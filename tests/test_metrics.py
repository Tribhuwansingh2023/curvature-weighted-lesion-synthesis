"""Unit tests for Stage 6 Phase 9 evaluation metrics (`src/metrics.py`)."""
from __future__ import annotations

import unittest

import cv2
import numpy as np
import pandas as pd

from src.metrics import (
    aggregate_distribution_stats,
    check_perceptual_metrics_availability,
    compute_border_luma_profile,
    compute_boundary_geometry_metrics,
    compute_image_quality_metrics,
    compute_segmentation_metrics,
    evaluate_prediction_pair,
    holm_bonferroni,
    paired_model_comparison,
)
from src.preprocessing import compute_letterbox_geometry


class TestMetricsEngine(unittest.TestCase):
    def test_valid_masked_image_quality_ignores_padding(self) -> None:
        geom = compute_letterbox_geometry(1500, 1000, 128)
        valid = geom.build_valid_mask()
        real = np.full((128, 128, 3), 180, dtype=np.uint8)
        real[~valid] = 0
        fake = real.copy()
        fake[valid] = np.clip(real[valid].astype(np.int16) + 10, 0, 255).astype(np.uint8)
        # Corrupt padded border heavily; valid-only metrics must remain identical!
        fake_pad_corrupt = fake.copy()
        fake_pad_corrupt[~valid] = 250

        q1 = compute_image_quality_metrics(real, fake, valid_mask=valid)
        q2 = compute_image_quality_metrics(real, fake_pad_corrupt, valid_mask=valid)
        self.assertAlmostEqual(q1["mae"], 10.0, places=5)
        self.assertAlmostEqual(q1["mse"], 100.0, places=5)
        self.assertAlmostEqual(q1["psnr"], q2["psnr"], places=6)
        self.assertAlmostEqual(q1["ssim"], q2["ssim"], places=6)
        self.assertAlmostEqual(q1["mae"], q2["mae"], places=6)

    def test_border_luma_profile_halo_detection(self) -> None:
        yy, xx = np.ogrid[:128, :128]
        d = np.hypot(xx - 64.0, yy - 64.0)
        gt = d <= 26.0
        img_flat = np.full((128, 128, 3), 170, dtype=np.uint8)
        img_flat[gt] = 90
        p_flat = compute_border_luma_profile(img_flat, gt)
        self.assertAlmostEqual(p_flat["halo_excess_luma"], 0.0, delta=0.5)
        self.assertGreater(p_flat["boundary_contrast_luma"], 75.0)

        img_halo = img_flat.copy()
        img_halo[(~gt) & (d <= 29.0)] = 215
        p_halo = compute_border_luma_profile(img_halo, gt)
        self.assertGreater(p_halo["halo_excess_luma"], 40.0)

    def test_segmentation_metrics_valid_mask_and_auc(self) -> None:
        geom = compute_letterbox_geometry(1500, 1000, 128)
        valid = geom.build_valid_mask()
        yy, xx = np.ogrid[:128, :128]
        target = (np.hypot(xx - 64.0, yy - 64.0) <= 20.0) & valid
        pred = (np.hypot(xx - 66.0, yy - 64.0) <= 20.0) & valid
        # Inject false positives only in ~valid padding; must be ignored
        pred_noisy = pred.copy()
        pred_noisy[~valid] = True

        prob = np.where(pred, 0.9, 0.1).astype(np.float64)
        prob[~valid] = 0.0
        s1 = compute_segmentation_metrics(target, pred, valid_mask=valid, pred_prob=prob)
        s2 = compute_segmentation_metrics(target, pred_noisy, valid_mask=valid, pred_prob=prob)
        self.assertEqual(s1["tp"], s2["tp"])
        self.assertEqual(s1["fp"], s2["fp"])
        self.assertGreater(s1["dice"], 0.85)
        self.assertGreater(s1["roc_auc"], 0.90)
        self.assertGreater(s1["pr_auc"], 0.85)

        s_noprob = compute_segmentation_metrics(target, pred, valid_mask=valid, pred_prob=None)
        self.assertTrue(np.isnan(s_noprob["roc_auc"]))
        self.assertTrue(np.isnan(s_noprob["pr_auc"]))

        # Analytical tie-aware check: t=[1,1,0,0], score=[0.9,0.5,0.5,0.1]
        t_tie = np.array([[True, True], [False, False]])
        p_tie = t_tie.copy()
        sc_tie = np.array([[0.9, 0.5], [0.5, 0.1]])
        s_tie = compute_segmentation_metrics(t_tie, p_tie, pred_prob=sc_tie)
        self.assertAlmostEqual(s_tie["roc_auc"], 0.875, places=6)
        self.assertAlmostEqual(s_tie["pr_auc"], 0.5 + 1.0 / 3.0, places=6)

    def test_boundary_geometry_notch_tip_hole_and_displacement(self) -> None:
        size = 128
        t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
        gt = np.zeros((size, size), dtype=np.uint8)
        # Disk with one deep sharp inward notch and one sharp outward tip
        r = np.full_like(t, 34.0)
        pts = np.c_[64.0 + r * np.cos(t), 64.0 + r * np.sin(t)]
        cv2.fillPoly(gt, [np.round(pts).astype(np.int32)], 1)
        gt_base = gt.copy()
        # Carve sharp V-notch on right
        notch = np.array([[104, 58], [76, 64], [104, 70]], dtype=np.int32)
        cv2.fillPoly(gt, [notch], 0)
        # Add outward tip on left
        tip = np.array([[30, 58], [14, 64], [30, 70]], dtype=np.int32)
        cv2.fillPoly(gt, [tip], 1)

        # 1. Exact identity check
        exact = compute_boundary_geometry_metrics(gt > 0, gt > 0)
        self.assertFalse(exact["failed_contour"])
        self.assertAlmostEqual(exact["assd_px"], 0.0, places=6)
        self.assertAlmostEqual(exact["sharp_px"], 0.0, places=6)
        self.assertAlmostEqual(exact["inward_notch_px"], 0.0, places=6)
        self.assertAlmostEqual(exact["outward_tip_px"], 0.0, places=6)
        self.assertEqual(exact["bf1_1"], 1.0)
        self.assertEqual(exact["topology_preserved"], 1.0)

        # 2. Smooth circle pred misses both notch & tip while matching smooth boundary
        miss_sharp = compute_boundary_geometry_metrics(gt > 0, gt_base > 0)
        self.assertGreater(miss_sharp["inward_notch_px"], miss_sharp["smooth_px"])
        self.assertGreater(miss_sharp["outward_tip_px"], miss_sharp["smooth_px"])

        # 3. Signed radial displacement check (expanded disk vs shrunk disk)
        yy, xx = np.ogrid[:size, :size]
        d = np.hypot(xx - 64.0, yy - 64.0)
        m_gt = d <= 30.0
        m_exp = d <= 33.0
        m_shr = d <= 27.0
        g_exp = compute_boundary_geometry_metrics(m_gt, m_exp)
        g_shr = compute_boundary_geometry_metrics(m_gt, m_shr)
        self.assertLess(g_exp["boundary_disp_median_px"], -2.0)
        self.assertGreater(g_shr["boundary_disp_median_px"], 2.0)
        self.assertAlmostEqual(g_exp["assd_px"], 3.0, delta=0.5)

        # 4. Ring hole preservation vs filled hole
        ring_gt = (d <= 40.0) & (d >= 14.0)
        ring_filled = d <= 40.0
        g_hole = compute_boundary_geometry_metrics(ring_gt, ring_filled)
        self.assertEqual(g_hole["gt_n_holes"], 1)
        self.assertEqual(g_hole["pred_n_holes"], 0)
        self.assertEqual(g_hole["n_hole_diff"], -1)
        self.assertEqual(g_hole["topology_preserved"], 0.0)
        self.assertGreater(g_hole["hd_px"], 10.0)

        # 5. Border-clipped lesion inside valid box preserves open arc
        geom = compute_letterbox_geometry(1500, 1000, size)
        valid = geom.build_valid_mask()
        y0, _, _, _ = geom.valid_box
        bc_gt = (np.hypot(xx - 64.0, yy - float(y0 + 10)) <= 24.0) & valid
        g_bc = compute_boundary_geometry_metrics(bc_gt, bc_gt, valid_mask=valid)
        self.assertEqual(g_bc["gt_open_arcs"], 1)
        self.assertFalse(g_bc["failed_contour"])

    def test_statistical_aggregation_image_unit_and_holm(self) -> None:
        # 24 images x 2 seeds -> experimental unit MUST be n_images = 24, n_seeds = 2
        rows = []
        rng = np.random.default_rng(7)
        for iid in range(24):
            b_base = 2.0 + rng.normal(0.0, 0.2)
            for seed in (42, 43):
                rows.append({"id": f"img_{iid:02d}", "seed": seed, "model": "B", "sharp_px": b_base, "dice": 0.90})
                rows.append({"id": f"img_{iid:02d}", "seed": seed, "model": "C", "sharp_px": b_base - 0.5, "dice": 0.93})
                rows.append({"id": f"img_{iid:02d}", "seed": seed, "model": "D", "sharp_px": b_base + 0.3, "dice": 0.89})
        df = pd.DataFrame(rows)

        agg = aggregate_distribution_stats(df, ["model"], ["sharp_px", "dice"])
        self.assertEqual(set(agg["n_images"].unique()), {24})

        paired = paired_model_comparison(
            df,
            comparisons=[("C", "B"), ("D", "B")],
            metrics=["sharp_px", "dice"],
            primary_spec=("D", "B", "sharp_px"),
            n_boot=500,
        )
        c_sharp = paired[(paired["new"] == "C") & (paired["metric"] == "sharp_px")].iloc[0]
        self.assertEqual(c_sharp["n_images"], 24)
        self.assertEqual(c_sharp["n_seeds"], 2)
        self.assertAlmostEqual(c_sharp["delta"], -0.5, places=6)
        self.assertEqual(c_sharp["pct_images_better"], 100.0)
        self.assertLess(c_sharp["holm_p"], 1e-3)

        adj = holm_bonferroni([0.001, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.003, places=6)
        self.assertAlmostEqual(adj[2], 0.06, places=6)
        self.assertAlmostEqual(adj[1], 0.06, places=6)

    def test_evaluate_pair_and_perceptual_availability(self) -> None:
        avail = check_perceptual_metrics_availability()
        self.assertIn("lpips", avail)
        self.assertIn("kid", avail)
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        yy, xx = np.ogrid[:64, :64]
        gt = np.hypot(xx - 32.0, yy - 32.0) <= 14.0
        res = evaluate_prediction_pair(gt, gt, real_rgb=img, fake_rgb=img)
        self.assertAlmostEqual(res["dice"], 1.0)
        self.assertAlmostEqual(res["mae"], 0.0)
        self.assertAlmostEqual(res["assd_px"], 0.0)


if __name__ == "__main__":
    unittest.main()
