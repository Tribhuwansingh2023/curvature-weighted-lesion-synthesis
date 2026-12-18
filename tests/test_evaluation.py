"""Unit tests for Stage 6 evaluation utilities (`src/evaluation.py`)."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np
import pandas as pd
import torch

from src.evaluation import (
    _verdict_rows_from_paired,
    build_unet,
    compute_radial_luma_profile,
    evaluate_geometry_with_cached_gt,
    infer_segmenter_probs,
    precompute_gt_cache,
    render_stage6_halo_and_bias_figure,
)
from src.metrics import compute_boundary_geometry_metrics


class TestStage6Evaluation(unittest.TestCase):
    def test_unet_shapes_and_valid_masking(self) -> None:
        torch.manual_seed(0)
        net = build_unet(3, 1, width=16).eval()
        imgs = np.full((2, 64, 64, 3), 128, dtype=np.uint8)
        imgs[0, 16:48, 16:48] = 60
        valid = np.zeros((2, 64, 64), dtype=bool)
        valid[:, 8:56, :] = True
        probs = infer_segmenter_probs(net, imgs, valid, batch_size=1, device=torch.device("cpu"))
        self.assertEqual(probs.shape, (2, 64, 64))
        self.assertTrue(np.all(probs[~valid] == 0.0))
        self.assertTrue(np.all((probs[valid] > 0.0) & (probs[valid] < 1.0)))

    def test_cached_gt_evaluator_exact_parity_with_src_metrics(self) -> None:
        h, w = 96, 96
        valid = np.zeros((h, w), dtype=bool)
        valid[12:84, 6:90] = True

        # Complex landscape mask: main clipped lesion + hole + satellite + notch
        gt = np.zeros((h, w), dtype=bool)
        yy, xx = np.mgrid[0:h, 0:w]
        main_disk = ((xx - 44) ** 2 + (yy - 28) ** 2) <= 22 ** 2
        gt[main_disk] = True
        gt[((xx - 44) ** 2 + (yy - 28) ** 2) <= 6 ** 2] = False  # hole
        gt[(xx >= 58) & (xx <= 66) & (yy >= 24) & (yy <= 32)] = False  # notch / indents
        gt[((xx - 74) ** 2 + (yy - 64) ** 2) <= 6 ** 2] = True  # satellite component
        gt &= valid

        # Slightly eroded / smoothed predicted mask
        pred = cv2.erode(gt.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        pred &= valid

        ref = compute_boundary_geometry_metrics(gt, pred, valid_mask=valid)
        cache = precompute_gt_cache(gt[None, ...], valid[None, ...])
        fast = evaluate_geometry_with_cached_gt(cache[0], pred)

        self.assertEqual(set(ref.keys()), set(fast.keys()))
        for k in ref:
            va, vb = ref[k], fast[k]
            if isinstance(va, (bool, np.bool_)):
                self.assertEqual(bool(va), bool(vb), msg=f"Mismatch bool key={k}")
            elif isinstance(va, (int, np.integer)):
                self.assertEqual(int(va), int(vb), msg=f"Mismatch int key={k}")
            elif np.isnan(va) or np.isnan(vb):
                self.assertTrue(np.isnan(va) and np.isnan(vb), msg=f"Mismatch NaN key={k}: {va} vs {vb}")
            else:
                self.assertAlmostEqual(float(va), float(vb), places=10, msg=f"Mismatch float key={k}")

    def test_radial_luma_profile_detects_outer_halo(self) -> None:
        h, w = 96, 96
        valid = np.ones((h, w), dtype=bool)
        yy, xx = np.mgrid[0:h, 0:w]
        mask = ((xx - 48) ** 2 + (yy - 48) ** 2) <= 20 ** 2
        from scipy.ndimage import distance_transform_edt

        d_in = distance_transform_edt(mask)
        d_out = distance_transform_edt(~mask)
        d_signed = (d_out - d_in).astype(np.float32)

        img_clean = np.full((h, w, 3), 170, dtype=np.uint8)
        img_clean[mask] = 50
        img_halo = img_clean.copy()
        halo_ring = (~mask) & (d_out <= 3.0)
        img_halo[halo_ring] = 225  # artificial bright halo ring

        p_clean = compute_radial_luma_profile(img_clean, d_signed, valid, radii=range(-4, 8))
        p_halo = compute_radial_luma_profile(img_halo, d_signed, valid, radii=range(-4, 8))
        self.assertGreater(p_halo[2] - p_halo[7], 40.0)
        self.assertLess(abs(p_clean[2] - p_clean[7]), 2.0)

    def test_verdict_and_halo_figure_render(self) -> None:
        paired = pd.DataFrame(
            [
                {"detector": "unet", "new": "C", "ref": "B", "metric": "sharp_px", "n_images": 20, "delta": -0.5, "lower95": -0.7, "upper95": -0.3},
                {"detector": "unet", "new": "C", "ref": "B", "metric": "smooth_px", "n_images": 20, "delta": -0.2, "lower95": -0.3, "upper95": -0.1},
                {"detector": "unet", "new": "C", "ref": "B", "metric": "smooth_reverse_px", "n_images": 20, "delta": -0.1, "lower95": -0.2, "upper95": 0.0},
            ]
        )
        verd = _verdict_rows_from_paired(paired)
        self.assertEqual(len(verd), 1)
        self.assertTrue(bool(verd.iloc[0]["sharp_improved"]))
        self.assertTrue(bool(verd.iloc[0]["smooth_both_non_inferior"]))

        co_rows = []
        rad_rows = []
        for m, gap, hx in [("REAL", 0.25, 1.0), ("B", 0.30, 2.0), ("G", 0.35, 14.0), ("H", 0.28, 11.0)]:
            co_rows.append(
                {
                    "id": "id1",
                    "model": m,
                    "seed": 42 if m != "REAL" else 0,
                    "in_confirm_clean": True,
                    "det_dice_vs_gt": 0.90 if m != "REAL" else 0.78,
                    "crit_dice_vs_gt": 0.89 if m != "REAL" else 0.77,
                    "otsu_rem_dice_vs_gt": 0.90 - gap,
                    "det_minus_otsu_dice": gap,
                    "halo_excess_luma": hx,
                }
            )
            for r in range(-6, 9):
                rad_rows.append({"cohort": "confirm_clean_n573", "model": m, "radius_px": r, "mean_luma": 150.0 + (hx if 1 <= r <= 3 else 0.0)})
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "halo.png"
            render_stage6_halo_and_bias_figure(pd.DataFrame(co_rows), pd.DataFrame(rad_rows), pd.DataFrame(), out_png)
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
