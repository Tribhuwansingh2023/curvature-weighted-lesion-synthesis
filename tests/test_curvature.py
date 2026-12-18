"""Unit tests for Stage 4 contour extraction and signed curvature across 10 canonical geometries."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from src.curvature import (
    CONTOUR_METHODS,
    _signed_curvature_and_angles,
    compute_border_weight_maps,
    compute_subpixel_sdf,
    extract_contours,
    make_synthetic_test_suite,
)


class TestContourAndCurvature(unittest.TestCase):
    """Validates hierarchy, open/closed handling, orientation sign, and all 10 geometric masks."""

    def setUp(self) -> None:
        self.suite = make_synthetic_test_suite(size=128)
        self.remediated_contour_methods = ("retr_ccomp", "retr_tree", "marching_squares")

    def test_01_circle_analytic_curvature_all_remediated(self) -> None:
        item = self.suite["circle"]
        exp_k = item["expected_k"]  # +1/30
        for method in ("retr_ccomp", "retr_tree", "marching_squares", "sdf_hessian"):
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=3.0)
            self.assertEqual(res.n_outer, 1, msg=method)
            self.assertEqual(res.n_holes, 0, msg=method)
            self.assertGreater(float(res.all_signed_curvature.mean()), 0.0, msg=method)
            self.assertLess(abs(float(res.all_signed_curvature.mean()) - exp_k), 0.005, msg=method)

    def test_02_ellipse_high_vs_low_curvature_extrema(self) -> None:
        item = self.suite["ellipse"]
        for method in ("retr_ccomp", "retr_tree", "marching_squares", "sdf_hessian"):
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=3.0)
            abs_k = np.abs(res.all_signed_curvature)
            self.assertGreater(np.quantile(abs_k, 0.95), 3.0 * np.quantile(abs_k, 0.10), msg=method)

    def test_03_rectangle_flat_sides_and_sharp_corners(self) -> None:
        item = self.suite["rectangle"]
        for method in ("retr_ccomp", "retr_tree", "marching_squares", "sdf_hessian"):
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            k = res.all_signed_curvature
            self.assertLess(float(np.median(np.abs(k))), 0.03, msg=method)
            self.assertGreater(float(k.max()), 0.10, msg=method)

    def test_04_star_convex_tips_and_concave_valleys(self) -> None:
        item = self.suite["star"]
        for method in ("retr_ccomp", "retr_tree", "marching_squares", "sdf_hessian"):
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            k = res.all_signed_curvature
            self.assertGreater(float(k.max()), 0.05, msg=method)
            self.assertLess(float(k.min()), -0.05, msg=method)

    def test_05_inward_notch_negative_spike(self) -> None:
        item = self.suite["inward_notch"]
        for method in self.remediated_contour_methods:
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            k = res.all_signed_curvature
            self.assertLess(float(k.min()), -0.08, msg=f"{method} failed to capture inward notch negative spike")
            # Smooth circular body outside the notch retains positive mean curvature
            self.assertGreater(float(np.median(k)), 0.0, msg=method)

    def test_06_outward_tip_positive_spike(self) -> None:
        item = self.suite["outward_tip"]
        for method in self.remediated_contour_methods:
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            k = res.all_signed_curvature
            self.assertGreater(float(k.max()), 0.10, msg=f"{method} failed to capture outward tip positive spike")
            self.assertGreater(float(np.quantile(k, 0.98)), 2.0 * float(np.median(k)), msg=method)

    def test_07_multiple_components_never_discarded(self) -> None:
        item = self.suite["multiple_components"]
        leg = extract_contours(item["mask"], method="legacy_external", sigma=1.5)
        self.assertEqual(len(leg.components), 1)
        for method in self.remediated_contour_methods:
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            self.assertEqual(res.n_outer, 3, msg=f"{method} dropped secondary satellite components")
            self.assertEqual(len(res.components), 3, msg=method)

    def test_08_ring_hole_extracted_with_negative_curvature(self) -> None:
        item = self.suite["ring"]
        leg = extract_contours(item["mask"], method="legacy_external", sigma=2.0)
        self.assertEqual(leg.n_holes, 0)
        for method in ("retr_ccomp", "retr_tree", "marching_squares"):
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=2.5)
            self.assertEqual(res.n_outer, 1, msg=method)
            self.assertEqual(res.n_holes, 1, msg=method)
            outer = [c for c in res.components if c.role == "outer"][0]
            hole = [c for c in res.components if c.role == "hole"][0]
            self.assertAlmostEqual(float(outer.signed_curvature.mean()), item["expected_k_outer"], delta=0.008, msg=method)
            self.assertAlmostEqual(float(hole.signed_curvature.mean()), item["expected_k_hole"], delta=0.015, msg=method)

    def test_09_thin_structures_preserved(self) -> None:
        item = self.suite["thin_structures"]
        for method in self.remediated_contour_methods:
            res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=1.5)
            self.assertEqual(res.n_outer, 1, msg=method)
            # Bounding extent along y must include the thin top antenna (top ~28 px) and main bodies (~80 px)
            pts = res.all_points_xy
            self.assertLess(float(pts[:, 1].min()), 30.0, msg=f"{method} lost top thin antenna")
            self.assertGreater(float(pts[:, 0].max() - pts[:, 0].min()), 75.0, msg=method)

        # Verify 1-pixel wide thin line doesn't yield NaN or collapse to empty
        line_mask = np.zeros((64, 64), dtype=bool)
        line_mask[20:45, 32] = True
        ms_line = extract_contours(line_mask, method="marching_squares", sigma=1.5)
        self.assertEqual(len(ms_line.components), 1)
        self.assertTrue(np.all(np.isfinite(ms_line.all_signed_curvature)))

    def test_10_border_clipped_open_arcs_no_wrap_spikes(self) -> None:
        for key in ("border_clipped_native", "border_clipped_letterbox"):
            item = self.suite[key]
            exp_k = item["expected_k"]
            leg = extract_contours(item["mask"], method="legacy_external", sigma=1.5)
            # Legacy wraps closed rectangle corners along the frame edge
            self.assertTrue(leg.components[0].is_closed)
            for method in self.remediated_contour_methods:
                res = extract_contours(item["mask"], method=method, valid_mask=item["valid"], sigma=2.5)
                self.assertEqual(res.n_open_arcs, 1, msg=f"{key}/{method} should produce 1 open arc")
                arc = res.components[0]
                self.assertFalse(arc.is_closed, msg=f"{key}/{method} must not connect open endpoints")
                self.assertEqual(arc.role, "open_arc", msg=method)
                # Interior open arc matches 1/R without corner spikes > 0.08 at clipped intersections
                interior_k = arc.signed_curvature[4:-4]
                self.assertLess(abs(float(interior_k.mean()) - exp_k), 0.008, msg=f"{key}/{method}")
                self.assertLess(float(np.max(np.abs(arc.signed_curvature))), 0.08, msg=f"{key}/{method} had border spike")

    def test_hierarchy_depth_and_orientation_invariance(self) -> None:
        # Island inside hole inside outer disk -> depth 0, 1, 2 preserved in RETR_TREE
        m = np.zeros((128, 128), dtype=bool)
        yy, xx = np.ogrid[:128, :128]
        d = np.hypot(xx - 64.0, yy - 64.0)
        m[d <= 48.0] = True
        m[d <= 26.0] = False
        m[d <= 10.0] = True
        tree_res = extract_contours(m, method="retr_tree", sigma=2.0)
        depths = sorted(c.depth for c in tree_res.components)
        roles = sorted(c.role for c in tree_res.components)
        self.assertEqual(depths, [0, 1, 2])
        self.assertEqual(roles, ["hole", "outer", "outer"])
        # Inner island depth 2 has parent_idx pointing to the depth 1 hole component
        depth2 = [c for c in tree_res.components if c.depth == 2][0]
        self.assertGreaterEqual(depth2.parent_idx, 0)
        self.assertEqual(tree_res.components[depth2.parent_idx].depth, 1)

        # Reversing point traversal order must keep signed curvature identical via SDF inward-normal sign
        sdf = compute_subpixel_sdf(self.suite["border_clipped_native"]["mask"])
        pts = extract_contours(self.suite["border_clipped_native"]["mask"], method="marching_squares").components[0].points_xy
        k_fwd, _ = _signed_curvature_and_angles(pts, is_closed=False, sigma=2.0, sdf=sdf)
        k_rev, _ = _signed_curvature_and_angles(pts[::-1], is_closed=False, sigma=2.0, sdf=sdf)
        np.testing.assert_allclose(k_fwd, k_rev[::-1], atol=1e-5)

    def test_border_weight_maps_conservation_and_valid_isolation(self) -> None:
        item = self.suite["border_clipped_letterbox"]
        weights = compute_border_weight_maps(item["mask"], valid_mask=item["valid"], method="marching_squares")
        v = item["valid"]
        for name in ("U", "C", "S", "D"):
            w_arr = weights[name]
            self.assertFalse(np.any(w_arr[~v] > 0.0), msg=f"{name} leaked into ~valid padding")
            self.assertAlmostEqual(float(w_arr.sum()), 1.0, places=5, msg=name)
            self.assertTrue(np.all(np.isfinite(w_arr)), msg=name)

        # Empty mask fallback does not crash
        empty = np.zeros((64, 64), dtype=bool)
        w_empty = compute_border_weight_maps(empty)
        self.assertAlmostEqual(float(w_empty["U"].sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()