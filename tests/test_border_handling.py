"""Unit tests for Stage 5 Phase 5 valid-region border-clipped mask handling."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.border_handling import (
    audit_valid_region_borders,
    compute_buffered_border_weight_maps,
    extract_border_aware_contours,
    make_border_synthetic_suite,
)
from src.preprocessing import compute_letterbox_geometry


class TestBorderHandling(unittest.TestCase):
    """Validates active valid_box tracking, open-arc exclusion, and localized intersection buffering."""

    def setUp(self) -> None:
        self.suite = make_border_synthetic_suite(size=128)

    def test_01_valid_region_edge_audit_landscape_vs_legacy(self) -> None:
        # Landscape letterbox lesion touching top valid rim y0=21 NEVER touches canvas outer row 0!
        item = self.suite["clipped_circle_landscape"]
        audit = audit_valid_region_borders(item["mask"], valid_mask=item["valid"])
        self.assertTrue(audit.touches_top)
        self.assertFalse(audit.touches_bottom)
        self.assertTrue(audit.touches_any_valid_edge)
        # Legacy [0,:], [-1,:], [:,0], [:,-1] misses top-valid-rim contact completely unless left/right hit
        # Wait: R=36 at x=64 spans x in [28, 100], so legacy_canvas_touch is strictly False!
        self.assertFalse(audit.legacy_canvas_touch)
        self.assertEqual(audit.valid_box, compute_letterbox_geometry(1500, 1000, 128).valid_box)
        self.assertEqual(audit.valid_box, (22, 107, 0, 128))
        self.assertGreater(audit.edge_contact_px["top"], 30)
        self.assertGreater(audit.artificial_frame_perimeter_px, 30.0)
        self.assertEqual(audit.n_intersections, 2)

    def test_02_open_arc_and_no_corner_curvature_spikes(self) -> None:
        for key in ("clipped_circle_landscape", "clipped_corner_landscape"):
            item = self.suite[key]
            m, v = item["mask"], item["valid"]
            res_leg = extract_border_aware_contours(m, valid_mask=v, method="legacy_external", sigma=2.5)
            res_b0 = extract_border_aware_contours(m, valid_mask=v, method="retr_tree", sigma=2.5, border_buffer_px=0, intersection_mode="localized")
            res_b2 = extract_border_aware_contours(m, valid_mask=v, method="retr_tree", sigma=2.5, border_buffer_px=2, intersection_mode="localized")

            self.assertEqual(res_b0.n_open_arcs, item["expected_open"], msg=key)
            self.assertEqual(res_b2.n_open_arcs, item["expected_open"], msg=key)
            self.assertFalse(res_b0.components[0].is_closed, msg=key)
            self.assertFalse(res_b2.components[0].is_closed, msg=key)
            # Legacy wraps corner spikes strongly (> 0.25); buffered localized eliminates corner distortion
            self.assertGreater(float(np.max(np.abs(res_leg.all_signed_curvature))), 0.20, msg=key)
            self.assertLess(float(np.max(np.abs(res_b2.all_signed_curvature))), 0.08, msg=key)
            self.assertLess(abs(float(res_b2.all_signed_curvature.mean()) - item["expected_k"]), 0.012, msg=key)
            # Buffer trims length strictly near intersections
            self.assertLess(len(res_b2.all_points_xy), len(res_b0.all_points_xy), msg=key)

    def test_03_localized_buffer_preserves_unclipped_near_wall_island(self) -> None:
        # Global rim erosion at buffer=2 clips an unclipped island sitting 1 px from bottom wall;
        # localized intersection buffering keeps ONLY cut lesions buffered and preserves the island closed!
        item = self.suite["clipped_plus_near_wall_island"]
        m, v = item["mask"], item["valid"]

        res_global = extract_border_aware_contours(
            m, valid_mask=v, method="retr_tree", sigma=1.5, border_buffer_px=2, intersection_mode="global_rim"
        )
        res_local = extract_border_aware_contours(
            m, valid_mask=v, method="retr_tree", sigma=1.5, border_buffer_px=2, intersection_mode="localized"
        )

        # Global clips the unclipped island (open_arcs == 2 or closed n_outer == 0)
        self.assertEqual(res_global.n_outer, 0)
        # Localized keeps the unclipped near-wall island as closed outer=1 AND the cut top lesion as open_arc=1
        self.assertEqual(res_local.n_outer, 1)
        self.assertEqual(res_local.n_open_arcs, 1)
        closed_island = [c for c in res_local.components if c.is_closed][0]
        self.assertEqual(closed_island.role, "outer")

    def test_04_buffered_weight_maps_conservation_and_zero_rim_leak(self) -> None:
        for key in self.suite:
            item = self.suite[key]
            m, v = item["mask"], item["valid"]
            wm = compute_buffered_border_weight_maps(
                m, valid_mask=v, method="retr_tree", border_buffer_px=2, intersection_mode="localized", exclude_touched_rim_band=True
            )
            audit = wm["audit"]
            for k in ("U", "C", "S", "D"):
                w = wm[k]
                self.assertAlmostEqual(float(w.sum()), 1.0, places=5, msg=f"{key}/{k}")
                self.assertFalse(np.any(w[~v] > 0.0), msg=f"{key}/{k} leaked outside valid_mask")
                self.assertEqual(float(w[audit.touched_rim_mask].sum()), 0.0, msg=f"{key}/{k} leaked onto cut wall")
                self.assertTrue(np.all(np.isfinite(w)), msg=f"{key}/{k}")

    def test_05_notch_retained_when_clipped_elsewhere(self) -> None:
        item = self.suite["clipped_notch_portrait"]
        res = extract_border_aware_contours(
            item["mask"], valid_mask=item["valid"], method="retr_tree", sigma=1.5, border_buffer_px=2, intersection_mode="localized"
        )
        self.assertEqual(res.n_open_arcs, 1)
        k = res.all_signed_curvature
        # True interior inward notch remains strongly negative even after stripping left boundary cut
        self.assertLess(float(k.min()), -0.10)
        # Positive smooth body flanks the notch
        self.assertGreater(float(np.median(k)), 0.0)


if __name__ == "__main__":
    unittest.main()
