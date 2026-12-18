"""Unit tests for aspect-preserving preprocessing, topology invariants, and reference evaluation."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.preprocessing import (
    CANONICAL_PREPROCESS_METHOD,
    _extract_boundary_4conn,
    build_reference_structures,
    canonical_preprocess_pair,
    compute_letterbox_geometry,
    compute_mask_topology,
    evaluate_mask_against_reference,
    preprocess_mask,
    preprocess_pair,
)


def _make_complex_lesion_pair(h: int = 768, w: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Builds a high-res synthetic lesion with tip, inward notch, interior hole, thin neck, and island."""
    mask = np.zeros((h, w), dtype=np.uint8)
    # Main bulbous body
    cv2.circle(mask, (w // 2 - 40, h // 2), 180, 255, -1)
    # Second connected lobe attached via thin horizontal bridge (~12px tall)
    cv2.circle(mask, (w // 2 + 210, h // 2), 65, 255, -1)
    cv2.rectangle(mask, (w // 2 + 100, h // 2 - 6), (w // 2 + 165, h // 2 + 6), 255, -1)
    # Outward sharp peninsula/tip (~36px wide base tapering to apex)
    tip_poly = np.array([[w // 2 - 55, h // 2 - 170], [w // 2 - 40, h // 2 - 255], [w // 2 - 22, h // 2 - 170]])
    cv2.fillPoly(mask, [tip_poly], 255)
    # Deep inward notch cut into bottom of main disk (~26px wide x 55px deep)
    notch_poly = np.array([[w // 2 - 60, h // 2 + 185], [w // 2 - 45, h // 2 + 115], [w // 2 - 30, h // 2 + 185]])
    cv2.fillPoly(mask, [notch_poly], 0)
    # Genuine interior hole (radius 18 px -> ~2.2 px at 128)
    cv2.circle(mask, (w // 2 - 90, h // 2 - 20), 18, 0, -1)
    # Genuine small isolated satellite component (12 px radius, away from main disk)
    cv2.circle(mask, (w // 2 - 290, h // 2 + 140), 12, 255, -1)

    photo = np.full((h, w, 3), 210, dtype=np.uint8)
    photo[mask > 0] = [110, 65, 50]
    return photo, mask


class TestPreprocessingAndTopology(unittest.TestCase):
    """Validates letterbox alignment, topological invariants, and structural feature retention."""

    def test_letterbox_geometry_matches_pillow_pad(self) -> None:
        cases = [
            (3008, 2000, 128),
            (4288, 2848, 128),
            (6708, 4459, 128),
            (6708, 4459, 256),
            (1022, 767, 128),
            (767, 1022, 256),
            (1504, 1129, 128),
            (1000, 1000, 128),
        ]
        for w, h, s in cases:
            geom = compute_letterbox_geometry(w, h, s)
            pad_v = np.asarray(
                ImageOps.pad(Image.new("L", (w, h), 255), (s, s), method=Image.Resampling.NEAREST, color=0)
            ) > 127
            np.testing.assert_array_equal(geom.build_valid_mask(), pad_v)

    def test_topology_euler_invariants(self) -> None:
        from skimage.measure import label as sk_label

        empty = np.zeros((64, 64), dtype=bool)
        self.assertEqual(compute_mask_topology(empty), {"cc_8": 0, "holes_4": 0, "euler_char": 0, "area_px": 0})

        disk = np.zeros((64, 64), dtype=bool)
        disk[16:48, 16:48] = True
        self.assertEqual(compute_mask_topology(disk), {"cc_8": 1, "holes_4": 0, "euler_char": 1, "area_px": 1024})

        ring = disk.copy()
        ring[24:40, 24:40] = False
        ring[6:10, 6:10] = True
        topo = compute_mask_topology(ring)
        self.assertEqual(topo["cc_8"], int(sk_label(ring, connectivity=2).max()))
        self.assertEqual(topo["holes_4"], int(sk_label(1 - np.pad(ring, 1, constant_values=0), connectivity=1).max()) - 1)
        self.assertEqual(topo["cc_8"], 2)
        self.assertEqual(topo["holes_4"], 1)
        self.assertEqual(topo["euler_char"], 1)

    def test_shared_geometry_and_topology_aware_retention(self) -> None:
        photo, mask = _make_complex_lesion_pair(768, 1024)
        ref = build_reference_structures(mask)
        self.assertEqual(ref["topo"]["cc_8"], 2)
        self.assertEqual(ref["topo"]["holes_4"], 1)
        self.assertEqual(len(ref["small_comp_coords"]), 1)
        self.assertGreaterEqual(len(ref["tip_coords"]), 1)
        self.assertGreaterEqual(len(ref["notch_coords"]), 1)

        for method in ("direct_nearest", "pad_nearest", "pad_area_t05", "pad_linear_t05", "pad_topo_aware"):
            m_out, p_out, v_out, geom = preprocess_pair(photo, mask, method=method, target_size=128)
            m_only, v_only, geom_only = preprocess_mask(mask, method=method, target_size=128)
            np.testing.assert_array_equal(m_out, m_only)
            np.testing.assert_array_equal(v_out, v_only)
            self.assertEqual(geom, geom_only)
            self.assertEqual(m_out.shape, (128, 128))
            self.assertEqual(p_out.shape, (128, 128, 3))
            self.assertEqual(v_out.shape, (128, 128))
            # Foreground mask must never bleed outside valid image box
            self.assertFalse(np.any(m_out & (~v_out)))
            res = evaluate_mask_against_reference(ref, m_out, geom)
            self.assertGreater(res["dice_vs_nat"], 0.90)
            if method == "pad_topo_aware":
                self.assertTrue(res["topo_preserved"], f"Expected exact topology preservation on {method}: {res}")
                self.assertEqual(res["small_comp_hit_rate"], 1.0)

    def test_ckdtree_boundary_distances_match_exact_edt(self) -> None:
        _, mask = _make_complex_lesion_pair(384, 512)
        ref = build_reference_structures(mask)
        m_out, v_out, geom = preprocess_mask(mask, method="pad_topo_aware", target_size=128)
        self.assertTrue(np.any(v_out))
        res = evaluate_mask_against_reference(ref, m_out, geom)

        inner_crop = m_out[geom.y0 : geom.y1, geom.x0 : geom.x1].astype(np.uint8) * 255
        cand_up = cv2.resize(inner_crop, (512, 384), interpolation=cv2.INTER_NEAREST) > 127
        bnd_ref = _extract_boundary_4conn(ref["mask"])
        bnd_up = _extract_boundary_4conn(cand_up)
        edt_ref = cv2.distanceTransform((~bnd_ref).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        edt_up = cv2.distanceTransform((~bnd_up).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        assd_edt = float(np.concatenate([edt_ref[bnd_up], edt_up[bnd_ref]]).mean())
        self.assertLess(abs(res["assd_nat_px"] - assd_edt), 0.1)

    def test_fast_upsampled_boundary_matches_bruteforce_exactly(self) -> None:
        from src.preprocessing import _extract_upsampled_boundary_pts_fast, _get_upsample_grid_cache

        for h, w, tsz in [(767, 1022, 128), (511, 383, 256)]:
            _, mask = _make_complex_lesion_pair(h, w)
            # Clip left edge on half of one image to test boundary clipping frame edge too
            mask[100:250, 0:25] = 255
            ref = build_reference_structures(mask)
            for method in ("direct_nearest", "pad_area_t05", "pad_topo_aware"):
                m_out, _, geom = preprocess_mask(mask, method=method, target_size=tsz, nat_topo_info=ref["nat_topo_info"])
                inner = np.ascontiguousarray(m_out[geom.y0 : geom.y1, geom.x0 : geom.x1] > 0)
                grid = _get_upsample_grid_cache(ref, inner.shape[0], inner.shape[1])
                pts_fast = _extract_upsampled_boundary_pts_fast(inner, grid, h, w)

                cand_up = cv2.resize(inner.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
                pts_brute = np.argwhere(_extract_boundary_4conn(cand_up)).astype(np.float32)
                np.testing.assert_array_equal(pts_fast, pts_brute)
                self.assertEqual(int(grid["cell_area"][inner].sum()), int(cand_up.sum()))
                self.assertEqual(int(grid["cell_fg"][inner].sum()), int(np.logical_and(ref["mask"], cand_up).sum()))

    def test_exact_disk_open_close_bbox_equals_full_frame(self) -> None:
        from src.preprocessing import _exact_disk_open_close

        m = np.zeros((180, 220), dtype=bool)
        # Concave C-shape touching top border and leaving empty space elsewhere
        m[0:50, 40:140] = True
        m[10:35, 65:115] = False
        m[90:140, 120:190] = True
        m[110:120, 150:160] = False
        r = 7
        op_bbox, cl_bbox = _exact_disk_open_close(m, r)

        pad_w = r + 2
        m_pad = np.pad(m.astype(np.uint8), pad_w, constant_values=0)
        er = cv2.distanceTransform(m_pad, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > float(r)
        op_full = (cv2.distanceTransform((~er).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= float(r))[pad_w:-pad_w, pad_w:-pad_w]
        dl = cv2.distanceTransform((1 - m_pad).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= float(r)
        cl_full = (cv2.distanceTransform(dl.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > float(r))[pad_w:-pad_w, pad_w:-pad_w]

        np.testing.assert_array_equal(op_bbox, op_full)
        np.testing.assert_array_equal(cl_bbox, cl_full)

    def test_canonical_pair_spatial_sync_and_edge_cases(self) -> None:
        self.assertEqual(CANONICAL_PREPROCESS_METHOD, "pad_area_t05")
        # Asymmetric lesion + fiducial color patch in photo must stay aligned after canonical preprocessing
        h, w = 240, 360
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[30:90, 220:300] = 255
        photo = np.full((h, w, 3), 200, dtype=np.uint8)
        photo[mask > 0] = [40, 80, 120]
        m_out, p_out, v_out, geom = canonical_preprocess_pair(photo, mask, target_size=128)
        self.assertEqual((geom.inner_w, geom.inner_h), (128, 85))
        # Padded borders strictly zero in photo, False in mask and valid_mask
        self.assertTrue(np.all(p_out[~v_out] == 0))
        self.assertFalse(np.any(m_out & (~v_out)))
        # Foreground interior in resized mask corresponds strictly to dark fiducial pixels in photo
        self.assertLess(float(p_out[m_out].mean()), 130.0)
        self.assertGreater(float(p_out[v_out & (~m_out)].mean()), 160.0)

        # Empty mask and 1-pixel mask edge cases must not crash
        empty_m = np.zeros((100, 150), dtype=np.uint8)
        empty_p = np.zeros((100, 150, 3), dtype=np.uint8)
        em_out, ep_out, ev_out, _ = canonical_preprocess_pair(empty_p, empty_m, target_size=128)
        self.assertFalse(np.any(em_out))
        self.assertEqual(compute_mask_topology(em_out)["cc_8"], 0)

        dot_m = np.zeros((100, 150), dtype=np.uint8)
        dot_m[50, 75] = 255
        dm_out, _, dv_out, _ = canonical_preprocess_pair(empty_p, dot_m, target_size=128)
        self.assertFalse(np.any(dm_out & (~dv_out)))


if __name__ == "__main__":
    unittest.main()
