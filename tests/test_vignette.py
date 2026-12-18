"""Unit tests for Phase 6 valid-region-aware vignette detection (`src/vignette.py`)."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.preprocessing import CANONICAL_PREPROCESS_METHOD, compute_letterbox_geometry, preprocess_pair
from src.vignette import (
    detect_vignette,
    legacy_vignette_detector,
    otsu_segment_lesion,
    valid_rim_vignette_detector,
)


def _make_padded_skin(src_w: int, src_h: int, target: int = 128, skin_rgb=(210, 180, 165)):
    geom = compute_letterbox_geometry(src_w, src_h, target)
    valid = geom.build_valid_mask()
    img = np.zeros((target, target, 3), dtype=np.uint8)
    img[valid] = np.array(skin_rgb, dtype=np.uint8)
    return img, valid, geom


class TestVignetteDetection(unittest.TestCase):
    def test_landscape_padding_and_metallic_bezel_rescue(self) -> None:
        # Landscape 1500x1000 -> y0=21..y1=107, x0=0..x1=128
        img, valid, geom = _make_padded_skin(1500, 1000, 128)
        y0, y1, x0, x1 = geom.valid_box
        yy, xx = np.ogrid[:128, :128]
        # 4-corner metallic octagonal/circular bezel at gray ~20 (missed by <=15 threshold)
        # Keep 1-px bright strip at x=0, x=127 so legacy canvas-rim flood-fill is also blind
        for cy, cx in [(y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)]:
            corner_disk = (np.hypot(yy - cy, xx - cx) <= 13.0) & valid
            img[corner_disk] = np.array([20, 20, 21], dtype=np.uint8)
        img[:, 0] = np.where(valid[:, 0], 200, 0)[:, None]
        img[:, -1] = np.where(valid[:, -1], 200, 0)[:, None]

        leg = legacy_vignette_detector(img, valid, threshold=15)
        res = detect_vignette(img, valid)
        self.assertFalse(bool(leg.any()), "Legacy <=15 canvas-rim detector should miss metallic interior-rim bezel")
        self.assertTrue(res.has_vignette)
        self.assertEqual(res.n_corners_anchored, 4)
        self.assertFalse(bool((res.vignette_mask & ~valid).any()), "Vignette mask must never leak into ~valid")
        self.assertEqual(int(res.safe_roi_mask.sum() + res.border_artifact_mask.sum()), int(valid.sum()))

    def test_portrait_padding_clean_vs_vignette(self) -> None:
        img_clean, valid_p, geom_p = _make_padded_skin(1000, 1500, 128)
        res_clean = detect_vignette(img_clean, valid_p)
        self.assertFalse(res_clean.has_vignette)
        self.assertFalse(res_clean.has_border_artifact)

        img_vig = img_clean.copy()
        y0, y1, x0, x1 = geom_p.valid_box
        yy, xx = np.ogrid[:128, :128]
        for cy, cx in [(y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)]:
            img_vig[(np.hypot(yy - cy, xx - cx) <= 16.0) & valid_p] = np.array([4, 4, 5], dtype=np.uint8)
        res_vig = detect_vignette(img_vig, valid_p)
        self.assertTrue(res_vig.has_vignette)
        self.assertEqual(res_vig.n_corners_anchored, 4)
        self.assertFalse(bool((res_vig.vignette_mask & ~valid_p).any()))

    def test_unpadded_native_edge_crescent_border_erode(self) -> None:
        # Unpadded valid_mask=None tests the critical cv2.erode(..., borderValue=0) fix!
        h, w = 160, 240
        img = np.full((h, w, 3), np.array([205, 175, 160], dtype=np.uint8))
        # Left-edge circular crescent spanning 15%..85% of height, faded corners (matching ISIC_0013975)
        yy, xx = np.ogrid[:h, :w]
        crescent = (xx <= 18) & (yy >= 20) & (yy <= 140)
        img[crescent] = np.array([14, 14, 14], dtype=np.uint8)
        res = detect_vignette(img, valid_mask=None)
        self.assertTrue(res.has_vignette, "Unpadded left-edge circular crescent must be detected via borderValue=0 rim")

    def test_white_scanner_frame_corner_seeding(self) -> None:
        # 1-px white outer border sealing pitch-black 4-corner aperture (ISIC_0000036 failure mode)
        img, valid, geom = _make_padded_skin(1500, 1125, 256)
        y0, y1, x0, x1 = geom.valid_box
        yy, xx = np.ogrid[:256, :256]
        for cy, cx in [(y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)]:
            img[(np.hypot(yy - cy, xx - cx) <= 44.0) & valid] = np.array([2, 2, 2], dtype=np.uint8)
        # Seal outer 1-px perimeter inside valid_box with white [255,255,255] scanner frame
        img[y0, x0:x1] = 255
        img[y1 - 1, x0:x1] = 255
        img[y0:y1, x0] = 255
        img[y0:y1, x1 - 1] = 255

        leg = legacy_vignette_detector(img, valid)
        vrim = valid_rim_vignette_detector(img, valid)
        res = detect_vignette(img, valid)
        self.assertFalse(bool(leg.any()))
        self.assertFalse(bool(vrim.any()))
        self.assertTrue(res.has_vignette)
        self.assertEqual(res.n_corners_anchored, 4)

    def test_scanner_black_frame_bar_and_otsu_safety(self) -> None:
        # Solid pitch-black horizontal bar sealed behind 1-px white border (ISIC_0000160 pattern)
        img, valid, geom = _make_padded_skin(720, 540, 128, skin_rgb=(220, 185, 175))
        y0, y1, x0, x1 = geom.valid_box
        img[y0, x0:x1] = 255
        img[y0 + 1 : y0 + 8, x0 + 1 : x1 - 1] = 2
        # Add central brown lesion
        yy, xx = np.ogrid[:128, :128]
        lesion = np.hypot(xx - 64, yy - 70) <= 18
        img[lesion] = np.array([120, 65, 45], dtype=np.uint8)

        res = detect_vignette(img, valid)
        self.assertFalse(res.has_vignette, "Full-width horizontal black bar should classify as scanner bar, not optical vignette")
        self.assertTrue(res.has_border_artifact)
        self.assertFalse(bool(res.safe_roi_mask[y0 + 4, 64]), "Bar pixels must be excluded from safe_roi_mask")

        otsu_rem = otsu_segment_lesion(img, valid, use_remediated=True)
        iou_lesion = float((otsu_rem & lesion).sum()) / float((otsu_rem | lesion).sum())
        self.assertGreater(iou_lesion, 0.85)

    def test_dark_border_clipped_melanoma_not_flagged(self) -> None:
        # Dark warm-brown melanoma (R-B=+22) clipped at top-mid & touching bottom-right (ISIC_0015372/14790 style)
        img, valid, geom = _make_padded_skin(1500, 1000, 128, skin_rgb=(210, 180, 165))
        y0, y1, x0, x1 = geom.valid_box
        yy, xx = np.ogrid[:128, :128]
        lesion = (np.hypot(xx - 72.0, yy - float(y0 + 12)) <= 20.0) & valid
        img[lesion] = np.array([34, 18, 10], dtype=np.uint8)  # gray ~21, R-B=+24, away from corners

        res = detect_vignette(img, valid)
        self.assertFalse(res.has_vignette, "Dark warm-brown border melanoma must not be misclassified as vignette")
        self.assertFalse(res.has_border_artifact)

        otsu_rem = otsu_segment_lesion(img, valid, use_remediated=True)
        dice = 2.0 * float((otsu_rem & lesion).sum()) / float(otsu_rem.sum() + lesion.sum())
        self.assertGreater(dice, 0.90)

    def test_hairline_dead_sensor_row_and_ruler_not_flagged(self) -> None:
        # 1-px dead black top row on uniform bright 256x256 valid frame (ISIC_0014735 style)
        img_dead, valid_dead, geom_dead = _make_padded_skin(1500, 1000, 256, skin_rgb=(205, 185, 175))
        y0, y1, x0, x1 = geom_dead.valid_box
        img_dead[y0, x0 + 10 : x1 - 40] = 0
        self.assertFalse(detect_vignette(img_dead, valid_dead).has_vignette)

        # Diagonal black-and-white ruler comb in BR corner (ISIC_0011224 style)
        img_ruler, valid_r, geom_r = _make_padded_skin(1024, 768, 256, skin_rgb=(215, 200, 195))
        ry0, ry1, rx0, rx1 = geom_r.valid_box
        for k in range(4):
            pt1 = (rx1 - 28 + k * 6, ry1 - 2)
            pt2 = (rx1 - 12 + k * 6, ry1 - 24)
            cv2.line(img_ruler, pt1, pt2, (6, 6, 6), 2)
        self.assertFalse(detect_vignette(img_ruler, valid_r).has_vignette)

    def test_padding_blur_bleed_prevented_and_cross_resolution_consistency(self) -> None:
        # Edge skin at [34, 34, 34] adjacent to zero padding must NOT bleed below 28
        img_bleed, valid_b, geom_b = _make_padded_skin(1500, 1000, 128, skin_rgb=(200, 175, 165))
        y0, y1, x0, x1 = geom_b.valid_box
        img_bleed[y0 : y0 + 1, x0:x1] = 35
        self.assertFalse(detect_vignette(img_bleed, valid_b).has_vignette)

        # Same synthetic 4-corner circular aperture checked across native (768x512), 256x256, and 128x128
        h_nat, w_nat = 512, 768
        nat_rgb = np.full((h_nat, w_nat, 3), np.array([205, 175, 160], dtype=np.uint8))
        nat_mask = np.zeros((h_nat, w_nat), dtype=bool)
        yy, xx = np.ogrid[:h_nat, :w_nat]
        for cy, cx in [(0, 0), (0, w_nat - 1), (h_nat - 1, 0), (h_nat - 1, w_nat - 1)]:
            nat_rgb[np.hypot(yy - cy, xx - cx) <= 84.0] = np.array([4, 4, 4], dtype=np.uint8)
        nat_mask[np.hypot(yy - h_nat / 2.0, xx - w_nat / 2.0) <= 120.0] = True

        res_nat = detect_vignette(nat_rgb, max_working_side=256)
        _, rgb_256, val_256, _ = preprocess_pair(nat_rgb, nat_mask, CANONICAL_PREPROCESS_METHOD, 256)
        _, rgb_128, val_128, _ = preprocess_pair(nat_rgb, nat_mask, CANONICAL_PREPROCESS_METHOD, 128)
        res_256 = detect_vignette(rgb_256, val_256)
        res_128 = detect_vignette(rgb_128, val_128)

        self.assertEqual(res_nat.vignette_mask.shape, (h_nat, w_nat))
        self.assertLessEqual(max(res_nat.working_shape), 256)
        self.assertTrue(res_nat.has_vignette and res_256.has_vignette and res_128.has_vignette)
        self.assertEqual((res_nat.n_corners_anchored, res_256.n_corners_anchored, res_128.n_corners_anchored), (4, 4, 4))
        self.assertAlmostEqual(res_nat.vignette_frac, res_256.vignette_frac, delta=0.015)
        self.assertAlmostEqual(res_256.vignette_frac, res_128.vignette_frac, delta=0.015)


if __name__ == "__main__":
    unittest.main()
