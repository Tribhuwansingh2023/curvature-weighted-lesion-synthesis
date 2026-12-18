"""Unit tests for multi-signal duplicate verification and group-aware splitting."""

import io
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data_audit import (
    build_duplicate_clusters,
    classify_candidate_pair,
    compute_dhash64,
    compute_phash64,
    generate_group_aware_split,
    hamming_matrix_u64,
    verify_candidate_pair,
)


def _make_textured_lesion(h: int = 384, w: int = 512, seed: int = 7, dark_border: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Creates a synthetic textured lesion with rich ORB corners for geometric match tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base_skin = np.stack(
        [
            210 + 10 * np.sin(xx / 18.0) + rng.normal(0, 4, (h, w)),
            175 + 8 * np.cos(yy / 21.0) + rng.normal(0, 4, (h, w)),
            155 + 8 * np.sin((xx + yy) / 27.0) + rng.normal(0, 4, (h, w)),
        ],
        axis=-1,
    )
    # Deterministic multi-frequency blobs/dots so ORB detects keypoints reliably
    cy, cx = h * 0.5, w * 0.5
    rad = np.sqrt(((yy - cy) / (h * 0.28)) ** 2 + ((xx - cx) / (w * 0.24)) ** 2)
    angle = np.arctan2(yy - cy, xx - cx)
    lesion_boundary = 1.0 + 0.14 * np.cos(5 * angle + seed) + 0.08 * np.sin(9 * angle)
    mask = (rad <= lesion_boundary).astype(np.uint8) * 255

    pigment = base_skin.copy()
    pigment[mask > 127, 0] -= 70
    pigment[mask > 127, 1] -= 95
    pigment[mask > 127, 2] -= 100

    for _ in range(90):
        px = int(rng.integers(int(w * 0.12), int(w * 0.88)))
        py = int(rng.integers(int(h * 0.12), int(h * 0.88)))
        rr = int(rng.integers(3, 9))
        delta = rng.integers(-45, 45, size=3).tolist()
        cv2.circle(pigment, (px, py), rr, (120 + delta[0], 90 + delta[1], 75 + delta[2]), -1)

    if dark_border:
        dist_center = np.hypot((xx - cx) / (w * 0.52), (yy - cy) / (h * 0.52))
        pigment[dist_center > 0.92] = 0.0

    rgb = np.clip(pigment, 0, 255).astype(np.uint8)
    return rgb, mask


class TestDuplicateVerificationAndSplits(unittest.TestCase):
    """Validates hashing, ORB/SSIM pairwise classification, clustering, and group-aware splits."""

    def test_hamming_matrix_and_phash_brightness_invariance(self) -> None:
        img, _ = _make_textured_lesion(256, 256, seed=11)
        g1 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        g2 = np.clip(g1.astype(np.int16) + 25, 0, 255).astype(np.uint8)
        h_arr = np.array([compute_phash64(g1), compute_phash64(g2)], dtype=np.uint64)
        d_arr = np.array([compute_dhash64(g1), compute_dhash64(g2)], dtype=np.uint64)
        ph_mat = hamming_matrix_u64(h_arr)
        dh_mat = hamming_matrix_u64(d_arr)
        self.assertEqual(ph_mat[0, 0], 0)
        self.assertLessEqual(ph_mat[0, 1], 4)
        self.assertLessEqual(dh_mat[0, 1], 4)

    def test_reencoded_classification(self) -> None:
        img, mask = _make_textured_lesion(300, 400, seed=17)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=68)
        reenc = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.uint8)
        geom = verify_candidate_pair(img, reenc, mask, mask)
        row = {
            **geom,
            "exact_jpeg": False,
            "exact_rgb": False,
            "width_a": 400,
            "height_a": 300,
            "aspect_a": round(400 / 300, 6),
            "width_b": 400,
            "height_b": 300,
            "aspect_b": round(400 / 300, 6),
            "dhash_dist": 0,
            "phash_dist": 0,
            "dhash_pad_dist": 0,
        }
        mclass, conf, _, _ = classify_candidate_pair(row)
        self.assertEqual(mclass, "reencoded_same_image")
        self.assertEqual(conf, "high")

    def test_same_session_shifted_frame(self) -> None:
        img, mask = _make_textured_lesion(400, 500, seed=23)
        M = np.float32([[1, 0, 28], [0, 1, -18]])
        shifted = cv2.warpAffine(img, M, (500, 400), borderMode=cv2.BORDER_REFLECT)
        shifted_mask = cv2.warpAffine(mask, M, (500, 400), flags=cv2.INTER_NEAREST)
        geom = verify_candidate_pair(img, shifted, mask, shifted_mask)
        self.assertGreaterEqual(geom["orb_ransac_inliers"], 35)
        self.assertGreaterEqual(geom["ssim_orb_aligned"], 0.72)
        row = {
            **geom,
            "exact_jpeg": False,
            "exact_rgb": False,
            "width_a": 500,
            "height_a": 400,
            "aspect_a": 1.25,
            "width_b": 500,
            "height_b": 400,
            "aspect_b": 1.25,
            "dhash_dist": 4,
            "phash_dist": 4,
            "dhash_pad_dist": 4,
        }
        mclass, _, _, _ = classify_candidate_pair(row)
        self.assertEqual(mclass, "same_session_shifted_frame")

    def test_cross_resolution_rescan(self) -> None:
        hi, hi_m = _make_textured_lesion(768, 1024, seed=31)
        lo = cv2.resize(hi[20:748, 30:994], (512, 384), interpolation=cv2.INTER_AREA)
        lo_m = cv2.resize(hi_m[20:748, 30:994], (512, 384), interpolation=cv2.INTER_NEAREST)
        geom = verify_candidate_pair(hi, lo, hi_m, lo_m)
        row = {
            **geom,
            "exact_jpeg": False,
            "exact_rgb": False,
            "width_a": 1024,
            "height_a": 768,
            "aspect_a": round(1024 / 768, 6),
            "width_b": 512,
            "height_b": 384,
            "aspect_b": round(512 / 384, 6),
            "dhash_dist": 2,
            "phash_dist": 2,
            "dhash_pad_dist": 2,
        }
        mclass, _, _, _ = classify_candidate_pair(row)
        self.assertEqual(mclass, "cross_resolution_rescan_or_crop")

    def test_false_positive_distinct_vignette_lesions(self) -> None:
        img_a, mask_a = _make_textured_lesion(300, 400, seed=101, dark_border=True)
        img_b, mask_b = _make_textured_lesion(300, 400, seed=202, dark_border=True)
        geom = verify_candidate_pair(img_a, img_b, mask_a, mask_b)
        row = {
            **geom,
            "exact_jpeg": False,
            "exact_rgb": False,
            "width_a": 400,
            "height_a": 300,
            "aspect_a": round(400 / 300, 6),
            "width_b": 400,
            "height_b": 300,
            "aspect_b": round(400 / 300, 6),
            "dhash_dist": 6,
            "phash_dist": 6,
            "dhash_pad_dist": 6,
        }
        mclass, _, _, _ = classify_candidate_pair(row)
        self.assertEqual(mclass, "false_positive")

    def test_group_aware_split_prevents_leakage(self) -> None:
        # 20 synthetic dev + 2 off_val + 4 test_v2 images with overlapping duplicate clusters
        rows = []
        for i in range(20):
            rows.append(
                {
                    "image_id": f"TR_{i:03d}",
                    "source_archive": "train2000",
                    "historical_split": "train" if i < 14 else ("validation" if i < 17 else "test"),
                    "diagnosis": "melanoma" if i % 4 == 0 else "nevus_or_other",
                    "age_approximate": 50,
                    "sex": "female",
                }
            )
        rows.append(
            {
                "image_id": "OV_001",
                "source_archive": "off_val150",
                "historical_split": "off_val",
                "diagnosis": "melanoma",
                "age_approximate": 50,
                "sex": "female",
            }
        )
        rows.append(
            {
                "image_id": "OV_002",
                "source_archive": "off_val150",
                "historical_split": "off_val",
                "diagnosis": "nevus_or_other",
                "age_approximate": 40,
                "sex": "male",
            }
        )
        for i in range(4):
            rows.append(
                {
                    "image_id": f"T2_{i:03d}",
                    "source_archive": "test_v2",
                    "historical_split": "test_v2",
                    "diagnosis": "melanoma" if i == 0 else "nevus_or_other",
                    "age_approximate": 50,
                    "sex": "female",
                }
            )
        idx_df = pd.DataFrame(rows)

        # Duplicate edges:
        # 1) TR_001 <-> T2_000 (cross train-test_v2 leak)
        # 2) T2_001 <-> T2_002 (internal test_v2 dup)
        # 3) TR_002 <-> TR_018 (internal train2000 cross-split dup: must stay together!)
        # 4) OV_001 <-> TR_003 (off_val vs train2000 leak)
        # 5) False positive TR_005 <-> T2_003 (must NOT be clustered!)
        pairs_df = pd.DataFrame(
            [
                {"id_a": "TR_001", "id_b": "T2_000", "match_class": "exact_duplicate"},
                {"id_a": "T2_001", "id_b": "T2_002", "match_class": "reencoded_same_image"},
                {"id_a": "TR_002", "id_b": "TR_018", "match_class": "cross_resolution_rescan_or_crop"},
                {"id_a": "OV_001", "id_b": "TR_003", "match_class": "exact_duplicate"},
                {"id_a": "TR_005", "id_b": "T2_003", "match_class": "false_positive"},
            ]
        )

        clusters_df, node_to_cluster = build_duplicate_clusters(pairs_df, idx_df)
        self.assertEqual(node_to_cluster["TR_002"], node_to_cluster["TR_018"])
        self.assertNotEqual(node_to_cluster["TR_005"], node_to_cluster["T2_003"])
        self.assertEqual(len(clusters_df), 8)

        split_df, t2_manifest = generate_group_aware_split(idx_df, node_to_cluster, seed=42)
        smap = dict(zip(split_df["id"], split_df["split"]))

        self.assertEqual(smap["TR_001"], "excluded_confirm_overlap")
        self.assertEqual(smap["TR_002"], smap["TR_018"])
        self.assertEqual(smap["OV_001"], "excluded_offval_overlap")
        self.assertEqual(smap["OV_002"], "off_val_clean")

        # Confirm clean excludes T2_000 (external overlap) and T2_002 (internal secondary), keeps T2_001 & T2_003
        t2_keep = dict(zip(t2_manifest["image_id"], t2_manifest["in_confirm_clean"]))
        self.assertFalse(t2_keep["T2_000"])
        self.assertTrue(t2_keep["T2_001"])
        self.assertFalse(t2_keep["T2_002"])
        self.assertTrue(t2_keep["T2_003"])
        self.assertIn("in_confirm_hist_n581", t2_manifest.columns)
        self.assertIn("in_confirm_hist_n580", t2_manifest.columns)

    def test_rotated_low_feature_cross_resolution_rescan_rule(self) -> None:
        row = {
            "exact_jpeg": False,
            "exact_rgb": False,
            "width_a": 3072,
            "height_a": 2304,
            "aspect_a": round(3072 / 2304, 6),
            "width_b": 1024,
            "height_b": 768,
            "aspect_b": round(1024 / 768, 6),
            "ssim_raw256": 0.582,
            "zncc_256": 0.826,
            "zncc_center": 0.862,
            "mae_256": 0.051,
            "orb_ransac_inliers": 34,
            "orb_interior_inliers": 19,
            "orb_inlier_ratio": 0.7727,
            "orb_shift_frac": 0.0426,
            "orb_scale_ratio": 1.0792,
            "ssim_orb_aligned": 0.6468,
            "zncc_orb_aligned": 0.8934,
            "dhash_dist": 7,
            "phash_dist": 14,
            "dhash_pad_dist": 8,
        }
        mclass, conf, _, needs_rev = classify_candidate_pair(row)
        self.assertEqual(mclass, "cross_resolution_rescan_or_crop")
        self.assertEqual(conf, "medium")
        self.assertTrue(needs_rev)


if __name__ == "__main__":
    unittest.main()
