"""Multi-signal dataset integrity, duplicate/leakage audit, and group-aware split generator.

All operations read directly from the official ISIC 2017 ZIP archives and
metadata CSVs without mutating any historical dataset, cache, or split file.
"""

from __future__ import annotations

import hashlib
import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity


POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class ArchiveSpec:
    """Pairs an ISIC photo archive with its segmentation mask archive and metadata."""

    source_archive: str
    photo_zip: str
    mask_zip: str
    part3_csv: Optional[str] = None
    metadata_csv: Optional[str] = None


DEFAULT_ARCHIVES: Tuple[ArchiveSpec, ...] = (
    ArchiveSpec(
        source_archive="train2000",
        photo_zip="ISIC-2017_Training_Data.zip",
        mask_zip="ISIC-2017_Training_Part1_GroundTruth.zip",
        part3_csv="Training Ground Truth data/ISIC-2017_Training_Part3_GroundTruth.csv",
        metadata_csv="Training Data/ISIC-2017_Training_Data/ISIC-2017_Training_Data/ISIC-2017_Training_Data_metadata.csv",
    ),
    ArchiveSpec(
        source_archive="off_val150",
        photo_zip="ISIC-2017_Validation_Data.zip",
        mask_zip="ISIC-2017_Validation_Part1_GroundTruth.zip",
        part3_csv="Validation Ground Truth data/ISIC-2017_Validation_Part3_GroundTruth.csv",
        metadata_csv="Validation Data/ISIC-2017_Validation_Data/ISIC-2017_Validation_Data/ISIC-2017_Validation_Data_metadata.csv",
    ),
    ArchiveSpec(
        source_archive="test_v2",
        photo_zip="ISIC-2017_Test_v2_Data.zip",
        mask_zip="ISIC-2017_Test_v2_Part1_GroundTruth.zip",
        part3_csv="Test Ground Truth data/ISIC-2017_Test_v2_Part3_GroundTruth.csv",
        metadata_csv="Test Data/ISIC-2017_Test_v2_Data/ISIC-2017_Test_v2_Data/ISIC-2017_Test_v2_Data_metadata.csv",
    ),
)

HISTORICAL_PROVISIONAL_19 = frozenset(
    {
        "ISIC_0015982",
        "ISIC_0016018",
        "ISIC_0016002",
        "ISIC_0015979",
        "ISIC_0016001",
        "ISIC_0012989",
        "ISIC_0013109",
        "ISIC_0016003",
        "ISIC_0015987",
        "ISIC_0014826",
        "ISIC_0015071",
        "ISIC_0015310",
        "ISIC_0015436",
        "ISIC_0014765",
        "ISIC_0015016",
        "ISIC_0014698",
        "ISIC_0015034",
        "ISIC_0015155",
        "ISIC_0015023",
    }
)
HISTORICAL_PROVISIONAL_20 = HISTORICAL_PROVISIONAL_19 | {"ISIC_0014575"}

DUPLICATE_CLUSTER_CLASSES = {
    "exact_duplicate",
    "reencoded_same_image",
    "same_session_shifted_frame",
    "cross_resolution_rescan_or_crop",
}


def compute_dhash64(gray: np.ndarray) -> int:
    """Computes 64-bit horizontal gradient difference hash (8x8 comparisons on 9x8 image)."""
    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    out = 0
    for b in bits:
        out = (out << 1) | int(bool(b))
    return int(out)


def compute_phash64(gray: np.ndarray) -> int:
    """Computes 64-bit DCT perceptual hash invariant to global DC brightness shifts."""
    small = np.asarray(Image.fromarray(gray).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    dct = cv2.dct(small)[:8, :8].ravel()
    med = float(np.median(dct[1:]))
    bits = dct > med
    out = 0
    for b in bits:
        out = (out << 1) | int(bool(b))
    return int(out)


def compute_thumb32(gray: np.ndarray) -> np.ndarray:
    """Computes zero-mean unit-norm 32x32 grayscale vector for brightness-invariant matching."""
    small = np.asarray(Image.fromarray(gray).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32).ravel()
    small = small - float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small = small / norm
    else:
        small[:] = 0.0
    return small


def hamming_matrix_u64(hashes: np.ndarray) -> np.ndarray:
    """Computes exact pairwise 64-bit Hamming distances using byte LUT XOR."""
    n = len(hashes)
    raw = hashes.astype(np.uint64).view(np.uint8).reshape(n, 8)
    dist = np.zeros((n, n), dtype=np.uint8)
    for byte_idx in range(8):
        xor = np.bitwise_xor.outer(raw[:, byte_idx], raw[:, byte_idx])
        dist += POPCOUNT_LUT[xor]
    return dist


def _load_diagnosis_and_metadata(meta_root: Optional[Path], spec: ArchiveSpec) -> pd.DataFrame:
    """Loads Part3 diagnosis and patient-demographics metadata if available."""
    frames: List[pd.DataFrame] = []
    if meta_root is None:
        return pd.DataFrame(columns=["image_id", "diagnosis", "age_approximate", "sex"])

    p3_df = pd.DataFrame()
    if spec.part3_csv and (meta_root / spec.part3_csv).exists():
        p3_df = pd.read_csv(meta_root / spec.part3_csv)
        mel = p3_df["melanoma"].astype(float) > 0.5
        seb = p3_df["seborrheic_keratosis"].astype(float) > 0.5
        p3_df["diagnosis"] = np.where(mel, "melanoma", np.where(seb, "seborrheic_keratosis", "nevus_or_other"))
        p3_df = p3_df[["image_id", "diagnosis"]]

    md_df = pd.DataFrame()
    if spec.metadata_csv and (meta_root / spec.metadata_csv).exists():
        md_df = pd.read_csv(meta_root / spec.metadata_csv)
        for col in ("age_approximate", "sex"):
            if col not in md_df.columns:
                md_df[col] = np.nan
        md_df = md_df[["image_id", "age_approximate", "sex"]]

    if not p3_df.empty and not md_df.empty:
        return p3_df.merge(md_df, on="image_id", how="outer")
    if not p3_df.empty:
        p3_df["age_approximate"] = np.nan
        p3_df["sex"] = np.nan
        return p3_df
    if not md_df.empty:
        md_df["diagnosis"] = "unknown"
        return md_df
    return pd.DataFrame(columns=["image_id", "diagnosis", "age_approximate", "sex"])


def load_archive_index(
    data_dir: Path,
    historical_split_csv: Optional[Path] = None,
    metadata_root: Optional[Path] = None,
    archives: Sequence[ArchiveSpec] = DEFAULT_ARCHIVES,
) -> pd.DataFrame:
    """Builds a unified index of all image-mask pairs across official archives."""
    hist_map: Dict[str, str] = {}
    if historical_split_csv and historical_split_csv.exists():
        hs = pd.read_csv(historical_split_csv)
        hist_map = dict(zip(hs["id"].astype(str), hs["split"].astype(str)))

    rows: List[Dict[str, Any]] = []
    for spec in archives:
        pz_path = data_dir / spec.photo_zip
        mz_path = data_dir / spec.mask_zip
        if not pz_path.exists() or not mz_path.exists():
            raise FileNotFoundError(f"Missing archive pair: {pz_path} / {mz_path}")

        meta_df = _load_diagnosis_and_metadata(metadata_root, spec)
        meta_lookup = meta_df.set_index("image_id").to_dict("index") if not meta_df.empty else {}

        with ZipFile(pz_path, "r") as pz, ZipFile(mz_path, "r") as mz:
            photos = {
                Path(m).stem: m
                for m in pz.namelist()
                if m.lower().endswith(".jpg") and not Path(m).name.startswith(".") and "__MACOSX" not in m
            }
            masks = {
                Path(m).stem.replace("_segmentation", ""): m
                for m in mz.namelist()
                if m.lower().endswith(".png") and not Path(m).name.startswith(".") and "__MACOSX" not in m
            }

            if set(photos.keys()) != set(masks.keys()):
                missing_masks = sorted(set(photos) - set(masks))
                missing_photos = sorted(set(masks) - set(photos))
                raise ValueError(
                    f"Photo/mask mismatch in {spec.source_archive}: "
                    f"missing_masks={missing_masks[:5]}, missing_photos={missing_photos[:5]}"
                )

            for image_id in sorted(photos):
                md = meta_lookup.get(image_id, {})
                rows.append(
                    {
                        "image_id": image_id,
                        "source_archive": spec.source_archive,
                        "historical_split": hist_map.get(
                            image_id, "off_val" if spec.source_archive == "off_val150" else spec.source_archive
                        ),
                        "photo_zip": spec.photo_zip,
                        "mask_zip": spec.mask_zip,
                        "photo_member": photos[image_id],
                        "mask_member": masks[image_id],
                        "diagnosis": str(md.get("diagnosis", "unknown")),
                        "age_approximate": md.get("age_approximate", np.nan),
                        "sex": md.get("sex", np.nan),
                        "patient_id_available": False,
                        "lesion_id_available": False,
                    }
                )

    return pd.DataFrame(rows).sort_values(["source_archive", "image_id"]).reset_index(drop=True)


def compute_image_signatures(
    index_df: pd.DataFrame,
    data_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Extracts cryptographic and perceptual signatures directly from ZIP entries."""
    n = len(index_df)
    dhash_sq = np.zeros(n, dtype=np.uint64)
    phash_sq = np.zeros(n, dtype=np.uint64)
    dhash_pad = np.zeros(n, dtype=np.uint64)
    thumb32 = np.zeros((n, 1024), dtype=np.float32)

    records: List[Dict[str, Any]] = []
    # Open each archive pair once per source_archive for speed
    open_zips: Dict[str, Tuple[ZipFile, ZipFile]] = {}
    try:
        for row_idx, row in index_df.iterrows():
            key = str(row["photo_zip"])
            if key not in open_zips:
                open_zips[key] = (
                    ZipFile(data_dir / row["photo_zip"], "r"),
                    ZipFile(data_dir / row["mask_zip"], "r"),
                )
            pz, mz = open_zips[key]

            raw_jpg = pz.read(row["photo_member"])
            jpeg_sha = hashlib.sha256(raw_jpg).hexdigest()
            bgr = cv2.imdecode(np.frombuffer(raw_jpg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Corrupt JPEG image: {row['image_id']}")
            h, w = bgr.shape[:2]
            rgb_h = hashlib.sha256()
            rgb_h.update(f"{w}x{h}:".encode("ascii"))
            rgb_h.update(memoryview(bgr))
            rgb_sha = rgb_h.hexdigest()

            gray_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            # Single C++ INTER_AREA downscale before computing 9x8 / 32x32 / padded hashes
            scale_128 = 128.0 / float(max(w, h))
            w_128 = max(9, int(round(w * scale_128)))
            h_128 = max(8, int(round(h * scale_128)))
            gray_aspect = cv2.resize(gray_arr, (w_128, h_128), interpolation=cv2.INTER_AREA)
            gray_64 = cv2.resize(gray_arr, (64, 64), interpolation=cv2.INTER_AREA)
            pad_gray = np.asarray(
                ImageOps.pad(Image.fromarray(gray_aspect), (9, 8), method=Image.Resampling.LANCZOS, color=0),
                dtype=np.uint8,
            )

            raw_mask = mz.read(row["mask_member"])
            m_arr = cv2.imdecode(np.frombuffer(raw_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
            if m_arr is None:
                raise ValueError(f"Corrupt PNG mask: {row['image_id']}")
            mask_h = hashlib.sha256()
            mask_h.update(memoryview(m_arr))
            mask_sha = mask_h.hexdigest()
            mask_frac = float((m_arr > 127).mean())

            dhash_sq[row_idx] = compute_dhash64(gray_64)
            phash_sq[row_idx] = compute_phash64(gray_64)
            pad_bits = (pad_gray[:, 1:].astype(np.int16) > pad_gray[:, :-1].astype(np.int16)).ravel()
            p_val = 0
            for b in pad_bits:
                p_val = (p_val << 1) | int(bool(b))
            dhash_pad[row_idx] = np.uint64(p_val)
            thumb32[row_idx] = compute_thumb32(gray_64)

            if (row_idx + 1) % 250 == 0 or (row_idx + 1) == n:
                print(f"[sig] {row_idx + 1}/{n} processed", flush=True)

            records.append(
                {
                    "image_id": row["image_id"],
                    "source_archive": row["source_archive"],
                    "historical_split": row["historical_split"],
                    "diagnosis": row["diagnosis"],
                    "age_approximate": row["age_approximate"],
                    "sex": row["sex"],
                    "compressed_bytes": len(raw_jpg),
                    "width": int(w),
                    "height": int(h),
                    "aspect_ratio": round(float(w) / float(h), 6),
                    "mask_area_frac": round(mask_frac, 6),
                    "jpeg_sha256": jpeg_sha,
                    "rgb_sha256": rgb_sha,
                    "mask_sha256": mask_sha,
                    "dhash_sq_hex": f"{int(dhash_sq[row_idx]):016x}",
                    "phash_sq_hex": f"{int(phash_sq[row_idx]):016x}",
                    "dhash_pad_hex": f"{int(dhash_pad[row_idx]):016x}",
                }
            )
    finally:
        for pz, mz in open_zips.values():
            pz.close()
            mz.close()

    sig_df = pd.DataFrame(records)
    arrays = {
        "dhash_sq": dhash_sq,
        "phash_sq": phash_sq,
        "dhash_pad": dhash_pad,
        "thumb32": thumb32,
    }
    return sig_df, arrays


def find_candidate_pairs(
    sig_df: pd.DataFrame,
    arrays: Dict[str, np.ndarray],
    max_dhash: int = 8,
    max_phash: int = 10,
    max_dhash_combo: Tuple[int, int] = (11, 16),
    max_dhash_pad: int = 6,
    min_thumb_cos: float = 0.975,
) -> pd.DataFrame:
    """Identifies candidate duplicate pairs across exact hashes, perceptual hashes, and cosine thumbnails."""
    n = len(sig_df)
    dhash_dist = hamming_matrix_u64(arrays["dhash_sq"])
    phash_dist = hamming_matrix_u64(arrays["phash_sq"])
    pad_dist = hamming_matrix_u64(arrays["dhash_pad"])
    cos_mat = np.clip(arrays["thumb32"] @ arrays["thumb32"].T, -1.0, 1.0)

    tri_i, tri_j = np.triu_indices(n, k=1)

    jpeg_vals = sig_df["jpeg_sha256"].to_numpy()
    rgb_vals = sig_df["rgb_sha256"].to_numpy()
    exact_jpeg = jpeg_vals[tri_i] == jpeg_vals[tri_j]
    exact_rgb = rgb_vals[tri_i] == rgb_vals[tri_j]

    d_sq = dhash_dist[tri_i, tri_j]
    p_sq = phash_dist[tri_i, tri_j]
    d_pad = pad_dist[tri_i, tri_j]
    c_val = cos_mat[tri_i, tri_j]

    d_comb, p_comb = max_dhash_combo
    hit = (
        exact_jpeg
        | exact_rgb
        | (d_sq <= max_dhash)
        | (p_sq <= max_phash)
        | ((d_sq <= d_comb) & (p_sq <= p_comb))
        | (d_pad <= max_dhash_pad)
        | (c_val >= min_thumb_cos)
    )

    sel = np.flatnonzero(hit)
    rows: List[Dict[str, Any]] = []
    for k in sel:
        i, j = int(tri_i[k]), int(tri_j[k])
        rows.append(
            {
                "idx_a": i,
                "idx_b": j,
                "exact_jpeg": bool(exact_jpeg[k]),
                "exact_rgb": bool(exact_rgb[k]),
                "dhash_dist": int(d_sq[k]),
                "phash_dist": int(p_sq[k]),
                "dhash_pad_dist": int(d_pad[k]),
                "thumb_cosine": float(c_val[k]),
            }
        )
    return pd.DataFrame(rows)


def _resize_to_square(arr: np.ndarray, size: int = 256, is_mask: bool = False) -> np.ndarray:
    if is_mask:
        return cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    interp = cv2.INTER_AREA if min(arr.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def _resize_max_dim(arr: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return arr
    scale = max_side / float(m)
    nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)


def _extract_orb_with_roi(
    gray1024: np.ndarray,
    orb: cv2.ORB,
) -> Tuple[Tuple[int, int], Sequence[cv2.KeyPoint], Optional[np.ndarray], np.ndarray]:
    """Extracts ORB features and marks keypoints falling inside the non-ruler/non-vignette interior oval."""
    h, w = gray1024.shape[:2]
    kp, des = orb.detectAndCompute(gray1024, None)
    kp_seq = kp or ()
    interior = np.zeros(len(kp_seq), dtype=bool)
    for idx, k in enumerate(kp_seq):
        x, y = float(k.pt[0]), float(k.pt[1])
        nx, ny = x / float(w), y / float(h)
        if 0.08 <= nx <= 0.92 and 0.08 <= ny <= 0.72:
            # Ellipse excludes corner lens rims and bottom/diagonal dermoscope rulers
            if ((nx - 0.50) / 0.42) ** 2 + ((ny - 0.40) / 0.34) ** 2 <= 1.0:
                if int(gray1024[min(h - 1, max(0, int(y))), min(w - 1, max(0, int(x)))]) > 28:
                    interior[idx] = True
    return (h, w), kp_seq, des, interior


def _compute_pair_metrics(
    a256: np.ndarray,
    b256: np.ndarray,
    m256_a: Optional[np.ndarray],
    m256_b: Optional[np.ndarray],
    shape_a: Tuple[int, int],
    kp1: Sequence[cv2.KeyPoint],
    des1: Optional[np.ndarray],
    kp1_int: np.ndarray,
    shape_b: Tuple[int, int],
    kp2: Sequence[cv2.KeyPoint],
    des2: Optional[np.ndarray],
    kp2_int: np.ndarray,
    run_orb: bool = True,
) -> Dict[str, Any]:
    """Shared SSIM, ZNCC (full & center ROI), mask-IoU, and ORB-RANSAC verification."""
    ssim_raw = float(structural_similarity(a256, b256, channel_axis=2, data_range=255))
    fa = a256.astype(np.float32)
    fb = b256.astype(np.float32)
    mae_256 = float(np.abs(fa - fb).mean() / 255.0)

    fa_z = fa - fa.mean()
    fb_z = fb - fb.mean()
    denom = float(np.linalg.norm(fa_z) * np.linalg.norm(fb_z))
    zncc_256 = float(np.sum(fa_z * fb_z) / denom) if denom > 1e-6 else 0.0

    # Central 64% crop ZNCC excludes peripheral vignette/aperture darkness
    ca_ctr = fa[46:210, 46:210]
    cb_ctr = fb[46:210, 46:210]
    caz, cbz = ca_ctr - ca_ctr.mean(), cb_ctr - cb_ctr.mean()
    d_ctr = float(np.linalg.norm(caz) * np.linalg.norm(cbz))
    zncc_center = float(np.sum(caz * cbz) / d_ctr) if d_ctr > 1e-6 else 0.0

    mask_iou_256 = float("nan")
    if m256_a is not None and m256_b is not None:
        union = int(np.logical_or(m256_a, m256_b).sum())
        mask_iou_256 = float(np.logical_and(m256_a, m256_b).sum() / union) if union > 0 else 1.0

    good_matches = 0
    inliers = 0
    interior_inliers = 0
    inlier_ratio = 0.0
    scale_ratio = float("nan")
    rot_deg = float("nan")
    shift_frac = float("nan")
    ssim_aligned = float("nan")
    zncc_aligned = float("nan")
    overlap_frac = 0.0

    if run_orb and des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = matcher.knnMatch(des1, des2, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        good_matches = len(good)
        if good_matches >= 8:
            q_idx = np.array([m.queryIdx for m in good], dtype=np.int32)
            t_idx = np.array([m.trainIdx for m in good], dtype=np.int32)
            pts1 = np.float32([kp1[idx].pt for idx in q_idx]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[idx].pt for idx in t_idx]).reshape(-1, 1, 2)
            H, inl_mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
            if H is not None and inl_mask is not None:
                inl = inl_mask.ravel().astype(bool)
                inliers = int(inl.sum())
                inlier_ratio = float(inliers / good_matches)
                interior_inliers = int(np.logical_and(kp1_int[q_idx[inl]], kp2_int[t_idx[inl]]).sum())
                if inliers >= 8:
                    ha, wa = shape_a
                    hb, wb = shape_b
                    inl_p1 = pts1[inl, 0, :] / np.array([wa, ha], dtype=np.float32)
                    inl_p2 = pts2[inl, 0, :] / np.array([wb, hb], dtype=np.float32)
                    shift_frac = float(np.median(np.linalg.norm(inl_p1 - inl_p2, axis=1)))

                    Sa = np.diag([256.0 / wa, 256.0 / ha, 1.0])
                    Sb_inv = np.diag([wb / 256.0, hb / 256.0, 1.0])
                    H256 = Sa @ H @ Sb_inv
                    det2 = float(np.linalg.det(H256[:2, :2]))
                    if abs(H256[2, 2]) > 1e-6:
                        H256 = H256 / H256[2, 2]
                        det2 = float(np.linalg.det(H256[:2, :2]))
                    if 0.15 <= det2 <= 6.5:
                        scale_ratio = float(np.sqrt(det2))
                        rot_deg = float(np.degrees(np.arctan2(H256[1, 0], H256[0, 0])))
                        warped_b = cv2.warpPerspective(b256, H256, (256, 256), flags=cv2.INTER_LINEAR)
                        ones_b = cv2.warpPerspective(
                            np.full((256, 256), 255, dtype=np.uint8), H256, (256, 256), flags=cv2.INTER_NEAREST
                        )
                        valid_ov = ones_b > 127
                        overlap_frac = float(valid_ov.mean())
                        if overlap_frac >= 0.45 and inliers >= 12:
                            ys, xs = np.where(valid_ov)
                            y0, y1 = int(ys.min()), int(ys.max()) + 1
                            x0, x1 = int(xs.min()), int(xs.max()) + 1
                            if (y1 - y0) >= 32 and (x1 - x0) >= 32:
                                crop_a = a256[y0:y1, x0:x1]
                                crop_b = warped_b[y0:y1, x0:x1]
                                ssim_aligned = float(
                                    structural_similarity(crop_a, crop_b, channel_axis=2, data_range=255)
                                )
                            ca = fa[valid_ov]
                            cb = warped_b.astype(np.float32)[valid_ov]
                            ca_z = ca - ca.mean()
                            cb_z = cb - cb.mean()
                            cd = float(np.linalg.norm(ca_z) * np.linalg.norm(cb_z))
                            zncc_aligned = float(np.sum(ca_z * cb_z) / cd) if cd > 1e-6 else 0.0

    return {
        "ssim_raw256": round(ssim_raw, 5),
        "zncc_256": round(zncc_256, 5),
        "zncc_center": round(zncc_center, 5),
        "mae_256": round(mae_256, 5),
        "mask_iou_256": round(mask_iou_256, 5) if np.isfinite(mask_iou_256) else np.nan,
        "orb_good_matches": good_matches,
        "orb_ransac_inliers": inliers,
        "orb_interior_inliers": interior_inliers,
        "orb_inlier_ratio": round(inlier_ratio, 4),
        "orb_scale_ratio": round(scale_ratio, 4) if np.isfinite(scale_ratio) else np.nan,
        "orb_rot_deg": round(rot_deg, 2) if np.isfinite(rot_deg) else np.nan,
        "orb_shift_frac": round(shift_frac, 4) if np.isfinite(shift_frac) else np.nan,
        "orb_overlap_frac": round(overlap_frac, 4),
        "ssim_orb_aligned": round(ssim_aligned, 5) if np.isfinite(ssim_aligned) else np.nan,
        "zncc_orb_aligned": round(zncc_aligned, 5) if np.isfinite(zncc_aligned) else np.nan,
    }


def verify_candidate_pair(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask_a: Optional[np.ndarray] = None,
    mask_b: Optional[np.ndarray] = None,
    orb_nfeatures: int = 1500,
) -> Dict[str, Any]:
    """Computes full geometric, SSIM, ZNCC, ORB RANSAC, and mask-IoU features for one candidate pair."""
    a256 = _resize_to_square(img_a, 256, is_mask=False)
    b256 = _resize_to_square(img_b, 256, is_mask=False)
    m256_a = (_resize_to_square(mask_a, 256, is_mask=True) > 127) if mask_a is not None else None
    m256_b = (_resize_to_square(mask_b, 256, is_mask=True) > 127) if mask_b is not None else None
    gray_a = cv2.cvtColor(_resize_max_dim(img_a, 1024), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(_resize_max_dim(img_b, 1024), cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=orb_nfeatures)
    shape_a, kp1, des1, kp1_int = _extract_orb_with_roi(gray_a, orb)
    shape_b, kp2, des2, kp2_int = _extract_orb_with_roi(gray_b, orb)
    return _compute_pair_metrics(
        a256=a256,
        b256=b256,
        m256_a=m256_a,
        m256_b=m256_b,
        shape_a=shape_a,
        kp1=kp1,
        des1=des1,
        kp1_int=kp1_int,
        shape_b=shape_b,
        kp2=kp2,
        des2=des2,
        kp2_int=kp2_int,
        run_orb=True,
    )


def classify_candidate_pair(row: Dict[str, Any]) -> Tuple[str, str, str, bool]:
    """Classifies a candidate pair using non-ruler interior ORB + multi-scale photometric checks."""
    if bool(row.get("exact_jpeg")) or bool(row.get("exact_rgb")):
        kind = "exact JPEG bytes" if row.get("exact_jpeg") else "identical decoded RGB pixels"
        return (
            "exact_duplicate",
            "high",
            f"Cryptographic SHA-256 match on {kind}",
            False,
        )

    dim_a = (int(row["width_a"]), int(row["height_a"]))
    dim_b = (int(row["width_b"]), int(row["height_b"]))
    same_dims = dim_a == dim_b
    aspect_diff = abs(float(row["aspect_a"]) - float(row["aspect_b"]))
    dim_ratio = max(max(dim_a) / max(1, max(dim_b)), max(dim_b) / max(1, max(dim_a)))

    ssim_raw = float(row["ssim_raw256"])
    zncc = float(row["zncc_256"])
    zncc_ctr = float(row.get("zncc_center", zncc))
    mae = float(row["mae_256"])
    inliers = int(row["orb_ransac_inliers"])
    int_inliers = int(row.get("orb_interior_inliers", inliers))
    inl_ratio = float(row["orb_inlier_ratio"])
    shift = float(row["orb_shift_frac"]) if pd.notna(row["orb_shift_frac"]) else 1.0
    scale = float(row["orb_scale_ratio"]) if pd.notna(row["orb_scale_ratio"]) else 1.0
    ssim_al = float(row["ssim_orb_aligned"]) if pd.notna(row["ssim_orb_aligned"]) else -1.0
    zncc_al = float(row["zncc_orb_aligned"]) if pd.notna(row["zncc_orb_aligned"]) else -1.0
    dhash_d = int(row["dhash_dist"])
    phash_d = int(row["phash_dist"])

    # 1. Re-encoded same image (near-identical frame & alignment, requiring strong ZNCC + SSIM)
    if (
        (same_dims or (dim_ratio < 1.10 and aspect_diff < 0.015))
        and ((ssim_raw >= 0.94 and zncc >= 0.97) or (zncc >= 0.99 and mae < 0.06))
        and (inliers == 0 or shift < 0.015)
    ):
        return (
            "reencoded_same_image",
            "high",
            f"Near-identical frame {dim_a} vs {dim_b} (SSIM={ssim_raw:.4f}, ZNCC={zncc:.4f})",
            False,
        )

    # 2. Cross-resolution rescan / crop (requires interior lesion/skin ORB away from rulers/corners)
    if not same_dims and (dim_ratio >= 1.15 or aspect_diff >= 0.02):
        if int_inliers >= 25 and (inl_ratio >= 0.63 or zncc_al >= 0.88) and (ssim_al >= 0.65 or zncc_al >= 0.88):
            return (
                "cross_resolution_rescan_or_crop",
                "high" if int_inliers >= 40 or ssim_al >= 0.78 else "medium",
                f"Cross-res {dim_a} vs {dim_b}: ORB_int={int_inliers} (ratio={inl_ratio:.2f}), SSIM_al={ssim_al:.3f}, ZNCC_al={zncc_al:.3f}",
                int_inliers < 35 or inl_ratio < 0.70,
            )
        if int_inliers >= 15 and inl_ratio >= 0.75 and zncc_al >= 0.88 and (ssim_al >= 0.64 or zncc_al >= 0.92):
            return (
                "cross_resolution_rescan_or_crop",
                "medium",
                f"Cross-res low-feature high-purity match ({dim_a} vs {dim_b}: ORB_int={int_inliers}, ratio={inl_ratio:.2f}, SSIM_al={ssim_al:.3f}, ZNCC_al={zncc_al:.3f})",
                True,
            )
        if ssim_raw >= 0.90 and zncc >= 0.97:
            return (
                "cross_resolution_rescan_or_crop",
                "high",
                f"Cross-res direct pixel match ({dim_a} vs {dim_b}: SSIM={ssim_raw:.3f}, ZNCC={zncc:.3f})",
                False,
            )

    # 3. Same-session shifted clinical frame (interior ORB OR strong smooth-lesion global/center ZNCC)
    if (
        int_inliers >= 25
        and inl_ratio >= 0.62
        and (ssim_al >= 0.70 or zncc_al >= 0.92)
        and zncc_al >= 0.88
        and (0.70 <= scale <= 1.43)
        and shift < 0.18
    ):
        return (
            "same_session_shifted_frame",
            "high" if int_inliers >= 60 and zncc_al >= 0.94 else "medium",
            f"Interior ORB shifted frame (ORB_int={int_inliers}, ratio={inl_ratio:.2f}, shift={shift:.3f}, SSIM_al={ssim_al:.3f}, ZNCC_al={zncc_al:.3f})",
            int_inliers < 50 or ssim_al < 0.75,
        )
    if (
        (same_dims or aspect_diff < 0.015)
        and zncc >= 0.965
        and zncc_ctr >= 0.90
        and ssim_raw >= 0.83
        and dhash_d <= 4
    ):
        return (
            "same_session_shifted_frame",
            "medium",
            f"Smooth shifted frame (SSIM_raw={ssim_raw:.3f}, ZNCC={zncc:.3f}, ZNCC_ctr={zncc_ctr:.3f}, dHash={dhash_d})",
            True,
        )

    # 4. Ambiguous / possible same lesion requiring visual verification
    if (
        (int_inliers >= 12 and inl_ratio >= 0.62 and (zncc_al >= 0.80 or ssim_al >= 0.60))
        or (zncc_ctr >= 0.935 and zncc >= 0.935 and min(dhash_d, phash_d) <= 8)
        or (zncc >= 0.965 and min(dhash_d, phash_d) <= 4)
    ):
        return (
            "possible_same_lesion_diff_acq",
            "low",
            f"Ambiguous similarity (ORB_int={int_inliers}, ratio={inl_ratio:.2f}, SSIM_raw={ssim_raw:.3f}, ZNCC_ctr={zncc_ctr:.3f}, dHash={dhash_d}, pHash={phash_d})",
            True,
        )

    # 5. False positive (vignette ring, shared ruler, or incidental similarity)
    return (
        "false_positive",
        "high" if int_inliers < 8 and zncc_ctr < 0.90 else "medium",
        f"Rejected (ORB_int={int_inliers}/{inliers}, ratio={inl_ratio:.2f}, SSIM_raw={ssim_raw:.3f}, ZNCC_ctr={zncc_ctr:.3f})",
        False,
    )


def verify_all_candidates(
    index_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    data_dir: Path,
    orb_nfeatures: int = 1500,
) -> pd.DataFrame:
    """Runs bounded-memory pairwise verification using precomputed compact descriptors and thumbnails."""
    if candidates_df.empty:
        return pd.DataFrame()

    needed = sorted(set(candidates_df["idx_a"]).union(set(candidates_df["idx_b"])))
    print(f"[verify] precomputing 256px + ORB features for {len(needed)} unique images across {len(candidates_df)} candidate pairs", flush=True)
    orb = cv2.ORB_create(nfeatures=orb_nfeatures)
    compact_cache: Dict[
        int, Tuple[np.ndarray, np.ndarray, Tuple[int, int], Sequence[cv2.KeyPoint], Optional[np.ndarray], np.ndarray]
    ] = {}
    open_zips: Dict[str, Tuple[ZipFile, ZipFile]] = {}
    try:
        for count_idx, idx in enumerate(needed, 1):
            row = index_df.iloc[idx]
            key = str(row["photo_zip"])
            if key not in open_zips:
                open_zips[key] = (
                    ZipFile(data_dir / row["photo_zip"], "r"),
                    ZipFile(data_dir / row["mask_zip"], "r"),
                )
            pz, mz = open_zips[key]
            bgr = cv2.imdecode(np.frombuffer(pz.read(row["photo_member"]), np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            msk = cv2.imdecode(np.frombuffer(mz.read(row["mask_member"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            a256 = _resize_to_square(rgb, 256, is_mask=False)
            m256 = _resize_to_square(msk, 256, is_mask=True) > 127
            gray1024 = cv2.cvtColor(_resize_max_dim(rgb, 1024), cv2.COLOR_RGB2GRAY)
            shape1024, kp, des, kp_int = _extract_orb_with_roi(gray1024, orb)
            compact_cache[idx] = (a256, m256, shape1024, kp, des, kp_int)
            if count_idx % 200 == 0 or count_idx == len(needed):
                print(f"[verify] prepared {count_idx}/{len(needed)} unique images", flush=True)
    finally:
        for pz, mz in open_zips.values():
            pz.close()
            mz.close()

    verified_rows: List[Dict[str, Any]] = []
    for k_idx, (_, cand) in enumerate(candidates_df.iterrows(), 1):
        i, j = int(cand["idx_a"]), int(cand["idx_b"])
        sa = sig_df.iloc[i]
        sb = sig_df.iloc[j]
        a256, m256_a, shape_a, kp1, des1, kp1_int = compact_cache[i]
        b256, m256_b, shape_b, kp2, des2, kp2_int = compact_cache[j]

        # Fast photometric gate before expensive ORB RANSAC on non-exact candidate pairs
        fa_q = a256.astype(np.float32)
        fb_q = b256.astype(np.float32)
        faz, fbz = fa_q - fa_q.mean(), fb_q - fb_q.mean()
        dq = float(np.linalg.norm(faz) * np.linalg.norm(fbz))
        zncc_q = float(np.sum(faz * fbz) / dq) if dq > 1e-6 else 0.0
        do_orb = bool(cand["exact_jpeg"]) or bool(cand["exact_rgb"]) or zncc_q >= 0.50 or int(cand["phash_dist"]) <= 12 or int(cand["dhash_dist"]) <= 6

        geom = _compute_pair_metrics(
            a256=a256,
            b256=b256,
            m256_a=m256_a,
            m256_b=m256_b,
            shape_a=shape_a,
            kp1=kp1,
            des1=des1,
            kp1_int=kp1_int,
            shape_b=shape_b,
            kp2=kp2,
            des2=des2,
            kp2_int=kp2_int,
            run_orb=do_orb,
        )
        if k_idx % 500 == 0 or k_idx == len(candidates_df):
            print(f"[verify] scored {k_idx}/{len(candidates_df)} candidate pairs", flush=True)
        pair_rec: Dict[str, Any] = {
            "id_a": sa["image_id"],
            "id_b": sb["image_id"],
            "archive_a": sa["source_archive"],
            "archive_b": sb["source_archive"],
            "hist_split_a": sa["historical_split"],
            "hist_split_b": sb["historical_split"],
            "diag_a": sa["diagnosis"],
            "diag_b": sb["diagnosis"],
            "same_diagnosis": sa["diagnosis"] == sb["diagnosis"],
            "age_a": sa["age_approximate"],
            "age_b": sb["age_approximate"],
            "sex_a": sa["sex"],
            "sex_b": sb["sex"],
            "width_a": int(sa["width"]),
            "height_a": int(sa["height"]),
            "aspect_a": float(sa["aspect_ratio"]),
            "width_b": int(sb["width"]),
            "height_b": int(sb["height"]),
            "aspect_b": float(sb["aspect_ratio"]),
            "exact_jpeg": bool(cand["exact_jpeg"]),
            "exact_rgb": bool(cand["exact_rgb"]),
            "exact_mask": bool(sa["mask_sha256"] == sb["mask_sha256"]),
            "dhash_dist": int(cand["dhash_dist"]),
            "phash_dist": int(cand["phash_dist"]),
            "dhash_pad_dist": int(cand["dhash_pad_dist"]),
            "thumb_cosine": round(float(cand["thumb_cosine"]), 5),
            **geom,
        }
        mclass, conf, reason, review = classify_candidate_pair(pair_rec)
        pair_rec["match_class"] = mclass
        pair_rec["confidence"] = conf
        pair_rec["reason"] = reason
        pair_rec["needs_visual_review"] = review
        pair_rec["cross_archive"] = sa["source_archive"] != sb["source_archive"]
        pair_rec["cross_historical_split"] = sa["historical_split"] != sb["historical_split"]
        verified_rows.append(pair_rec)

    out = pd.DataFrame(verified_rows)
    order = [
        "exact_duplicate",
        "reencoded_same_image",
        "same_session_shifted_frame",
        "cross_resolution_rescan_or_crop",
        "possible_same_lesion_diff_acq",
        "false_positive",
    ]
    out["_rank"] = out["match_class"].map({k: idx for idx, k in enumerate(order)})
    out = out.sort_values(["_rank", "orb_ransac_inliers", "ssim_raw256"], ascending=[True, False, False])
    return out.drop(columns=["_rank"]).reset_index(drop=True)


def export_review_contact_sheets(
    pairs_df: pd.DataFrame,
    index_df: pd.DataFrame,
    data_dir: Path,
    out_dir: Path,
    include_classes: Iterable[str] = (
        "exact_duplicate",
        "reencoded_same_image",
        "same_session_shifted_frame",
        "cross_resolution_rescan_or_crop",
        "possible_same_lesion_diff_acq",
    ),
    per_sheet: int = 8,
) -> List[Path]:
    """Renders annotated visual inspection sheets for duplicate and ambiguous pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("duplicate_review_sheet_*.png"):
        old_png.unlink()
    sub = pairs_df[pairs_df["match_class"].isin(set(include_classes)) | pairs_df["needs_visual_review"]].copy()
    if sub.empty:
        return []

    idx_map = index_df.set_index("image_id").to_dict("index")
    open_zips: Dict[str, Tuple[ZipFile, ZipFile]] = {}
    saved_paths: List[Path] = []
    try:
        chunks = [sub.iloc[s : s + per_sheet] for s in range(0, len(sub), per_sheet)]
        for s_idx, chunk in enumerate(chunks, 1):
            rows_img: List[np.ndarray] = []
            for _, r in chunk.iterrows():
                panels = []
                for side in ("a", "b"):
                    iid = r[f"id_{side}"]
                    info = idx_map[iid]
                    zkey = info["photo_zip"]
                    if zkey not in open_zips:
                        open_zips[zkey] = (
                            ZipFile(data_dir / info["photo_zip"], "r"),
                            ZipFile(data_dir / info["mask_zip"], "r"),
                        )
                    pz, mz = open_zips[zkey]
                    with Image.open(io.BytesIO(pz.read(info["photo_member"]))) as im:
                        rgb = np.asarray(ImageOps.pad(im.convert("RGB"), (180, 180), color=(20, 20, 20)), dtype=np.uint8)
                    with Image.open(io.BytesIO(mz.read(info["mask_member"]))) as mim:
                        m = np.asarray(ImageOps.pad(mim.convert("L"), (180, 180), method=Image.Resampling.NEAREST, color=0))
                    cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    cv2.drawContours(bgr, cnts, -1, (0, 255, 255), 1)
                    lbl = f"{iid} [{r[f'hist_split_{side}']}] {r[f'width_{side}']}x{r[f'height_{side}']}"
                    cv2.putText(bgr, lbl, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
                    panels.append(bgr)

                info_panel = np.full((180, 360, 3), 24, dtype=np.uint8)
                t1 = f"CLASS: {r['match_class']} ({r['confidence']})"
                t2 = f"SSIM_raw={r['ssim_raw256']:.3f}  SSIM_al={r['ssim_orb_aligned']}"
                t3 = f"ORB_int={r.get('orb_interior_inliers', '?')}/{r['orb_ransac_inliers']}/{r['orb_good_matches']}"
                t4 = f"ZNCC_256={r['zncc_256']:.3f} ZNCC_ctr={r.get('zncc_center', '?')} IoU={r['mask_iou_256']}"
                t5 = f"Diag: {r['diag_a']} vs {r['diag_b']} | rev={r['needs_visual_review']}"
                for k_line, txt in enumerate([t1, t2, t3, t4, t5]):
                    cv2.putText(info_panel, txt[:48], (8, 28 + k_line * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
                rows_img.append(np.hstack([panels[0], panels[1], info_panel]))

            canvas = np.vstack(rows_img)
            out_file = out_dir / f"duplicate_review_sheet_{s_idx:02d}.png"
            cv2.imwrite(str(out_file), canvas)
            saved_paths.append(out_file)
    finally:
        for pz, mz in open_zips.values():
            pz.close()
            mz.close()

    return saved_paths


def build_duplicate_clusters(
    pairs_df: pd.DataFrame,
    index_df: pd.DataFrame,
    cluster_classes: Iterable[str] = DUPLICATE_CLUSTER_CLASSES,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Builds Union-Find connected clusters over confirmed image-level duplicate edges."""
    allowed = set(cluster_classes)
    active = pairs_df[pairs_df["match_class"].isin(allowed)].copy()

    parent: Dict[str, str] = {iid: iid for iid in index_df["image_id"]}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    pair_classes_by_node: Dict[str, List[str]] = defaultdict(list)
    for _, r in active.iterrows():
        a, b = str(r["id_a"]), str(r["id_b"])
        union(a, b)
        pair_classes_by_node[a].append(str(r["match_class"]))
        pair_classes_by_node[b].append(str(r["match_class"]))

    groups: Dict[str, List[str]] = defaultdict(list)
    for iid in sorted(parent):
        groups[find(iid)].append(iid)

    node_to_cluster: Dict[str, str] = {}
    multi_rows: List[Dict[str, Any]] = []
    meta_map = index_df.set_index("image_id").to_dict("index")

    c_counter = 0
    for root_id, members in sorted(groups.items()):
        if len(members) == 1:
            cid = f"SINGLE_{members[0]}"
            node_to_cluster[members[0]] = cid
            continue

        c_counter += 1
        cid = f"DUP_C{c_counter:03d}"
        archives = sorted({meta_map[m]["source_archive"] for m in members})
        splits = sorted({meta_map[m]["historical_split"] for m in members})
        edge_types = sorted({t for m in members for t in pair_classes_by_node[m]})
        touches_test_v2 = any(meta_map[m]["source_archive"] == "test_v2" for m in members)
        for m in sorted(members):
            node_to_cluster[m] = cid
            info = meta_map[m]
            multi_rows.append(
                {
                    "cluster_id": cid,
                    "cluster_size": len(members),
                    "image_id": m,
                    "source_archive": info["source_archive"],
                    "historical_split": info["historical_split"],
                    "diagnosis": info["diagnosis"],
                    "edge_classes": ";".join(edge_types),
                    "archives_in_cluster": ";".join(archives),
                    "hist_splits_in_cluster": ";".join(splits),
                    "touches_test_v2": touches_test_v2,
                    "cross_archive_leak": len(archives) > 1,
                    "cross_hist_split_leak": len(splits) > 1,
                }
            )

    clusters_df = pd.DataFrame(multi_rows)
    return clusters_df, node_to_cluster


def generate_group_aware_split(
    index_df: pd.DataFrame,
    node_to_cluster: Dict[str, str],
    seed: int = 20261217,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generates cluster-atomic stratified dev splits and explicit Test_v2 clean cohort flags."""
    df = index_df.copy()
    df["cluster_id"] = df["image_id"].map(node_to_cluster)
    test_v2_clusters = set(df.loc[df["source_archive"] == "test_v2", "cluster_id"])

    # Assign confirmation cohort vs quarantine for Test_v2 overlapping images
    df["test_v2_cluster_touch"] = df["cluster_id"].isin(test_v2_clusters)

    dev_df = df[(df["source_archive"] == "train2000") & (~df["test_v2_cluster_touch"])].copy()
    cluster_groups: List[Dict[str, Any]] = []
    for cid, grp in dev_df.groupby("cluster_id"):
        # Deterministic cluster stratum by primary diagnosis (highest severity: melanoma > sk > nevus)
        diags = grp["diagnosis"].tolist()
        if "melanoma" in diags:
            stratum = "melanoma"
        elif "seborrheic_keratosis" in diags:
            stratum = "seborrheic_keratosis"
        else:
            stratum = "nevus_or_other"
        cluster_groups.append(
            {
                "cluster_id": cid,
                "size": len(grp),
                "stratum": stratum,
                "member_ids": sorted(grp["image_id"].tolist()),
            }
        )

    rng = np.random.default_rng(seed)
    # Process larger multi-image clusters first inside each stratum for tight quota balance
    split_names = ("train", "validation", "internal_test")
    target_fracs = {"train": train_frac, "validation": val_frac, "internal_test": 1.0 - train_frac - val_frac}

    dev_split_map: Dict[str, str] = {}
    strata_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in cluster_groups:
        strata_groups[g["stratum"]].append(g)

    for stratum, s_groups in sorted(strata_groups.items()):
        total_s = sum(g["size"] for g in s_groups)
        targets = {sp: total_s * target_fracs[sp] for sp in split_names}
        counts = {sp: 0 for sp in split_names}

        # Deterministic shuffle within size bucket (largest clusters first)
        s_groups.sort(key=lambda g: g["cluster_id"])
        perm = rng.permutation(len(s_groups))
        shuffled = [s_groups[i] for i in perm]
        shuffled.sort(key=lambda g: -g["size"])

        for g in shuffled:
            # Choose split maximizing remaining deficit ratio (target - count) / max(1, target)
            best_sp = max(
                split_names,
                key=lambda sp: ((targets[sp] - counts[sp]) / max(1.0, targets[sp]), -counts[sp], sp == "train"),
            )
            counts[best_sp] += g["size"]
            for iid in g["member_ids"]:
                dev_split_map[iid] = best_sp

    # Official Validation (150) stays cleanly isolated; exclude any cluster overlapping train2000 or test_v2
    dev_and_quarantine_clusters = set(df.loc[df["source_archive"].isin(["train2000", "test_v2"]), "cluster_id"])

    assigned_splits: List[str] = []
    exclusion_reasons: List[str] = []
    for _, row in df.iterrows():
        iid = row["image_id"]
        src = row["source_archive"]
        cid = row["cluster_id"]
        if src == "test_v2":
            assigned_splits.append("confirm_all")
            exclusion_reasons.append("")
        elif src == "train2000":
            if row["test_v2_cluster_touch"]:
                assigned_splits.append("excluded_confirm_overlap")
                exclusion_reasons.append(f"Cluster {cid} overlaps Test_v2")
            else:
                assigned_splits.append(dev_split_map[iid])
                exclusion_reasons.append("")
        else:  # off_val150
            if cid in dev_and_quarantine_clusters:
                assigned_splits.append("excluded_offval_overlap")
                exclusion_reasons.append(f"Cluster {cid} overlaps train2000 or Test_v2")
            else:
                assigned_splits.append("off_val_clean")
                exclusion_reasons.append("")

    df["remediation_split"] = assigned_splits
    df["exclusion_reason"] = exclusion_reasons

    # Build Test_v2 manifest (N=600 plus clean deduplicated confirmation flags)
    test_v2_df = df[df["source_archive"] == "test_v2"].copy().sort_values("image_id").reset_index(drop=True)
    non_test_v2_clusters = set(df.loc[df["source_archive"] != "test_v2", "cluster_id"])

    keep_clean: List[bool] = []
    excl_reason_t2: List[str] = []
    seen_clusters: set[str] = set()
    for _, r in test_v2_df.iterrows():
        cid = str(r["cluster_id"])
        overlaps_external = cid in non_test_v2_clusters
        if overlaps_external:
            keep_clean.append(False)
            excl_reason_t2.append(f"cross_split_overlap:{cid}")
        elif cid.startswith("DUP_") and cid in seen_clusters:
            keep_clean.append(False)
            excl_reason_t2.append(f"internal_test_v2_duplicate_secondary:{cid}")
        else:
            keep_clean.append(True)
            excl_reason_t2.append("")
        seen_clusters.add(cid)

    test_v2_df["in_confirm_n600"] = True
    test_v2_df["in_confirm_hist_n581"] = ~test_v2_df["image_id"].isin(HISTORICAL_PROVISIONAL_19)
    test_v2_df["in_confirm_hist_n580"] = ~test_v2_df["image_id"].isin(HISTORICAL_PROVISIONAL_20)
    test_v2_df["in_confirm_clean"] = keep_clean
    test_v2_df["confirm_exclusion_reason"] = excl_reason_t2

    # Verify strict cluster isolation across active splits
    active_splits = ["train", "validation", "internal_test", "off_val_clean", "confirm_all"]
    split_clusters = {
        sp: set(df.loc[df["remediation_split"] == sp, "cluster_id"]) for sp in active_splits
    }
    for idx_a in range(len(active_splits)):
        for idx_b in range(idx_a + 1, len(active_splits)):
            sa, sb = active_splits[idx_a], active_splits[idx_b]
            overlap = split_clusters[sa].intersection(split_clusters[sb])
            if overlap:
                raise AssertionError(f"Cluster leakage detected between {sa} and {sb}: {sorted(overlap)}")

    split_out = df[
        [
            "image_id",
            "remediation_split",
            "cluster_id",
            "source_archive",
            "historical_split",
            "diagnosis",
            "age_approximate",
            "sex",
            "exclusion_reason",
        ]
    ].rename(columns={"image_id": "id", "remediation_split": "split"})
    return split_out, test_v2_df


def run_stage2_audit(
    project_root: Path,
    metadata_root: Optional[Path] = None,
    split_seed: int = 20261217,
    max_dhash: int = 8,
    max_phash: int = 10,
    max_dhash_combo: Tuple[int, int] = (11, 16),
    max_dhash_pad: int = 6,
    min_thumb_cos: float = 0.975,
    from_cached_manifest: bool = False,
) -> Dict[str, Any]:
    """Executes the complete Stage 2 duplicate audit and group-aware split pipeline."""
    data_dir = project_root / "data"
    rep_dir = project_root / "reports" / "C311_REMEDIATION_V1"
    out_data_dir = data_dir / "C311_REMEDIATION_V1"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_data_dir.mkdir(parents=True, exist_ok=True)

    index_df = load_archive_index(
        data_dir=data_dir,
        historical_split_csv=data_dir / "split.csv",
        metadata_root=metadata_root,
    )
    manifest_csv = rep_dir / "duplicate_manifest.csv"
    if from_cached_manifest and manifest_csv.exists():
        print("[manifest] reclassifying pairs from cached duplicate_manifest.csv", flush=True)
        pairs_df = pd.read_csv(manifest_csv)
        meta_lkp = index_df.set_index("image_id").to_dict("index")
        pairs_df["diag_a"] = pairs_df["id_a"].map(lambda k: meta_lkp[k]["diagnosis"])
        pairs_df["diag_b"] = pairs_df["id_b"].map(lambda k: meta_lkp[k]["diagnosis"])
        pairs_df["same_diagnosis"] = pairs_df["diag_a"] == pairs_df["diag_b"]
        pairs_df["age_a"] = pairs_df["id_a"].map(lambda k: meta_lkp[k]["age_approximate"])
        pairs_df["age_b"] = pairs_df["id_b"].map(lambda k: meta_lkp[k]["age_approximate"])
        pairs_df["sex_a"] = pairs_df["id_a"].map(lambda k: meta_lkp[k]["sex"])
        pairs_df["sex_b"] = pairs_df["id_b"].map(lambda k: meta_lkp[k]["sex"])
        sig_csv = rep_dir / "image_signatures_manifest.csv"
        if sig_csv.exists():
            sig_df = pd.read_csv(sig_csv)
            sig_df["age_approximate"] = sig_df["image_id"].map(lambda k: meta_lkp[k]["age_approximate"])
            sig_df["sex"] = sig_df["image_id"].map(lambda k: meta_lkp[k]["sex"])
            sig_df.to_csv(sig_csv, index=False)
        new_cls, new_conf, new_reason, new_rev = [], [], [], []
        for _, r in pairs_df.iterrows():
            c, cf, rs, rv = classify_candidate_pair(r.to_dict())
            new_cls.append(c)
            new_conf.append(cf)
            new_reason.append(rs)
            new_rev.append(rv)
        pairs_df["match_class"] = new_cls
        pairs_df["confidence"] = new_conf
        pairs_df["reason"] = new_reason
        pairs_df["needs_visual_review"] = new_rev
        n_cands = len(pairs_df)
    else:
        sig_csv = rep_dir / "image_signatures_manifest.csv"
        sig_npz = rep_dir / "image_signatures_arrays.npz"
        if sig_csv.exists() and sig_npz.exists():
            print("[sig] loading cached image signatures from image_signatures_arrays.npz", flush=True)
            sig_df = pd.read_csv(sig_csv)
            with np.load(sig_npz) as zf:
                arrays = {k: zf[k] for k in zf.files}
        else:
            sig_df, arrays = compute_image_signatures(index_df=index_df, data_dir=data_dir)
            sig_df.to_csv(sig_csv, index=False)
            np.savez_compressed(sig_npz, **arrays)

        cands_df = find_candidate_pairs(
            sig_df=sig_df,
            arrays=arrays,
            max_dhash=max_dhash,
            max_phash=max_phash,
            max_dhash_combo=max_dhash_combo,
            max_dhash_pad=max_dhash_pad,
            min_thumb_cos=min_thumb_cos,
        )
        n_cands = len(cands_df)
        print(f"[cand] total candidate pairs={n_cands}", flush=True)
        pairs_df = verify_all_candidates(index_df=index_df, sig_df=sig_df, candidates_df=cands_df, data_dir=data_dir)

    clusters_df, node_to_cluster = build_duplicate_clusters(pairs_df=pairs_df, index_df=index_df)
    split_df, test_v2_manifest_df = generate_group_aware_split(
        index_df=index_df,
        node_to_cluster=node_to_cluster,
        seed=split_seed,
    )

    # Save audit artifacts strictly inside C311_REMEDIATION_V1 folders
    pairs_df.to_csv(manifest_csv, index=False)
    clusters_df.to_csv(rep_dir / "duplicate_clusters.csv", index=False)

    review_df = pairs_df[
        pairs_df["needs_visual_review"]
        | (pairs_df["match_class"] == "possible_same_lesion_diff_acq")
    ].reset_index(drop=True)
    review_df.to_csv(rep_dir / "duplicate_review_required.csv", index=False)

    sheet_paths = export_review_contact_sheets(
        pairs_df=pairs_df,
        index_df=index_df,
        data_dir=data_dir,
        out_dir=rep_dir / "review_sheets",
    )

    split_df.to_csv(out_data_dir / "split_v2.csv", index=False)
    test_v2_manifest_df.to_csv(out_data_dir / "test_v2_manifest.csv", index=False)

    return {
        "n_images": len(index_df),
        "n_candidates": n_cands,
        "class_counts": pairs_df["match_class"].value_counts().to_dict() if not pairs_df.empty else {},
        "n_review_required": len(review_df),
        "n_clusters": int(clusters_df["cluster_id"].nunique()) if not clusters_df.empty else 0,
        "n_clustered_images": len(clusters_df),
        "split_counts": split_df["split"].value_counts().to_dict(),
        "n_confirm_clean": int(test_v2_manifest_df["in_confirm_clean"].sum()),
        "n_confirm_hist_n581": int(test_v2_manifest_df["in_confirm_hist_n581"].sum()),
        "n_confirm_hist_n580": int(test_v2_manifest_df["in_confirm_hist_n580"].sum()),
        "sheet_paths": [str(p) for p in sheet_paths],
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run Stage 2 duplicate & split audit.")
    parser.add_argument("--from-manifest", action="store_true", help="Reclassify from cached duplicate_manifest.csv")
    args = parser.parse_args()

    default_root = Path(__file__).resolve().parents[1]
    default_meta = default_root.parents[1] / "Dataset"
    meta_arg = default_meta if default_meta.exists() else None
    summary = run_stage2_audit(
        project_root=default_root,
        metadata_root=meta_arg,
        from_cached_manifest=args.from_manifest,
    )
    print(json.dumps(summary, indent=2))

