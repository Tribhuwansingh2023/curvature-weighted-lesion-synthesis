"""Phase 6 (Stage 5) Valid-Region-Aware Vignette Detection & Resolution Auditing.

Replaces the historical border-seeded flood-fill (`FineTuned.ipynb` Cell 22 `otsu_detector`)
which:
  1. Bleeds zero-padding across `~valid` via unnormalized `cv2.GaussianBlur`.
  2. Seeds only outer canvas edges (`[0,:], [-1,:], [:,0], [:,-1]`), missing top/bottom
     dark corners inside landscape padded frames (and side corners in portrait padding if offset).
  3. Misses medium metallic dermoscope bezels (`gray ~ 16..28`) and corners sealed by a
     1-2 px white scanner frame (`ISIC_0000030`..`0000045`, `ISIC_0000160`).
  4. Misclassifies dark border-clipped melanomas (`rb_med` warm brown, negative corner
     drop), 1-px dead camera sensor rows, and black/white zebra rulers as vignettes.

All detection heuristics/thresholds in `detect_vignette` were calibrated strictly on the
`N=51` non-confirmation `dev_calibration` subset of `vignette_visual_audit_sample.csv`
(`split_v2 in {train, validation, off_val_clean}`) and never tuned on `confirm_all` (`Test_v2`).
Full-archive predictions outside the `86`-image visually inspected reference sample remain
heuristic because ISIC-2017 provides no official vignette ground-truth annotations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.border_handling import infer_valid_box
from src.data_audit import load_archive_index
from src.preprocessing import CANONICAL_PREPROCESS_METHOD, compute_letterbox_geometry, preprocess_pair

ROOT_DEFAULT = Path(__file__).resolve().parent.parent
DATA_DEFAULT = ROOT_DEFAULT / "data"
SPLIT_V2_DEFAULT = DATA_DEFAULT / "C311_REMEDIATION_V1" / "split_v2.csv"
TEST_V2_MANIFEST_DEFAULT = DATA_DEFAULT / "C311_REMEDIATION_V1" / "test_v2_manifest.csv"
HIST_SPLIT_DEFAULT = DATA_DEFAULT / "split.csv"
METADATA_ROOT_DEFAULT = Path(r"d:\MLPP project\Dataset")
AUDIT_SAMPLE_DEFAULT = ROOT_DEFAULT / "reports" / "C311_REMEDIATION_V1" / "vignette_visual_audit_sample.csv"
REPORTS_DIR_DEFAULT = ROOT_DEFAULT / "reports" / "C311_REMEDIATION_V1"
CACHE_DIR_DEFAULT = DATA_DEFAULT / "cache"


@dataclass(frozen=True)
class VignetteComponent:
    """Telemetry for a single dark valid-boundary-connected candidate component."""

    comp_id: int
    area_px: int
    area_frac: float
    min_corner_dist_diag: float
    anchored_corner_idx: int
    max_depth_frac: float
    span_x_frac: float
    span_y_frac: float
    fill_ratio: float
    median_gray: float
    median_rb: float
    median_chroma: float
    contrast_p75: float
    corner_drop: float
    edge_drop: float
    category: str
    accepted_vignette: bool
    accepted_frame_bar: bool
    rejection_reason: str


@dataclass
class VignetteResult:
    """Structured valid-region-aware vignette and dark border-artifact detection output."""

    has_vignette: bool
    has_border_artifact: bool
    vignette_mask: np.ndarray
    border_artifact_mask: np.ndarray
    safe_roi_mask: np.ndarray
    vignette_frac: float
    border_artifact_frac: float
    n_corners_anchored: int
    anchored_corners: Tuple[int, ...]
    input_shape: Tuple[int, int]
    working_shape: Tuple[int, int]
    components: List[VignetteComponent] = field(default_factory=list)


def _normalize_valid_mask(shape_hw: Tuple[int, int], valid_mask: Optional[np.ndarray]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if valid_mask is None:
        return np.ones((h, w), dtype=bool)
    v = np.asarray(valid_mask, dtype=bool)
    if v.shape != (h, w):
        raise ValueError(f"valid_mask shape {v.shape} does not match image {(h, w)}")
    return v


def _valid_normalized_blur(rgb: np.ndarray, valid: np.ndarray, sigma: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    """Computes light 3x3 Gaussian-smoothed gray and RGB strictly inside `valid` with zero padding bleed."""
    vf = valid.astype(np.float32)
    w = cv2.GaussianBlur(vf, (3, 3), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)
    w = np.maximum(w, 1e-6)
    rgb_f = rgb.astype(np.float32)
    rgb_s = cv2.GaussianBlur(rgb_f * vf[..., None], (3, 3), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT) / w[..., None]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_s = cv2.GaussianBlur(gray * vf, (3, 3), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT) / w
    return gray_s, rgb_s


def _downscale_valid_for_grid(
    rgb: np.ndarray,
    valid: np.ndarray,
    max_side: int = 512,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], bool]:
    """Downscales huge native images inside `valid_box` via INTER_AREA to `max_side` for scale normalization."""
    y0, y1, x0, x1 = infer_valid_box(valid)
    ih, iw = y1 - y0, x1 - x0
    if max(ih, iw) > max_side:
        scale = float(max_side) / float(max(ih, iw))
        nw = max(16, int(round(iw * scale)))
        nh = max(16, int(round(ih * scale)))
        crop_rgb = cv2.resize(rgb[y0:y1, x0:x1], (nw, nh), interpolation=cv2.INTER_AREA)
        crop_valid = valid[y0:y1, x0:x1]
        if crop_valid.all():
            val_w = np.ones((nh, nw), dtype=bool)
        else:
            val_w = cv2.resize(crop_valid.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        return crop_rgb, val_w, (y0, y1, x0, x1), True
    return rgb, valid, (y0, y1, x0, x1), False


def _map_mask_to_input(
    mask_work: np.ndarray,
    input_shape: Tuple[int, int],
    valid_input: np.ndarray,
    box_orig: Tuple[int, int, int, int],
    was_downscaled: bool,
) -> np.ndarray:
    if not mask_work.any():
        return np.zeros(input_shape, dtype=bool)
    if not was_downscaled:
        return mask_work & valid_input
    y0, y1, x0, x1 = box_orig
    out = np.zeros(input_shape, dtype=bool)
    resized = cv2.resize(mask_work.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
    out[y0:y1, x0:x1] = resized
    return out & valid_input


def legacy_vignette_detector(
    image_rgb: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    threshold: int = 15,
) -> np.ndarray:
    """Exact reproduction of historical `FineTuned.ipynb` Cell 22 canvas-rim vignette detector."""
    valid = _normalize_valid_mask(image_rgb.shape[:2], valid_mask)
    gray = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    dark_corner = (gray <= threshold) & valid
    _, labels_c = cv2.connectedComponents(dark_corner.astype(np.uint8))
    border_labels = set(np.unique(np.r_[labels_c[0, :], labels_c[-1, :], labels_c[:, 0], labels_c[:, -1]])) - {0}
    if not border_labels:
        return np.zeros_like(valid, dtype=bool)
    return np.isin(labels_c, list(border_labels)) & valid


def valid_rim_vignette_detector(
    image_rgb: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    threshold: int = 15,
) -> np.ndarray:
    """Single-fix baseline: seeds along `valid` rim (`borderValue=0`) while preserving historical blur/thresh."""
    valid = _normalize_valid_mask(image_rgb.shape[:2], valid_mask)
    if not valid.any():
        return np.zeros_like(valid, dtype=bool)
    gray = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    dark_corner = (gray <= threshold) & valid
    _, labels_c = cv2.connectedComponents(dark_corner.astype(np.uint8))
    er1 = cv2.erode(
        valid.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_rim = valid & (er1 == 0)
    rim_labels = set(np.unique(labels_c[valid_rim])) - {0}
    if not rim_labels:
        return np.zeros_like(valid, dtype=bool)
    return np.isin(labels_c, list(rim_labels)) & valid


def _score_dark_components(
    rgb_w: np.ndarray,
    val_w: np.ndarray,
    dark_thresh: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...], List[VignetteComponent]]:
    y0, y1, x0, x1 = infer_valid_box(val_w)
    ih, iw = y1 - y0, x1 - x0
    mdim = max(1, min(ih, iw))
    diag = max(1.0, math.hypot(ih, iw))
    v_area = max(1, int(val_w.sum()))

    gray_s, rgb_s = _valid_normalized_blur(rgb_w, val_w, sigma=0.45)
    raw_gray = cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    skin_p75 = float(np.percentile(gray_s[val_w], 75))

    # Scale-normalized rim seed (borderValue=0 guarantees true boundary erosion on unpadded sides)
    rim_px = max(1, int(round(0.015 * mdim)))
    er_rim = cv2.erode(
        val_w.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        iterations=rim_px,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_rim = val_w & (er_rim == 0)

    c_rad = max(2, int(round(0.035 * mdim)))
    corners = [(y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)]
    corner_seed = np.zeros_like(val_w, dtype=bool)
    for cy, cx in corners:
        corner_seed[max(y0, cy - c_rad) : min(y1, cy + c_rad + 1), max(x0, cx - c_rad) : min(x1, cx + c_rad + 1)] = True
    corner_seed &= val_w
    seed_mask = valid_rim | corner_seed

    cand = val_w & (gray_s <= dark_thresh)
    vig_mask = np.zeros_like(val_w, dtype=bool)
    bar_mask = np.zeros_like(val_w, dtype=bool)
    if not cand.any():
        return vig_mask, bar_mask, tuple(), []

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    sub_g = gray_s[y0:y1, x0:x1]
    sub_v = val_w[y0:y1, x0:x1]
    yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
    e_band = max(1, int(round(0.025 * mdim)))
    e_dists = [yy - y0, (y1 - 1) - yy, xx - x0, (x1 - 1) - xx]

    components: List[VignetteComponent] = []
    anchored_corners_set: set[int] = set()

    for k in range(1, n_lbl):
        cm = labels == k
        if not (cm & seed_mask).any():
            continue
        area = int(stats[k, cv2.CC_STAT_AREA])
        area_frac = float(area) / float(v_area)
        if area < 2 or area_frac < 0.00008:
            continue

        ys, xs = np.where(cm)
        cdists = [float(np.min(np.hypot(ys - cy, xs - cx))) for cy, cx in corners]
        min_cdist_diag = min(cdists) / float(diag)
        c_idx = int(np.argmin(cdists))
        cy, cx = corners[c_idx]

        bx = int(stats[k, cv2.CC_STAT_LEFT])
        by = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        span_x = bw / float(iw)
        span_y = bh / float(ih)
        min_bside_frac = min(bw, bh) / float(mdim)
        aspect_elong = max(bw, bh) / float(max(1, min(bw, bh)))
        fill_ratio = float(area) / float(max(1, bw * bh))

        dists_to_edges = np.minimum(np.minimum(ys - y0, (y1 - 1) - ys), np.minimum(xs - x0, (x1 - 1) - xs))
        max_depth_frac = float(dists_to_edges.max()) / float(mdim)

        vals_g = gray_s[cm]
        vals_rgb = rgb_s[cm]
        g_p50 = float(np.median(vals_g))
        rb_med = float(np.median(vals_rgb[:, 0] - vals_rgb[:, 2]))
        chroma_med = float(np.median(np.max(vals_rgb, axis=1) - np.min(vals_rgb, axis=1)))
        contrast_p75 = skin_p75 - g_p50

        d_c = np.hypot(yy - cy, xx - cx)
        outer_ring = sub_v & (d_c <= max(2.0, 0.03 * diag))
        inner_ring = sub_v & (d_c > 0.06 * diag) & (d_c <= 0.16 * diag)
        if outer_ring.any() and inner_ring.any():
            c_outer_med = float(np.median(sub_g[outer_ring]))
            c_drop = float(np.median(sub_g[inner_ring])) - c_outer_med
        else:
            c_outer_med = 255.0
            c_drop = 0.0

        sub_cm = cm[y0:y1, x0:x1]
        if c_outer_med <= 45.0:
            h_rad = max(3, int(round(0.04 * mdim)))
            hk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * h_rad + 1, 2 * h_rad + 1))
            dil_cm = cv2.dilate(sub_cm.astype(np.uint8), hk) > 0
            halo_ring = sub_v & dil_cm & (~cand[y0:y1, x0:x1])
            if halo_ring.any():
                c_drop = max(c_drop, float(np.median(sub_g[halo_ring])) - c_outer_med)
        edge_counts = [int((sub_cm & (ed_arr <= e_band)).sum()) for ed_arr in e_dists]
        if max(edge_counts) > 0:
            e_idx = int(np.argmax(edge_counts))
        else:
            edges_min = [abs(int(ys.min()) - y0), abs((y1 - 1) - int(ys.max())), abs(int(xs.min()) - x0), abs((x1 - 1) - int(xs.max()))]
            e_idx = int(np.argmin(edges_min))
        ed = e_dists[e_idx]
        e_out_mask = sub_v & (ed <= e_band)
        in_lo = max(3, int(round(max(0.12, max_depth_frac + 0.05) * mdim)))
        in_hi = min(max(iw, ih) // 2, max(in_lo + 3, int(round((max_depth_frac + 0.22) * mdim))))
        e_in_mask = sub_v & (ed >= in_lo) & (ed <= in_hi)
        e_drop = (float(np.median(sub_g[e_in_mask])) - float(np.median(sub_g[e_out_mask]))) if (e_out_mask.any() and e_in_mask.any()) else 0.0

        c_patch = raw_gray[max(y0, cy - c_rad) : min(y1, cy + c_rad + 1), max(x0, cx - c_rad) : min(x1, cx + c_rad + 1)]
        c_patch_bright = float((c_patch > 140.0).mean()) if c_patch.size else 0.0

        # Dev-calibrated discrimination rules:
        neutral_ok = (rb_med <= 12.5) and (chroma_med <= 14.5) and (contrast_p75 >= 45.0)
        solid_ok = fill_ratio >= 0.25
        is_hairline_row = (min_bside_frac < 0.015) and (aspect_elong >= 6.0) and (e_drop < 5.0)
        is_corner_anchored = (min_cdist_diag <= 0.016) and (c_drop >= 1.5 or e_drop >= 10.0)
        is_edge_crescent = (max(span_x, span_y) >= 0.35) and (max_depth_frac <= 0.24) and (e_drop >= 35.0) and (not is_hairline_row)
        is_frame_bar = (
            ((span_x >= 0.90 and span_y <= 0.15) or (span_y >= 0.90 and span_x <= 0.15))
            and fill_ratio >= 0.78
            and neutral_ok
            and (e_drop >= 40.0)
            and (not is_hairline_row)
        )
        is_ruler_comb = (area_frac < 0.005) and (c_patch_bright > 0.65) and (min_cdist_diag > 0.003)

        accepted_bar = bool(is_frame_bar)
        accepted_vig = bool((not accepted_bar) and neutral_ok and solid_ok and (not is_hairline_row) and (not is_ruler_comb) and (is_corner_anchored or is_edge_crescent))

        if accepted_bar:
            cat = "scanner_frame_bar"
            reason = ""
            bar_mask |= cm
        elif accepted_vig:
            cat = "optical_edge_crescent" if (not is_corner_anchored and is_edge_crescent) else "optical_vignette"
            reason = ""
            vig_mask |= cm
            for ci, cd in enumerate(cdists):
                if cd / float(diag) <= 0.045:
                    anchored_corners_set.add(ci)
        else:
            cat = "rejected"
            reasons = []
            if not neutral_ok:
                reasons.append("warm_or_low_contrast")
            if not solid_ok:
                reasons.append("sparse_comb")
            if is_hairline_row:
                reasons.append("hairline_sensor_strip")
            if is_ruler_comb:
                reasons.append("corner_ruler_comb")
            if not (is_corner_anchored or is_edge_crescent):
                reasons.append("unanchored_or_negative_gradient")
            reason = ";".join(reasons) if reasons else "rejected"

        components.append(
            VignetteComponent(
                comp_id=int(k),
                area_px=area,
                area_frac=round(area_frac, 6),
                min_corner_dist_diag=round(min_cdist_diag, 6),
                anchored_corner_idx=c_idx,
                max_depth_frac=round(max_depth_frac, 6),
                span_x_frac=round(span_x, 6),
                span_y_frac=round(span_y, 6),
                fill_ratio=round(fill_ratio, 6),
                median_gray=round(g_p50, 3),
                median_rb=round(rb_med, 3),
                median_chroma=round(chroma_med, 3),
                contrast_p75=round(contrast_p75, 3),
                corner_drop=round(c_drop, 3),
                edge_drop=round(e_drop, 3),
                category=cat,
                accepted_vignette=accepted_vig,
                accepted_frame_bar=accepted_bar,
                rejection_reason=reason,
            )
        )

    return vig_mask, bar_mask, tuple(sorted(anchored_corners_set)), components


def detect_vignette(
    image_rgb: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    max_working_side: int = 512,
    dark_thresh: float = 28.0,
    return_masks: bool = True,
) -> VignetteResult:
    """Detects optical dermoscope vignettes & dark scanner bars strictly inside `valid_mask`.

    When `return_masks=True` (default), returned masks match `image_rgb.shape[:2]`.
    When `return_masks=False` (batch telemetry fast-path), masks stay on `working_shape`
    (`<= max_working_side`) to avoid multi-megapixel upsampling allocations on huge native frames.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image_rgb.shape}")
    in_h, in_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    valid_in = _normalize_valid_mask((in_h, in_w), valid_mask)
    if not valid_in.any():
        empty = np.zeros((in_h, in_w), dtype=bool)
        return VignetteResult(
            has_vignette=False,
            has_border_artifact=False,
            vignette_mask=empty,
            border_artifact_mask=empty,
            safe_roi_mask=empty,
            vignette_frac=0.0,
            border_artifact_frac=0.0,
            n_corners_anchored=0,
            anchored_corners=tuple(),
            input_shape=(in_h, in_w),
            working_shape=(in_h, in_w),
            components=[],
        )

    rgb_w, val_w, box_orig, was_downscaled = _downscale_valid_for_grid(image_rgb, valid_in, max_side=max_working_side)
    work_shape = (int(rgb_w.shape[0]), int(rgb_w.shape[1]))
    vig_w, bar_w, anchored_corners, comps = _score_dark_components(rgb_w, val_w, dark_thresh=dark_thresh)

    if not return_masks:
        art_w = vig_w if not bar_w.any() else (bar_w if not vig_w.any() else (vig_w | bar_w))
        safe_w = val_w & ~art_w
        vw_area = max(1, int(val_w.sum()))
        return VignetteResult(
            has_vignette=bool(any(c.accepted_vignette for c in comps) and vig_w.any()),
            has_border_artifact=bool(any(c.accepted_vignette or c.accepted_frame_bar for c in comps) and art_w.any()),
            vignette_mask=vig_w,
            border_artifact_mask=art_w,
            safe_roi_mask=safe_w,
            vignette_frac=float(vig_w.sum()) / float(vw_area),
            border_artifact_frac=float(art_w.sum()) / float(vw_area),
            n_corners_anchored=len(anchored_corners),
            anchored_corners=anchored_corners,
            input_shape=(in_h, in_w),
            working_shape=work_shape,
            components=comps,
        )

    vig_in = _map_mask_to_input(vig_w, (in_h, in_w), valid_in, box_orig, was_downscaled)
    bar_in = _map_mask_to_input(bar_w, (in_h, in_w), valid_in, box_orig, was_downscaled)
    if not bar_w.any():
        art_in = vig_in
    elif not vig_w.any():
        art_in = bar_in
    else:
        art_in = vig_in | bar_in
    safe_roi = valid_in.copy() if not art_in.any() else (valid_in & ~art_in)

    v_area = max(1, int(valid_in.sum()))
    vig_frac = float(vig_in.sum()) / float(v_area)
    art_frac = float(art_in.sum()) / float(v_area)
    return VignetteResult(
        has_vignette=bool(any(c.accepted_vignette for c in comps) and vig_in.any()),
        has_border_artifact=bool((any(c.accepted_vignette or c.accepted_frame_bar for c in comps)) and art_in.any()),
        vignette_mask=vig_in,
        border_artifact_mask=art_in,
        safe_roi_mask=safe_roi,
        vignette_frac=vig_frac,
        border_artifact_frac=art_frac,
        n_corners_anchored=len(anchored_corners),
        anchored_corners=anchored_corners,
        input_shape=(in_h, in_w),
        working_shape=work_shape,
        components=comps,
    )


def otsu_segment_lesion(
    image_rgb: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    use_remediated: bool = True,
) -> np.ndarray:
    """Largest-component Otsu lesion segmentation with safe valid-region vignette masking."""
    valid = _normalize_valid_mask(image_rgb.shape[:2], valid_mask)
    if not valid.any():
        return np.zeros_like(valid, dtype=bool)
    if not use_remediated:
        gray = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        vig = legacy_vignette_detector(image_rgb, valid)
        roi = valid & ~vig
        if roi.sum() < 50:
            roi = valid
        thresh = cv2.threshold(gray[roi].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        dark = ((gray <= thresh) & roi).astype(np.uint8)
        n, labels, info, _ = cv2.connectedComponentsWithStats(dark)
        return (labels == 1 + int(np.argmax(info[1:, cv2.CC_STAT_AREA]))) if n > 1 else dark.astype(bool)

    vig_res = detect_vignette(image_rgb, valid)
    roi = vig_res.safe_roi_mask
    if int(roi.sum()) < max(50, int(round(0.05 * valid.sum()))):
        roi = valid
    gray_s, _ = _valid_normalized_blur(image_rgb, roi, sigma=0.45)
    vals_u8 = np.clip(np.round(gray_s[roi]), 0, 255).astype(np.uint8)
    thresh, _ = cv2.threshold(vals_u8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((gray_s <= float(thresh)) & roi).astype(np.uint8)
    n, labels, info, _ = cv2.connectedComponentsWithStats(dark)
    if n <= 1:
        return dark.astype(bool)
    return (labels == 1 + int(np.argmax(info[1:, cv2.CC_STAT_AREA]))) & roi


def _raw_native_rim15_stats(rgb_nat: np.ndarray) -> Tuple[bool, int, float]:
    """Raw full-resolution border flood-fill at thresh<=15 (reproducing raw audit baseline check)."""
    # Exact mathematical lower bound: 3x3 nonnegative blur at outer 1-px rim uses only rows/cols within 2 px.
    # If grayscale luminance across all 4 two-pixel boundary strips exceeds 18, blur<=15 on rim is impossible.
    h, w = rgb_nat.shape[:2]
    b_min = min(
        int(cv2.cvtColor(rgb_nat[:2, :, :], cv2.COLOR_RGB2GRAY).min()) if h >= 2 else 0,
        int(cv2.cvtColor(rgb_nat[-2:, :, :], cv2.COLOR_RGB2GRAY).min()) if h >= 2 else 0,
        int(cv2.cvtColor(rgb_nat[:, :2, :], cv2.COLOR_RGB2GRAY).min()) if w >= 2 else 0,
        int(cv2.cvtColor(rgb_nat[:, -2:, :], cv2.COLOR_RGB2GRAY).min()) if w >= 2 else 0,
    )
    if b_min > 18:
        return False, 0, 0.0
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb_nat, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    uf = np.where(gray <= 15, np.uint8(1), np.uint8(0))
    del gray
    if not (uf[0, :].any() or uf[h - 1, :].any() or uf[:, 0].any() or uf[:, w - 1].any()):
        return False, 0, 0.0
    px = 0
    for x in np.flatnonzero(uf[0, :] == 1):
        if uf[0, x] == 1:
            px += int(cv2.floodFill(uf, None, (int(x), 0), 2, 0, 0, 8)[0])
    for x in np.flatnonzero(uf[h - 1, :] == 1):
        if uf[h - 1, x] == 1:
            px += int(cv2.floodFill(uf, None, (int(x), h - 1), 2, 0, 0, 8)[0])
    for y in np.flatnonzero(uf[:, 0] == 1):
        if uf[y, 0] == 1:
            px += int(cv2.floodFill(uf, None, (0, int(y)), 2, 0, 0, 8)[0])
    for y in np.flatnonzero(uf[:, w - 1] == 1):
        if uf[y, w - 1] == 1:
            px += int(cv2.floodFill(uf, None, (w - 1, int(y)), 2, 0, 0, 8)[0])
    return (px > 0), px, float(px) / float(h * w)


def _dice_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    denom = int(a.sum()) + int(b.sum())
    return 1.0 if denom == 0 else (2.0 * inter / float(denom))


def _fast_pad_area_pair(
    rgb_nat: np.ndarray,
    mu8_nat: np.ndarray,
    target_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact LetterboxGeometry pair using SIMD INTER_AREA for >=4x downscales and canonical preprocess_pair otherwise."""
    h_nat, w_nat = mu8_nat.shape[:2]
    gm = compute_letterbox_geometry(w_nat, h_nat, target_size)
    if min(h_nat, w_nat) < max(gm.inner_w, gm.inner_h) * 4:
        return preprocess_pair(rgb_nat, mu8_nat > 127, CANONICAL_PREPROCESS_METHOD, target_size=target_size)[:3]
    val = gm.build_valid_mask()
    rgb_out = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    rgb_out[gm.y0 : gm.y1, gm.x0 : gm.x1] = cv2.resize(rgb_nat, (gm.inner_w, gm.inner_h), interpolation=cv2.INTER_AREA)
    m_bin = np.where(mu8_nat > 127, np.uint8(255), np.uint8(0))
    m_out = np.zeros((target_size, target_size), dtype=bool)
    m_out[gm.y0 : gm.y1, gm.x0 : gm.x1] = cv2.resize(m_bin, (gm.inner_w, gm.inner_h), interpolation=cv2.INTER_AREA) >= 128
    return m_out, rgb_out, val


def _worker_vignette_batch(args: tuple) -> List[Dict[str, Any]]:
    cv2.setNumThreads(1)
    data_dir_str, zip_pair_key, recs = args
    pzip_name, mzip_name = zip_pair_key
    data_dir = Path(data_dir_str)
    out: List[Dict[str, Any]] = []
    with ZipFile(data_dir / pzip_name, "r") as pz, ZipFile(data_dir / mzip_name, "r") as mz:
        for r in recs:
            pbuf = np.frombuffer(pz.read(r["photo_member"]), dtype=np.uint8)
            bgr_nat = cv2.imdecode(pbuf, cv2.IMREAD_COLOR)
            del pbuf
            if bgr_nat is None:
                raise RuntimeError(f"Failed photo decode: {r['image_id']}")
            rgb_nat = cv2.cvtColor(bgr_nat, cv2.COLOR_BGR2RGB)
            del bgr_nat
            mbuf = np.frombuffer(mz.read(r["mask_member"]), dtype=np.uint8)
            mu8 = cv2.imdecode(mbuf, cv2.IMREAD_GRAYSCALE)
            del mbuf
            if mu8 is None:
                raise RuntimeError(f"Failed mask decode: {r['image_id']}")
            h_nat, w_nat = mu8.shape[:2]

            # Build 256 & 128 resized pairs before freeing full-resolution arrays
            m_256, rgb_256, val_256 = _fast_pad_area_pair(rgb_nat, mu8, 256)
            m_128, rgb_128, val_128 = _fast_pad_area_pair(rgb_nat, mu8, 128)
            # Native full-res detections on working grid (avoids 30-MP upsampling allocs)
            nat_res = detect_vignette(rgb_nat, None, return_masks=False)
            nat_raw_has, nat_raw_px, nat_raw_frac = _raw_native_rim15_stats(rgb_nat)
            del rgb_nat
            wh, ww = nat_res.working_shape
            if nat_res.vignette_mask.any():
                m_work = (mu8 > 127) if (h_nat, w_nat) == (wh, ww) else (cv2.resize(mu8, (ww, wh), interpolation=cv2.INTER_NEAREST) > 127)
                nat_ov = float((nat_res.vignette_mask & m_work).sum()) / float(nat_res.vignette_mask.sum())
                del m_work
            else:
                nat_ov = 0.0
            del mu8
            nat_has = bool(nat_res.has_vignette)
            nat_has_art = bool(nat_res.has_border_artifact)
            nat_frac = float(nat_res.vignette_frac)
            nat_corners = int(nat_res.n_corners_anchored)
            del nat_res

            # Processed 256x256
            res_256 = detect_vignette(rgb_256, val_256)
            ov_256 = float((res_256.vignette_mask & m_256).sum()) / float(res_256.vignette_mask.sum()) if res_256.vignette_mask.any() else 0.0

            # Processed 128x128
            leg_128 = legacy_vignette_detector(rgb_128, val_128, threshold=15)
            vrim_128 = valid_rim_vignette_detector(rgb_128, val_128, threshold=15)
            res_128 = detect_vignette(rgb_128, val_128)
            ov_128 = float((res_128.vignette_mask & m_128).sum()) / float(res_128.vignette_mask.sum()) if res_128.vignette_mask.any() else 0.0
            leg_ov_128 = float((leg_128 & m_128).sum()) / float(leg_128.sum()) if leg_128.any() else 0.0

            # Otsu lesion segmentation baseline vs remediated on 128x128
            otsu_leg = otsu_segment_lesion(rgb_128, val_128, use_remediated=False)
            otsu_rem = otsu_segment_lesion(rgb_128, val_128, use_remediated=True)

            v128_area = max(1, int(val_128.sum()))
            out.append(
                {
                    "image_id": r["image_id"],
                    "source_archive": r["source_archive"],
                    "historical_split": r["historical_split"],
                    "split_v2": r["split_v2"],
                    "in_confirm_n600": bool(r["in_confirm_n600"]),
                    "in_confirm_clean": bool(r["in_confirm_clean"]),
                    "native_w": int(w_nat),
                    "native_h": int(h_nat),
                    "orientation": "landscape" if w_nat > h_nat else ("portrait" if h_nat > w_nat else "square"),
                    "legacy128_has": bool(leg_128.any()),
                    "legacy128_px": int(leg_128.sum()),
                    "legacy128_frac": round(float(leg_128.sum()) / float(v128_area), 6),
                    "legacy128_ov_mask": round(leg_ov_128, 6),
                    "validrim128_has": bool(vrim_128.any()),
                    "validrim128_px": int(vrim_128.sum()),
                    "rem128_has": bool(res_128.has_vignette),
                    "rem128_has_art": bool(res_128.has_border_artifact),
                    "rem128_px": int(res_128.vignette_mask.sum()),
                    "rem128_art_px": int(res_128.border_artifact_mask.sum()),
                    "rem128_frac": round(res_128.vignette_frac, 6),
                    "rem128_corners": int(res_128.n_corners_anchored),
                    "rem128_ov_mask": round(ov_128, 6),
                    "rem256_has": bool(res_256.has_vignette),
                    "rem256_has_art": bool(res_256.has_border_artifact),
                    "rem256_px": int(res_256.vignette_mask.sum()),
                    "rem256_frac": round(res_256.vignette_frac, 6),
                    "rem256_corners": int(res_256.n_corners_anchored),
                    "rem256_ov_mask": round(ov_256, 6),
                    "rem_nat_has": nat_has,
                    "rem_nat_has_art": nat_has_art,
                    "rem_nat_frac": round(nat_frac, 6),
                    "rem_nat_corners": nat_corners,
                    "rem_nat_ov_mask": round(nat_ov, 6),
                    "raw_nat_rim15_has": bool(nat_raw_has),
                    "raw_nat_rim15_px": int(nat_raw_px),
                    "raw_nat_rim15_frac": round(nat_raw_frac, 6),
                    "otsu_legacy_dice_128": round(_dice_bool(otsu_leg, m_128), 6),
                    "otsu_rem_dice_128": round(_dice_bool(otsu_rem, m_128), 6),
                }
            )
    return out


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    tn = int((~yt & ~yp).sum())
    prec = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    spec = tn / float(tn + fp) if (tn + fp) > 0 else 1.0
    fpr = fp / float(tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": int(len(yt)),
        "pos": int(yt.sum()),
        "neg": int((~yt).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
    }


def evaluate_visual_audit(
    manifest_df: pd.DataFrame,
    audit_csv: Path,
    reports_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluates legacy vs valid_rim vs remediated detectors on visually verified reference set."""
    audit_df = pd.read_csv(audit_csv)
    merged = audit_df.merge(manifest_df, on=["image_id", "source_archive", "split_v2"], how="left", suffixes=("", "_m"))

    detectors = [
        ("legacy_128", "legacy128_has", "visual_is_vignette"),
        ("valid_rim_128", "validrim128_has", "visual_is_vignette"),
        ("remediated_128", "rem128_has", "visual_is_vignette"),
        ("remediated_256", "rem256_has", "visual_is_vignette"),
        ("remediated_native", "rem_nat_has", "visual_is_vignette"),
        ("raw_native_rim15", "raw_nat_rim15_has", "visual_is_vignette"),
        ("remediated_128_any_art", "rem128_has_art", "visual_has_dark_frame_artifact"),
        ("remediated_256_any_art", "rem256_has_art", "visual_has_dark_frame_artifact"),
        ("remediated_native_any_art", "rem_nat_has_art", "visual_has_dark_frame_artifact"),
    ]
    eval_rows: List[Dict[str, Any]] = []
    subsets = [
        ("dev_calibration", merged["calibration_role"] == "dev_calibration"),
        ("confirm_test_holdout", merged["calibration_role"] == "confirm_test_holdout"),
        ("internal_test_holdout", merged["calibration_role"] == "internal_test_holdout"),
        ("all_visual_audit_86", np.ones(len(merged), dtype=bool)),
    ]
    for sub_name, mask_s in subsets:
        sub = merged.loc[mask_s]
        for det_name, pred_col, gt_col in detectors:
            m = _binary_metrics(sub[gt_col].to_numpy(bool), sub[pred_col].to_numpy(bool))
            eval_rows.append({"subset": sub_name, "detector": det_name, "target": gt_col, **m})

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(reports_dir / "vignette_audit_evaluation.csv", index=False)
    merged.to_csv(reports_dir / "vignette_audit_per_image.csv", index=False)
    return eval_df, merged


def audit_historical_cache_vignettes(
    cache_dir: Path,
    reports_dir: Path,
    split_used_csv: Optional[Path] = ROOT_DEFAULT / "results" / "finetuned_128_d1d67463fe" / "split_used.csv",
    hist_split_csv: Optional[Path] = HIST_SPLIT_DEFAULT,
) -> pd.DataFrame:
    """Read-only reconciliation against historical cached uint8 arrays (`main_128_a9081b0f`, `confirm_128_4b1fd934`)."""
    main_splits: Optional[List[str]] = None
    if split_used_csv is not None and Path(split_used_csv).exists():
        main_splits = pd.read_csv(split_used_csv)["split"].astype(str).tolist()
    elif hist_split_csv is not None and Path(hist_split_csv).exists():
        sdf = pd.read_csv(hist_split_csv)
        ordered = pd.concat(
            [sdf[sdf["split"] == s].head(lim) for s, lim in (("train", 1400), ("validation", 300), ("test", 300))],
            ignore_index=True,
        )
        main_splits = ordered["split"].astype(str).tolist()

    rows: List[Dict[str, Any]] = []
    for sub_name in ("main_128_a9081b0f", "confirm_128_4b1fd934"):
        sdir = cache_dir / sub_name
        if not sdir.exists():
            continue
        photos = np.load(sdir / "photos.npy", mmap_mode="r")
        valids = np.load(sdir / "valid.npy", mmap_mode="r")
        masks = np.load(sdir / "masks.npy", mmap_mode="r")
        n = len(photos)
        if sub_name.startswith("main_") and main_splits is not None and len(main_splits) == n:
            splits = main_splits
        elif sub_name.startswith("confirm_"):
            splits = ["confirm"] * n
        else:
            splits = ["unknown"] * n
        for i in range(n):
            p = np.asarray(photos[i], dtype=np.uint8)
            v = np.asarray(valids[i], dtype=bool)
            m = np.asarray(masks[i], dtype=bool)
            leg = legacy_vignette_detector(p, v, threshold=15)
            vrim = valid_rim_vignette_detector(p, v, threshold=15)
            rem = detect_vignette(p, v)
            sp = splits[i]
            rows.append(
                {
                    "cache_name": sub_name,
                    "cache_split": sp,
                    "idx": int(i),
                    "legacy_has": bool(leg.any()),
                    "legacy_px": int(leg.sum()),
                    "vrim_has": bool(vrim.any()),
                    "vrim_px": int(vrim.sum()),
                    "rem_has": bool(rem.has_vignette),
                    "rem_px": int(rem.vignette_mask.sum()),
                    "otsu_legacy_dice": round(_dice_bool(otsu_segment_lesion(p, v, False), m), 6),
                    "otsu_rem_dice": round(_dice_bool(otsu_segment_lesion(p, v, True), m), 6),
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        summary = (
            df.groupby(["cache_name", "cache_split"], as_index=False)
            .agg(
                n=("idx", "count"),
                legacy_any=("legacy_has", "sum"),
                legacy_ge50=("legacy_px", lambda s: int((s >= 50).sum())),
                vrim_any=("vrim_has", "sum"),
                vrim_ge50=("vrim_px", lambda s: int((s >= 50).sum())),
                rem_any=("rem_has", "sum"),
                rem_ge50=("rem_px", lambda s: int((s >= 50).sum())),
                otsu_leg_dice_mean=("otsu_legacy_dice", "mean"),
                otsu_rem_dice_mean=("otsu_rem_dice", "mean"),
            )
        )
        summary.to_csv(reports_dir / "vignette_cache_reconciliation.csv", index=False)
        return summary
    return df


def render_comparison_review_sheet(
    data_dir: Path,
    manifest_df: pd.DataFrame,
    per_image_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Renders 128x128 side-by-side comparison tiles (Legacy vs Remediated vignette & Otsu) for key audit cases."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    idx_df = load_archive_index(data_dir)
    target_ids = [
        "ISIC_0015447",  # landscape valid_rim rescue + black bezel
        "ISIC_0013034",  # 4-corner octagonal bezel
        "ISIC_0000252",  # portrait circular aperture
        "ISIC_0000036",  # 1-px white frame sealing aperture
        "ISIC_0012223",  # tiny metallic bezel gray~16-28
        "ISIC_0014923",  # tiny bezel + left bar
        "ISIC_0014790",  # dark border-clipped melanoma (legacy catastrophic FP)
        "ISIC_0015372",  # warm dark border melanoma (legacy FP)
        "ISIC_0015062",  # top-mid dark border melanoma
        "ISIC_0014955",  # bottom zebra ruler
        "ISIC_0011224",  # BR diagonal ruler ticks
        "ISIC_0000160",  # top black scanner frame bar
    ]
    sub = idx_df[idx_df["image_id"].isin(target_ids)].copy()
    order = {k: i for i, k in enumerate(target_ids)}
    sub["ord"] = sub["image_id"].map(order)
    sub = sub.sort_values("ord")
    meta_map = per_image_df.set_index("image_id").to_dict("index")

    tile_s = 128
    pad = 8
    header_h = 34
    cols_per_row = 4  # [Original + GT], [Legacy Vig (red)], [Remediated Vig/Bar (cyan/amber)], [Otsu: Leg yellow vs Rem green]
    n_rows = len(sub)
    canvas_w = cols_per_row * tile_s + (cols_per_row + 1) * pad + 260
    canvas_h = header_h + n_rows * (tile_s + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    headers = ["Original + GT(lime)", "Legacy <=15 (red)", "Remediated Vig(cyan)/Bar(org)", "Otsu Leg(ylw) vs Rem(grn)"]
    for ci, htxt in enumerate(headers):
        draw.text((260 + pad + ci * (tile_s + pad), 10), htxt, fill=(230, 230, 240), font=font)

    zips: Dict[str, ZipFile] = {}
    try:
        for ri, (_, r) in enumerate(sub.iterrows()):
            pz_n, mz_n = r["photo_zip"], r["mask_zip"]
            if pz_n not in zips:
                zips[pz_n] = ZipFile(data_dir / pz_n, "r")
            if mz_n not in zips:
                zips[mz_n] = ZipFile(data_dir / mz_n, "r")
            with Image.open(io.BytesIO(zips[pz_n].read(r["photo_member"]))) as pim:
                rgb_nat = np.asarray(pim.convert("RGB"), dtype=np.uint8)
            mu8 = cv2.imdecode(np.frombuffer(zips[mz_n].read(r["mask_member"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            m_128, rgb_128, val_128, _ = preprocess_pair(rgb_nat, mu8 > 127, CANONICAL_PREPROCESS_METHOD, target_size=128)

            leg = legacy_vignette_detector(rgb_128, val_128)
            rem = detect_vignette(rgb_128, val_128)
            bar_only = rem.border_artifact_mask & ~rem.vignette_mask
            o_leg = otsu_segment_lesion(rgb_128, val_128, False)
            o_rem = otsu_segment_lesion(rgb_128, val_128, True)

            def _contour_overlay(base: np.ndarray, mask: np.ndarray, col: Tuple[int, int, int]) -> np.ndarray:
                out_im = base.copy()
                if mask.any():
                    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(out_im, cnts, -1, col, 1)
                return out_im

            def _tint(base: np.ndarray, mask: np.ndarray, col: Tuple[int, int, int], alpha: float = 0.6) -> np.ndarray:
                out_im = base.astype(np.float32)
                if mask.any():
                    out_im[mask] = (1.0 - alpha) * out_im[mask] + alpha * np.array(col, dtype=np.float32)
                return np.clip(out_im, 0, 255).astype(np.uint8)

            p0 = _contour_overlay(rgb_128, m_128, (80, 255, 100))
            p1 = _tint(rgb_128, leg, (255, 50, 50), 0.70)
            p2 = _tint(_tint(rgb_128, rem.vignette_mask, (0, 235, 255), 0.70), bar_only, (255, 175, 40), 0.70)
            p3 = _contour_overlay(_contour_overlay(rgb_128, o_leg, (255, 220, 40)), o_rem, (60, 255, 120))

            y_top = header_h + ri * (tile_s + pad)
            iid = r["image_id"]
            info = meta_map.get(iid, {})
            lbl_txt = (
                f"{iid}\n"
                f"[{info.get('visual_category', '')}]\n"
                f"role={info.get('calibration_role', '')[:12]}\n"
                f"GT_vig={info.get('visual_is_vignette')}\n"
                f"leg128={bool(leg.any())}({int(leg.sum())})\n"
                f"rem128={rem.has_vignette}({int(rem.vignette_mask.sum())})\n"
                f"OtsuDice { _dice_bool(o_leg, m_128):.2f}->{ _dice_bool(o_rem, m_128):.2f}"
            )
            draw.text((8, y_top + 6), lbl_txt, fill=(225, 225, 235), font=font)
            for ci, panel in enumerate([p0, p1, p2, p3]):
                canvas.paste(Image.fromarray(panel), (260 + pad + ci * (tile_s + pad), y_top))
    finally:
        for zf in zips.values():
            zf.close()

    canvas.save(out_png)
    return out_png


def generate_vignette_manifest(
    data_dir: Path = DATA_DEFAULT,
    split_v2_csv: Path = SPLIT_V2_DEFAULT,
    test_v2_manifest_csv: Path = TEST_V2_MANIFEST_DEFAULT,
    historical_split_csv: Optional[Path] = HIST_SPLIT_DEFAULT,
    metadata_root: Optional[Path] = METADATA_ROOT_DEFAULT,
    audit_csv: Path = AUDIT_SAMPLE_DEFAULT,
    reports_dir: Path = REPORTS_DIR_DEFAULT,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    workers: int = 4,
) -> Dict[str, Any]:
    """Runs full 2,750-image Stage 5 vignette comparison across native, 256x256, and 128x128."""
    t0 = time.perf_counter()
    reports_dir.mkdir(parents=True, exist_ok=True)
    hist_arg = historical_split_csv if (historical_split_csv is not None and Path(historical_split_csv).exists()) else None
    meta_arg = metadata_root if (metadata_root is not None and Path(metadata_root).exists()) else None
    idx_df = load_archive_index(data_dir, hist_arg, meta_arg)
    sp = pd.read_csv(split_v2_csv)
    sp_col = "id" if "id" in sp.columns else "image_id"
    sp = sp.rename(columns={sp_col: "image_id"})
    t2m = pd.read_csv(test_v2_manifest_csv)[["image_id", "in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean"]]
    merged = (
        idx_df.merge(sp[["image_id", "split"]].rename(columns={"split": "split_v2"}), on="image_id", how="left")
        .merge(t2m, on="image_id", how="left")
    )
    merged["split_v2"] = merged["split_v2"].fillna("")
    for col in ("in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean"):
        merged[col] = merged[col].fillna(False).astype(bool)

    records = merged.to_dict("records")
    by_zip: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["photo_zip"]), str(rec["mask_zip"]))
        by_zip.setdefault(key, []).append(rec)

    tasks: List[tuple] = []
    chunk_size = 15
    for key, recs in by_zip.items():
        for i in range(0, len(recs), chunk_size):
            tasks.append((str(data_dir), key, recs[i : i + chunk_size]))

    all_rows: List[Dict[str, Any]] = []
    done = 0
    next_p = 100
    if workers <= 1:
        for t in tasks:
            res = _worker_vignette_batch(t)
            all_rows.extend(res)
            done += len(res)
            if done >= next_p or done == len(records):
                print(f"[vignette-manifest] {done}/{len(records)} in {time.perf_counter() - t0:.1f}s", flush=True)
                while next_p <= done:
                    next_p += 100
    else:
        from concurrent.futures import FIRST_COMPLETED, wait

        with ProcessPoolExecutor(max_workers=workers) as ex:
            pending = iter(tasks)
            active: Dict[Any, int] = {}
            for _ in range(max(2, min(workers * 2, len(tasks)))):
                t = next(pending, None)
                if t is None:
                    break
                active[ex.submit(_worker_vignette_batch, t)] = 1
            while active:
                done_f, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
                for fut in done_f:
                    active.pop(fut)
                    res = fut.result()
                    all_rows.extend(res)
                    done += len(res)
                    if done >= next_p or done == len(records):
                        print(f"[vignette-manifest] {done}/{len(records)} in {time.perf_counter() - t0:.1f}s", flush=True)
                        while next_p <= done:
                            next_p += 100
                    t = next(pending, None)
                    if t is not None:
                        active[ex.submit(_worker_vignette_batch, t)] = 1

    manifest_df = pd.DataFrame(all_rows).sort_values(["source_archive", "image_id"]).reset_index(drop=True)
    manifest_csv = reports_dir / "vignette_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    eval_df, per_image_df = evaluate_visual_audit(manifest_df, audit_csv, reports_dir)
    cache_df = audit_historical_cache_vignettes(cache_dir, reports_dir)
    review_png = render_comparison_review_sheet(
        data_dir=data_dir,
        manifest_df=manifest_df,
        per_image_df=per_image_df,
        out_png=reports_dir / "review_sheets" / "stage5_vignette_comparison.png",
    )
    return {
        "manifest_csv": str(manifest_csv),
        "n_rows": int(len(manifest_df)),
        "eval_rows": int(len(eval_df)),
        "cache_rows": int(len(cache_df)),
        "review_png": str(review_png),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description="Run Stage 5 Phase 6 valid-region vignette detection audit.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--split-v2", type=Path, default=SPLIT_V2_DEFAULT)
    parser.add_argument("--test-v2-manifest", type=Path, default=TEST_V2_MANIFEST_DEFAULT)
    parser.add_argument("--historical-split", type=Path, default=HIST_SPLIT_DEFAULT)
    parser.add_argument("--metadata-root", type=Path, default=METADATA_ROOT_DEFAULT)
    parser.add_argument("--audit-csv", type=Path, default=AUDIT_SAMPLE_DEFAULT)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR_DEFAULT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR_DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    res = generate_vignette_manifest(
        data_dir=args.data_dir,
        split_v2_csv=args.split_v2,
        test_v2_manifest_csv=args.test_v2_manifest,
        historical_split_csv=args.historical_split,
        metadata_root=args.metadata_root,
        audit_csv=args.audit_csv,
        reports_dir=args.reports_dir,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
