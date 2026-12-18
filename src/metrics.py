"""Stage 6 Phase 9: Comprehensive Valid-Region Image, Segmentation, Boundary & Statistical Metrics.

Addresses all Phase 8/9 evaluation gaps identified in the baseline audit:
  * All pixel & image quality metrics (MAE, MSE, PSNR, SSIM, Dice, IoU, ROC-AUC, PR-AUC) are
    restricted strictly inside `valid_mask` (zero `~valid` padding dilution).
  * Boundary geometry uses Stage 4+5 `extract_border_aware_contours(..., method="retr_tree",
    intersection_mode="localized", border_buffer_px=1)` instead of single-contour `RETR_EXTERNAL`
    + `mode="wrap"`, preserving multi-component islands, interior holes, and open border-clipped arcs.
  * Signed curvature (`kappa > 0` convex outward tips, `kappa < 0` concave inward notches/holes)
    decomposes sharp error into `sharp_px`, `outward_tip_px`, and `inward_notch_px`.
  * Topology metrics (`n_components`, `n_holes`, `euler`, `topology_preserved`) and signed boundary
    displacement (`boundary_disp_median_px`) diagnose fragmentation & shrinkage/expansion halos.
  * Statistical aggregation enforces image-level pairing (averaging across seeds per image before
    hypothesis testing), reports Mean, SD, Median, IQR, 95% bootstrap CI, Wilcoxon p, Cohen dz,
    rank-biserial correlation, and Holm-Bonferroni correction, plus separate seed-level CIs.
  * LPIPS and KID interfaces explicitly report availability without downloading uncached weights or
    fabricating perceptual scores offline.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity

from src.border_handling import extract_border_aware_contours, infer_valid_box
from src.curvature import CANONICAL_CONTOUR_METHOD, compute_subpixel_sdf
from src.preprocessing import compute_mask_topology


HIGHER_IS_BETTER = frozenset(
    {
        "psnr",
        "ssim",
        "bf1_1",
        "bf1_2",
        "bf1_3",
        "dice",
        "iou",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "roc_auc",
        "pr_auc",
        "topology_preserved",
    }
)

# Frozen Stage 4 reference defaults (smooth <= 50th pct, sharp >= 85th pct on 128x128 retr_tree)
DEFAULT_ANGLE_LOW = 0.085
DEFAULT_ANGLE_HIGH = 0.240
DEFAULT_KAPPA_HIGH = 0.145


def _ensure_valid(shape_hw: Tuple[int, int], valid_mask: Optional[np.ndarray]) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if valid_mask is None:
        return np.ones((h, w), dtype=bool)
    v = np.asarray(valid_mask, dtype=bool)
    if v.shape != (h, w):
        raise ValueError(f"valid_mask shape {v.shape} != expected {(h, w)}")
    return v


def check_perceptual_metrics_availability() -> Dict[str, Dict[str, Any]]:
    """Checks offline/runtime availability of LPIPS and KID InceptionV3 weights without network calls."""
    out: Dict[str, Dict[str, Any]] = {}
    hub_dir = Path(os.path.expanduser("~/.cache/torch/hub/checkpoints"))
    has_lpips = importlib.util.find_spec("lpips") is not None
    if has_lpips:
        has_alex = hub_dir.exists() and any("alex" in p.name.lower() for p in hub_dir.glob("*"))
        out["lpips"] = {
            "installed": True,
            "weights_cached": bool(has_alex),
            "status": "available" if has_alex else "requires_weights_download",
        }
    else:
        out["lpips"] = {
            "installed": False,
            "weights_cached": False,
            "status": "unavailable_not_installed",
        }

    has_tv = importlib.util.find_spec("torchvision") is not None
    if has_tv:
        has_inc = hub_dir.exists() and any("inception" in p.name.lower() for p in hub_dir.glob("*"))
        out["kid"] = {
            "installed": True,
            "weights_cached": bool(has_inc),
            "status": "available" if has_inc else "requires_weights_download",
        }
    else:
        out["kid"] = {
            "installed": False,
            "weights_cached": False,
            "status": "unavailable_not_installed",
        }
    return out


def compute_image_quality_metrics(
    real_rgb: np.ndarray,
    fake_rgb: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes MAE, MSE, PSNR, and SSIM strictly over valid non-padded pixels."""
    real_arr = np.asarray(real_rgb, dtype=np.float64)
    fake_arr = np.asarray(fake_rgb, dtype=np.float64)
    if real_arr.shape != fake_arr.shape or real_arr.ndim != 3 or real_arr.shape[2] != 3:
        raise ValueError(f"Expected identical HxWx3 images, got {real_arr.shape} vs {fake_arr.shape}")

    valid = _ensure_valid(real_arr.shape[:2], valid_mask)
    if not np.any(valid):
        return {"mae": np.nan, "mse": np.nan, "psnr": np.nan, "ssim": np.nan}

    diff = real_arr[valid] - fake_arr[valid]
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-10)))

    y0, y1, x0, x1 = infer_valid_box(valid)
    crop_a = real_arr[y0:y1, x0:x1]
    crop_b = fake_arr[y0:y1, x0:x1]
    crop_v = valid[y0:y1, x0:x1]
    min_dim = min(crop_a.shape[0], crop_a.shape[1])
    if min_dim < 3:
        ssim_val = np.nan
    else:
        win = 7 if min_dim >= 7 else (min_dim if min_dim % 2 == 1 else min_dim - 1)
        _, ssim_map = structural_similarity(
            crop_a,
            crop_b,
            win_size=win,
            channel_axis=2,
            data_range=255.0,
            full=True,
        )
        ssim_val = float(ssim_map[crop_v].mean()) if crop_v.any() else np.nan

    return {
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim_val,
    }


def compute_border_luma_profile(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measures luminance gradient across GT lesion boundary (`outer rim - far skin`) for halo auditing."""
    valid = _ensure_valid(image_rgb.shape[:2], valid_mask)
    if roi_mask is not None:
        valid = valid & np.asarray(roi_mask, dtype=bool)
    m = (np.asarray(gt_mask) > 0) & valid
    bg = (~m) & valid
    if not m.any() or not bg.any():
        return {
            "inner_rim_luma": np.nan,
            "outer_rim_luma": np.nan,
            "far_skin_luma": np.nan,
            "halo_excess_luma": np.nan,
            "boundary_contrast_luma": np.nan,
        }

    gray = (
        0.299 * image_rgb[..., 0].astype(np.float64)
        + 0.587 * image_rgb[..., 1].astype(np.float64)
        + 0.114 * image_rgb[..., 2].astype(np.float64)
    )
    d_out = distance_transform_edt(~m)  # distance outside lesion (0 on mask, >0 in bg)
    d_in = distance_transform_edt(m)    # distance inside lesion

    inner_rim = m & (d_in > 0.0) & (d_in <= 2.5)
    outer_rim = bg & (d_out > 0.0) & (d_out <= 3.0)
    far_skin = bg & (d_out > 6.0)

    inner_luma = float(gray[inner_rim].mean()) if inner_rim.any() else np.nan
    outer_luma = float(gray[outer_rim].mean()) if outer_rim.any() else np.nan
    far_luma = float(gray[far_skin].mean()) if far_skin.any() else np.nan
    halo_excess = float(outer_luma - far_luma) if (np.isfinite(outer_luma) and np.isfinite(far_luma)) else np.nan
    contrast = float(outer_luma - inner_luma) if (np.isfinite(outer_luma) and np.isfinite(inner_luma)) else np.nan
    return {
        "inner_rim_luma": inner_luma,
        "outer_rim_luma": outer_luma,
        "far_skin_luma": far_luma,
        "halo_excess_luma": halo_excess,
        "boundary_contrast_luma": contrast,
    }


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U / Wilcoxon rank statistic."""
    yt = np.asarray(y_true, dtype=bool)
    n_pos = int(yt.sum())
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = stats.rankdata(np.asarray(y_score, dtype=np.float64), method="average")
    return float((ranks[yt].sum() - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg))


def _average_precision_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-function average precision matching scikit-learn average_precision_score."""
    yt = np.asarray(y_true, dtype=bool)
    total_pos = int(yt.sum())
    if total_pos == 0 or total_pos == len(yt):
        return np.nan
    sc = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-sc, kind="mergesort")
    y_sorted = yt[order].astype(np.float64)
    sc_sorted = sc[order]
    distinct = np.where(np.diff(sc_sorted) != 0.0)[0]
    thr_idx = np.r_[distinct, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1.0 + thr_idx) - tps
    recalls = tps / float(total_pos)
    precisions = tps / np.maximum(tps + fps, 1.0)
    rec_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - rec_prev) * precisions))


def compute_segmentation_metrics(
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    pred_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Computes pixel classification & overlap metrics strictly inside `valid_mask`."""
    t_full = np.asarray(target_mask) > 0
    p_full = np.asarray(pred_mask) > 0
    if t_full.shape != p_full.shape:
        raise ValueError(f"Mask shape mismatch: {t_full.shape} vs {p_full.shape}")
    valid = _ensure_valid(t_full.shape, valid_mask)

    t = t_full[valid]
    p = p_full[valid]
    if len(t) == 0:
        return {
            "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "accuracy": np.nan, "precision": np.nan, "recall": np.nan,
            "specificity": np.nan, "dice": np.nan, "f1": np.nan,
            "iou": np.nan, "roc_auc": np.nan, "pr_auc": np.nan,
        }

    tp = int((t & p).sum())
    fp = int((~t & p).sum())
    fn = int((t & ~p).sum())
    tn = int((~t & ~p).sum())
    total = tp + fp + fn + tn

    accuracy = (tp + tn) / float(max(total, 1))
    precision = (tp / float(tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = (tp / float(tp + fn)) if (tp + fn) > 0 else 1.0
    specificity = (tn / float(tn + fp)) if (tn + fp) > 0 else 1.0
    dice = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    iou = (tp / float(tp + fp + fn)) if (tp + fp + fn) > 0 else 1.0

    roc_auc = np.nan
    pr_auc = np.nan
    if pred_prob is not None:
        prob_arr = np.asarray(pred_prob, dtype=np.float64)
        if prob_arr.shape != t_full.shape:
            raise ValueError(f"pred_prob shape {prob_arr.shape} != {t_full.shape}")
        probs = prob_arr[valid]
        if np.all(np.isfinite(probs)) and 0 < int(t.sum()) < len(t):
            roc_auc = _roc_auc_exact(t, probs)
            pr_auc = _average_precision_exact(t, probs)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "dice": float(dice),
        "f1": float(dice),
        "iou": float(iou),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def compute_boundary_geometry_metrics(
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    method: str = CANONICAL_CONTOUR_METHOD,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 1,
    intersection_mode: str = "localized",
    angle_low: float = DEFAULT_ANGLE_LOW,
    angle_high: float = DEFAULT_ANGLE_HIGH,
    kappa_high: float = DEFAULT_KAPPA_HIGH,
) -> Dict[str, Any]:
    """Computes hierarchical, border-aware boundary geometry, notch/tip & topology metrics."""
    t_full = np.asarray(target_mask) > 0
    p_full = np.asarray(pred_mask) > 0
    if t_full.shape != p_full.shape:
        raise ValueError(f"Mask shape mismatch: {t_full.shape} vs {p_full.shape}")
    valid = _ensure_valid(t_full.shape, valid_mask)
    t_val = t_full & valid
    p_val = p_full & valid

    gt_topo = compute_mask_topology(t_val)
    pred_topo = compute_mask_topology(p_val)
    gt_n_comp = int(gt_topo["cc_8"])
    pred_n_comp = int(pred_topo["cc_8"])
    gt_n_holes = int(gt_topo["holes_4"])
    pred_n_holes = int(pred_topo["holes_4"])
    gt_euler = int(gt_topo["euler_char"])
    pred_euler = int(pred_topo["euler_char"])

    c_gt = extract_border_aware_contours(
        t_val,
        valid_mask=valid,
        method=method,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        intersection_mode=intersection_mode,
    )
    c_pred = extract_border_aware_contours(
        p_val,
        valid_mask=valid,
        method=method,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        intersection_mode=intersection_mode,
    )

    pts_a = c_gt.all_points_xy
    pts_b = c_pred.all_points_xy
    kap_a = c_gt.all_signed_curvature
    kap_b = c_pred.all_signed_curvature
    ang_a = c_gt.all_turning_angle

    sharp_mask = (np.abs(kap_a) >= kappa_high) | (ang_a >= angle_high) if len(ang_a) > 0 else np.zeros((0,), dtype=bool)
    tip_mask = (kap_a >= kappa_high) if len(kap_a) > 0 else np.zeros((0,), dtype=bool)
    notch_mask = (kap_a <= -kappa_high) if len(kap_a) > 0 else np.zeros((0,), dtype=bool)
    smooth_mask = ((ang_a <= angle_low) & (~sharp_mask)) if len(ang_a) > 0 else np.zeros((0,), dtype=bool)

    base: Dict[str, Any] = {
        "gt_n_components": gt_n_comp,
        "pred_n_components": pred_n_comp,
        "n_comp_diff": pred_n_comp - gt_n_comp,
        "gt_n_holes": gt_n_holes,
        "pred_n_holes": pred_n_holes,
        "n_hole_diff": pred_n_holes - gt_n_holes,
        "gt_euler": gt_euler,
        "pred_euler": pred_euler,
        "euler_diff": pred_euler - gt_euler,
        "topology_preserved": float(pred_n_comp == gt_n_comp and pred_n_holes == gt_n_holes),
        "gt_open_arcs": int(c_gt.n_open_arcs),
        "pred_open_arcs": int(c_pred.n_open_arcs),
        "n_gt_contour_pts": int(len(pts_a)),
        "n_pred_contour_pts": int(len(pts_b)),
        "n_sharp": int(sharp_mask.sum()),
        "n_tips": int(tip_mask.sum()),
        "n_notches": int(notch_mask.sum()),
        "n_smooth": int(smooth_mask.sum()),
    }

    nan_geom = {
        "sharp_px": np.nan,
        "outward_tip_px": np.nan,
        "inward_notch_px": np.nan,
        "smooth_px": np.nan,
        "smooth_reverse_px": np.nan,
        "assd_px": np.nan,
        "hd95_px": np.nan,
        "hd_px": np.nan,
        "boundary_disp_mean_px": np.nan,
        "boundary_disp_median_px": np.nan,
        "bf1_1": 0.0,
        "bf1_2": 0.0,
        "bf1_3": 0.0,
        "curv_err": np.nan,
        "signed_curv_err": np.nan,
        "curv_w1_dist": np.nan,
        "failed_contour": True,
    }

    if len(pts_a) == 0 or len(pts_b) == 0:
        base.update(nan_geom)
        return base

    tree_b = cKDTree(pts_b)
    tree_a = cKDTree(pts_a)
    fwd, nn_b = tree_b.query(pts_a, workers=1)
    rev, nn_a = tree_a.query(pts_b, workers=1)
    both = np.r_[fwd, rev]

    def _safe_mean(arr: np.ndarray) -> float:
        return float(arr.mean()) if len(arr) > 0 else np.nan

    # Signed radial boundary displacement via GT subpixel SDF (+ inside GT / shrinkage, - outside GT / halo)
    gt_sdf = compute_subpixel_sdf(t_val, valid)
    rc_b = np.column_stack([pts_b[:, 1], pts_b[:, 0]]).T
    signed_disp = map_coordinates(gt_sdf, rc_b, order=1, mode="nearest")

    # Sharp curvature alignment: fallback to top 15% |kappa_a| if fixed threshold yields none on smooth lesion
    eval_curv_mask = sharp_mask
    if not np.any(eval_curv_mask) and len(kap_a) > 0:
        eval_curv_mask = np.abs(kap_a) >= float(np.quantile(np.abs(kap_a), 0.85))
    curv_err = float(np.mean(np.abs(np.abs(kap_a[eval_curv_mask]) - np.abs(kap_b[nn_b[eval_curv_mask]])))) if np.any(eval_curv_mask) else np.nan
    signed_curv_err = float(np.mean(np.abs(kap_a[eval_curv_mask] - kap_b[nn_b[eval_curv_mask]]))) if np.any(eval_curv_mask) else np.nan
    curv_w1 = float(stats.wasserstein_distance(np.abs(kap_a), np.abs(kap_b))) if (len(kap_a) > 0 and len(kap_b) > 0) else np.nan

    bf1 = {}
    for tol in (1, 2, 3):
        p_tol = float((rev <= float(tol)).mean())
        r_tol = float((fwd <= float(tol)).mean())
        bf1[f"bf1_{tol}"] = float(2.0 * p_tol * r_tol / (p_tol + r_tol)) if (p_tol + r_tol) > 0.0 else 0.0

    base.update(
        {
            "sharp_px": _safe_mean(fwd[sharp_mask]),
            "outward_tip_px": _safe_mean(fwd[tip_mask]),
            "inward_notch_px": _safe_mean(fwd[notch_mask]),
            "smooth_px": _safe_mean(fwd[smooth_mask]),
            "smooth_reverse_px": _safe_mean(rev[smooth_mask[nn_a]]),
            "assd_px": float(0.5 * (fwd.mean() + rev.mean())),
            "hd95_px": float(np.quantile(both, 0.95)),
            "hd_px": float(both.max()),
            "boundary_disp_mean_px": float(signed_disp.mean()),
            "boundary_disp_median_px": float(np.median(signed_disp)),
            **bf1,
            "curv_err": curv_err,
            "signed_curv_err": signed_curv_err,
            "curv_w1_dist": curv_w1,
            "failed_contour": False,
        }
    )
    return base


def evaluate_prediction_pair(
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    pred_prob: Optional[np.ndarray] = None,
    real_rgb: Optional[np.ndarray] = None,
    fake_rgb: Optional[np.ndarray] = None,
    **geom_kwargs: Any,
) -> Dict[str, Any]:
    """Unified per-image evaluator combining segmentation, boundary geometry, and image quality."""
    out: Dict[str, Any] = {}
    out.update(compute_segmentation_metrics(target_mask, pred_mask, valid_mask=valid_mask, pred_prob=pred_prob))
    out.update(compute_boundary_geometry_metrics(target_mask, pred_mask, valid_mask=valid_mask, **geom_kwargs))
    if real_rgb is not None and fake_rgb is not None:
        out.update(compute_image_quality_metrics(real_rgb, fake_rgb, valid_mask=valid_mask))
    if fake_rgb is not None:
        out.update(compute_border_luma_profile(fake_rgb, target_mask, valid_mask=valid_mask))
    elif real_rgb is not None:
        out.update(compute_border_luma_profile(real_rgb, target_mask, valid_mask=valid_mask))
    return out


# ---------------------------------------------------------------------------
# Statistical Aggregation & Paired Hypothesis Testing
# ---------------------------------------------------------------------------

def kde_mode(values: np.ndarray, default: float = np.nan) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return default
    if np.std(vals) < 1e-8 or len(vals) < 5:
        return float(np.median(vals))
    try:
        kde = stats.gaussian_kde(vals)
        grid = np.linspace(vals.min(), vals.max(), 256)
        return float(grid[int(np.argmax(kde(grid)))])
    except Exception:
        counts, edges = np.histogram(vals, bins=min(25, len(vals)))
        idx = int(np.argmax(counts))
        return float(0.5 * (edges[idx] + edges[idx + 1]))


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Computes Holm-Bonferroni step-down family-wise adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return p.copy()
    valid_idx = np.where(np.isfinite(p))[0]
    out = p.copy()
    if len(valid_idx) == 0:
        return out
    pv = p[valid_idx]
    order = np.argsort(pv)
    adjusted = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order])
    res_v = np.empty_like(pv)
    res_v[order] = np.minimum(adjusted, 1.0)
    out[valid_idx] = res_v
    return out


def aggregate_distribution_stats(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    image_id_col: str = "id",
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Aggregates per-image distributions cleanly (averaging seeds per image first so unit=image)."""
    if len(df) == 0:
        return pd.DataFrame()
    unit_cols = list(group_cols) + [image_id_col]
    # Average seeds per image first when multiple seeds share the same group
    num_cols = [c for c in metric_cols if c in df.columns]
    per_img = df.groupby(unit_cols, as_index=False, dropna=False)[num_cols].mean(numeric_only=True)

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for key, grp in per_img.groupby(list(group_cols), dropna=False):
        key_tup = key if isinstance(key, tuple) else (key,)
        base = {col: val for col, val in zip(group_cols, key_tup)}
        for m in num_cols:
            raw = grp[m].to_numpy(dtype=float)
            vals = raw[np.isfinite(raw)]
            n_val = int(len(vals))
            n_miss = int(len(raw) - n_val)
            if n_val == 0:
                rows.append(
                    {
                        **base,
                        "metric": m,
                        "n_images": n_val,
                        "n_missing": n_miss,
                        "mean": np.nan,
                        "std": np.nan,
                        "median": np.nan,
                        "q25": np.nan,
                        "q75": np.nan,
                        "iqr": np.nan,
                        "mode": np.nan,
                        "ci95_low": np.nan,
                        "ci95_high": np.nan,
                    }
                )
                continue
            q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
            if n_val >= 2 and n_boot > 0:
                idx = rng.integers(0, n_val, size=(n_boot, n_val))
                b_means = vals[idx].mean(axis=1)
                ci_lo, ci_hi = np.quantile(b_means, [0.025, 0.975])
            else:
                ci_lo, ci_hi = float(vals[0]), float(vals[0])
            rows.append(
                {
                    **base,
                    "metric": m,
                    "n_images": n_val,
                    "n_missing": n_miss,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if n_val > 1 else 0.0,
                    "median": float(med),
                    "q25": float(q25),
                    "q75": float(q75),
                    "iqr": float(q75 - q25),
                    "mode": kde_mode(vals),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                }
            )
    return pd.DataFrame(rows)


def paired_model_comparison(
    df: pd.DataFrame,
    comparisons: Sequence[Tuple[str, str]],
    metrics: Sequence[str],
    model_col: str = "model",
    image_id_col: str = "id",
    seed_col: str = "seed",
    primary_spec: Optional[Tuple[str, str, str]] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Runs image-unit & seed-level paired comparison with bootstrap 95% CI, Wilcoxon, dz, and Holm-p."""
    if len(df) == 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    for metric in metrics:
        if metric not in df.columns:
            continue
        has_seed = seed_col in df.columns
        idx_cols = [image_id_col, seed_col] if has_seed else [image_id_col]
        wide = df.pivot_table(index=idx_cols, columns=model_col, values=metric, aggfunc="mean")
        for new_m, ref_m in comparisons:
            if new_m not in wide.columns or ref_m not in wide.columns:
                continue
            both = wide[[new_m, ref_m]].dropna()
            if both.empty:
                continue
            # Image is the primary experimental unit: average across matched seeds per image first
            per_img = both.groupby(level=0).mean() if has_seed else both
            v_new = per_img[new_m].to_numpy(dtype=float)
            v_ref = per_img[ref_m].to_numpy(dtype=float)
            d = v_new - v_ref
            n_img = len(d)
            if n_img >= 2:
                boot = d[rng.integers(0, n_img, size=(n_boot, n_img))].mean(axis=1)
                lo95, hi95 = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
            else:
                lo95, hi95 = float(d[0]), float(d[0])

            nonzero = d[d != 0.0]
            if len(nonzero) >= 1:
                p_val = float(stats.wilcoxon(nonzero).pvalue)
                ranks = stats.rankdata(np.abs(nonzero))
                rb = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
            else:
                p_val, rb = 1.0, 0.0

            sd_d = float(d.std(ddof=1)) if n_img > 1 else 0.0
            cohen_dz = float(d.mean() / sd_d) if sd_d > 0.0 else 0.0
            better = (d > 0.0) if metric in HIGHER_IS_BETTER else (d < 0.0)

            # Separate seed-level summary across matched seeds
            seed_t_lo = np.nan
            seed_t_hi = np.nan
            n_seeds = 1
            seed_sd = np.nan
            if has_seed:
                per_seed = (both[new_m] - both[ref_m]).groupby(level=1).mean()
                n_seeds = int(len(per_seed))
                if n_seeds >= 2:
                    s_arr = per_seed.to_numpy(dtype=float)
                    seed_sd = float(s_arr.std(ddof=1))
                    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))
                    half = t_crit * seed_sd / np.sqrt(n_seeds)
                    seed_t_lo = float(s_arr.mean() - half)
                    seed_t_hi = float(s_arr.mean() + half)

            is_primary = bool(primary_spec is not None and (new_m, ref_m, metric) == primary_spec)
            rows.append(
                {
                    "primary": is_primary,
                    "new": new_m,
                    "ref": ref_m,
                    "metric": metric,
                    "n_images": int(n_img),
                    "n_seeds": int(n_seeds),
                    "mean_new": float(v_new.mean()),
                    "mean_ref": float(v_ref.mean()),
                    "median_delta": float(np.median(d)),
                    "delta": float(d.mean()),
                    "lower95": lo95,
                    "upper95": hi95,
                    "wilcoxon_p": p_val,
                    "cohen_dz": cohen_dz,
                    "rank_biserial": rb,
                    "pct_images_better": 100.0 * float(better.mean()),
                    "seed_delta_sd": seed_sd,
                    "seed_t_ci95_lo": seed_t_lo,
                    "seed_t_ci95_hi": seed_t_hi,
                }
            )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df
    out_df["holm_p"] = out_df["wilcoxon_p"]
    sec_mask = ~out_df["primary"]
    if bool(sec_mask.any()):
        out_df.loc[sec_mask, "holm_p"] = holm_bonferroni(out_df.loc[sec_mask, "wilcoxon_p"].to_numpy())
    return out_df
