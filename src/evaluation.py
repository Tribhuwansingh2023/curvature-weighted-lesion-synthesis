"""Stage 6 (Phases 8-12): Detector/Critic Bias Audit, Clean Confirmation Re-Evaluation,
Stratified Subgroup Analysis, Qualitative Figures, and Blinded Human Study Package Export.

All historical assets (caches, checkpoints, generated PNGs, and legacy CSVs) are strictly
read-only inputs; every new table, manifest, figure, and report is written cleanly under
`reports/C311_REMEDIATION_V1/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import stats
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import torch

from src.border_handling import extract_border_aware_contours, infer_valid_box
from src.curvature import CANONICAL_CONTOUR_METHOD, compute_subpixel_sdf
from src.human_eval import export_blinded_study_package
from src.metrics import (
    DEFAULT_ANGLE_HIGH,
    DEFAULT_ANGLE_LOW,
    DEFAULT_KAPPA_HIGH,
    aggregate_distribution_stats,
    check_perceptual_metrics_availability,
    compute_border_luma_profile,
    compute_image_quality_metrics,
    compute_segmentation_metrics,
    paired_model_comparison,
)
from src.preprocessing import compute_mask_topology
from src.vignette import otsu_segment_lesion


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = DEFAULT_PROJECT_ROOT / "data"
DEFAULT_CACHE_MAIN = DEFAULT_DATA_DIR / "cache" / "main_128_a9081b0f"
DEFAULT_CACHE_CONF = DEFAULT_DATA_DIR / "cache" / "confirm_128_4b1fd934"
DEFAULT_CKPT_DIR = DEFAULT_PROJECT_ROOT / "checkpoints" / "finetuned_128_d1d67463fe"
DEFAULT_RESULTS_DIR = DEFAULT_PROJECT_ROOT / "results" / "finetuned_128_d1d67463fe"
DEFAULT_REPORTS_DIR = DEFAULT_PROJECT_ROOT / "reports" / "C311_REMEDIATION_V1"
DEFAULT_STAGE6_DIR = DEFAULT_REPORTS_DIR / "stage6_eval"

ALL_MODELS: Tuple[str, ...] = ("A", "B", "C", "S", "D", "G", "H")
SEEDS: Tuple[int, ...] = (42, 43)

COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("D", "B"),
    ("H", "B"),
    ("H", "G"),
    ("H", "D"),
    ("D", "S"),
    ("S", "B"),
    ("C", "B"),
    ("B", "A"),
    ("G", "B"),
)

PAIRED_METRICS: Tuple[str, ...] = (
    "sharp_px",
    "outward_tip_px",
    "inward_notch_px",
    "smooth_px",
    "smooth_reverse_px",
    "assd_px",
    "hd95_px",
    "hd_px",
    "boundary_disp_median_px",
    "bf1_1",
    "bf1_2",
    "bf1_3",
    "curv_err",
    "curv_w1_dist",
    "topology_preserved",
    "dice",
    "iou",
    "f1",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "roc_auc",
    "pr_auc",
    "mae",
    "mse",
    "psnr",
    "ssim",
    "halo_excess_luma",
    "boundary_contrast_luma",
)

SUBGROUP_PAIRED_METRICS: Tuple[str, ...] = (
    "sharp_px",
    "outward_tip_px",
    "inward_notch_px",
    "smooth_px",
    "smooth_reverse_px",
    "assd_px",
    "hd95_px",
    "bf1_1",
    "dice",
    "iou",
    "roc_auc",
    "pr_auc",
    "topology_preserved",
    "psnr",
    "ssim",
    "halo_excess_luma",
)

SUBGROUP_COLS: Tuple[str, ...] = (
    "all_cohort",
    "clean_core",
    "border_clipped",
    "border_clipped_nat",
    "tiny_lesion",
    "full_frame",
    "vignetted",
    "blurry",
    "multi_component",
    "holes_or_thin",
)

COHORT_DEFS: Tuple[Tuple[str, str], ...] = (
    ("confirm_n600", "in_confirm_n600"),
    ("confirm_hist_n581", "in_confirm_hist_n581"),
    ("confirm_hist_n580", "in_confirm_hist_n580"),
    ("confirm_clean_n573", "in_confirm_clean"),
)


# ---------------------------------------------------------------------------
# Historical UNet Segmenter Definition (Lazy Torch Import for Fast Workers)
# ---------------------------------------------------------------------------

def conv_block(cin: int, cout: int, stride: int = 1) -> Any:
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


def build_unet(cin: int = 3, cout: int = 1, width: int = 32) -> Any:
    """Constructs exact UNet segmenter architecture matching FineTuned.ipynb Cell 16."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class UNet(nn.Module):
        def __init__(self, c_in: int = 3, c_out: int = 1, w_base: int = 32) -> None:
            super().__init__()
            w = int(w_base)
            self.start = conv_block(c_in, w)
            self.down = nn.ModuleList([conv_block(w * k, w * k * 2, 2) for k in (1, 2, 4, 8)])
            self.up = nn.ModuleList([conv_block(w * k * 3, w * k) for k in (8, 4, 2, 1)])
            self.head = nn.Conv2d(w, c_out, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.start(x)
            skips = []
            for layer in self.down:
                skips.append(x)
                x = layer(x)
            for layer, skip in zip(self.up, reversed(skips)):
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = layer(torch.cat([x, skip], dim=1))
            return self.head(x)

    return UNet(cin, cout, width)


def select_eval_device(prefer_cuda: bool = True) -> "torch.device":
    import torch

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_segmenter(ckpt_path: Path, width: int, device: "torch.device") -> Any:
    """Loads a saved segmenter checkpoint read-only (`weights_only=True`)."""
    import torch

    model = build_unet(3, 1, width=width)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval().requires_grad_(False)
    return model


def infer_segmenter_probs(
    model: Any,
    images_u8: np.ndarray,
    valid_masks: np.ndarray,
    batch_size: int = 64,
    device: Optional["torch.device"] = None,
) -> np.ndarray:
    """Runs normalized `[-1, 1]` inference returning sigmoid probability maps masked to `valid_masks`."""
    import torch

    dev = device if device is not None else next(model.parameters()).device
    n, h, w, _ = images_u8.shape
    probs = np.zeros((n, h, w), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            x = torch.from_numpy(np.ascontiguousarray(images_u8[s:e])).permute(0, 3, 1, 2).to(dev).float() / 127.5 - 1.0
            p = torch.sigmoid(model(x))[:, 0].detach().cpu().numpy()
            p[~(valid_masks[s:e] > 0)] = 0.0
            probs[s:e] = p.astype(np.float32)
    return probs


def predict_otsu_masks(
    images_u8: np.ndarray,
    valid_masks: np.ndarray,
    use_remediated: bool = True,
) -> np.ndarray:
    """Runs Otsu threshold segmentation across `(N, H, W, 3)` images inside `valid_masks`."""
    n, h, w, _ = images_u8.shape
    out = np.zeros((n, h, w), dtype=bool)
    for i in range(n):
        out[i] = otsu_segment_lesion(images_u8[i], valid_masks[i], use_remediated=use_remediated)
    return out


# ---------------------------------------------------------------------------
# Fast Precomputed-GT Pair Evaluator (Exact Parity with src.metrics)
# ---------------------------------------------------------------------------

def precompute_gt_cache(
    target_masks: np.ndarray,
    valid_masks: np.ndarray,
    method: str = CANONICAL_CONTOUR_METHOD,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 1,
    intersection_mode: str = "localized",
    angle_low: float = DEFAULT_ANGLE_LOW,
    angle_high: float = DEFAULT_ANGLE_HIGH,
    kappa_high: float = DEFAULT_KAPPA_HIGH,
) -> List[Dict[str, Any]]:
    """Precomputes GT contours, SDF, topology, and EDT distance fields once per image_id."""
    cache: List[Dict[str, Any]] = []
    for t_raw, v_raw in zip(target_masks, valid_masks):
        valid = np.asarray(v_raw, dtype=bool)
        t_val = (np.asarray(t_raw) > 0) & valid
        gt_topo = compute_mask_topology(t_val)
        c_gt = extract_border_aware_contours(
            t_val,
            valid_mask=valid,
            method=method,
            sigma=sigma,
            spacing=spacing,
            border_buffer_px=border_buffer_px,
            intersection_mode=intersection_mode,
        )
        pts_a = c_gt.all_points_xy
        kap_a = c_gt.all_signed_curvature
        ang_a = c_gt.all_turning_angle

        sharp_mask = (np.abs(kap_a) >= kappa_high) | (ang_a >= angle_high) if len(ang_a) > 0 else np.zeros((0,), dtype=bool)
        tip_mask = (kap_a >= kappa_high) if len(kap_a) > 0 else np.zeros((0,), dtype=bool)
        notch_mask = (kap_a <= -kappa_high) if len(kap_a) > 0 else np.zeros((0,), dtype=bool)
        smooth_mask = ((ang_a <= angle_low) & (~sharp_mask)) if len(ang_a) > 0 else np.zeros((0,), dtype=bool)
        eval_curv_mask = sharp_mask
        if not np.any(eval_curv_mask) and len(kap_a) > 0:
            eval_curv_mask = np.abs(kap_a) >= float(np.quantile(np.abs(kap_a), 0.85))

        gt_sdf = compute_subpixel_sdf(t_val, valid) if len(pts_a) > 0 else None
        d_in = distance_transform_edt(t_val)
        d_out = distance_transform_edt((~t_val) & valid)
        d_signed = (d_out - d_in).astype(np.float32)  # <0 inside mask, >0 outside in bg

        cache.append(
            {
                "t_val": t_val,
                "valid": valid,
                "gt_n_comp": int(gt_topo["cc_8"]),
                "gt_n_holes": int(gt_topo["holes_4"]),
                "gt_euler": int(gt_topo["euler_char"]),
                "gt_open_arcs": int(c_gt.n_open_arcs),
                "pts_a": pts_a,
                "kap_a": kap_a,
                "sharp_mask": sharp_mask,
                "tip_mask": tip_mask,
                "notch_mask": notch_mask,
                "smooth_mask": smooth_mask,
                "eval_curv_mask": eval_curv_mask,
                "gt_sdf": gt_sdf,
                "d_signed": d_signed,
            }
        )
    return cache


def evaluate_geometry_with_cached_gt(
    gt_entry: Dict[str, Any],
    pred_mask: np.ndarray,
    method: str = CANONICAL_CONTOUR_METHOD,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 1,
    intersection_mode: str = "localized",
) -> Dict[str, Any]:
    """Computes `compute_boundary_geometry_metrics`-identical outputs using precomputed GT cache."""
    valid = gt_entry["valid"]
    p_val = (np.asarray(pred_mask) > 0) & valid
    pred_topo = compute_mask_topology(p_val)
    gt_n_comp = gt_entry["gt_n_comp"]
    gt_n_holes = gt_entry["gt_n_holes"]
    gt_euler = gt_entry["gt_euler"]
    pred_n_comp = int(pred_topo["cc_8"])
    pred_n_holes = int(pred_topo["holes_4"])
    pred_euler = int(pred_topo["euler_char"])

    c_pred = extract_border_aware_contours(
        p_val,
        valid_mask=valid,
        method=method,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        intersection_mode=intersection_mode,
    )
    pts_a = gt_entry["pts_a"]
    pts_b = c_pred.all_points_xy
    kap_a = gt_entry["kap_a"]
    kap_b = c_pred.all_signed_curvature
    sharp_mask = gt_entry["sharp_mask"]
    tip_mask = gt_entry["tip_mask"]
    notch_mask = gt_entry["notch_mask"]
    smooth_mask = gt_entry["smooth_mask"]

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
        "gt_open_arcs": gt_entry["gt_open_arcs"],
        "pred_open_arcs": int(c_pred.n_open_arcs),
        "n_gt_contour_pts": int(len(pts_a)),
        "n_pred_contour_pts": int(len(pts_b)),
        "n_sharp": int(sharp_mask.sum()),
        "n_tips": int(tip_mask.sum()),
        "n_notches": int(notch_mask.sum()),
        "n_smooth": int(smooth_mask.sum()),
    }
    if len(pts_a) == 0 or len(pts_b) == 0:
        base.update(
            {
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
        )
        return base

    tree_a = gt_entry.get("tree_a")
    if tree_a is None:
        tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    fwd, nn_b = tree_b.query(pts_a, workers=1)
    rev, nn_a = tree_a.query(pts_b, workers=1)
    both = np.r_[fwd, rev]

    def _safe_mean(arr: np.ndarray) -> float:
        return float(arr.mean()) if len(arr) > 0 else np.nan

    rc_b = np.column_stack([pts_b[:, 1], pts_b[:, 0]]).T
    signed_disp = map_coordinates(gt_entry["gt_sdf"], rc_b, order=1, mode="nearest")
    eval_curv_mask = gt_entry["eval_curv_mask"]
    curv_err = (
        float(np.mean(np.abs(np.abs(kap_a[eval_curv_mask]) - np.abs(kap_b[nn_b[eval_curv_mask]]))))
        if np.any(eval_curv_mask)
        else np.nan
    )
    signed_curv_err = (
        float(np.mean(np.abs(kap_a[eval_curv_mask] - kap_b[nn_b[eval_curv_mask]])))
        if np.any(eval_curv_mask)
        else np.nan
    )
    curv_w1 = (
        float(stats.wasserstein_distance(np.abs(kap_a), np.abs(kap_b)))
        if (len(kap_a) > 0 and len(kap_b) > 0)
        else np.nan
    )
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


def compute_radial_luma_profile(
    image_rgb: np.ndarray,
    d_signed: np.ndarray,
    valid_mask: np.ndarray,
    radii: Sequence[int] = range(-6, 9),
) -> Dict[int, float]:
    """Computes mean image luminance at signed boundary radii (`r<0` lesion, `r>0` skin)."""
    gray = (
        0.299 * image_rgb[..., 0].astype(np.float64)
        + 0.587 * image_rgb[..., 1].astype(np.float64)
        + 0.114 * image_rgb[..., 2].astype(np.float64)
    )
    v = valid_mask > 0
    out: Dict[int, float] = {}
    for r in radii:
        band = v & (d_signed >= float(r) - 0.5) & (d_signed < float(r) + 0.5)
        out[int(r)] = float(gray[band].mean()) if np.any(band) else np.nan
    return out


# ---------------------------------------------------------------------------
# Phase 11 Self-Contained Subgroup Manifest Builder
# ---------------------------------------------------------------------------

def _laplacian_var_exact_u8(gray_u8: np.ndarray) -> float:
    lap16 = cv2.Laplacian(gray_u8, cv2.CV_16S)
    _, stddev = cv2.meanStdDev(lap16)
    return float(stddev[0, 0] ** 2)


def build_confirm_subgroup_manifest(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_conf_dir: Path = DEFAULT_CACHE_CONF,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    out_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Builds exact, reproducible 600-row Test_v2 subgroup manifest without external scratch deps."""
    cv2.setNumThreads(1)
    t2_path = data_dir / "C311_REMEDIATION_V1" / "test_v2_manifest.csv"
    t2_df = pd.read_csv(t2_path).sort_values("image_id").reset_index(drop=True)
    confirm_ids = t2_df["image_id"].tolist()

    masks = np.load(cache_conf_dir / "masks.npy", mmap_mode="r")
    photos = np.load(cache_conf_dir / "photos.npy", mmap_mode="r")
    valid = np.load(cache_conf_dir / "valid.npy", mmap_mode="r")
    if len(masks) != len(confirm_ids):
        raise ValueError(f"confirm cache size {len(masks)} != test_v2_manifest size {len(confirm_ids)}")

    # Compute exact raw native Laplacian variance directly from Test_v2 archive (never from resized cache!)
    lap_native_map: Dict[str, float] = {}
    z_path = data_dir / str(t2_df["photo_zip"].iloc[0])
    with ZipFile(z_path, "r") as zf:
        for iid, mem in zip(confirm_ids, t2_df["photo_member"].tolist()):
            buf = np.frombuffer(zf.read(mem), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed Test_v2 JPEG decode: {iid}")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            lap_native_map[iid] = _laplacian_var_exact_u8(gray)

    # Merge Stage 3, Stage 5 Border, Stage 5 Vignette manifests
    bc_df = pd.read_csv(reports_dir / "border_clipped_manifest.csv")
    bc_df = bc_df[bc_df["source_archive"] == "test_v2"][
        ["image_id", "bc_nat", "bc_pad_area_128", "bc_pad_near_128", "legacy_canvas_touch_128", "native_w", "native_h", "is_landscape"]
    ]
    prep_df = pd.read_csv(reports_dir / "preprocessing_per_image.csv")
    prep_pad_area = prep_df[(prep_df["source_archive"] == "test_v2") & (prep_df["method_tag"] == "pad_area_t05_128")][
        ["image_id", "cc_nat", "holes_nat", "cc_proc", "holes_proc", "topo_preserved"]
    ].rename(columns={"cc_proc": "cc_pad_area_128", "holes_proc": "holes_pad_area_128", "topo_preserved": "topo_pres_pad_area_128"})

    vig_df = pd.read_csv(reports_dir / "vignette_manifest.csv")
    vig_df = vig_df[vig_df["source_archive"] == "test_v2"][
        ["image_id", "rem128_has", "rem128_px", "rem128_has_art", "legacy128_has", "legacy128_px", "rem_nat_has", "otsu_legacy_dice_128", "otsu_rem_dice_128"]
    ]

    rows: List[Dict[str, Any]] = []
    for idx, iid in enumerate(confirm_ids):
        v = np.asarray(valid[idx], dtype=bool)
        m = (np.asarray(masks[idx]) > 0) & v
        p = np.asarray(photos[idx], dtype=np.uint8)
        v_area = max(1, int(v.sum()))
        fg_frac = float(m.sum()) / float(v_area)
        topo = compute_mask_topology(m)

        # Normalized 128 interior valid-box Laplacian variance (excludes padding edge!)
        y0, y1, x0, x1 = infer_valid_box(v)
        g128 = cv2.cvtColor(p[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        lap_128 = float(cv2.Laplacian(g128, cv2.CV_64F).var())

        rows.append(
            {
                "image_id": iid,
                "cache_idx": int(idx),
                "fg_valid_frac_128": fg_frac,
                "cc8_cache128": int(topo["cc_8"]),
                "holes_cache128": int(topo["holes_4"]),
                "tiny_lesion": bool(fg_frac < 0.01),
                "full_frame": bool(fg_frac > 0.80),
                "multi_component": bool(topo["cc_8"] > 1),
                "lap_native": float(lap_native_map[iid]),
                "lap_valid128_crop": lap_128,
            }
        )

    out_df = (
        t2_df[["image_id", "diagnosis", "in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean", "confirm_exclusion_reason"]]
        .merge(pd.DataFrame(rows), on="image_id", how="left")
        .merge(bc_df, on="image_id", how="left")
        .merge(prep_pad_area, on="image_id", how="left")
        .merge(vig_df, on="image_id", how="left")
    )

    # Bottom 5% native Laplacian (n=30 on N=600) AND normalized 128 Laplacian (separate column)
    nat_sorted = np.sort(out_df["lap_native"].to_numpy())
    blur_nat_cutoff = float(nat_sorted[max(0, int(round(0.05 * len(nat_sorted))) - 1)])
    p128_sorted = np.sort(out_df["lap_valid128_crop"].to_numpy())
    blur_128_cutoff = float(p128_sorted[max(0, int(round(0.05 * len(p128_sorted))) - 1)])

    out_df["blur_native_p5"] = out_df["lap_native"] <= blur_nat_cutoff
    out_df["blur_valid128_p5"] = out_df["lap_valid128_crop"] <= blur_128_cutoff
    out_df["blur_native_p5_cutoff"] = blur_nat_cutoff
    out_df["blur_valid128_p5_cutoff"] = blur_128_cutoff

    # Canonical Phase 11 subgroup booleans (explicitly non-mutually-exclusive!)
    out_df["all_cohort"] = True
    out_df["border_clipped"] = out_df["bc_pad_near_128"].astype(bool)
    out_df["border_clipped_nat"] = out_df["bc_nat"].astype(bool)
    out_df["vignetted"] = out_df["rem128_has"].astype(bool)
    out_df["blurry"] = out_df["blur_native_p5"].astype(bool)
    out_df["holes_or_thin"] = (out_df["holes_nat"].astype(int) > 0) | (out_df["holes_cache128"].astype(int) > 0)
    out_df["clean_core"] = ~(
        out_df["border_clipped"]
        | out_df["tiny_lesion"]
        | out_df["full_frame"]
        | out_df["vignetted"]
        | out_df["blurry"]
        | out_df["multi_component"]
        | out_df["holes_or_thin"]
    )

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
    return out_df


# ---------------------------------------------------------------------------
# Phase 8: Frozen Segmenter Generalization & Co-Adaptation Audit
# ---------------------------------------------------------------------------

def audit_real_segmenter_generalization(
    cache_main_dir: Path = DEFAULT_CACHE_MAIN,
    cache_conf_dir: Path = DEFAULT_CACHE_CONF,
    split_used_csv: Path = DEFAULT_RESULTS_DIR / "split_used.csv",
    split_v2_csv: Path = DEFAULT_DATA_DIR / "C311_REMEDIATION_V1" / "split_v2.csv",
    test_v2_manifest_csv: Path = DEFAULT_DATA_DIR / "C311_REMEDIATION_V1" / "test_v2_manifest.csv",
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """Evaluates DETECTOR, CRITIC, and Otsu baselines on REAL photos across Dev & Test_v2 splits."""
    dev = device if device is not None else select_eval_device()
    det_model = load_segmenter(ckpt_dir / "detector" / "best.pt", width=32, device=dev)
    crit_model = load_segmenter(ckpt_dir / "critic" / "best.pt", width=24, device=dev)

    su = pd.read_csv(split_used_csv).rename(columns={"id": "image_id"})
    sv2 = pd.read_csv(split_v2_csv).rename(columns={"id": "image_id"})
    su_m = su.merge(sv2[["image_id", "split"]].rename(columns={"split": "split_v2"}), on="image_id", how="left")

    main_photos = np.load(cache_main_dir / "photos.npy", mmap_mode="r")
    main_masks = np.load(cache_main_dir / "masks.npy", mmap_mode="r")
    main_valid = np.load(cache_main_dir / "valid.npy", mmap_mode="r")

    t2 = pd.read_csv(test_v2_manifest_csv).sort_values("image_id").reset_index(drop=True)
    conf_photos = np.load(cache_conf_dir / "photos.npy", mmap_mode="r")
    conf_masks = np.load(cache_conf_dir / "masks.npy", mmap_mode="r")
    conf_valid = np.load(cache_conf_dir / "valid.npy", mmap_mode="r")

    rows: List[Dict[str, Any]] = []

    def _eval_split_block(split_label: str, indices: np.ndarray, photos_arr: np.ndarray, masks_arr: np.ndarray, valid_arr: np.ndarray) -> None:
        if len(indices) == 0:
            return
        ph = np.asarray(photos_arr[indices], dtype=np.uint8)
        mk = np.asarray(masks_arr[indices]) > 0
        vl = np.asarray(valid_arr[indices]) > 0

        p_det = infer_segmenter_probs(det_model, ph, vl, device=dev)
        p_crit = infer_segmenter_probs(crit_model, ph, vl, device=dev)
        m_det = (p_det > 0.5) & vl
        m_crit = (p_crit > 0.5) & vl
        m_otsu_rem = predict_otsu_masks(ph, vl, use_remediated=True)
        m_otsu_leg = predict_otsu_masks(ph, vl, use_remediated=False)

        for det_name, pred_arr, prob_arr in [
            ("detector_unet", m_det, p_det),
            ("critic_unet", m_crit, p_crit),
            ("otsu_rem", m_otsu_rem, None),
            ("otsu_legacy", m_otsu_leg, None),
        ]:
            per = []
            for j in range(len(indices)):
                seg = compute_segmentation_metrics(mk[j], pred_arr[j], valid_mask=vl[j], pred_prob=(prob_arr[j] if prob_arr is not None else None))
                per.append(seg)
            pdf = pd.DataFrame(per)
            # Also inter-segmenter agreement
            agr = [compute_segmentation_metrics(m_det[j], m_crit[j], valid_mask=vl[j])["dice"] for j in range(len(indices))]
            rows.append(
                {
                    "split": split_label,
                    "segmenter": det_name,
                    "n_images": int(len(indices)),
                    "dice_mean": float(pdf["dice"].mean()),
                    "dice_median": float(pdf["dice"].median()),
                    "dice_std": float(pdf["dice"].std(ddof=1)),
                    "iou_mean": float(pdf["iou"].mean()),
                    "accuracy_mean": float(pdf["accuracy"].mean()),
                    "precision_mean": float(pdf["precision"].mean()),
                    "recall_mean": float(pdf["recall"].mean()),
                    "specificity_mean": float(pdf["specificity"].mean()),
                    "roc_auc_mean": float(pdf["roc_auc"].mean()) if pdf["roc_auc"].notna().any() else np.nan,
                    "pr_auc_mean": float(pdf["pr_auc"].mean()) if pdf["pr_auc"].notna().any() else np.nan,
                    "mean_fp_frac_valid": float((pdf["fp"] / np.maximum(pdf["tp"] + pdf["fp"] + pdf["fn"] + pdf["tn"], 1)).mean()),
                    "mean_fn_frac_valid": float((pdf["fn"] / np.maximum(pdf["tp"] + pdf["fp"] + pdf["fn"] + pdf["tn"], 1)).mean()),
                    "det_crit_dice_mean": float(np.mean(agr)),
                }
            )

    for sp_name in ("train", "validation", "test"):
        idx_arr = su_m.index[su_m["split"] == sp_name].to_numpy()
        _eval_split_block(f"hist_{sp_name}", idx_arr, main_photos, main_masks, main_valid)
        idx_clean = su_m.index[(su_m["split"] == sp_name) & (su_m["split_v2"] != "excluded_confirm_overlap")].to_numpy()
        if len(idx_clean) != len(idx_arr):
            _eval_split_block(f"hist_{sp_name}_no_confirm_leak", idx_clean, main_photos, main_masks, main_valid)

    _eval_split_block("confirm_n600", np.arange(len(t2)), conf_photos, conf_masks, conf_valid)
    _eval_split_block("confirm_clean_n573", t2.index[t2["in_confirm_clean"]].to_numpy(), conf_photos, conf_masks, conf_valid)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Parallel Per-Image Geometry Evaluation Worker
# ---------------------------------------------------------------------------

def _eval_model_chunk(
    args: Tuple[
        str,
        int,
        List[str],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        List[Dict[str, Any]],
        List[int],
    ]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, np.ndarray]]:
    """Evaluates segmentation, Stage 6 boundary geometry, IQ, halo, and DETECTOR/CRITIC agreement."""
    cv2.setNumThreads(1)
    (
        model_name,
        seed,
        image_ids,
        real_photos,
        fake_photos,
        masks,
        valid,
        det_probs,
        crit_probs,
        otsu_rem_masks,
        otsu_leg_masks,
        gt_cache,
        indices,
    ) = args

    is_real = model_name == "REAL"
    per_image_rows: List[Dict[str, Any]] = []
    co_adapt_rows: List[Dict[str, Any]] = []

    for j in indices:
        iid = image_ids[j]
        v = valid[j] > 0
        gt = (masks[j] > 0) & v
        r_rgb = real_photos[j]
        eval_rgb = r_rgb if is_real else fake_photos[j]
        gt_c = gt_cache[j]

        # Image quality + halo profile computed once per (model, seed, image_id)
        halo = compute_border_luma_profile(eval_rgb, gt, valid_mask=v)
        if not is_real:
            iq = compute_image_quality_metrics(r_rgb, eval_rgb, valid_mask=v)
        else:
            iq = {"mae": np.nan, "mse": np.nan, "psnr": np.nan, "ssim": np.nan}

        m_det = (det_probs[j] > 0.5) & v
        m_crit = (crit_probs[j] > 0.5) & v
        m_orem = otsu_rem_masks[j] & v
        m_oleg = otsu_leg_masks[j] & v

        det_vs_crit_dice = compute_segmentation_metrics(m_det, m_crit, valid_mask=v)["dice"]
        prob_l1 = float(np.mean(np.abs(det_probs[j][v] - crit_probs[j][v]))) if np.any(v) else np.nan
        det_dice = crit_dice = orem_dice = oleg_dice = np.nan

        for det_label, pred_m, prob_m in [
            ("unet", m_det, det_probs[j]),
            ("critic", m_crit, crit_probs[j]),
            ("otsu_rem", m_orem, None),
            ("otsu_legacy", m_oleg, None),
        ]:
            seg = compute_segmentation_metrics(gt, pred_m, valid_mask=v, pred_prob=prob_m)
            # Run full Stage 6 RETR_TREE boundary geometry for primary 3 segmenters
            if det_label in ("unet", "critic", "otsu_rem"):
                geom = evaluate_geometry_with_cached_gt(gt_c, pred_m)
            else:
                geom = {}

            if det_label == "unet":
                det_dice = seg["dice"]
            elif det_label == "critic":
                crit_dice = seg["dice"]
            elif det_label == "otsu_rem":
                orem_dice = seg["dice"]
            elif det_label == "otsu_legacy":
                oleg_dice = seg["dice"]

            if det_label in ("unet", "critic", "otsu_rem"):
                per_image_rows.append(
                    {
                        "id": iid,
                        "model": model_name,
                        "seed": int(seed),
                        "detector": det_label,
                        **iq,
                        **halo,
                        **seg,
                        **geom,
                    }
                )

        co_adapt_rows.append(
            {
                "id": iid,
                "model": model_name,
                "seed": int(seed),
                "det_dice_vs_gt": det_dice,
                "crit_dice_vs_gt": crit_dice,
                "otsu_rem_dice_vs_gt": orem_dice,
                "otsu_leg_dice_vs_gt": oleg_dice,
                "det_minus_otsu_dice": float(det_dice - orem_dice),
                "crit_minus_det_dice": float(crit_dice - det_dice),
                "det_crit_pred_dice": float(det_vs_crit_dice),
                "det_crit_prob_l1": prob_l1,
                **halo,
            }
        )

    return per_image_rows, co_adapt_rows, {}


# ---------------------------------------------------------------------------
# Qualitative Figure & Bias Visuals
# ---------------------------------------------------------------------------

def render_stage6_halo_and_bias_figure(
    co_adapt_df: pd.DataFrame,
    radial_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Renders 3-panel Phase 8 figure: Segmenter Gap, Radial Halo Luma, and Boundary Displacement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    clean_co = co_adapt_df[co_adapt_df["in_confirm_clean"]].copy()
    models_ord = ["REAL", "A", "B", "C", "S", "D", "G", "H"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel A: Dice across DETECTOR vs CRITIC vs Otsu (Remediated) on N=573 clean confirm
    ax = axes[0]
    grp_a = clean_co.groupby(["model", "id"])[["det_dice_vs_gt", "crit_dice_vs_gt", "otsu_rem_dice_vs_gt"]].mean().groupby("model").mean()
    avail_a = [m for m in models_ord if m in grp_a.index]
    x = np.arange(len(avail_a))
    w = 0.25
    ax.bar(x - w, [grp_a.loc[m, "det_dice_vs_gt"] for m in avail_a], width=w, label="DETECTOR (UNet w=32)", color="#2563eb")
    ax.bar(x, [grp_a.loc[m, "crit_dice_vs_gt"] for m in avail_a], width=w, label="CRITIC (UNet w=24)", color="#7c3aed")
    ax.bar(x + w, [grp_a.loc[m, "otsu_rem_dice_vs_gt"] for m in avail_a], width=w, label="Otsu (Remediated)", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(avail_a)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("Mean Dice vs GT Mask")
    ax.set_title("A. DETECTOR/CRITIC vs Otsu Gap (N=573 Clean)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Radial Border Luminance Profile relative to far skin (r >= +6 px)
    ax = axes[1]
    rc = radial_df[radial_df["cohort"] == "confirm_clean_n573"].copy()
    colors = {
        "REAL": "#111827",
        "A": "#6b7280",
        "B": "#2563eb",
        "C": "#0891b2",
        "S": "#16a34a",
        "D": "#0d9488",
        "G": "#e11d48",
        "H": "#9333ea",
    }
    for m in ["REAL", "B", "C", "D", "G", "H"]:
        sub = rc[rc["model"] == m].sort_values("radius_px")
        if sub.empty:
            continue
        far_base = sub[sub["radius_px"] >= 6]["mean_luma"].mean()
        ax.plot(
            sub["radius_px"],
            sub["mean_luma"] - far_base,
            marker="o" if m in ("REAL", "G", "H") else None,
            markersize=3.5,
            linewidth=2.2 if m in ("REAL", "G", "H") else 1.5,
            color=colors[m],
            label=m,
        )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Signed Radius from GT Boundary (px; <0 lesion, >0 skin)")
    ax.set_ylabel("Luma Relative to Far Skin (r >= +6 px)")
    ax.set_title("B. Outer-Rim Bright Halo Artifact Profile (G/H)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # Panel C: Halo Excess Luma vs Unet-Otsu Gap
    ax = axes[2]
    for m in ["REAL", "A", "B", "C", "S", "D", "G", "H"]:
        sub_m = clean_co[clean_co["model"] == m]
        if sub_m.empty:
            continue
        hx = sub_m.groupby("id")["halo_excess_luma"].mean().mean()
        gap = sub_m.groupby("id")["det_minus_otsu_dice"].mean().mean()
        ax.scatter(hx, gap, s=110, color=colors[m], edgecolors="black", zorder=4)
        ax.annotate(m, (hx, gap), textcoords="offset points", xytext=(6, 4), fontsize=9, fontweight="bold")
    real_rows = clean_co[clean_co["model"] == "REAL"]
    if not real_rows.empty:
        ax.axvline(real_rows["halo_excess_luma"].mean(), color="#111827", linestyle="--", alpha=0.5, label="REAL Halo Baseline")
    ax.set_xlabel("Mean Outer-Rim Halo Excess (Luma[0..3] - Luma[>6])")
    ax.set_ylabel("UNet Dice Minus Otsu Dice Gap")
    ax.set_title("C. Halo Amplification vs Evaluator Gap")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def _draw_mask_contours(rgb: np.ndarray, mask: np.ndarray, bgr_color: Tuple[int, int, int]) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(bgr, cnts, -1, bgr_color, 1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_subgroups_qualitative_figure(
    sub_df: pd.DataFrame,
    per_img_df: pd.DataFrame,
    real_photos: np.ndarray,
    masks: np.ndarray,
    valid: np.ndarray,
    results_dir: Path,
    out_png: Path,
) -> Path:
    """Renders 1 representative non-cherry-picked case per Phase 11 stratum on `confirm_clean_n573`."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    clean_sub = sub_df[sub_df["in_confirm_clean"]].copy()
    unet_b = per_img_df[(per_img_df["detector"] == "unet") & (per_img_df["model"] == "B")].groupby("id")["assd_px"].median()

    strata = [
        ("clean_core", "Clean Core"),
        ("border_clipped", "Border Clipped"),
        ("tiny_lesion", "Tiny (<1%)"),
        ("full_frame", "Full-Frame (>80%)"),
        ("vignetted", "Vignetted"),
        ("blurry", "Blurry (Native p5)"),
        ("multi_component", "Multi-Comp (128)"),
        ("holes_or_thin", "Holes / Thin Web"),
    ]
    picked: List[Tuple[str, str, int]] = []
    used_ids: set[str] = set()
    for col, title in strata:
        cand = clean_sub[clean_sub[col]].copy()
        if len(cand) == 0:
            continue
        cand["b_assd"] = cand["image_id"].map(unet_b).fillna(0.0)
        cand = cand.sort_values(["b_assd", "image_id"])
        # Median difficulty case by Model B ASSD (avoiding cherry-picked easiest/hardest!)
        pref = cand[~cand["image_id"].isin(used_ids)]
        pick_df = pref if len(pref) > 0 else cand
        row = pick_df.iloc[len(pick_df) // 2]
        iid = str(row["image_id"])
        used_ids.add(iid)
        picked.append((col, f"{title}\n{iid}", int(row["cache_idx"])))

    cols = ["REAL (GT cyan)", "A s42 (GT gold)", "B s42 (GT gold)", "C s42 (GT gold)", "D s42 (GT gold)", "G s42 (GT gold)", "H s42 (GT gold)"]
    model_dirs = [None, "A_42", "B_42", "C_42", "D_42", "G_42", "H_42"]
    tile = 128
    pad = 6
    left_w = 148
    top_h = 34
    w_tot = left_w + len(cols) * (tile + pad) + pad
    h_tot = top_h + len(picked) * (tile + pad) + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for ci, h_txt in enumerate(cols):
        draw.text((left_w + pad + ci * (tile + pad) + 4, 10), h_txt, fill=(235, 240, 250), font=font)

    gen_root = results_dir / "confirm" / "generated"
    for ri, (col, lbl_txt, cidx) in enumerate(picked):
        y0 = top_h + pad + ri * (tile + pad)
        draw.text((8, y0 + 18), lbl_txt, fill=(225, 230, 240), font=font)
        gt = (np.asarray(masks[cidx]) > 0) & (np.asarray(valid[cidx]) > 0)
        iid = lbl_txt.split("\n")[-1]
        for ci, mdir in enumerate(model_dirs):
            x0 = left_w + pad + ci * (tile + pad)
            if mdir is None:
                img = np.asarray(real_photos[cidx], dtype=np.uint8)
                panel = _draw_mask_contours(img, gt, (255, 255, 0))  # cyan in RGB!
            else:
                with Image.open(gen_root / mdir / f"{iid}.png") as im:
                    img = np.asarray(im.convert("RGB"), dtype=np.uint8)
                panel = _draw_mask_contours(img, gt, (0, 220, 255))
            canvas.paste(Image.fromarray(panel), (x0, y0))

    canvas.save(out_png)
    return out_png


# ---------------------------------------------------------------------------
# Phase 10 & 11 Master Orchestrator
# ---------------------------------------------------------------------------

def _verdict_rows_from_paired(paired_df: pd.DataFrame, smooth_margin_px: float = 0.1) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if paired_df.empty:
        return pd.DataFrame()
    sub = paired_df[(paired_df["ref"] == "B") & (paired_df["new"].isin(["C", "S", "D", "G", "H"]))]
    for (det, new), grp in sub.groupby(["detector", "new"]):
        m = grp.set_index("metric")
        if not {"sharp_px", "smooth_px", "smooth_reverse_px"}.issubset(set(m.index)):
            continue
        rows.append(
            {
                "detector": det,
                "model": new,
                "ref": "B",
                "n_images": int(m.loc["sharp_px", "n_images"]),
                "sharp_delta": float(m.loc["sharp_px", "delta"]),
                "sharp_ci95_lo": float(m.loc["sharp_px", "lower95"]),
                "sharp_ci95_hi": float(m.loc["sharp_px", "upper95"]),
                "sharp_improved": bool(m.loc["sharp_px", "upper95"] < 0.0),
                "tip_delta": float(m.loc["outward_tip_px", "delta"]) if "outward_tip_px" in m.index else np.nan,
                "notch_delta": float(m.loc["inward_notch_px", "delta"]) if "inward_notch_px" in m.index else np.nan,
                "smooth_fwd_delta": float(m.loc["smooth_px", "delta"]),
                "smooth_fwd_ci95_hi": float(m.loc["smooth_px", "upper95"]),
                "smooth_rev_delta": float(m.loc["smooth_reverse_px", "delta"]),
                "smooth_rev_ci95_hi": float(m.loc["smooth_reverse_px", "upper95"]),
                "smooth_both_non_inferior": bool(
                    m.loc["smooth_px", "upper95"] < smooth_margin_px and m.loc["smooth_reverse_px", "upper95"] < smooth_margin_px
                ),
            }
        )
    return pd.DataFrame(rows)


def run_stage6_evaluation(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_main_dir: Path = DEFAULT_CACHE_MAIN,
    cache_conf_dir: Path = DEFAULT_CACHE_CONF,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    workers: int = 3,
    rebuild_manifest: bool = False,
) -> Dict[str, Any]:
    """Executes all Stage 6 Phases (8, 9, 10, 11, 12 export) on saved outputs."""
    out_dir = reports_dir / "stage6_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = select_eval_device()
    print(f"[stage6] Device: {dev} | workers: {workers}", flush=True)
    print("[stage6] Perceptual metrics availability:", check_perceptual_metrics_availability(), flush=True)

    # 1. Build or reuse verified self-contained subgroup manifest on confirm Test_v2
    sub_csv = out_dir / "confirm_subgroup_manifest.csv"
    if (not rebuild_manifest) and sub_csv.exists():
        sub_df = pd.read_csv(sub_csv)
        if len(sub_df) == 600 and "clean_core" in sub_df.columns:
            print(f"[stage6] Reusing existing confirm_subgroup_manifest.csv (N={len(sub_df)}, clean={int(sub_df['in_confirm_clean'].sum())})", flush=True)
        else:
            sub_df = build_confirm_subgroup_manifest(data_dir=data_dir, cache_conf_dir=cache_conf_dir, reports_dir=reports_dir, out_csv=sub_csv)
            print(f"[stage6] Built confirm_subgroup_manifest.csv (N={len(sub_df)}, clean={int(sub_df['in_confirm_clean'].sum())})", flush=True)
    else:
        sub_df = build_confirm_subgroup_manifest(data_dir=data_dir, cache_conf_dir=cache_conf_dir, reports_dir=reports_dir, out_csv=sub_csv)
        print(f"[stage6] Built confirm_subgroup_manifest.csv (N={len(sub_df)}, clean={int(sub_df['in_confirm_clean'].sum())})", flush=True)
    confirm_ids = sub_df["image_id"].tolist()
    n_conf = len(confirm_ids)

    # 2. Audit real-image generalization of DETECTOR & CRITIC across Dev + Confirm
    real_gen_df = audit_real_segmenter_generalization(
        cache_main_dir=cache_main_dir,
        cache_conf_dir=cache_conf_dir,
        split_used_csv=results_dir / "split_used.csv",
        split_v2_csv=data_dir / "C311_REMEDIATION_V1" / "split_v2.csv",
        test_v2_manifest_csv=data_dir / "C311_REMEDIATION_V1" / "test_v2_manifest.csv",
        ckpt_dir=ckpt_dir,
        device=dev,
    )
    real_gen_df.to_csv(out_dir / "detector_critic_real_generalization.csv", index=False)
    print("[stage6] Saved detector_critic_real_generalization.csv", flush=True)

    # 3. Load confirm cache & frozen segmenters, precompute GT contours once
    conf_masks = np.asarray(np.load(cache_conf_dir / "masks.npy", mmap_mode="r")) > 0
    conf_photos = np.asarray(np.load(cache_conf_dir / "photos.npy", mmap_mode="r"), dtype=np.uint8)
    conf_valid = np.asarray(np.load(cache_conf_dir / "valid.npy", mmap_mode="r")) > 0
    gt_cache = precompute_gt_cache(conf_masks, conf_valid)

    det_model = load_segmenter(ckpt_dir / "detector" / "best.pt", width=32, device=dev)
    crit_model = load_segmenter(ckpt_dir / "critic" / "best.pt", width=24, device=dev)

    # Collect (model, seed) evaluation targets
    targets: List[Tuple[str, int, Optional[Path]]] = [("REAL", 0, None)]
    gen_root = results_dir / "confirm" / "generated"
    for seed in SEEDS:
        for m in ALL_MODELS:
            targets.append((m, seed, gen_root / f"{m}_{seed}"))

    all_per_rows: List[Dict[str, Any]] = []
    all_co_rows: List[Dict[str, Any]] = []
    radii = list(range(-6, 9))
    radial_accum: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}

    chunk_size = 150
    ex = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for model_name, seed, m_dir in targets:
            if m_dir is None:
                imgs = conf_photos
            else:
                imgs = np.stack([np.asarray(Image.open(m_dir / f"{iid}.png").convert("RGB"), dtype=np.uint8) for iid in confirm_ids], axis=0)

            det_probs = infer_segmenter_probs(det_model, imgs, conf_valid, device=dev)
            crit_probs = infer_segmenter_probs(crit_model, imgs, conf_valid, device=dev)
            otsu_rem = predict_otsu_masks(imgs, conf_valid, use_remediated=True)
            otsu_leg = predict_otsu_masks(imgs, conf_valid, use_remediated=False)

            chunk_tasks = [
                (
                    model_name,
                    seed,
                    confirm_ids[s : min(n_conf, s + chunk_size)],
                    conf_photos[s : min(n_conf, s + chunk_size)],
                    imgs[s : min(n_conf, s + chunk_size)],
                    conf_masks[s : min(n_conf, s + chunk_size)],
                    conf_valid[s : min(n_conf, s + chunk_size)],
                    det_probs[s : min(n_conf, s + chunk_size)],
                    crit_probs[s : min(n_conf, s + chunk_size)],
                    otsu_rem[s : min(n_conf, s + chunk_size)],
                    otsu_leg[s : min(n_conf, s + chunk_size)],
                    gt_cache[s : min(n_conf, s + chunk_size)],
                    list(range(min(n_conf, s + chunk_size) - s)),
                )
                for s in range(0, n_conf, chunk_size)
            ]
            for cohort_name, _ in COHORT_DEFS:
                k = (cohort_name, model_name)
                if k not in radial_accum:
                    radial_accum[k] = {"sums": np.zeros(len(radii), dtype=np.float64), "cnts": np.zeros(len(radii), dtype=np.int64)}

            if ex is None:
                chunk_results = [_eval_model_chunk(t) for t in chunk_tasks]
            else:
                chunk_results = []
                futs = [ex.submit(_eval_model_chunk, t) for t in chunk_tasks]
                for fut in as_completed(futs):
                    chunk_results.append(fut.result())

            for p_rows, c_rows, _ in chunk_results:
                all_per_rows.extend(p_rows)
                all_co_rows.extend(c_rows)

            # Single-pass cohort radial accumulation
            cohort_masks = {cohort_name: sub_df[flag_col].to_numpy(dtype=bool) for cohort_name, flag_col in COHORT_DEFS}
            for j in range(n_conf):
                prof = compute_radial_luma_profile(imgs[j], gt_cache[j]["d_signed"], conf_valid[j], radii=radii)
                for cohort_name, _ in COHORT_DEFS:
                    if not cohort_masks[cohort_name][j]:
                        continue
                    acc = radial_accum[(cohort_name, model_name)]
                    for ri, r in enumerate(radii):
                        vr = prof[r]
                        if np.isfinite(vr):
                            acc["sums"][ri] += vr
                            acc["cnts"][ri] += 1

            print(f"[stage6] Evaluated {model_name}_{seed} across unet/critic/otsu_rem", flush=True)
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    meta_cols = sub_df[
        ["image_id", "in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean"] + list(SUBGROUP_COLS)
    ].rename(columns={"image_id": "id"})

    per_df = pd.DataFrame(all_per_rows).merge(
        meta_cols[["id", "in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean"]],
        on="id",
        how="left",
    )
    per_df.to_csv(out_dir / "remediated_per_image_metrics.csv", index=False)

    co_df = pd.DataFrame(all_co_rows).merge(
        meta_cols[["id", "in_confirm_n600", "in_confirm_clean"] + list(SUBGROUP_COLS)],
        on="id",
        how="left",
    )
    co_df.to_csv(out_dir / "detector_critic_co_adaptation.csv", index=False)

    rad_rows = []
    for (cohort_name, model_name), acc in sorted(radial_accum.items()):
        for ri, r in enumerate(radii):
            cnt = int(acc["cnts"][ri])
            rad_rows.append(
                {
                    "cohort": cohort_name,
                    "model": model_name,
                    "radius_px": int(r),
                    "n_samples": cnt,
                    "mean_luma": float(acc["sums"][ri] / cnt) if cnt > 0 else np.nan,
                }
            )
    radial_df = pd.DataFrame(rad_rows)
    radial_df.to_csv(out_dir / "radial_border_halo_profile.csv", index=False)

    return _finalize_stage6_outputs(
        sub_df=sub_df,
        per_df=per_df,
        co_df=co_df,
        radial_df=radial_df,
        conf_photos=conf_photos,
        conf_masks=conf_masks,
        conf_valid=conf_valid,
        results_dir=results_dir,
        reports_dir=reports_dir,
    )


def _compute_radial_halo_df(
    sub_df: pd.DataFrame,
    conf_photos: np.ndarray,
    conf_masks: np.ndarray,
    conf_valid: np.ndarray,
    results_dir: Path,
) -> pd.DataFrame:
    """Fast ~4s pure-NumPy pass computing signed boundary luminance profiles across REAL + A..H."""
    radii = list(range(-6, 9))
    confirm_ids = sub_df["image_id"].tolist()
    n_conf = len(confirm_ids)
    d_signed_list: List[np.ndarray] = []
    for j in range(n_conf):
        v = conf_valid[j]
        t_val = conf_masks[j] & v
        d_in = distance_transform_edt(t_val)
        d_out = distance_transform_edt((~t_val) & v)
        d_signed_list.append((d_out - d_in).astype(np.float32))

    targets: List[Tuple[str, Optional[Path]]] = [("REAL", None)]
    gen_root = results_dir / "confirm" / "generated"
    for seed in SEEDS:
        for m in ALL_MODELS:
            targets.append((m, gen_root / f"{m}_{seed}"))

    radial_accum: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    cohort_masks = {cohort_name: sub_df[flag_col].to_numpy(dtype=bool) for cohort_name, flag_col in COHORT_DEFS}
    for model_name, m_dir in targets:
        for cohort_name, _ in COHORT_DEFS:
            k = (cohort_name, model_name)
            if k not in radial_accum:
                radial_accum[k] = {"sums": np.zeros(len(radii), dtype=np.float64), "cnts": np.zeros(len(radii), dtype=np.int64)}
        for j in range(n_conf):
            if m_dir is None:
                rgb = conf_photos[j]
            else:
                with Image.open(m_dir / f"{confirm_ids[j]}.png") as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            prof = compute_radial_luma_profile(rgb, d_signed_list[j], conf_valid[j], radii=radii)
            for cohort_name, _ in COHORT_DEFS:
                if not cohort_masks[cohort_name][j]:
                    continue
                acc = radial_accum[(cohort_name, model_name)]
                for ri, r in enumerate(radii):
                    vr = prof[r]
                    if np.isfinite(vr):
                        acc["sums"][ri] += vr
                        acc["cnts"][ri] += 1

    rad_rows = []
    for (cohort_name, model_name), acc in sorted(radial_accum.items()):
        for ri, r in enumerate(radii):
            cnt = int(acc["cnts"][ri])
            rad_rows.append(
                {
                    "cohort": cohort_name,
                    "model": model_name,
                    "radius_px": int(r),
                    "n_samples": cnt,
                    "mean_luma": float(acc["sums"][ri] / cnt) if cnt > 0 else np.nan,
                }
            )
    return pd.DataFrame(rad_rows)


def _finalize_stage6_outputs(
    sub_df: pd.DataFrame,
    per_df: pd.DataFrame,
    co_df: pd.DataFrame,
    radial_df: pd.DataFrame,
    conf_photos: np.ndarray,
    conf_masks: np.ndarray,
    conf_valid: np.ndarray,
    results_dir: Path,
    reports_dir: Path,
) -> Dict[str, Any]:
    """Runs Phase 8/10/11 stats aggregations, renders PNG figures, and exports blinded human study."""
    out_dir = reports_dir / "stage6_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_cols = sub_df[
        ["image_id", "in_confirm_n600", "in_confirm_hist_n581", "in_confirm_hist_n580", "in_confirm_clean"] + list(SUBGROUP_COLS)
    ].rename(columns={"image_id": "id"})
    if "all_cohort" not in co_df.columns:
        co_df = co_df.copy()
        co_df["all_cohort"] = True

    # Phase 8 real-image subgroup breakdown (DETECTOR vs CRITIC vs Otsu on REAL N=573 clean)
    real_co = co_df[(co_df["model"] == "REAL") & (co_df["in_confirm_clean"])]
    real_sub_rows = []
    for scol in SUBGROUP_COLS:
        sblk = real_co[real_co[scol]]
        real_sub_rows.append(
            {
                "subgroup": scol,
                "n_images": int(len(sblk)),
                "det_dice_mean": float(sblk["det_dice_vs_gt"].mean()),
                "crit_dice_mean": float(sblk["crit_dice_vs_gt"].mean()),
                "otsu_rem_dice_mean": float(sblk["otsu_rem_dice_vs_gt"].mean()),
                "otsu_leg_dice_mean": float(sblk["otsu_leg_dice_vs_gt"].mean()),
                "det_crit_pred_dice": float(sblk["det_crit_pred_dice"].mean()),
                "det_minus_otsu_dice": float(sblk["det_minus_otsu_dice"].mean()),
                "halo_excess_luma": float(sblk["halo_excess_luma"].mean()),
            }
        )
    pd.DataFrame(real_sub_rows).to_csv(out_dir / "detector_critic_real_subgroups.csv", index=False)

    # Phase 10: Cohort summaries & paired stats (N=600, 581, 580, 573)
    all_summaries: List[pd.DataFrame] = []
    all_paired: List[pd.DataFrame] = []
    all_verdicts: List[pd.DataFrame] = []
    for cohort_name, flag_col in COHORT_DEFS:
        cdf = per_df[per_df[flag_col]].copy()
        s_df = aggregate_distribution_stats(cdf, group_cols=["detector", "model"], metric_cols=PAIRED_METRICS, n_boot=1000, seed=42)
        s_df.insert(0, "cohort", cohort_name)
        all_summaries.append(s_df)

        for det in ("unet", "critic", "otsu_rem"):
            d_sub = cdf[(cdf["detector"] == det) & (cdf["model"] != "REAL")].copy()
            p_df = paired_model_comparison(
                d_sub,
                comparisons=COMPARISONS,
                metrics=PAIRED_METRICS,
                primary_spec=("D", "B", "sharp_px") if det == "unet" else None,
                n_boot=3000,
                seed=42,
            )
            p_df.insert(0, "detector", det)
            p_df.insert(0, "cohort", cohort_name)
            all_paired.append(p_df)
            v_df = _verdict_rows_from_paired(p_df)
            if not v_df.empty:
                v_df.insert(0, "cohort", cohort_name)
                all_verdicts.append(v_df)

    summary_all_df = pd.concat(all_summaries, ignore_index=True)
    paired_all_df = pd.concat(all_paired, ignore_index=True)
    verdict_all_df = pd.concat(all_verdicts, ignore_index=True)
    summary_all_df.to_csv(out_dir / "confirm_summary_all_cohorts.csv", index=False)
    paired_all_df.to_csv(out_dir / "confirm_paired_all_cohorts.csv", index=False)
    verdict_all_df.to_csv(out_dir / "confirm_verdict_all_cohorts.csv", index=False)

    # Per-seed summary on N=573 clean confirm
    clean_per = per_df[per_df["in_confirm_clean"]].copy()
    per_seed_df = aggregate_distribution_stats(clean_per, group_cols=["detector", "model", "seed"], metric_cols=SUBGROUP_PAIRED_METRICS, n_boot=500, seed=42)
    per_seed_df.to_csv(out_dir / "confirm_per_seed_clean.csv", index=False)

    # Phase 11: Stratified Subgroup Analysis across N=573 clean confirm (reports/C311_REMEDIATION_V1/subgroup_metrics.csv)
    clean_with_sub = clean_per.merge(meta_cols[["id"] + [c for c in SUBGROUP_COLS if c != "all_cohort"]], on="id", how="left")
    clean_with_sub["all_cohort"] = True
    sub_stat_parts: List[pd.DataFrame] = []
    sub_pair_parts: List[pd.DataFrame] = []
    for scol in SUBGROUP_COLS:
        sblk = clean_with_sub[clean_with_sub[scol]].copy()
        if sblk.empty:
            continue
        st = aggregate_distribution_stats(sblk, group_cols=["detector", "model"], metric_cols=SUBGROUP_PAIRED_METRICS, n_boot=1000, seed=42)
        st.insert(0, "subgroup", scol)
        sub_stat_parts.append(st)
        for det in ("unet", "critic", "otsu_rem"):
            sb_det = sblk[(sblk["detector"] == det) & (sblk["model"] != "REAL")]
            if sb_det.empty:
                continue
            sp_df = paired_model_comparison(sb_det, comparisons=[("C", "B"), ("S", "B"), ("D", "B"), ("G", "B"), ("H", "B"), ("H", "D"), ("B", "A")], metrics=SUBGROUP_PAIRED_METRICS, n_boot=2000, seed=42)
            sp_df.insert(0, "detector", det)
            sp_df.insert(0, "subgroup", scol)
            sub_pair_parts.append(sp_df)

    subgroup_metrics_df = pd.concat(sub_stat_parts, ignore_index=True)
    subgroup_paired_df = pd.concat(sub_pair_parts, ignore_index=True)
    subgroup_metrics_df.to_csv(reports_dir / "subgroup_metrics.csv", index=False)
    subgroup_paired_df.to_csv(out_dir / "subgroup_paired_comparisons.csv", index=False)

    # Render Phase 8 + Phase 11 figures
    halo_png = render_stage6_halo_and_bias_figure(
        co_df,
        radial_df,
        subgroup_metrics_df,
        reports_dir / "review_sheets" / "stage6_detector_critic_halo.png",
    )
    qual_png = render_subgroups_qualitative_figure(
        sub_df,
        per_df[per_df["in_confirm_clean"]],
        conf_photos,
        conf_masks,
        conf_valid,
        results_dir,
        reports_dir / "review_sheets" / "stage6_subgroups_qualitative.png",
    )

    # Phase 12: Export Blinded Human Study Package (strictly unannotated, real clean cases only)
    study_dir = reports_dir / "blinded_human_study"
    clean_only = sub_df[sub_df["in_confirm_clean"]].copy()
    study_items: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    study_cases: List[Tuple[str, str, Tuple[int, int, int, int]]] = []
    for scol in ("clean_core", "border_clipped", "multi_component", "holes_or_thin", "tiny_lesion", "vignetted"):
        cand = clean_only[clean_only[scol] & (~clean_only["image_id"].isin(seen_ids))].sort_values("image_id")
        for _, crow in cand.head(3 if scol != "clean_core" else 4).iterrows():
            iid = str(crow["image_id"])
            cidx = int(crow["cache_idx"])
            seen_ids.add(iid)
            study_cases.append((iid, scol, infer_valid_box(conf_valid[cidx])))
            if len(study_cases) >= 16:
                break
        if len(study_cases) >= 16:
            break

    gen_root = results_dir / "confirm" / "generated"
    for iid, scol, vbox in study_cases:
        for m in ("B", "C", "D", "H"):
            study_items.append(
                {
                    "image_id": iid,
                    "model": m,
                    "seed": 42,
                    "stratum": scol,
                    "rgb_path": str(gen_root / f"{m}_42" / f"{iid}.png"),
                    "valid_box": vbox,
                }
            )
    study_meta = export_blinded_study_package(
        output_dir=study_dir,
        image_items=study_items,
        models=("B", "C", "D", "H"),
        seed=20261218,
        display_scale=4,
    )

    print(
        f"[stage6] Complete! out_dir={out_dir}, subgroup_csv={reports_dir / 'subgroup_metrics.csv'}, "
        f"blinded_items={study_meta['n_blinded_items']} ({study_meta['status']})",
        flush=True,
    )
    return {
        "n_confirm": int(len(sub_df)),
        "n_clean": int(sub_df["in_confirm_clean"].sum()),
        "out_dir": str(out_dir),
        "halo_png": str(halo_png),
        "qual_png": str(qual_png),
        "blinded_study_meta": study_meta,
    }


def postprocess_stage6_from_saved(
    cache_conf_dir: Path = DEFAULT_CACHE_CONF,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Any]:
    """Finalizes Stage 6 reports/stats/figures from saved Stage 6 per-image CSVs (no torch required)."""
    out_dir = reports_dir / "stage6_eval"
    sub_df = pd.read_csv(out_dir / "confirm_subgroup_manifest.csv")
    per_df = pd.read_csv(out_dir / "remediated_per_image_metrics.csv")
    co_df = pd.read_csv(out_dir / "detector_critic_co_adaptation.csv")
    conf_masks = np.asarray(np.load(cache_conf_dir / "masks.npy", mmap_mode="r")) > 0
    conf_photos = np.asarray(np.load(cache_conf_dir / "photos.npy", mmap_mode="r"), dtype=np.uint8)
    conf_valid = np.asarray(np.load(cache_conf_dir / "valid.npy", mmap_mode="r")) > 0

    radial_path = out_dir / "radial_border_halo_profile.csv"
    radial_df = _compute_radial_halo_df(sub_df, conf_photos, conf_masks, conf_valid, results_dir)
    radial_df.to_csv(radial_path, index=False)
    print(f"[stage6-post] Computed radial_border_halo_profile.csv ({len(radial_df)} rows)", flush=True)

    return _finalize_stage6_outputs(
        sub_df=sub_df,
        per_df=per_df,
        co_df=co_df,
        radial_df=radial_df,
        conf_photos=conf_photos,
        conf_masks=conf_masks,
        conf_valid=conf_valid,
        results_dir=results_dir,
        reports_dir=reports_dir,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Stage 6 evaluation pipeline (Phases 8-12).")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--rebuild-manifest", action="store_true")
    p.add_argument("--postprocess-only", action="store_true")
    return p


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    if args.postprocess_only:
        postprocess_stage6_from_saved()
    else:
        run_stage6_evaluation(workers=args.workers, rebuild_manifest=args.rebuild_manifest)
