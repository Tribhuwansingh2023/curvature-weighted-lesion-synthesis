"""Multi-component, hierarchical, open/closed contour extraction and curvature estimation.

Orientation & Sign Convention (canonical across all Stage 4 estimators):
  * Coordinates are tracked in continuous floating-point image coordinates `(x, y)` = `(col, row)`.
  * Signed curvature `kappa` is oriented against the **inward foreground normal** `n_in` pointing
    strictly from boundary into mask foreground (`phi_sdf > 0` inside mask, `< 0` outside):
      - `kappa > 0` : convex protrusion curving toward foreground (e.g., circle boundary `+1/R`, outward tip)
      - `kappa < 0` : concave indentation curving away from foreground (e.g., inward notch, circular hole `-1/R_hole`)
  * Open contours (e.g., border-clipped lesions leaving `valid_mask`) are NEVER closed or wrapped
    periodically; Gaussian derivatives use linear-tangent endpoint extension instead of `mode="wrap"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import find_contours as sk_find_contours


CONTOUR_METHODS = ("legacy_external", "retr_ccomp", "retr_tree", "marching_squares", "sdf_hessian")


@dataclass(frozen=True)
class ContourComponent:
    """Single extracted boundary component (closed loop or open border-clipped arc)."""

    points_xy: np.ndarray        # (N, 2) resampled points in global (x=col, y=row) coordinates
    is_closed: bool              # True for interior loops, False for open border-clipped curves
    role: str                    # "outer" | "hole" | "open_arc"
    depth: int                   # Hierarchy nesting depth (0 outer, 1 hole, 2+ nested)
    parent_idx: int              # Index of parent component in ContourResult.components, or -1
    arc_length_px: float         # Total Euclidean arc length before uniform resampling
    signed_curvature: np.ndarray # (N,) oriented curvature kappa (1/px)
    turning_angle_rad: np.ndarray # (N,) non-negative turning angle magnitude (rad in [0, pi])


@dataclass(frozen=True)
class ContourResult:
    """Complete multi-component boundary & curvature representation for one binary mask."""

    method: str
    components: Tuple[ContourComponent, ...]
    sigma: float
    spacing: float
    n_outer: int
    n_holes: int
    n_open_arcs: int

    @property
    def all_points_xy(self) -> np.ndarray:
        if not self.components:
            return np.zeros((0, 2), dtype=np.float64)
        return np.vstack([c.points_xy for c in self.components])

    @property
    def all_signed_curvature(self) -> np.ndarray:
        if not self.components:
            return np.zeros((0,), dtype=np.float64)
        return np.concatenate([c.signed_curvature for c in self.components])

    @property
    def all_turning_angle(self) -> np.ndarray:
        if not self.components:
            return np.zeros((0,), dtype=np.float64)
        return np.concatenate([c.turning_angle_rad for c in self.components])


def compute_subpixel_sdf(mask: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Computes continuous signed distance field (SDF > 0 inside foreground, ~0 at 0.5-pixel boundary)."""
    m_bool = mask > 0
    if valid_mask is not None:
        m_eff = m_bool & (valid_mask > 0)
    else:
        m_eff = m_bool
    m_u8 = m_eff.astype(np.uint8)
    if not np.any(m_u8):
        return np.full(m_eff.shape, -10.0, dtype=np.float32)
    if np.all(m_u8):
        return np.full(m_eff.shape, 10.0, dtype=np.float32)
    edt_fg = cv2.distanceTransform(m_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    edt_bg = cv2.distanceTransform((1 - m_u8).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sdf = np.where(m_eff, edt_fg - 0.5, -(edt_bg - 0.5)).astype(np.float32)
    return sdf


def _valid_frame_rim(valid_mask: np.ndarray, border_buffer_px: int = 0) -> np.ndarray:
    """Identifies valid-box rim pixels touching invalid padding or frame borders (+ optional buffer)."""
    v_u8 = (valid_mask > 0).astype(np.uint8)
    v_pad = np.pad(v_u8, 1, constant_values=0)
    eroded = cv2.erode(v_pad, np.ones((3, 3), dtype=np.uint8), iterations=1 + int(max(0, border_buffer_px)))
    interior = eroded[1:-1, 1:-1] > 0
    return (valid_mask > 0) & (~interior)


def _split_closed_loop_at_frame(pts_xy: np.ndarray, valid_rim: np.ndarray) -> List[Tuple[np.ndarray, bool]]:
    """Splits a closed integer contour at valid-frame rim intersections into open arcs (never wrapping across cuts)."""
    if len(pts_xy) == 0:
        return []
    ix = np.clip(np.rint(pts_xy[:, 0]).astype(int), 0, valid_rim.shape[1] - 1)
    iy = np.clip(np.rint(pts_xy[:, 1]).astype(int), 0, valid_rim.shape[0] - 1)
    on_rim = valid_rim[iy, ix]

    if not np.any(on_rim):
        return [(pts_xy.astype(np.float64), True)]
    if np.all(on_rim):
        return []

    # Rotate cyclic contour so index 0 starts directly at a rim pixel; avoids cutting one contiguous open arc in two
    shift = int(np.flatnonzero(on_rim)[0])
    pts_rot = np.roll(pts_xy, -shift, axis=0)
    rim_rot = np.roll(on_rim, -shift)

    segments: List[Tuple[np.ndarray, bool]] = []
    n = len(pts_rot)
    i = 0
    while i < n:
        if rim_rot[i]:
            i += 1
            continue
        j = i
        while j < n and not rim_rot[j]:
            j += 1
        if j - i >= 2:
            segments.append((pts_rot[i:j].astype(np.float64), False))
        i = j
    return segments


def _resample_polyline(
    pts_xy: np.ndarray,
    is_closed: bool,
    spacing: float = 1.0,
    min_arc_len: float = 2.0,
    min_points: int = 5,
) -> Tuple[Optional[np.ndarray], float]:
    """Uniformly resamples an open or closed polyline by Euclidean arc length."""
    if len(pts_xy) < 2:
        return None, 0.0
    if is_closed:
        if np.allclose(pts_xy[0], pts_xy[-1]):
            base = pts_xy[:-1]
            if len(base) < 2:
                return None, 0.0
            path = pts_xy
        else:
            path = np.vstack([pts_xy, pts_xy[0]])
        diffs = np.diff(path, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        arc = np.r_[0.0, np.cumsum(seg_lens)]
        total_len = float(arc[-1])
        if total_len < float(min_arc_len):
            return None, total_len
        n_pts = max(int(min_points), int(round(total_len / max(float(spacing), 1e-3))))
        s_grid = np.linspace(0.0, total_len, n_pts, endpoint=False)
        resampled = np.column_stack([np.interp(s_grid, arc, axis) for axis in path.T])
        return resampled, total_len

    # Open arc: never append endpoint back to start; include both endpoints cleanly
    diffs = np.diff(pts_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    arc = np.r_[0.0, np.cumsum(seg_lens)]
    total_len = float(arc[-1])
    if total_len < float(min_arc_len):
        return None, total_len
    n_pts = max(int(min_points), int(round(total_len / max(float(spacing), 1e-3))) + 1)
    s_grid = np.linspace(0.0, total_len, n_pts, endpoint=True)
    resampled = np.column_stack([np.interp(s_grid, arc, axis) for axis in pts_xy.T])
    return resampled, total_len


def _tangent_linear_pad(pts: np.ndarray, pad: int) -> np.ndarray:
    """Extends an open curve linearly along its local endpoint tangents to prevent wrap/reflection cusps."""
    n = len(pts)
    m = min(3, n - 1)
    v_start = (pts[m] - pts[0]) / float(m)
    v_end = (pts[-1] - pts[-1 - m]) / float(m)
    ks = np.arange(1, pad + 1, dtype=np.float64)[:, None]
    left = pts[0:1] - ks[::-1] * v_start[None, :]
    right = pts[-1:] + ks * v_end[None, :]
    return np.vstack([left, pts, right])


def _mean_sample_spacing(pts_xy: np.ndarray, is_closed: bool) -> float:
    """Computes mean neighbor step spacing along a closed loop or open polyline."""
    if len(pts_xy) < 2:
        return 1.0
    if is_closed:
        step = np.linalg.norm(np.roll(pts_xy, -1, axis=0) - pts_xy, axis=1).mean()
    else:
        step = np.linalg.norm(np.diff(pts_xy, axis=0), axis=1).mean()
    return max(float(step), 1e-6)


def _signed_curvature_and_angles(
    pts_xy: np.ndarray,
    is_closed: bool,
    sigma: float,
    sdf: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes oriented Gaussian-derivative curvature (+ convex into fg) and turning angle (rad)."""
    n = len(pts_xy)
    if n < 3:
        return np.zeros((n,), dtype=np.float64), np.zeros((n,), dtype=np.float64)

    ds = _mean_sample_spacing(pts_xy, is_closed=is_closed)
    if is_closed:
        total_len = float(ds * n)
        sigma_eff = min(float(sigma), max(0.35 * ds, 0.22 * total_len))
    else:
        sigma_eff = float(sigma)
    sigma_s = max(sigma_eff / ds, 0.35)

    if is_closed:
        d1 = gaussian_filter1d(pts_xy, sigma_s, axis=0, order=1, mode="wrap") / ds
        d2 = gaussian_filter1d(pts_xy, sigma_s, axis=0, order=2, mode="wrap") / (ds ** 2)
        smooth = gaussian_filter1d(pts_xy, max(ds, sigma_eff) / ds, axis=0, mode="wrap")
        step = max(1, min(int(round(3.0 / ds)), n // 4))
        if n > 2 * step:
            before = smooth - np.roll(smooth, step, axis=0)
            after = np.roll(smooth, -step, axis=0) - smooth
            cross_ang = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
            angles = np.arctan2(np.abs(cross_ang), np.sum(before * after, axis=1))
        else:
            angles = np.zeros((n,), dtype=np.float64)
    else:
        pad = max(4, int(np.ceil(4.0 * sigma_s)))
        ext = _tangent_linear_pad(pts_xy, pad)
        d1 = gaussian_filter1d(ext, sigma_s, axis=0, order=1, mode="nearest")[pad:-pad] / ds
        d2 = gaussian_filter1d(ext, sigma_s, axis=0, order=2, mode="nearest")[pad:-pad] / (ds ** 2)
        smooth = gaussian_filter1d(ext, max(ds, sigma_eff) / ds, axis=0, mode="nearest")[pad:-pad]
        step = max(1, min(int(round(3.0 / ds)), max(1, n // 4)))
        angles = np.zeros((n,), dtype=np.float64)
        if n > 2 * step:
            b_vec = smooth[step : n - step] - smooth[: n - 2 * step]
            a_vec = smooth[2 * step : n] - smooth[step : n - step]
            cross_ang = b_vec[:, 0] * a_vec[:, 1] - b_vec[:, 1] * a_vec[:, 0]
            angles[step : n - step] = np.arctan2(np.abs(cross_ang), np.sum(b_vec * a_vec, axis=1))
            angles[:step] = angles[step]
            angles[-step:] = angles[-step - 1]

    # Floor speed norm at 0.25 (ideal arc-length curve has ||d1|| ~= 1) to prevent sub-pixel hairpin 0/0 singularities
    denom = np.maximum((d1 ** 2).sum(axis=1), 0.25 ** 2) ** 1.5
    k_left = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / denom

    # Determine inward foreground normal orientation (+1 if (-ty, tx) points into fg, -1 otherwise)
    d1_norm = np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-8)
    tang = d1 / d1_norm
    n_left = np.column_stack([-tang[:, 1], tang[:, 0]])

    h, w = sdf.shape[:2]
    probe_scores = np.zeros((n,), dtype=np.float64)
    for delta in (0.25, 0.50):
        p_plus = pts_xy + delta * n_left
        p_minus = pts_xy - delta * n_left
        rc_p = np.vstack([np.clip(p_plus[:, 1], 0, h - 1), np.clip(p_plus[:, 0], 0, w - 1)])
        rc_m = np.vstack([np.clip(p_minus[:, 1], 0, h - 1), np.clip(p_minus[:, 0], 0, w - 1)])
        s_p = map_coordinates(sdf, rc_p, order=1, mode="nearest")
        s_m = map_coordinates(sdf, rc_m, order=1, mode="nearest")
        if valid_mask is not None:
            vp = valid_mask[np.clip(np.rint(rc_p[0]).astype(int), 0, h - 1), np.clip(np.rint(rc_p[1]).astype(int), 0, w - 1)]
            vm = valid_mask[np.clip(np.rint(rc_m[0]).astype(int), 0, h - 1), np.clip(np.rint(rc_m[1]).astype(int), 0, w - 1)]
            both_v = vp & vm
            probe_scores += np.where(both_v, s_p - s_m, 0.0)
        else:
            probe_scores += (s_p - s_m)

    total_orient = float(np.median(probe_scores))
    if abs(total_orient) < 1e-4:
        total_orient = float(np.sum(probe_scores))
    orient_sign = 1.0 if total_orient >= 0.0 else -1.0
    if not np.any(np.abs(probe_scores) > 1e-4) and is_closed:
        # Thin 1-px structure fallback: check foreground shoelace orientation
        x, y = pts_xy[:, 0], pts_xy[:, 1]
        area2 = float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
        if abs(area2) > 1e-6:
            orient_sign = float(np.sign(area2))

    return (k_left * orient_sign).astype(np.float64), angles.astype(np.float64)


# ---------------------------------------------------------------------------
# Historical Baseline Wrapper (Preserved Strictly for Audited Comparison)
# ---------------------------------------------------------------------------

def resample_contour_legacy(mask: np.ndarray, spacing: float = 1.0) -> Optional[np.ndarray]:
    """Historical v3/FineTuned `resample_contour` (`RETR_EXTERNAL`, largest component, `arc >= 8.0`)."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    path = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
    path = np.vstack([path, path[0]])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] < 8.0:
        return None
    s = np.linspace(0.0, arc[-1], max(int(round(arc[-1] / spacing)), 8), endpoint=False)
    return np.column_stack([np.interp(s, arc, axis) for axis in path.T])


def extract_contours_legacy(
    mask: np.ndarray,
    sigma: float = 1.5,
    spacing: float = 1.0,
) -> ContourResult:
    """Runs the historical single-contour periodic-wrapped curvature extractor."""
    pts = resample_contour_legacy(mask, spacing=spacing)
    if pts is None:
        return ContourResult("legacy_external", (), float(sigma), float(spacing), 0, 0, 0)
    d1 = gaussian_filter1d(pts, sigma, axis=0, order=1, mode="wrap")
    d2 = gaussian_filter1d(pts, sigma, axis=0, order=2, mode="wrap")
    ds = max(float(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).mean()), 1e-6)
    d1, d2 = d1 / ds, d2 / (ds ** 2)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum((d1 ** 2).sum(axis=1), 1e-8) ** 1.5
    x, y = pts[:, 0], pts[:, 1]
    k_signed = k * float(np.sign(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) or 1.0)

    smooth = gaussian_filter1d(pts, 1.0, axis=0, mode="wrap")
    step = max(1, min(3, len(pts) // 4))
    before = smooth - np.roll(smooth, step, axis=0)
    after = np.roll(smooth, -step, axis=0) - smooth
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    angles = np.arctan2(np.abs(cross), np.sum(before * after, axis=1))
    comp = ContourComponent(
        points_xy=pts,
        is_closed=True,
        role="outer",
        depth=0,
        parent_idx=-1,
        arc_length_px=float(ds * len(pts)),
        signed_curvature=k_signed,
        turning_angle_rad=angles,
    )
    return ContourResult("legacy_external", (comp,), float(sigma), float(spacing), 1, 0, 0)


# ---------------------------------------------------------------------------
# Remediated Contour & Curvature Representations
# ---------------------------------------------------------------------------

def _extract_opencv_hierarchical(
    mask: np.ndarray,
    mode_flag: int,
    method_name: str,
    valid_mask: Optional[np.ndarray],
    sigma: float,
    spacing: float,
    border_buffer_px: int,
    min_arc_len: float,
) -> ContourResult:
    m_bool = mask > 0
    if valid_mask is not None:
        v_bool = valid_mask > 0
        m_work = m_bool & v_bool
    else:
        v_bool = np.ones_like(m_bool, dtype=bool)
        m_work = m_bool

    if not np.any(m_work):
        return ContourResult(method_name, (), float(sigma), float(spacing), 0, 0, 0)

    sdf = compute_subpixel_sdf(m_work, v_bool)
    valid_rim = _valid_frame_rim(v_bool, border_buffer_px=border_buffer_px)
    contours, hierarchy = cv2.findContours(m_work.astype(np.uint8), mode_flag, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return ContourResult(method_name, (), float(sigma), float(spacing), 0, 0, 0)

    hier = hierarchy[0]
    n_raw = len(contours)

    def _get_depth(idx: int) -> int:
        d = 0
        cur = int(hier[idx][3])
        seen = {idx}
        while cur != -1 and cur not in seen:
            seen.add(cur)
            d += 1
            cur = int(hier[cur][3])
        return d

    raw_depths = [_get_depth(i) for i in range(n_raw)]
    raw_to_comp: Dict[int, int] = {}
    built: List[ContourComponent] = []
    n_outer = 0
    n_holes = 0
    n_open = 0

    for raw_i in range(n_raw):
        raw_pts = contours[raw_i].reshape(-1, 2).astype(np.float64)
        depth = raw_depths[raw_i]
        parent_raw = int(hier[raw_i][3])
        parent_comp = raw_to_comp.get(parent_raw, -1)

        # Single-pixel / 2-pixel sub-arc micro-components (len < 3 vertices in findContours)
        if len(raw_pts) == 1:
            pt = raw_pts.copy()
            comp = ContourComponent(
                points_xy=pt,
                is_closed=True,
                role="outer" if depth % 2 == 0 else "hole",
                depth=depth,
                parent_idx=parent_comp,
                arc_length_px=1.0,
                signed_curvature=np.zeros((1,), dtype=np.float64),
                turning_angle_rad=np.zeros((1,), dtype=np.float64),
            )
            raw_to_comp[raw_i] = len(built)
            built.append(comp)
            n_outer += 1 if comp.role == "outer" else 0
            n_holes += 1 if comp.role == "hole" else 0
            continue

        pieces = _split_closed_loop_at_frame(raw_pts, valid_rim)
        for p_idx, (seg_xy, is_closed) in enumerate(pieces):
            res_pts, arc_len = _resample_polyline(
                seg_xy, is_closed=is_closed, spacing=spacing, min_arc_len=min_arc_len, min_points=5 if is_closed else 4
            )
            if res_pts is None:
                continue
            k_signed, ang = _signed_curvature_and_angles(res_pts, is_closed=is_closed, sigma=sigma, sdf=sdf, valid_mask=v_bool)
            if not is_closed:
                role = "open_arc"
                n_open += 1
            elif depth % 2 == 0:
                role = "outer"
                n_outer += 1
            else:
                role = "hole"
                n_holes += 1
            comp = ContourComponent(
                points_xy=res_pts,
                is_closed=is_closed,
                role=role,
                depth=depth,
                parent_idx=parent_comp,
                arc_length_px=arc_len,
                signed_curvature=k_signed,
                turning_angle_rad=ang,
            )
            if p_idx == 0:
                raw_to_comp[raw_i] = len(built)
            built.append(comp)

    return ContourResult(method_name, tuple(built), float(sigma), float(spacing), n_outer, n_holes, n_open)


def extract_contours_ccomp(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Two-level `RETR_CCOMP` extractor (outer + holes + multi-components + open border arcs)."""
    return _extract_opencv_hierarchical(
        mask=mask,
        mode_flag=cv2.RETR_CCOMP,
        method_name="retr_ccomp",
        valid_mask=valid_mask,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        min_arc_len=min_arc_len,
    )


def extract_contours_tree(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Full-hierarchy `RETR_TREE` extractor (nested depth tracking + open border arcs)."""
    return _extract_opencv_hierarchical(
        mask=mask,
        mode_flag=cv2.RETR_TREE,
        method_name="retr_tree",
        valid_mask=valid_mask,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        min_arc_len=min_arc_len,
    )


def extract_contours_marching_squares(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Subpixel Marching Squares (`skimage.measure.find_contours` level=0.5) extractor.

    Crops inside active valid-region bounds when rectangular (or trims at invalid rims when
    non-rectangular) so border-clipped contours terminate cleanly as open subpixel curves without
    wrapping along artificial frame chords, and 1-px thin structures never fold back onto themselves.
    """
    m_bool = mask > 0
    if valid_mask is not None:
        v_bool = valid_mask > 0
        m_work = m_bool & v_bool
    else:
        v_bool = np.ones_like(m_bool, dtype=bool)
        m_work = m_bool

    if not np.any(m_work):
        return ContourResult("marching_squares", (), float(sigma), float(spacing), 0, 0, 0)

    sdf = compute_subpixel_sdf(m_work, v_bool)
    vy, vx = np.nonzero(v_bool)
    y0, y1 = int(vy.min()), int(vy.max()) + 1
    x0, x1 = int(vx.min()), int(vx.max()) + 1
    sub_m = m_work[y0:y1, x0:x1].astype(np.float32)

    raw_loops = sk_find_contours(sub_m, level=0.5)
    is_rect_valid = bool(np.all(v_bool[y0:y1, x0:x1]))
    valid_rim = None if (is_rect_valid and border_buffer_px == 0) else _valid_frame_rim(v_bool, border_buffer_px=border_buffer_px)

    built: List[ContourComponent] = []
    n_outer = 0
    n_holes = 0
    n_open = 0

    for c_rc in raw_loops:
        # skimage returns (row, col) -> convert to global (x, y)
        pts_xy = np.column_stack([c_rc[:, 1] + x0, c_rc[:, 0] + y0]).astype(np.float64)
        closed_raw = bool(len(pts_xy) >= 3 and np.allclose(pts_xy[0], pts_xy[-1], atol=1e-6))

        if valid_rim is not None and closed_raw:
            pieces = _split_closed_loop_at_frame(pts_xy[:-1], valid_rim)
        elif valid_rim is not None and not closed_raw:
            # Open curve clipped further by non-rect valid_rim / safety buffer
            ix = np.clip(np.rint(pts_xy[:, 0]).astype(int), 0, valid_rim.shape[1] - 1)
            iy = np.clip(np.rint(pts_xy[:, 1]).astype(int), 0, valid_rim.shape[0] - 1)
            keep = ~valid_rim[iy, ix]
            pieces = []
            idx = 0
            while idx < len(pts_xy):
                if not keep[idx]:
                    idx += 1
                    continue
                end = idx
                while end < len(pts_xy) and keep[end]:
                    end += 1
                if end - idx >= 2:
                    pieces.append((pts_xy[idx:end], False))
                idx = end
        else:
            pieces = [(pts_xy, closed_raw)]

        for seg_xy, is_closed in pieces:
            res_pts, arc_len = _resample_polyline(
                seg_xy, is_closed=is_closed, spacing=spacing, min_arc_len=min_arc_len, min_points=5 if is_closed else 4
            )
            if res_pts is None:
                continue
            k_signed, ang = _signed_curvature_and_angles(res_pts, is_closed=is_closed, sigma=sigma, sdf=sdf, valid_mask=v_bool)
            if not is_closed:
                role = "open_arc"
                depth = 0
                n_open += 1
            else:
                # In skimage find_contours(..., level=0.5, positive_orientation="low"),
                # closed contours in global (x=col, y=row) wind with area2 > 0 for foreground outer regions
                # and area2 < 0 for enclosed background holes (exact down to 1x1 pinholes).
                raw_ring = seg_xy[:-1] if (len(seg_xy) >= 4 and np.allclose(seg_xy[0], seg_xy[-1], atol=1e-6)) else seg_xy
                rx, ry = raw_ring[:, 0], raw_ring[:, 1]
                area2_raw = float(np.sum(rx * np.roll(ry, -1) - ry * np.roll(rx, -1)))
                if area2_raw >= 0.0:
                    role = "outer"
                    depth = 0
                    n_outer += 1
                else:
                    role = "hole"
                    depth = 1
                    n_holes += 1

            built.append(
                ContourComponent(
                    points_xy=res_pts,
                    is_closed=is_closed,
                    role=role,
                    depth=depth,
                    parent_idx=-1,
                    arc_length_px=arc_len,
                    signed_curvature=k_signed,
                    turning_angle_rad=ang,
                )
            )

    return ContourResult("marching_squares", tuple(built), float(sigma), float(spacing), n_outer, n_holes, n_open)


def compute_sdf_hessian_curvature_map(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
) -> np.ndarray:
    """Computes implicit level-set curvature field `kappa = -div(grad(phi)/|grad(phi)|)` from SDF.

    Uses `phi > 0` inside foreground so `+kappa > 0` represents convex foreground boundaries
    and `-kappa < 0` represents concave bays or interior holes.
    """
    sdf = compute_subpixel_sdf(mask, valid_mask=valid_mask).astype(np.float64)
    phi = gaussian_filter(sdf, sigma=float(sigma), mode="nearest")
    py, px = np.gradient(phi)
    pyy, pyx = np.gradient(py)
    pxy, pxx = np.gradient(px)
    px2 = px * px
    py2 = py * py
    grad_norm3 = np.maximum(px2 + py2, 1e-8) ** 1.5
    kappa_map = -(pxx * py2 - 2.0 * px * py * pxy + pyy * px2) / grad_norm3
    return np.clip(kappa_map, -2.0, 2.0)


def extract_contours_sdf_hessian(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Samples `SDF Hessian` curvature field onto Marching Squares level-set coordinates."""
    ms = extract_contours_marching_squares(
        mask=mask,
        valid_mask=valid_mask,
        sigma=sigma,
        spacing=spacing,
        border_buffer_px=border_buffer_px,
        min_arc_len=min_arc_len,
    )
    if not ms.components:
        return ContourResult("sdf_hessian", (), float(sigma), float(spacing), 0, 0, 0)
    k_map = compute_sdf_hessian_curvature_map(mask, valid_mask=valid_mask, sigma=sigma)
    h, w = k_map.shape
    new_comps: List[ContourComponent] = []
    for c in ms.components:
        rc = np.vstack([np.clip(c.points_xy[:, 1], 0, h - 1), np.clip(c.points_xy[:, 0], 0, w - 1)])
        k_sampled = map_coordinates(k_map, rc, order=1, mode="nearest")
        new_comps.append(
            ContourComponent(
                points_xy=c.points_xy,
                is_closed=c.is_closed,
                role=c.role,
                depth=c.depth,
                parent_idx=c.parent_idx,
                arc_length_px=c.arc_length_px,
                signed_curvature=k_sampled.astype(np.float64),
                turning_angle_rad=c.turning_angle_rad,
            )
        )
    return ContourResult("sdf_hessian", tuple(new_comps), float(sigma), float(spacing), ms.n_outer, ms.n_holes, ms.n_open_arcs)


CANONICAL_CONTOUR_METHOD = "retr_tree"


def extract_contours(
    mask: np.ndarray,
    method: str = CANONICAL_CONTOUR_METHOD,
    valid_mask: Optional[np.ndarray] = None,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Unified dispatcher for historical and remediated Stage 4 contour/curvature extractors."""
    if method == "legacy_external":
        return extract_contours_legacy(mask, sigma=sigma, spacing=spacing)
    if method == "retr_ccomp":
        return extract_contours_ccomp(mask, valid_mask, sigma, spacing, border_buffer_px, min_arc_len)
    if method == "retr_tree":
        return extract_contours_tree(mask, valid_mask, sigma, spacing, border_buffer_px, min_arc_len)
    if method == "marching_squares":
        return extract_contours_marching_squares(mask, valid_mask, sigma, spacing, border_buffer_px, min_arc_len)
    if method == "sdf_hessian":
        return extract_contours_sdf_hessian(mask, valid_mask, sigma, spacing, border_buffer_px, min_arc_len)
    raise ValueError(f"Unknown contour method: {method}")


def project_contour_values_to_band(
    shape_hw: Tuple[int, int],
    contour_pts_xy: np.ndarray,
    point_values: np.ndarray,
    band_px: float = 2.0,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Maps continuous contour point values to valid pixels within `band_px` via exact cKDTree."""
    h, w = shape_hw
    v_bool = (valid_mask > 0) if valid_mask is not None else np.ones((h, w), dtype=bool)
    if len(contour_pts_xy) == 0 or not np.any(v_bool):
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.float32)

    tree = cKDTree(contour_pts_xy.astype(np.float64))
    vy, vx = np.nonzero(v_bool)
    query_xy = np.column_stack([vx.astype(np.float64), vy.astype(np.float64)])
    dists, nn_idx = tree.query(query_xy, workers=1)
    in_b = dists <= float(band_px)

    band = np.zeros((h, w), dtype=bool)
    val_map = np.zeros((h, w), dtype=np.float32)
    if np.any(in_b):
        by, bx = vy[in_b], vx[in_b]
        band[by, bx] = True
        val_map[by, bx] = np.asarray(point_values, dtype=np.float32)[nn_idx[in_b]]
    return band, val_map


def compute_border_weight_maps(
    mask: np.ndarray,
    kappa_refs: Sequence[float] = (0.20, 0.12),
    sigmas: Sequence[float] = (1.5, 3.0),
    valid_mask: Optional[np.ndarray] = None,
    method: str = CANONICAL_CONTOUR_METHOD,
    band_px: float = 2.0,
    alpha: float = 0.60,
    gain: float = 6.0,
) -> Dict[str, np.ndarray]:
    """Builds strictly `valid_mask`-confined, equal-sum normalized U/C/S/D border weight maps."""
    res_fine = extract_contours(mask, method=method, valid_mask=valid_mask, sigma=float(sigmas[0]))
    res_coarse = extract_contours(mask, method=method, valid_mask=valid_mask, sigma=float(sigmas[1]))

    h, w = mask.shape[:2]
    v_bool = (valid_mask > 0) if valid_mask is not None else np.ones((h, w), dtype=bool)
    pts_xy = res_fine.all_points_xy
    if len(pts_xy) == 0:
        # Degenerate fallback: uniform valid mask (or zeros if completely empty)
        u = np.zeros((h, w), dtype=np.float32)
        if np.any(v_bool):
            u[v_bool] = 1.0 / float(v_bool.sum())
        return {"U": u, "C": u.copy(), "S": u.copy(), "D": u.copy(), "band": v_bool.copy()}

    ang = res_fine.all_turning_angle
    r_fine = np.clip(np.abs(res_fine.all_signed_curvature) / max(float(kappa_refs[0]), 1e-6), 0.0, 1.0)
    k_coarse = res_coarse.all_signed_curvature
    if len(k_coarse) != len(pts_xy) and len(k_coarse) > 0:
        # Interpolate coarse curvature onto fine contour points by nearest coordinate
        _, nn = cKDTree(res_coarse.all_points_xy).query(pts_xy, workers=1)
        k_coarse = k_coarse[nn]
    elif len(k_coarse) == 0:
        k_coarse = np.zeros_like(r_fine)
    r_coarse = np.clip(np.abs(k_coarse) / max(float(kappa_refs[1]), 1e-6), 0.0, 1.0)
    r_multi = np.sqrt(r_fine * r_coarse)

    band, f_ang = project_contour_values_to_band((h, w), pts_xy, ang, band_px=band_px, valid_mask=v_bool)
    _, f_s = project_contour_values_to_band((h, w), pts_xy, r_fine, band_px=band_px, valid_mask=v_bool)
    _, f_d = project_contour_values_to_band((h, w), pts_xy, r_multi, band_px=band_px, valid_mask=v_bool)

    band_sum = float(band.sum())
    if band_sum <= 0.0:
        u = np.zeros((h, w), dtype=np.float32)
        if np.any(v_bool):
            u[v_bool] = 1.0 / float(v_bool.sum())
        return {"U": u, "C": u.copy(), "S": u.copy(), "D": u.copy(), "band": v_bool.copy()}

    u = (band.astype(np.float32) / band_sum).astype(np.float32)

    raw_c = band.astype(np.float32) * (1.0 + float(gain) * np.clip(f_ang / (np.pi / 2.0), 0.0, 1.0))
    w_c = (raw_c / max(float(raw_c.sum()), 1e-12)).astype(np.float32)

    def _blend(field: np.ndarray) -> np.ndarray:
        raw_r = band.astype(np.float32) * (1.0 + float(gain) * np.clip(field, 0.0, 1.0))
        r_norm = raw_r / max(float(raw_r.sum()), 1e-12)
        w_out = (1.0 - float(alpha)) * u + float(alpha) * r_norm
        return (w_out / max(float(w_out.sum()), 1e-12)).astype(np.float32)

    return {
        "U": u,
        "C": w_c,
        "S": _blend(f_s),
        "D": _blend(f_d),
        "band": band,
    }


# ---------------------------------------------------------------------------
# Synthetic Geometric Suite & Stage 4 Benchmark
# ---------------------------------------------------------------------------

def make_synthetic_test_suite(size: int = 128) -> Dict[str, Dict[str, Any]]:
    """Constructs all 10 required synthetic masks with analytic curvature & topology expectations."""
    sc = float(size) / 128.0
    t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    cx = cy = 64.0 * sc

    def _poly(pts: np.ndarray, val: int = 1, base: Optional[np.ndarray] = None) -> np.ndarray:
        out = np.zeros((size, size), dtype=np.uint8) if base is None else base.copy()
        cv2.fillPoly(out, [np.round(pts).astype(np.int32)], int(val))
        return out

    # 1. Circle R = 30 * sc (constant kappa = +1/R)
    r_c = 30.0 * sc
    m_circle = _poly(np.c_[cx + r_c * np.cos(t), cy + r_c * np.sin(t)]) > 0

    # 2. Ellipse a = 45 * sc, b = 18 * sc (kappa_max = a/b^2, kappa_min = b/a^2)
    ea, eb = 45.0 * sc, 18.0 * sc
    m_ellipse = _poly(np.c_[cx + ea * np.cos(t), cy + eb * np.sin(t)]) > 0

    # 3. Rotated Rectangle 60*sc x 40*sc (flat sides |k|~0, 4 corners k>0)
    m_rect = _poly(cv2.boxPoints(((cx, cy), (60.0 * sc, 40.0 * sc), 25.0))) > 0

    # 4. 6-point Star (alternating positive convex tips & negative concave valleys)
    r_star = 30.0 * sc + 12.0 * sc * np.cos(6.0 * t)
    m_star = _poly(np.c_[cx + r_star * np.cos(t), cy + r_star * np.sin(t)]) > 0

    # 5. Circle with deep sharp inward V-notch (negative curvature spike at notch apex)
    m_notch_u8 = _poly(np.c_[cx + 38.0 * sc * np.cos(t), cy + 38.0 * sc * np.sin(t)])
    notch_poly = np.array(
        [[cx - 6.0 * sc, cy + 40.0 * sc], [cx, cy + 20.0 * sc], [cx + 6.0 * sc, cy + 40.0 * sc]]
    )
    m_notch = _poly(notch_poly, val=0, base=m_notch_u8) > 0

    # 6. Circle with narrow outward peninsula tip (strong positive curvature spike at apex)
    m_tip_u8 = _poly(np.c_[cx + 34.0 * sc * np.cos(t), cy + 34.0 * sc * np.sin(t)])
    tip_poly = np.array(
        [[cx - 6.0 * sc, cy - 32.0 * sc], [cx, cy - 52.0 * sc], [cx + 6.0 * sc, cy - 32.0 * sc]]
    )
    m_tip = _poly(tip_poly, val=1, base=m_tip_u8) > 0

    # 7. Multi-component mask (main disk + medium satellite r=7 + tiny satellite r=2.5)
    m_multi = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_multi, (int(round(52 * sc)), int(round(64 * sc))), int(round(28 * sc)), 1, -1)
    cv2.circle(m_multi, (int(round(102 * sc)), int(round(40 * sc))), max(2, int(round(7 * sc))), 1, -1)
    cv2.circle(m_multi, (int(round(98 * sc)), int(round(94 * sc))), max(1, int(round(2.5 * sc))), 1, -1)
    m_multi_b = m_multi > 0

    # 8. Ring-shaped mask (outer R_out=42*sc, inner hole R_in=16*sc)
    r_out, r_in = 42.0 * sc, 16.0 * sc
    m_ring = _poly(np.c_[cx + r_out * np.cos(t), cy + r_out * np.sin(t)])
    m_ring = (_poly(np.c_[cx + r_in * np.cos(t), cy + r_in * np.sin(t)], val=0, base=m_ring)) > 0

    # 9. Thin structures (two lobes joined by 2-px horizontal neck + 2-px antenna)
    m_thin = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_thin, (int(round(38 * sc)), int(round(64 * sc))), int(round(16 * sc)), 1, -1)
    cv2.circle(m_thin, (int(round(88 * sc)), int(round(64 * sc))), int(round(14 * sc)), 1, -1)
    y_mid = int(round(64 * sc))
    m_thin[y_mid - 1 : y_mid + 1, int(round(52 * sc)) : int(round(76 * sc))] = 1
    m_thin[int(round(28 * sc)) : int(round(52 * sc)), int(round(88 * sc)) - 1 : int(round(88 * sc)) + 1] = 1
    m_thin_b = m_thin > 0

    # 10a. Border-clipped circle at native left edge x=0 (center at (18, 64), radius 38)
    r_clip = 38.0 * sc
    m_clipped_nat = _poly(np.c_[18.0 * sc + r_clip * np.cos(t), cy + r_clip * np.sin(t)]) > 0

    # 10b. Border-clipped circle inside padded letterbox valid_mask (y in [22..107), clipped at y=22)
    v_letter = np.zeros((size, size), dtype=bool)
    y0_v, y1_v = int(round(22 * sc)), int(round(107 * sc))
    v_letter[y0_v:y1_v, :] = True
    m_clipped_pad = (_poly(np.c_[cx + r_clip * np.cos(t), (y0_v + 14.0 * sc) + r_clip * np.sin(t)]) > 0) & v_letter

    ones = np.ones((size, size), dtype=bool)
    return {
        "circle": {"mask": m_circle, "valid": ones, "expected_k": 1.0 / r_c, "role": "circle"},
        "ellipse": {"mask": m_ellipse, "valid": ones, "expected_k_max": ea / (eb ** 2), "expected_k_min": eb / (ea ** 2)},
        "rectangle": {"mask": m_rect, "valid": ones},
        "star": {"mask": m_star, "valid": ones},
        "inward_notch": {"mask": m_notch, "valid": ones},
        "outward_tip": {"mask": m_tip, "valid": ones},
        "multiple_components": {"mask": m_multi_b, "valid": ones, "expected_n_outer": 3},
        "ring": {"mask": m_ring, "valid": ones, "expected_k_outer": 1.0 / r_out, "expected_k_hole": -1.0 / r_in},
        "thin_structures": {"mask": m_thin_b, "valid": ones},
        "border_clipped_native": {"mask": m_clipped_nat, "valid": ones, "expected_k": 1.0 / r_clip},
        "border_clipped_letterbox": {"mask": m_clipped_pad, "valid": v_letter, "expected_k": 1.0 / r_clip},
    }


def _endpoint_trim_slice(k_arr: np.ndarray, is_closed: bool, trim: int = 3) -> np.ndarray:
    """Drops trim points adjacent to cut endpoints on open arcs when computing interior arc fidelity."""
    if is_closed or len(k_arr) <= 2 * trim + 2:
        return k_arr
    return k_arr[trim:-trim]


def run_stage4_synthetic_benchmark(size: int = 128, sigma: float = 1.5) -> pd.DataFrame:
    """Evaluates all 5 contour/curvature methods on the 10-shape synthetic geometry suite."""
    suite = make_synthetic_test_suite(size=size)
    rows: List[Dict[str, Any]] = []
    for shape_name, item in suite.items():
        mask = item["mask"]
        valid = item["valid"]
        for method in CONTOUR_METHODS:
            res = extract_contours(mask, method=method, valid_mask=valid, sigma=sigma)
            all_k = res.all_signed_curvature
            outer_k = (
                np.concatenate([c.signed_curvature for c in res.components if c.role in ("outer", "open_arc")])
                if any(c.role in ("outer", "open_arc") for c in res.components)
                else np.zeros((0,))
            )
            hole_k = (
                np.concatenate([c.signed_curvature for c in res.components if c.role == "hole"])
                if any(c.role == "hole" for c in res.components)
                else np.zeros((0,))
            )
            interior_k = (
                np.concatenate([_endpoint_trim_slice(c.signed_curvature, c.is_closed) for c in res.components])
                if res.components
                else np.zeros((0,))
            )
            end_k = (
                np.concatenate(
                    [np.r_[c.signed_curvature[:3], c.signed_curvature[-3:]] for c in res.components if not c.is_closed and len(c.signed_curvature) >= 6]
                )
                if any((not c.is_closed and len(c.signed_curvature) >= 6) for c in res.components)
                else np.zeros((0,))
            )
            exp_k = item.get("expected_k", float("nan"))
            mean_k = float(interior_k.mean()) if len(interior_k) else float("nan")
            rel_err = float(abs(mean_k - exp_k) / abs(exp_k)) if (np.isfinite(exp_k) and np.isfinite(mean_k)) else float("nan")

            rows.append(
                {
                    "shape": shape_name,
                    "method": method,
                    "n_components": len(res.components),
                    "n_outer": res.n_outer,
                    "n_holes": res.n_holes,
                    "n_open_arcs": res.n_open_arcs,
                    "total_points": int(len(all_k)),
                    "kappa_mean": mean_k,
                    "kappa_median": float(np.median(all_k)) if len(all_k) else float("nan"),
                    "kappa_min": float(all_k.min()) if len(all_k) else float("nan"),
                    "kappa_max": float(all_k.max()) if len(all_k) else float("nan"),
                    "outer_k_mean": float(outer_k.mean()) if len(outer_k) else float("nan"),
                    "hole_k_mean": float(hole_k.mean()) if len(hole_k) else float("nan"),
                    "open_endpoint_max_abs_k": float(np.max(np.abs(end_k))) if len(end_k) else float("nan"),
                    "circle_rel_err": rel_err,
                }
            )
    return pd.DataFrame(rows)


def run_stage4_real_isic_benchmark(
    data_dir: Path,
    metadata_root: Path,
    historical_split_csv: Path,
    split_v2_csv: Path,
    per_image_stage3_csv: Path,
    output_dir: Path,
    target_size: int = 128,
    sigma: float = 1.5,
) -> Dict[str, Any]:
    """Benchmarks legacy vs remediated extractors on targeted real ISIC-2017 cohorts at 128x128."""
    import io
    from zipfile import ZipFile
    from PIL import Image
    from src.data_audit import load_archive_index
    from src.preprocessing import CANONICAL_PREPROCESS_METHOD, preprocess_mask

    output_dir.mkdir(parents=True, exist_ok=True)
    idx_df = load_archive_index(data_dir=data_dir, historical_split_csv=historical_split_csv, metadata_root=metadata_root)
    sv2 = pd.read_csv(split_v2_csv)[["id", "split"]].rename(columns={"id": "image_id", "split": "split_v2"})
    idx_df = idx_df.merge(sv2, on="image_id", how="left")

    # Select representative non-confirmation (dev + off_val_clean) real masks PLUS border-clipped/multi/holed examples
    # strictly from dev/off_val_clean (zero tuning on Test_v2; also log Test_v2 border/webbing stats audit-only separately).
    s3 = pd.read_csv(per_image_stage3_csv)
    s3_pa = s3[s3["method_tag"] == f"pad_area_t05_{target_size}"].set_index("image_id")

    dev_df = idx_df[idx_df["split_v2"].isin(["train", "validation", "internal_test", "off_val_clean"])].copy()
    dev_df["cc_proc"] = dev_df["image_id"].map(s3_pa["cc_proc"])
    dev_df["holes_proc"] = dev_df["image_id"].map(s3_pa["holes_proc"])
    dev_df["border_clipped_nat"] = dev_df["image_id"].map(s3_pa["border_clipped_nat"])

    chosen_ids: List[Tuple[str, str]] = []
    # Up to 30 multi-component (proc), 30 border-clipped, all holed in dev, plus 60 stratified clean dev masks
    for iid in dev_df[dev_df["cc_proc"] > 1]["image_id"].tolist()[:30]:
        chosen_ids.append((iid, "multi_comp_proc"))
    for iid in dev_df[dev_df["holes_proc"] > 0]["image_id"].tolist()[:30]:
        chosen_ids.append((iid, "has_holes_proc"))
    for iid in dev_df[dev_df["border_clipped_nat"] == True]["image_id"].tolist()[:40]:  # noqa: E712
        chosen_ids.append((iid, "border_clipped"))
    clean_pool = dev_df[(dev_df["cc_proc"] == 1) & (dev_df["holes_proc"] == 0) & (~dev_df["border_clipped_nat"])]
    for iid in clean_pool["image_id"].iloc[:: max(1, len(clean_pool) // 60)][:60].tolist():
        chosen_ids.append((iid, "clean_dev"))

    cohort_map: Dict[str, List[str]] = {}
    for iid, grp_lbl in chosen_ids:
        cohort_map.setdefault(iid, []).append(grp_lbl)
    unique_ids = list(cohort_map.keys())
    idx_sub = idx_df[idx_df["image_id"].isin(unique_ids)]

    rows: List[Dict[str, Any]] = []
    for mzip, grp in idx_sub.groupby("mask_zip", sort=False):
        with ZipFile(data_dir / mzip, "r") as mz:
            for rec in grp.itertuples(index=False):
                mask_arr = np.asarray(Image.open(io.BytesIO(mz.read(rec.mask_member))).convert("L")) > 127
                m_proc, v_proc, _ = preprocess_mask(mask_arr, method=CANONICAL_PREPROCESS_METHOD, target_size=target_size)
                # Compute true 8-CC, holes, and valid-rim touch on the processed mask
                from src.preprocessing import compute_mask_topology
                topo = compute_mask_topology(m_proc)
                rim = _valid_frame_rim(v_proc, border_buffer_px=0)
                touches_rim = bool(np.any(m_proc & rim))

                for method in CONTOUR_METHODS:
                    res = extract_contours(m_proc, method=method, valid_mask=v_proc, sigma=sigma)
                    all_k = res.all_signed_curvature
                    rows.append(
                        {
                            "image_id": rec.image_id,
                            "split_v2": rec.split_v2,
                            "cohorts": ";".join(cohort_map[rec.image_id]),
                            "cc_proc": topo["cc_8"],
                            "holes_proc": topo["holes_4"],
                            "touches_valid_rim": touches_rim,
                            "method": method,
                            "extracted_components": len(res.components),
                            "n_outer": res.n_outer,
                            "n_holes": res.n_holes,
                            "n_open_arcs": res.n_open_arcs,
                            "total_points": int(len(all_k)),
                            "max_abs_kappa": float(np.max(np.abs(all_k))) if len(all_k) else float("nan"),
                            "p95_abs_kappa": float(np.quantile(np.abs(all_k), 0.95)) if len(all_k) else float("nan"),
                            "p50_abs_kappa": float(np.quantile(np.abs(all_k), 0.50)) if len(all_k) else float("nan"),
                            "missed_hole": bool(topo["holes_4"] > 0 and res.n_holes == 0),
                            "missed_component": bool(topo["cc_8"] > 1 and res.n_outer < topo["cc_8"] and not touches_rim),
                        }
                    )

    real_df = pd.DataFrame(rows)
    real_path = output_dir / "stage4_real_isic_comparison.csv"
    real_df.to_csv(real_path, index=False)

    synth_df = run_stage4_synthetic_benchmark(size=target_size, sigma=sigma)
    synth_path = output_dir / "stage4_synthetic_comparison.csv"
    synth_df.to_csv(synth_path, index=False)

    # Aggregate summary by method across key real subsets
    summary_rows: List[Dict[str, Any]] = []
    sub_filters = [
        ("all_sampled_dev", pd.Series(True, index=real_df.index)),
        ("multi_comp_proc", real_df["cc_proc"] > 1),
        ("has_holes_proc", real_df["holes_proc"] > 0),
        ("touches_valid_rim", real_df["touches_valid_rim"] == True),  # noqa: E712
        ("clean_interior", (real_df["cc_proc"] == 1) & (real_df["holes_proc"] == 0) & (~real_df["touches_valid_rim"])),
    ]
    for sname, smask in sub_filters:
        sub_s = real_df.loc[smask]
        if sub_s.empty:
            continue
        for method in CONTOUR_METHODS:
            g = sub_s[sub_s["method"] == method]
            if g.empty:
                continue
            summary_rows.append(
                {
                    "slice": sname,
                    "method": method,
                    "n_images": int(len(g)),
                    "mean_components": float(g["extracted_components"].mean()),
                    "mean_outer": float(g["n_outer"].mean()),
                    "mean_holes": float(g["n_holes"].mean()),
                    "mean_open_arcs": float(g["n_open_arcs"].mean()),
                    "mean_total_points": float(g["total_points"].mean()),
                    "mean_p50_abs_kappa": float(g["p50_abs_kappa"].mean()),
                    "mean_p95_abs_kappa": float(g["p95_abs_kappa"].mean()),
                    "mean_max_abs_kappa": float(g["max_abs_kappa"].mean()),
                    "missed_hole_rate": float(g["missed_hole"].mean()),
                    "missed_comp_rate": float(g["missed_component"].mean()),
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "stage4_summary_comparison.csv"
    summary_df.to_csv(summary_path, index=False)

    return {
        "n_real_images": len(unique_ids),
        "synthetic_csv": str(synth_path),
        "real_isic_csv": str(real_path),
        "summary_csv": str(summary_path),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Stage 4 Contour Extraction & Curvature Benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--metadata-root", type=Path, default=Path(r"d:\MLPP project\Dataset"))
    parser.add_argument("--historical-split-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--split-v2-csv", type=Path, default=Path("data/C311_REMEDIATION_V1/split_v2.csv"))
    parser.add_argument("--per-image-stage3-csv", type=Path, default=Path("reports/C311_REMEDIATION_V1/preprocessing_per_image.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/C311_REMEDIATION_V1"))
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--sigma", type=float, default=1.5)
    args = parser.parse_args()

    res = run_stage4_real_isic_benchmark(
        data_dir=args.data_dir,
        metadata_root=args.metadata_root,
        historical_split_csv=args.historical_split_csv,
        split_v2_csv=args.split_v2_csv,
        per_image_stage3_csv=args.per_image_stage3_csv,
        output_dir=args.output_dir,
        target_size=args.target_size,
        sigma=args.sigma,
    )
    print(json.dumps(res, indent=2))
