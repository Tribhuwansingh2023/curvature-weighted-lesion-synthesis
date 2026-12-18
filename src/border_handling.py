"""Stage 5 Phase 5: Valid-region-aware border-clipped mask handling & buffered curvature estimation.

Tracks exact active `valid_mask` / `valid_box` regions after aspect-preserving padding, audits
border contact at native, 128x128, and 256x256 resolutions, excludes artificial image-frame
chords, applies configurable localized safety buffers (`border_buffer_px`) strictly around
boundary intersections (preserving non-touching contours), and generates the Stage 5
`border_clipped_manifest.csv` and `border_curvature_tests.csv` deliverables.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.curvature import (
    CANONICAL_CONTOUR_METHOD,
    ContourComponent,
    ContourResult,
    _resample_polyline,
    _signed_curvature_and_angles,
    _split_closed_loop_at_frame,
    _valid_frame_rim,
    compute_subpixel_sdf,
    extract_contours_legacy,
    project_contour_values_to_band,
)
from src.data_audit import load_archive_index
from src.preprocessing import LetterboxGeometry, compute_letterbox_geometry, preprocess_mask


BORDER_INTERSECTION_MODES = ("localized", "global_rim")


@dataclass(frozen=True)
class ValidRegionBorderAudit:
    """Exact border-contact summary of a binary mask relative to its valid image region."""

    shape_hw: Tuple[int, int]
    valid_box: Tuple[int, int, int, int]
    valid_rim: np.ndarray
    touches_top: bool
    touches_bottom: bool
    touches_left: bool
    touches_right: bool
    touches_any_valid_edge: bool
    legacy_canvas_touch: bool
    edge_contact_px: Dict[str, int]
    artificial_frame_perimeter_px: float
    n_intersections: int
    intersection_points_xy: np.ndarray
    touched_rim_mask: np.ndarray


def infer_valid_box(valid_mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Infers tight (y0, y1, x0, x1) half-open bounds of `valid_mask` in O(H+W) memory."""
    v = valid_mask > 0
    h, w = v.shape[:2]
    row_any = np.any(v, axis=1)
    if not np.any(row_any):
        return (0, h, 0, w)
    col_any = np.any(v, axis=0)
    ys = np.flatnonzero(row_any)
    xs = np.flatnonzero(col_any)
    return (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)


def _find_contour_rim_transitions(pts_xy: np.ndarray, valid_rim_0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Identifies per-vertex rim membership and exact transition junction coordinates on a closed trace."""
    ix = np.clip(np.rint(pts_xy[:, 0]).astype(int), 0, valid_rim_0.shape[1] - 1)
    iy = np.clip(np.rint(pts_xy[:, 1]).astype(int), 0, valid_rim_0.shape[0] - 1)
    on_rim = valid_rim_0[iy, ix]
    n = len(pts_xy)
    if n < 2 or not np.any(on_rim) or np.all(on_rim):
        return on_rim, np.zeros((0, 2), dtype=np.float64)
    nxt_rim = np.roll(on_rim, -1)
    # Transition edges: rim -> interior or interior -> rim
    junc_idx = np.flatnonzero(on_rim != nxt_rim)
    pts_j = []
    for idx in junc_idx.tolist():
        p_cur = pts_xy[idx] if on_rim[idx] else pts_xy[(idx + 1) % n]
        pts_j.append(p_cur)
    junc_xy = np.asarray(pts_j, dtype=np.float64).reshape(-1, 2) if pts_j else np.zeros((0, 2), dtype=np.float64)
    return on_rim, junc_xy


def audit_valid_region_borders(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    geom: Optional[LetterboxGeometry] = None,
) -> ValidRegionBorderAudit:
    """Audits mask contact against active `valid_mask` edges, frame arcs, and cut intersections."""
    m_bool = mask > 0
    h, w = m_bool.shape[:2]
    if valid_mask is None and geom is None:
        # Fast O(H+W) full-frame path (avoids allocating multi-megabyte full-res copies on native masks)
        top_px = int(m_bool[0, :].sum()) if h > 0 else 0
        bot_px = int(m_bool[-1, :].sum()) if h > 0 else 0
        lft_px = int(m_bool[:, 0].sum()) if w > 0 else 0
        rgt_px = int(m_bool[:, -1].sum()) if w > 0 else 0
        any_edge = (top_px + bot_px + lft_px + rgt_px) > 0
        rim_0 = np.zeros((h, w), dtype=bool)
        if h > 0 and w > 0:
            rim_0[0, :] = True
            rim_0[-1, :] = True
            rim_0[:, 0] = True
            rim_0[:, -1] = True
        touched_rim = m_bool & rim_0 if any_edge else np.zeros((h, w), dtype=bool)
        art_perim = 0.0
        junc_list: List[np.ndarray] = []
        if any_edge:
            contours, _ = cv2.findContours(m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                pts = cnt.reshape(-1, 2).astype(np.float64)
                on_rim, junc_xy = _find_contour_rim_transitions(pts, rim_0)
                if np.any(on_rim):
                    nxt = np.roll(pts, -1, axis=0)
                    nxt_on = np.roll(on_rim, -1)
                    both_rim = on_rim & nxt_on
                    if np.any(both_rim):
                        art_perim += float(np.linalg.norm(nxt[both_rim] - pts[both_rim], axis=1).sum())
                if len(junc_xy) > 0:
                    junc_list.append(junc_xy)
        junc_all = np.vstack(junc_list) if junc_list else np.zeros((0, 2), dtype=np.float64)
        return ValidRegionBorderAudit(
            shape_hw=(h, w),
            valid_box=(0, h, 0, w),
            valid_rim=rim_0,
            touches_top=top_px > 0,
            touches_bottom=bot_px > 0,
            touches_left=lft_px > 0,
            touches_right=rgt_px > 0,
            touches_any_valid_edge=any_edge,
            legacy_canvas_touch=any_edge,
            edge_contact_px={
                "top": top_px,
                "bottom": bot_px,
                "left": lft_px,
                "right": rgt_px,
                "total_rim_px": int(touched_rim.sum()),
            },
            artificial_frame_perimeter_px=float(art_perim),
            n_intersections=int(len(junc_all)),
            intersection_points_xy=junc_all,
            touched_rim_mask=touched_rim,
        )

    v_bool = (valid_mask > 0) if valid_mask is not None else geom.build_valid_mask()
    rim_0 = _valid_frame_rim(v_bool, border_buffer_px=0)
    y0, y1, x0, x1 = geom.valid_box if geom is not None else infer_valid_box(v_bool)
    m_work = m_bool & v_bool
    touched_rim = m_work & rim_0

    if np.any(v_bool):
        top_px = int((m_work[y0, x0:x1] & rim_0[y0, x0:x1]).sum())
        bot_px = int((m_work[y1 - 1, x0:x1] & rim_0[y1 - 1, x0:x1]).sum())
        lft_px = int((m_work[y0:y1, x0] & rim_0[y0:y1, x0]).sum())
        rgt_px = int((m_work[y0:y1, x1 - 1] & rim_0[y0:y1, x1 - 1]).sum())
    else:
        top_px = bot_px = lft_px = rgt_px = 0

    legacy_touch = bool(
        np.any(m_work)
        and (
            m_work[0, :].any()
            or m_work[-1, :].any()
            or m_work[:, 0].any()
            or m_work[:, -1].any()
        )
    )

    art_perim = 0.0
    junc_list: List[np.ndarray] = []
    if np.any(touched_rim):
        # RETR_EXTERNAL captures every foreground shell meeting valid_rim without scanning 5,000+ interior holes
        contours, _ = cv2.findContours(m_work.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            on_rim, junc_xy = _find_contour_rim_transitions(pts, rim_0)
            if np.any(on_rim):
                nxt = np.roll(pts, -1, axis=0)
                nxt_on = np.roll(on_rim, -1)
                both_rim = on_rim & nxt_on
                if np.any(both_rim):
                    art_perim += float(np.linalg.norm(nxt[both_rim] - pts[both_rim], axis=1).sum())
            if len(junc_xy) > 0:
                junc_list.append(junc_xy)

    junc_all = np.vstack(junc_list) if junc_list else np.zeros((0, 2), dtype=np.float64)
    return ValidRegionBorderAudit(
        shape_hw=(h, w),
        valid_box=(y0, y1, x0, x1),
        valid_rim=rim_0,
        touches_top=top_px > 0,
        touches_bottom=bot_px > 0,
        touches_left=lft_px > 0,
        touches_right=rgt_px > 0,
        touches_any_valid_edge=bool(np.any(touched_rim)),
        legacy_canvas_touch=legacy_touch,
        edge_contact_px={
            "top": top_px,
            "bottom": bot_px,
            "left": lft_px,
            "right": rgt_px,
            "total_rim_px": int(touched_rim.sum()),
        },
        artificial_frame_perimeter_px=float(art_perim),
        n_intersections=int(len(junc_all)),
        intersection_points_xy=junc_all,
        touched_rim_mask=touched_rim,
    )


def _trim_open_arc_near_intersections(
    seg_xy: np.ndarray,
    j_start_xy: np.ndarray,
    j_end_xy: np.ndarray,
    border_buffer_px: int,
) -> Optional[np.ndarray]:
    """Removes leading/trailing open-arc samples within `border_buffer_px` of frame intersections."""
    if border_buffer_px <= 0:
        return seg_xy
    if len(seg_xy) < 3:
        return None
    r = float(border_buffer_px) + 1e-6
    d_start = np.linalg.norm(seg_xy - j_start_xy[None, :], axis=1)
    d_end = np.linalg.norm(seg_xy - j_end_xy[None, :], axis=1)

    i0 = 0
    while i0 < len(seg_xy) and d_start[i0] <= r:
        i0 += 1
    i1 = len(seg_xy) - 1
    while i1 >= i0 and d_end[i1] <= r:
        i1 -= 1

    # Guard against short arcs whose interior enters the opposite endpoint's disk directly
    if i1 - i0 + 1 < 2:
        return None
    return seg_xy[i0 : i1 + 1]


def _split_closed_contour_localized(
    pts_xy: np.ndarray,
    valid_rim_0: np.ndarray,
    border_buffer_px: int,
) -> List[Tuple[np.ndarray, bool]]:
    """Splits only rim-intersecting closed loops and buffers exclusively around those intersections."""
    if len(pts_xy) == 0:
        return []
    ix = np.clip(np.rint(pts_xy[:, 0]).astype(int), 0, valid_rim_0.shape[1] - 1)
    iy = np.clip(np.rint(pts_xy[:, 1]).astype(int), 0, valid_rim_0.shape[0] - 1)
    on_rim = valid_rim_0[iy, ix]

    # Non-touching contours stay completely closed regardless of border_buffer_px
    if not np.any(on_rim):
        return [(pts_xy.astype(np.float64), True)]
    if np.all(on_rim):
        return []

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
        # Exact junction pixels flanking the open interior arc [i : j]
        j_start_xy = pts_rot[(i - 1) % n].astype(np.float64)
        j_end_xy = pts_rot[j % n].astype(np.float64)
        seg_xy = pts_rot[i:j].astype(np.float64)
        if border_buffer_px > 0:
            trimmed = _trim_open_arc_near_intersections(seg_xy, j_start_xy, j_end_xy, border_buffer_px)
            if trimmed is not None and len(trimmed) >= 2:
                segments.append((trimmed, False))
        elif len(seg_xy) >= 2:
            segments.append((seg_xy, False))
        i = j
    return segments


def extract_border_aware_contours(
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    method: str = CANONICAL_CONTOUR_METHOD,
    sigma: float = 1.5,
    spacing: float = 1.0,
    border_buffer_px: int = 0,
    intersection_mode: str = "localized",
    min_arc_len: float = 2.0,
) -> ContourResult:
    """Extracts contours cleanly excluding valid-frame arcs with configurable intersection buffering.

    Unlike `src.curvature`'s global rim erosion, `intersection_mode='localized'` splits ONLY
    contours that intersect the 1-px `valid_mask` boundary (`rim_0`) and buffers ONLY around
    those cut intersections so non-touching islands or lobes close to untouched walls stay intact.
    """
    if method == "legacy_external":
        return extract_contours_legacy(mask, sigma=sigma, spacing=spacing)
    if intersection_mode not in BORDER_INTERSECTION_MODES:
        raise ValueError(f"Unknown intersection_mode: {intersection_mode}")
    if method not in ("retr_tree", "retr_ccomp"):
        raise ValueError(f"extract_border_aware_contours supports retr_tree / retr_ccomp / legacy_external, got {method}")

    m_bool = mask > 0
    v_bool = (valid_mask > 0) if valid_mask is not None else np.ones_like(m_bool, dtype=bool)
    m_work = m_bool & v_bool
    if not np.any(m_work):
        return ContourResult(f"{method}_{intersection_mode}_b{border_buffer_px}", (), float(sigma), float(spacing), 0, 0, 0)

    sdf = compute_subpixel_sdf(m_work, v_bool)
    rim_0 = _valid_frame_rim(v_bool, border_buffer_px=0)
    rim_global = _valid_frame_rim(v_bool, border_buffer_px=int(max(0, border_buffer_px)))
    mode_flag = cv2.RETR_TREE if method == "retr_tree" else cv2.RETR_CCOMP

    contours, hierarchy = cv2.findContours(m_work.astype(np.uint8), mode_flag, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return ContourResult(f"{method}_{intersection_mode}_b{border_buffer_px}", (), float(sigma), float(spacing), 0, 0, 0)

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
    n_outer = n_holes = n_open = 0

    for raw_i in range(n_raw):
        raw_pts = contours[raw_i].reshape(-1, 2).astype(np.float64)
        depth = raw_depths[raw_i]
        parent_comp = raw_to_comp.get(int(hier[raw_i][3]), -1)

        if len(raw_pts) == 1:
            pt = raw_pts.copy()
            iy, ix = int(round(pt[0, 1])), int(round(pt[0, 0]))
            rim_check = rim_global if intersection_mode == "global_rim" else rim_0
            if 0 <= iy < rim_check.shape[0] and 0 <= ix < rim_check.shape[1] and rim_check[iy, ix]:
                continue
            role = "outer" if depth % 2 == 0 else "hole"
            comp = ContourComponent(
                points_xy=pt,
                is_closed=True,
                role=role,
                depth=depth,
                parent_idx=parent_comp,
                arc_length_px=1.0,
                signed_curvature=np.zeros((1,), dtype=np.float64),
                turning_angle_rad=np.zeros((1,), dtype=np.float64),
            )
            raw_to_comp[raw_i] = len(built)
            built.append(comp)
            n_outer += 1 if role == "outer" else 0
            n_holes += 1 if role == "hole" else 0
            continue

        if intersection_mode == "global_rim":
            pieces = _split_closed_loop_at_frame(raw_pts, rim_global)
        else:
            pieces = _split_closed_contour_localized(raw_pts, rim_0, border_buffer_px=int(max(0, border_buffer_px)))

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

    return ContourResult(
        method=f"{method}_{intersection_mode}_b{border_buffer_px}",
        components=tuple(built),
        sigma=float(sigma),
        spacing=float(spacing),
        n_outer=n_outer,
        n_holes=n_holes,
        n_open_arcs=n_open,
    )


def compute_buffered_border_weight_maps(
    mask: np.ndarray,
    kappa_refs: Sequence[float] = (0.20, 0.12),
    sigmas: Sequence[float] = (1.5, 3.0),
    valid_mask: Optional[np.ndarray] = None,
    method: str = CANONICAL_CONTOUR_METHOD,
    band_px: float = 2.0,
    alpha: float = 0.60,
    gain: float = 6.0,
    border_buffer_px: int = 1,
    intersection_mode: str = "localized",
    exclude_touched_rim_band: bool = True,
) -> Dict[str, Any]:
    """Computes `valid_mask`-confined U/C/S/D weight maps with localized intersection buffering.

    When `exclude_touched_rim_band=True` and the lesion touches `valid_rim`, artificial cut-wall
    pixels (`touched_rim_mask`) and pixels within `border_buffer_px` of cut junction coordinates
    are excluded from the spatial border band so weights remain strictly on genuine lesion contours.
    """
    h, w = mask.shape[:2]
    v_bool = (valid_mask > 0) if valid_mask is not None else np.ones((h, w), dtype=bool)
    audit = audit_valid_region_borders(mask, valid_mask=v_bool)

    res_fine = extract_border_aware_contours(
        mask,
        valid_mask=v_bool,
        method=method,
        sigma=float(sigmas[0]),
        border_buffer_px=border_buffer_px,
        intersection_mode=intersection_mode,
    )
    res_coarse = extract_border_aware_contours(
        mask,
        valid_mask=v_bool,
        method=method,
        sigma=float(sigmas[1]),
        border_buffer_px=border_buffer_px,
        intersection_mode=intersection_mode,
    )

    band_valid_domain = v_bool.copy()
    if exclude_touched_rim_band and audit.touches_any_valid_edge:
        # Exclude pixels right along the artificial frame chord + intersection buffer zone
        band_valid_domain[audit.touched_rim_mask] = False
        if border_buffer_px > 0 and len(audit.intersection_points_xy) > 0:
            yy, xx = np.nonzero(band_valid_domain)
            if len(yy) > 0:
                q_xy = np.column_stack([xx.astype(np.float64), yy.astype(np.float64)])
                d_junc, _ = cKDTree(audit.intersection_points_xy).query(q_xy, workers=1)
                in_buf = d_junc <= float(border_buffer_px)
                band_valid_domain[yy[in_buf], xx[in_buf]] = False

    pts_xy = res_fine.all_points_xy
    if len(pts_xy) == 0 or not np.any(band_valid_domain):
        fallback_dom = band_valid_domain if np.any(band_valid_domain) else v_bool
        u = np.zeros((h, w), dtype=np.float32)
        if np.any(fallback_dom):
            u[fallback_dom] = 1.0 / float(fallback_dom.sum())
        return {
            "U": u,
            "C": u.copy(),
            "S": u.copy(),
            "D": u.copy(),
            "band": fallback_dom.copy(),
            "audit": audit,
            "contours_fine": res_fine,
            "contours_coarse": res_coarse,
        }

    ang = res_fine.all_turning_angle
    r_fine = np.clip(np.abs(res_fine.all_signed_curvature) / max(float(kappa_refs[0]), 1e-6), 0.0, 1.0)
    k_coarse = res_coarse.all_signed_curvature
    if len(k_coarse) != len(pts_xy) and len(k_coarse) > 0:
        _, nn = cKDTree(res_coarse.all_points_xy).query(pts_xy, workers=1)
        k_coarse = k_coarse[nn]
    elif len(k_coarse) == 0:
        k_coarse = np.zeros_like(r_fine)
    r_coarse = np.clip(np.abs(k_coarse) / max(float(kappa_refs[1]), 1e-6), 0.0, 1.0)
    r_multi = np.sqrt(r_fine * r_coarse)

    band, f_ang = project_contour_values_to_band((h, w), pts_xy, ang, band_px=band_px, valid_mask=band_valid_domain)
    _, f_s = project_contour_values_to_band((h, w), pts_xy, r_fine, band_px=band_px, valid_mask=band_valid_domain)
    _, f_d = project_contour_values_to_band((h, w), pts_xy, r_multi, band_px=band_px, valid_mask=band_valid_domain)

    band_sum = float(band.sum())
    if band_sum <= 0.0:
        u = np.zeros((h, w), dtype=np.float32)
        if np.any(band_valid_domain):
            u[band_valid_domain] = 1.0 / float(band_valid_domain.sum())
        return {
            "U": u,
            "C": u.copy(),
            "S": u.copy(),
            "D": u.copy(),
            "band": band_valid_domain.copy(),
            "audit": audit,
            "contours_fine": res_fine,
            "contours_coarse": res_coarse,
        }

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
        "audit": audit,
        "contours_fine": res_fine,
        "contours_coarse": res_coarse,
    }


def make_border_synthetic_suite(size: int = 128) -> Dict[str, Dict[str, Any]]:
    """Builds 5 synthetic border-clipped test masks covering single/corner cuts, notches & near-wall islands."""
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    # 1. Clipped circle on 3:2 landscape letterbox valid region (y in [21, 107), x in [0, 128))
    geom = compute_letterbox_geometry(1500, 1000, size)
    valid_land = geom.build_valid_mask()
    y0, y1, x0, x1 = geom.valid_box

    r_disk = 36.0
    m1 = (np.hypot(xx - 64.0, yy - float(y0 + 10)) <= r_disk) & valid_land

    # 2. Corner-cut circle straddling top-left valid corner (x0, y0)
    m2 = (np.hypot(xx - float(x0 + 14), yy - float(y0 + 14)) <= 32.0) & valid_land

    # 3. Top-clipped disk + non-touching island 1 px from untouched bottom valid wall (y1 - 2)
    m3 = (np.hypot(xx - 64.0, yy - float(y0 + 8)) <= 24.0) & valid_land
    island = np.hypot(xx - 92.0, yy - float(y1 - 6)) <= 4.0  # closest pixel at y1 - 2 (1 px gap before rim y1 - 1)
    m3 = (m3 | island) & valid_land

    # 4. Left-clipped disk on portrait valid frame with sharp genuine interior inward notch
    geom_p = compute_letterbox_geometry(1000, 1500, size)
    valid_port = geom_p.build_valid_mask()
    py0, py1, px0, px1 = geom_p.valid_box
    m4 = (np.hypot(xx - float(px0 + 10), yy - 64.0) <= 34.0) & valid_port
    notch = np.array([[px0 + 46, 56], [px0 + 26, 64], [px0 + 46, 72]], dtype=np.int32)
    m4_u8 = m4.astype(np.uint8) * 255
    cv2.fillPoly(m4_u8, [notch], 0)
    m4 = (m4_u8 > 127) & valid_port

    # 5. Grazing shallow-angle border touch on full frame
    valid_full = np.ones((size, size), dtype=bool)
    # Ellipse barely grazing y = 0 from x = 35..93
    m5 = (((xx - 64.0) / 48.0) ** 2 + ((yy - 18.0) / 20.0) ** 2) <= 1.0

    return {
        "clipped_circle_landscape": {"mask": m1, "valid": valid_land, "expected_k": 1.0 / r_disk, "expected_open": 1, "expected_closed": 0},
        "clipped_corner_landscape": {"mask": m2, "valid": valid_land, "expected_k": 1.0 / 32.0, "expected_open": 1, "expected_closed": 0},
        "clipped_plus_near_wall_island": {"mask": m3, "valid": valid_land, "expected_k": None, "expected_open": 1, "expected_closed": 1},
        "clipped_notch_portrait": {"mask": m4, "valid": valid_port, "expected_k": None, "expected_open": 1, "expected_closed": 0},
        "clipped_grazing_full": {"mask": m5, "valid": valid_full, "expected_k": None, "expected_open": 1, "expected_closed": 0},
    }


def _manifest_worker(args: tuple) -> List[Dict[str, Any]]:
    cv2.setNumThreads(1)
    data_dir_str, mzip_name, recs = args
    out: List[Dict[str, Any]] = []
    with ZipFile(Path(data_dir_str) / mzip_name) as mz:
        for r in recs:
            buf = np.frombuffer(mz.read(r["mask_member"]), dtype=np.uint8)
            mu8 = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            del buf
            if mu8 is None:
                raise RuntimeError(f"Failed mask decode: {r['image_id']}")
            m_nat = mu8 > 127
            h_nat, w_nat = m_nat.shape[:2]

            nat_audit = audit_valid_region_borders(m_nat)

            g_128 = compute_letterbox_geometry(w_nat, h_nat, 128)
            g_256 = compute_letterbox_geometry(w_nat, h_nat, 256)
            v_128 = g_128.build_valid_mask()
            v_256 = g_256.build_valid_mask()

            m_f32 = m_nat.astype(np.float32)
            del m_nat
            i128 = cv2.INTER_AREA if min(h_nat, w_nat) >= max(g_128.inner_w, g_128.inner_h) else cv2.INTER_LINEAR
            i256 = cv2.INTER_AREA if min(h_nat, w_nat) >= max(g_256.inner_w, g_256.inner_h) else cv2.INTER_LINEAR
            m_128 = np.zeros((128, 128), dtype=bool)
            m_128[g_128.y0 : g_128.y1, g_128.x0 : g_128.x1] = cv2.resize(m_f32, (g_128.inner_w, g_128.inner_h), interpolation=i128) >= 0.50
            m_256 = np.zeros((256, 256), dtype=bool)
            m_256[g_256.y0 : g_256.y1, g_256.x0 : g_256.x1] = cv2.resize(m_f32, (g_256.inner_w, g_256.inner_h), interpolation=i256) >= 0.50
            del m_f32

            # Nearest mask matching Pillow ImageOps.pad(..., NEAREST)
            from PIL import Image, ImageOps
            mu8_bin = np.where(mu8 > 127, np.uint8(255), np.uint8(0))
            del mu8
            m_near128 = np.asarray(ImageOps.pad(Image.fromarray(mu8_bin, mode="L"), (128, 128), method=Image.Resampling.NEAREST, color=0)) > 127
            del mu8_bin

            a_128 = audit_valid_region_borders(m_128, v_128, g_128)
            a_near128 = audit_valid_region_borders(m_near128, v_128, g_128)
            a_256 = audit_valid_region_borders(m_256, v_256, g_256)

            n_open_128 = 0
            if a_128.touches_any_valid_edge:
                c128 = extract_border_aware_contours(m_128, v_128, method="retr_tree", border_buffer_px=1, intersection_mode="localized")
                n_open_128 = int(c128.n_open_arcs)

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
                    "is_landscape": bool(w_nat > h_nat),
                    "valid_box_128": f"{g_128.y0}:{g_128.y1},{g_128.x0}:{g_128.x1}",
                    "valid_box_256": f"{g_256.y0}:{g_256.y1},{g_256.x0}:{g_256.x1}",
                    "bc_nat": nat_audit.touches_any_valid_edge,
                    "nat_top": nat_audit.touches_top,
                    "nat_bottom": nat_audit.touches_bottom,
                    "nat_left": nat_audit.touches_left,
                    "nat_right": nat_audit.touches_right,
                    "nat_contact_px": nat_audit.edge_contact_px["total_rim_px"],
                    "nat_intersections": nat_audit.n_intersections,
                    "bc_pad_area_128": a_128.touches_any_valid_edge,
                    "bc_pad_near_128": a_near128.touches_any_valid_edge,
                    "legacy_canvas_touch_128": a_128.legacy_canvas_touch,
                    "pad128_contact_px": a_128.edge_contact_px["total_rim_px"],
                    "pad128_intersections": a_128.n_intersections,
                    "pad128_art_perim_px": round(a_128.artificial_frame_perimeter_px, 3),
                    "pad128_open_arcs_b1": n_open_128,
                    "bc_pad_area_256": a_256.touches_any_valid_edge,
                    "pad256_contact_px": a_256.edge_contact_px["total_rim_px"],
                    "pad256_intersections": a_256.n_intersections,
                    "pad256_art_perim_px": round(a_256.artificial_frame_perimeter_px, 3),
                }
            )
    return out


def generate_border_clipped_manifest(
    data_dir: Path,
    metadata_root: Path,
    historical_split_csv: Path,
    split_v2_csv: Path,
    test_v2_manifest_csv: Path,
    output_csv: Path,
    workers: int = 4,
) -> pd.DataFrame:
    """Audits all 2,750 ISIC-2017 PNG masks at native, 128x128, and 256x256 valid regions."""
    idx = load_archive_index(data_dir, historical_split_csv, metadata_root)
    sv2 = pd.read_csv(split_v2_csv)[["id", "split"]].rename(columns={"id": "image_id", "split": "split_v2"})
    t2m = pd.read_csv(test_v2_manifest_csv)[["image_id", "in_confirm_n600", "in_confirm_clean"]]
    idx = idx.merge(sv2, on="image_id", how="left").merge(t2m, on="image_id", how="left")
    idx["split_v2"] = idx["split_v2"].fillna("")
    idx["in_confirm_n600"] = idx["in_confirm_n600"].fillna(False).astype(bool)
    idx["in_confirm_clean"] = idx["in_confirm_clean"].fillna(False).astype(bool)

    tasks = []
    for mzip, grp in idx.groupby("mask_zip", sort=False):
        recs = grp[["image_id", "source_archive", "historical_split", "split_v2", "in_confirm_n600", "in_confirm_clean", "mask_member"]].to_dict("records")
        for i in range(0, len(recs), 25):
            tasks.append((str(data_dir), str(mzip), recs[i : i + 25]))

    rows: List[Dict[str, Any]] = []
    done = 0
    next_p = 200
    t0 = time.perf_counter()
    from concurrent.futures import FIRST_COMPLETED, wait

    with ProcessPoolExecutor(max_workers=max(1, min(workers, os.cpu_count() or 2))) as ex:
        pending = iter(tasks)
        active: Dict[Any, int] = {}
        for _ in range(max(2, min(workers * 2, len(tasks)))):
            t = next(pending, None)
            if t is None:
                break
            active[ex.submit(_manifest_worker, t)] = 1
        while active:
            done_f, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
            for fut in done_f:
                active.pop(fut)
                res = fut.result()
                rows.extend(res)
                done += len(res)
                if done >= next_p or done == len(idx):
                    print(f"[border-manifest] {done}/{len(idx)} in {time.perf_counter() - t0:.1f}s", flush=True)
                    while next_p <= done:
                        next_p += 200
                t = next(pending, None)
                if t is not None:
                    active[ex.submit(_manifest_worker, t)] = 1

    df = pd.DataFrame(rows).sort_values(["source_archive", "image_id"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def run_border_curvature_tests(
    data_dir: Path,
    manifest_df: pd.DataFrame,
    output_csv: Path,
    metadata_root: Path,
    historical_split_csv: Path,
) -> pd.DataFrame:
    """Runs synthetic + real dev/off_val border-clipped ablation across intersection buffer rules."""
    idx = load_archive_index(data_dir, historical_split_csv, metadata_root)
    rows: List[Dict[str, Any]] = []

    configs = [
        ("legacy_external", "legacy", 0, False),
        ("retr_tree_global_buf0", "global_rim", 0, False),
        ("retr_tree_global_buf1", "global_rim", 1, False),
        ("retr_tree_global_buf2", "global_rim", 2, False),
        ("retr_tree_local_buf0", "localized", 0, True),
        ("retr_tree_local_buf1", "localized", 1, True),
        ("retr_tree_local_buf2", "localized", 2, True),
        ("retr_tree_local_buf3", "localized", 3, True),
    ]

    # 1. Synthetic ground-truth suite
    syn_suite = make_border_synthetic_suite(size=128)
    for name, item in syn_suite.items():
        m, v = item["mask"], item["valid"]
        audit = audit_valid_region_borders(m, valid_mask=v)
        # Interior points far (>4 px) from valid_rim to measure uncorrupted curvature bias
        interior_safe = ~_valid_frame_rim(v, border_buffer_px=4)
        for tag, mode_str, buf, excl_band in configs:
            if mode_str == "legacy":
                res = extract_contours_legacy(m, sigma=2.5)
                pts = res.all_points_xy
                k = res.all_signed_curvature
                # Legacy unmasked weights spill onto rim
                from src.curvature import compute_border_weight_maps
                wm = compute_border_weight_maps(m, valid_mask=None, method="legacy_external")
                w_d = wm["D"]
            else:
                res = extract_border_aware_contours(
                    m, valid_mask=v, method="retr_tree", sigma=2.5, border_buffer_px=buf, intersection_mode=mode_str
                )
                wm = compute_buffered_border_weight_maps(
                    m, valid_mask=v, method="retr_tree", border_buffer_px=buf, intersection_mode=mode_str, exclude_touched_rim_band=excl_band
                )
                pts = res.all_points_xy
                k = res.all_signed_curvature
                w_d = wm["D"]

            rim_weight = float(w_d[audit.touched_rim_mask].sum()) if np.any(audit.touched_rim_mask) else 0.0
            invalid_weight = float(w_d[~v].sum()) if np.any(~v) else 0.0
            max_abs_k = float(np.max(np.abs(k))) if len(k) > 0 else 0.0
            p95_abs_k = float(np.quantile(np.abs(k), 0.95)) if len(k) > 0 else 0.0
            int_err = np.nan
            if item["expected_k"] is not None and len(pts) > 0:
                ix = np.clip(np.rint(pts[:, 0]).astype(int), 0, 127)
                iy = np.clip(np.rint(pts[:, 1]).astype(int), 0, 127)
                safe_mask = interior_safe[iy, ix]
                if np.any(safe_mask):
                    int_err = float(np.abs(np.mean(k[safe_mask]) - float(item["expected_k"])))
            rows.append(
                {
                    "cohort": "synthetic",
                    "sample_id": name,
                    "method_tag": tag,
                    "intersection_mode": mode_str,
                    "border_buffer_px": buf,
                    "exclude_rim_band": excl_band,
                    "n_outer": res.n_outer,
                    "n_holes": res.n_holes,
                    "n_open_arcs": res.n_open_arcs,
                    "total_points": len(pts),
                    "max_abs_kappa": max_abs_k,
                    "p95_abs_kappa": p95_abs_k,
                    "interior_mean_abs_err": int_err,
                    "touched_rim_weight": rim_weight,
                    "invalid_pad_weight": invalid_weight,
                    "total_valid_weight": float(w_d[v].sum()),
                }
            )

    # 2. Real ISIC-2017 non-confirmation border-clipped masks (Train2000 + OffVal150 only; Test_v2 untouched)
    dev_bc_ids = set(
        manifest_df.loc[
            (manifest_df["source_archive"] != "test_v2") & (manifest_df["bc_pad_area_128"]),
            "image_id",
        ].tolist()
    )
    dev_rows = idx[idx["image_id"].isin(dev_bc_ids)]
    for mzip, grp in dev_rows.groupby("mask_zip", sort=False):
        with ZipFile(data_dir / mzip) as mz:
            for r in grp.itertuples():
                buf_b = np.frombuffer(mz.read(r.mask_member), dtype=np.uint8)
                mu8 = cv2.imdecode(buf_b, cv2.IMREAD_GRAYSCALE)
                m_nat = mu8 > 127
                m_128, v_128, _ = preprocess_mask(m_nat, "pad_area_t05", 128)
                audit = audit_valid_region_borders(m_128, valid_mask=v_128)
                for tag, mode_str, buf, excl_band in configs:
                    if mode_str == "legacy":
                        res = extract_contours_legacy(m_128, sigma=1.5)
                        from src.curvature import compute_border_weight_maps
                        w_d = compute_border_weight_maps(m_128, valid_mask=None, method="legacy_external")["D"]
                    else:
                        res = extract_border_aware_contours(
                            m_128, valid_mask=v_128, method="retr_tree", sigma=1.5, border_buffer_px=buf, intersection_mode=mode_str
                        )
                        w_d = compute_buffered_border_weight_maps(
                            m_128, valid_mask=v_128, method="retr_tree", border_buffer_px=buf, intersection_mode=mode_str, exclude_touched_rim_band=excl_band
                        )["D"]
                    k = res.all_signed_curvature
                    rows.append(
                        {
                            "cohort": f"real_dev_{r.source_archive}",
                            "sample_id": r.image_id,
                            "method_tag": tag,
                            "intersection_mode": mode_str,
                            "border_buffer_px": buf,
                            "exclude_rim_band": excl_band,
                            "n_outer": res.n_outer,
                            "n_holes": res.n_holes,
                            "n_open_arcs": res.n_open_arcs,
                            "total_points": len(res.all_points_xy),
                            "max_abs_kappa": float(np.max(np.abs(k))) if len(k) > 0 else 0.0,
                            "p95_abs_kappa": float(np.quantile(np.abs(k), 0.95)) if len(k) > 0 else 0.0,
                            "interior_mean_abs_err": np.nan,
                            "touched_rim_weight": float(w_d[audit.touched_rim_mask].sum()) if np.any(audit.touched_rim_mask) else 0.0,
                            "invalid_pad_weight": float(w_d[~v_128].sum()) if np.any(~v_128) else 0.0,
                            "total_valid_weight": float(w_d[v_128].sum()),
                        }
                    )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    import argparse

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description="Stage 5 Phase 5 Border-Clipped Audit & Curvature Tests")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--metadata-root", type=Path, default=Path(r"d:\MLPP project\Dataset"))
    parser.add_argument("--historical-split-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--split-v2-csv", type=Path, default=Path("data/C311_REMEDIATION_V1/split_v2.csv"))
    parser.add_argument("--test-v2-manifest-csv", type=Path, default=Path("data/C311_REMEDIATION_V1/test_v2_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/C311_REMEDIATION_V1"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t_start = time.perf_counter()
    df_m = generate_border_clipped_manifest(
        data_dir=args.data_dir,
        metadata_root=args.metadata_root,
        historical_split_csv=args.historical_split_csv,
        split_v2_csv=args.split_v2_csv,
        test_v2_manifest_csv=args.test_v2_manifest_csv,
        output_csv=args.output_dir / "border_clipped_manifest.csv",
        workers=args.workers,
    )
    print(f"Manifest saved: {len(df_m)} rows ({time.perf_counter() - t_start:.1f}s)", flush=True)
    df_t = run_border_curvature_tests(
        data_dir=args.data_dir,
        manifest_df=df_m,
        output_csv=args.output_dir / "border_curvature_tests.csv",
        metadata_root=args.metadata_root,
        historical_split_csv=args.historical_split_csv,
    )
    print(f"Curvature tests saved: {len(df_t)} rows (total {time.perf_counter() - t_start:.1f}s)", flush=True)
