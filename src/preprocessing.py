"""Aspect-preserving preprocessing, topology-aware mask resampling, and full-res topology evaluation."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import io
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class LetterboxGeometry:
    """Stores exact coordinate mapping between native images and padded square tensors."""

    src_w: int
    src_h: int
    target_size: int
    scale: float
    inner_w: int
    inner_h: int
    x0: int
    y0: int

    @property
    def x1(self) -> int:
        return self.x0 + self.inner_w

    @property
    def y1(self) -> int:
        return self.y0 + self.inner_h

    @property
    def valid_box(self) -> Tuple[int, int, int, int]:
        """Returns (y0, y1, x0, x1) half-open bounds inside target_size canvas."""
        return (self.y0, self.y1, self.x0, self.x1)

    def build_valid_mask(self) -> np.ndarray:
        """Returns boolean valid-region mask matching active content box."""
        valid = np.zeros((self.target_size, self.target_size), dtype=bool)
        valid[self.y0 : self.y1, self.x0 : self.x1] = True
        return valid


def compute_letterbox_geometry(src_w: int, src_h: int, target_size: int) -> LetterboxGeometry:
    """Computes deterministic aspect-preserving centering matching ImageOps.pad(..., centering=(0.5, 0.5))."""
    if src_w <= 0 or src_h <= 0 or target_size <= 0:
        raise ValueError(f"Invalid dimensions: {(src_w, src_h)} -> {target_size}")
    im_ratio = src_w / src_h
    dest_ratio = 1.0
    if im_ratio != dest_ratio:
        if im_ratio > dest_ratio:
            inner_w = int(target_size)
            inner_h = max(1, min(target_size, int(round(src_h / src_w * target_size))))
        else:
            inner_w = max(1, min(target_size, int(round(src_w / src_h * target_size))))
            inner_h = int(target_size)
    else:
        inner_w = int(target_size)
        inner_h = int(target_size)
    scale = min(target_size / float(src_w), target_size / float(src_h))
    x0 = int(round((target_size - inner_w) * 0.5))
    y0 = int(round((target_size - inner_h) * 0.5))
    return LetterboxGeometry(
        src_w=int(src_w),
        src_h=int(src_h),
        target_size=int(target_size),
        scale=float(scale),
        inner_w=inner_w,
        inner_h=inner_h,
        x0=x0,
        y0=y0,
    )


def _bin_bounds(n_src: int, n_dst: int) -> Tuple[np.ndarray, np.ndarray]:
    """Computes start/end source index ranges for each coarse pixel index."""
    edges = np.floor(np.linspace(0, n_src, n_dst + 1)).astype(np.int32)
    starts = edges[:-1]
    ends = np.maximum(starts + 1, edges[1:])
    ends = np.minimum(ends, n_src)
    return starts, ends


def _can_punch_hole_pixel_preserve_cc(out: np.ndarray, ry: int, rx: int, cc_before_box: List[Optional[int]]) -> bool:
    """Checks via O(1) 3x3 local 8-connectivity whether clearing out[ry, rx] keeps global cc_8 invariant."""
    oh, ow = out.shape
    py0, py1 = max(0, ry - 1), min(oh, ry + 2)
    px0, px1 = max(0, rx - 1), min(ow, rx + 2)
    patch = out[py0:py1, px0:px1].astype(np.uint8)
    patch[ry - py0, rx - px0] = 0
    if not np.any(patch):
        return False  # Do not erase an isolated 1-pixel component
    local_n, _ = cv2.connectedComponents(patch, connectivity=8)
    if local_n == 2:
        # All 8-neighbors remain connected inside the 3x3 neighborhood -> global cc_8 strictly unchanged
        return True
    if cc_before_box[0] is None:
        cc_before_box[0] = int(cv2.connectedComponents(out.astype(np.uint8), connectivity=8)[0])
    out[ry, rx] = False
    new_cc = int(cv2.connectedComponents(out.astype(np.uint8), connectivity=8)[0])
    out[ry, rx] = True
    return new_cc == cc_before_box[0]


def _extract_native_topo_info(m_bool: np.ndarray) -> Dict[str, Any]:
    """Extracts 8-connected components and 4-connected interior holes once per native mask."""
    h, w = m_bool.shape[:2]
    m_u8 = m_bool.astype(np.uint8)
    cc_n, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    m_pad = np.pad(m_u8, 1, constant_values=0)
    bg_n, bg_lbl, bg_stats, _ = cv2.connectedComponentsWithStats((1 - m_pad).astype(np.uint8), connectivity=4)
    return {
        "h": h,
        "w": w,
        "cc_n": int(cc_n),
        "cc_lbl": cc_lbl,
        "cc_stats": cc_stats,
        "bg_n": int(bg_n),
        "bg_lbl": bg_lbl,
        "bg_stats": bg_stats,
    }


def resample_mask_topology_aware(
    mask_bin: np.ndarray,
    inner_w: int,
    inner_h: int,
    threshold: float = 0.50,
    nat_topo_info: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Downsamples a binary mask while preserving genuine components, thin bridges, and interior holes.

    Uses continuous INTER_AREA coverage p in [0, 1] alongside coarse spatial bin mapping from native
    components/holes so genuine small islands and thin webs are preserved without morphological dilation.
    """
    h, w = mask_bin.shape[:2]
    m_bool = mask_bin.astype(bool)
    if (h, w) == (inner_h, inner_w):
        return m_bool.copy()

    cov = cv2.resize(m_bool.astype(np.float32), (inner_w, inner_h), interpolation=cv2.INTER_AREA)
    out = cov >= float(threshold)

    # Map every native pixel to its coarse bin coordinate (vectorized)
    row_to_r = np.minimum(inner_h - 1, (np.arange(h, dtype=np.int64) * inner_h) // h)
    col_to_c = np.minimum(inner_w - 1, (np.arange(w, dtype=np.int64) * inner_w) // w)

    if nat_topo_info is None:
        nat_topo_info = _extract_native_topo_info(m_bool)
    nat_cc_num = nat_topo_info["cc_n"]
    nat_cc = nat_topo_info["cc_lbl"]
    nat_stats = nat_topo_info["cc_stats"]

    # 1. Restore lost or fragmented native 8-connected components
    out_cc_num, _ = cv2.connectedComponents(out.astype(np.uint8), connectivity=8)
    if not (nat_cc_num == 2 and out_cc_num == 2):
        n_bins = inner_h * inner_w
        for cid in range(1, nat_cc_num):
            bx, by, bw, bh, _ = nat_stats[cid]
            if int(bw) * int(bh) <= 8192 and (row_to_r[by] == row_to_r[by + bh - 1]) and (col_to_c[bx] == col_to_c[bx + bw - 1]):
                ur = int(row_to_r[by])
                uc = int(col_to_c[bx])
                if not out[ur, uc]:
                    out[ur, uc] = True
                continue
            sub_ys, sub_xs = np.nonzero(nat_cc[by : by + bh, bx : bx + bw] == cid)
            ys = sub_ys + by
            xs = sub_xs + bx
            flat_bins = row_to_r[ys] * inner_w + col_to_c[xs]
            if flat_bins.size <= 8192:
                uniq_bins = np.unique(flat_bins)
            else:
                uniq_bins = np.flatnonzero(np.bincount(flat_bins, minlength=n_bins))
            urs, ucs = uniq_bins // inner_w, uniq_bins % inner_w

            # Active coarse pixels overlapping this native component
            in_comp = np.zeros((inner_h, inner_w), dtype=bool)
            in_comp[urs, ucs] = True

            active_in_c = out & in_comp
            if not np.any(active_in_c):
                # Component vanished under thresholding: restore highest-coverage pixel inside its footprint
                best_idx = int(np.argmax(cov[urs, ucs]))
                out[urs[best_idx], ucs[best_idx]] = True
                active_in_c[urs[best_idx], ucs[best_idx]] = True

            # Check if native component broke into multiple fragments inside its bin footprint
            frag_n, frag_lbl = cv2.connectedComponents(active_in_c.astype(np.uint8), connectivity=8)
            if frag_n > 2:
                # Connect fragments strictly using highest-coverage bridge pixels inside in_comp (MST over 8-neighbors)
                _reconnect_component_fragments(out=out, in_comp=in_comp, cov=cov, frag_lbl=frag_lbl, frag_n=frag_n)

    # 2. Preserve interior 4-connected background holes that were completely pinched shut
    bg_num = nat_topo_info["bg_n"]
    if bg_num > 2:
        bg_lbl = nat_topo_info["bg_lbl"]
        bg_stats = nat_topo_info["bg_stats"]
        bg_inner = bg_lbl[1:-1, 1:-1]
        outer_id = int(bg_lbl[0, 0])
        n_bins = inner_h * inner_w
        cc_before_box: List[Optional[int]] = [None]
        for hid in range(1, bg_num):
            if hid == outer_id:
                continue
            bx, by, bw, bh, _ = bg_stats[hid]
            ry0 = max(0, by - 1)
            ry1 = min(h, by + bh - 1)
            rx0 = max(0, bx - 1)
            rx1 = min(w, bx + bw - 1)
            if ry1 <= ry0 or rx1 <= rx0:
                continue
            r0, r1 = int(row_to_r[ry0]), int(row_to_r[ry1 - 1])
            c0, c1 = int(col_to_c[rx0]), int(col_to_c[rx1 - 1])
            if r0 == r1 and c0 == c1:
                if not out[r0, c0]:
                    continue
                if _can_punch_hole_pixel_preserve_cc(out, r0, c0, cc_before_box):
                    out[r0, c0] = False
                continue

            sub_ys, sub_xs = np.nonzero(bg_inner[ry0:ry1, rx0:rx1] == hid)
            if sub_ys.size == 0:
                continue
            ys = sub_ys + ry0
            xs = sub_xs + rx0
            flat_bins = row_to_r[ys] * inner_w + col_to_c[xs]
            if flat_bins.size <= 8192:
                uniq_bins = np.unique(flat_bins)
            else:
                uniq_bins = np.flatnonzero(np.bincount(flat_bins, minlength=n_bins))
            urs, ucs = uniq_bins // inner_w, uniq_bins % inner_w
            if not np.all(out[urs, ucs]):
                continue
            # Toggle minimum foreground coverage pixel strictly inside hole footprint if it preserves cc_8
            order = np.argsort(cov[urs, ucs])
            for idx_opt in order[: min(3, len(order))]:
                ry, rx = int(urs[idx_opt]), int(ucs[idx_opt])
                if not out[ry, rx]:
                    continue
                if _can_punch_hole_pixel_preserve_cc(out, ry, rx, cc_before_box):
                    out[ry, rx] = False
                    break

    return out


def _reconnect_component_fragments(
    out: np.ndarray,
    in_comp: np.ndarray,
    cov: np.ndarray,
    frag_lbl: np.ndarray,
    frag_n: int,
) -> None:
    """Connects coarse fragments of one native component using shortest highest-coverage path in in_comp."""
    import heapq

    h, w = out.shape
    # Greedy Prim-style shortest bridge search over in_comp until all fragments belong to fragment 1's component
    # Start from fragment 1 pixels
    for target_frag in range(2, frag_n):
        src_mask = frag_lbl == 1
        dst_mask = frag_lbl == target_frag
        if not np.any(dst_mask):
            continue
        ys, xs = np.nonzero(src_mask)
        dist = np.full((h, w), np.inf, dtype=np.float32)
        parent_y = np.full((h, w), -1, dtype=np.int32)
        parent_x = np.full((h, w), -1, dtype=np.int32)
        pq: List[Tuple[float, int, int]] = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            dist[y, x] = 0.0
            heapq.heappush(pq, (0.0, y, x))

        hit_pt: Optional[Tuple[int, int]] = None
        while pq:
            d, cy, cx = heapq.heappop(pq)
            if d > dist[cy, cx]:
                continue
            if dst_mask[cy, cx]:
                hit_pt = (cy, cx)
                break
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and in_comp[ny, nx]:
                        step_cost = 0.0 if out[ny, nx] else max(0.01, 1.01 - float(cov[ny, nx]))
                        nd = d + step_cost
                        if nd < dist[ny, nx]:
                            dist[ny, nx] = nd
                            parent_y[ny, nx] = cy
                            parent_x[ny, nx] = cx
                            heapq.heappush(pq, (nd, ny, nx))
        if hit_pt is not None:
            cy, cx = hit_pt
            while cy != -1 and cx != -1:
                out[cy, cx] = True
                frag_lbl[cy, cx] = 1
                py, px = int(parent_y[cy, cx]), int(parent_x[cy, cx])
                cy, cx = py, px
            frag_lbl[dst_mask] = 1


def preprocess_mask(
    mask_bin: np.ndarray,
    method: str,
    target_size: int = 128,
    nat_topo_info: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, LetterboxGeometry]:
    """Preprocesses a binary mask into (mask_out, valid_mask, geom) using the specified method."""
    h, w = mask_bin.shape[:2]
    m_bool = mask_bin > 0
    m_u8 = m_bool.astype(np.uint8) * 255

    if method == "direct_nearest":
        m_out = cv2.resize(m_u8, (target_size, target_size), interpolation=cv2.INTER_NEAREST) > 127
        v_out = np.ones((target_size, target_size), dtype=bool)
        geom = LetterboxGeometry(w, h, target_size, target_size / float(max(w, h)), target_size, target_size, 0, 0)
        return m_out, v_out, geom

    if method == "pad_nearest":
        m_im = Image.fromarray(m_u8, mode="L")
        shape = (target_size, target_size)
        m_pad = ImageOps.pad(m_im, shape, method=Image.Resampling.NEAREST, color=0)
        geom = compute_letterbox_geometry(w, h, target_size)
        return (np.asarray(m_pad) > 127), geom.build_valid_mask(), geom

    geom = compute_letterbox_geometry(w, h, target_size)
    m_f32 = m_bool.astype(np.float32)
    if method == "pad_area_t05":
        interp = cv2.INTER_AREA if min(h, w) >= max(geom.inner_w, geom.inner_h) else cv2.INTER_LINEAR
        m_inner = cv2.resize(m_f32, (geom.inner_w, geom.inner_h), interpolation=interp) >= 0.50
    elif method == "pad_linear_t05":
        m_inner = cv2.resize(m_f32, (geom.inner_w, geom.inner_h), interpolation=cv2.INTER_LINEAR) >= 0.50
    elif method == "pad_topo_aware":
        m_inner = resample_mask_topology_aware(
            m_bool,
            geom.inner_w,
            geom.inner_h,
            threshold=0.50,
            nat_topo_info=nat_topo_info,
        )
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")

    m_out = np.zeros((target_size, target_size), dtype=bool)
    m_out[geom.y0 : geom.y1, geom.x0 : geom.x1] = m_inner
    return m_out, geom.build_valid_mask(), geom


def preprocess_pair(
    photo_rgb: np.ndarray,
    mask_bin: np.ndarray,
    method: str,
    target_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, LetterboxGeometry]:
    """Preprocesses a paired photo and binary mask using identical spatial geometry.

    Supported methods:
      - direct_nearest: cv2.resize directly to (target_size, target_size) [no letterboxing]
      - pad_nearest: PIL ImageOps.pad NEAREST mask / LANCZOS photo [historical FineTuned]
      - pad_area_t05: Aspect-preserving letterbox with INTER_AREA mask (>= 0.50) / LANCZOS photo
      - pad_linear_t05: Aspect-preserving letterbox with INTER_LINEAR mask (>= 0.50) / LANCZOS photo
        pad_topo_aware: Aspect-preserving letterbox with experimental topology-preserving area mask / LANCZOS photo
            (evaluated in Stage 3; NOT recommended as default because forcing sub-pixel webbing/speck restoration
            amplifies Test_v2 pinhole noise and Train2000 brush dust).
    """
    h, w = mask_bin.shape[:2]
    if photo_rgb.shape[:2] != (h, w):
        raise ValueError(f"Photo/mask size mismatch: {photo_rgb.shape[:2]} vs {(h, w)}")

    m_out, v_out, geom = preprocess_mask(mask_bin, method=method, target_size=target_size)

    if method == "direct_nearest":
        interp_p = cv2.INTER_AREA if min(h, w) > target_size else cv2.INTER_LINEAR
        p_out = cv2.resize(photo_rgb, (target_size, target_size), interpolation=interp_p)
        return m_out, p_out, v_out, geom

    if method == "pad_nearest":
        p_im = Image.fromarray(photo_rgb, mode="RGB")
        p_pad = ImageOps.pad(p_im, (target_size, target_size), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
        return m_out, np.asarray(p_pad, dtype=np.uint8), v_out, geom

    p_inner = np.asarray(
        Image.fromarray(photo_rgb, mode="RGB").resize((geom.inner_w, geom.inner_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    p_out = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    p_out[geom.y0 : geom.y1, geom.x0 : geom.x1] = p_inner
    return m_out, p_out, v_out, geom


CANONICAL_PREPROCESS_METHOD = "pad_area_t05"


def canonical_preprocess_pair(
    photo_rgb: np.ndarray,
    mask_bin: np.ndarray,
    target_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, LetterboxGeometry]:
    """Applies the Stage 3 protocol-selected aspect-preserving preprocessing (`pad_area_t05`)."""
    return preprocess_pair(
        photo_rgb=photo_rgb,
        mask_bin=mask_bin,
        method=CANONICAL_PREPROCESS_METHOD,
        target_size=target_size,
    )


def compute_mask_topology(mask: np.ndarray) -> Dict[str, int]:
    """Computes 8-connected components, 4-connected interior holes, and Euler characteristic."""
    m = (mask > 0).astype(np.uint8)
    area_px = int(m.sum())
    if area_px == 0:
        return {"cc_8": 0, "holes_4": 0, "euler_char": 0, "area_px": 0}
    cc_n, _ = cv2.connectedComponents(m, connectivity=8)
    cc_8 = int(cc_n - 1)
    m_pad = np.pad(m, 1, constant_values=0)
    bg_n, _ = cv2.connectedComponents((1 - m_pad).astype(np.uint8), connectivity=4)
    holes_4 = max(0, int(bg_n - 2))
    return {
        "cc_8": cc_8,
        "holes_4": holes_4,
        "euler_char": cc_8 - holes_4,
        "area_px": area_px,
    }


def _extract_boundary_4conn(mask_bool: np.ndarray) -> np.ndarray:
    """Returns 1-px interior boundary pixels of a binary mask using 0-padded 4-neighbor erosion."""
    if not np.any(mask_bool):
        return np.zeros_like(mask_bool, dtype=bool)
    pad = np.pad(mask_bool.astype(np.uint8), 1, constant_values=0)
    k4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    eroded = cv2.erode(pad, k4)[1:-1, 1:-1] > 0
    return mask_bool & (~eroded)


def _exact_disk_open_close(mask_bool: np.ndarray, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    """Constant-time O(HW) exact Euclidean isotropic morphological opening and closing evaluated on tight bbox."""
    h, w = mask_bool.shape[:2]
    m_u8 = mask_bool.astype(np.uint8)
    row_any = np.any(m_u8, axis=1)
    if radius <= 0 or not np.any(row_any):
        return mask_bool.copy(), mask_bool.copy()

    col_any = np.any(m_u8, axis=0)
    y_idx = np.flatnonzero(row_any)
    x_idx = np.flatnonzero(col_any)
    pad_w = radius + 2
    by0 = int(y_idx[0])
    by1 = int(y_idx[-1]) + 1
    bx0 = int(x_idx[0])
    bx1 = int(x_idx[-1]) + 1

    # Add symmetric zero border >= radius + 2 around tight bbox so EDT is 100% identical to full-frame 0-padding
    crop = m_u8[by0:by1, bx0:bx1]
    m_pad = np.pad(crop, pad_w, constant_values=0)

    # Opening: erode(r) then dilate(r) via exact EDT
    edt_fg = cv2.distanceTransform(m_pad, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    eroded = edt_fg > float(radius)
    if np.any(eroded):
        edt_er = cv2.distanceTransform((~eroded).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        opened_pad = edt_er <= float(radius)
    else:
        opened_pad = np.zeros_like(m_pad, dtype=bool)
    opened = np.zeros((h, w), dtype=bool)
    opened[by0:by1, bx0:bx1] = opened_pad[pad_w:-pad_w, pad_w:-pad_w]

    # Closing: dilate(r) then erode(r) via exact EDT
    edt_bg = cv2.distanceTransform((1 - m_pad).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dilated = edt_bg <= float(radius)
    if np.all(dilated):
        closed_crop = np.ones_like(m_pad, dtype=bool)
    else:
        edt_dil = cv2.distanceTransform(dilated.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        closed_crop = edt_dil > float(radius)
    closed = np.zeros((h, w), dtype=bool)
    closed[by0:by1, bx0:bx1] = closed_crop[pad_w:-pad_w, pad_w:-pad_w]
    return opened, closed


def build_reference_structures(mask_nat: np.ndarray) -> Dict[str, Any]:
    """Precomputes native full-res topology, cKDTree boundary index, small components, tips, and notches."""
    m = mask_nat > 0
    h, w = m.shape[:2]
    nat_topo_info = _extract_native_topo_info(m)
    area_px = int(m.sum())
    cc_8 = max(0, nat_topo_info["cc_n"] - 1) if area_px > 0 else 0
    holes_4 = max(0, nat_topo_info["bg_n"] - 2) if area_px > 0 else 0
    topo = {"cc_8": cc_8, "holes_4": holes_4, "euler_char": cc_8 - holes_4, "area_px": area_px}

    bnd = _extract_boundary_4conn(m)
    bnd_pts = np.argwhere(bnd).astype(np.float32)
    bnd_tree = cKDTree(bnd_pts) if len(bnd_pts) > 0 else None
    border_clipped_nat = bool(np.any(m[0, :]) or np.any(m[-1, :]) or np.any(m[:, 0]) or np.any(m[:, -1]))

    # Small / secondary components breakdown using already computed cc_lbl & cc_stats
    cc_n = nat_topo_info["cc_n"]
    cc_lbl = nat_topo_info["cc_lbl"]
    stats = nat_topo_info["cc_stats"]
    small_comp_coords: List[Tuple[np.ndarray, np.ndarray]] = []
    if cc_n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_id = int(np.argmax(areas)) + 1
        for cid in range(1, cc_n):
            if cid != largest_id:
                bx, by, bw, bh, _ = stats[cid]
                sy, sx = np.nonzero(cc_lbl[by : by + bh, bx : bx + bw] == cid)
                small_comp_coords.append((sy + by, sx + bx))

    # Scale-normalized morphological narrow tips (M \ Open_r) & inward notches (Close_r \ M)
    d_eq = float(np.sqrt(4.0 * max(1, area_px) / np.pi))
    morph_r = max(3, int(round(0.025 * d_eq)))
    min_feature_px = max(16, int(round(0.15 * np.pi * morph_r * morph_r)))
    opened, closed = _exact_disk_open_close(m, morph_r)

    raw_tips = m & (~opened)
    raw_notches = closed & (~m)

    tips_lbl_n, tips_lbl, t_stats, _ = cv2.connectedComponentsWithStats(raw_tips.astype(np.uint8), connectivity=8)
    tip_coords: List[Tuple[np.ndarray, np.ndarray]] = []
    for tid in range(1, tips_lbl_n):
        if int(t_stats[tid, cv2.CC_STAT_AREA]) >= min_feature_px:
            bx, by, bw, bh, _ = t_stats[tid]
            sy, sx = np.nonzero(tips_lbl[by : by + bh, bx : bx + bw] == tid)
            tip_coords.append((sy + by, sx + bx))

    notch_lbl_n, notch_lbl, n_stats, _ = cv2.connectedComponentsWithStats(raw_notches.astype(np.uint8), connectivity=8)
    notch_coords: List[Tuple[np.ndarray, np.ndarray]] = []
    for nid in range(1, notch_lbl_n):
        if int(n_stats[nid, cv2.CC_STAT_AREA]) >= min_feature_px:
            bx, by, bw, bh, _ = n_stats[nid]
            sy, sx = np.nonzero(notch_lbl[by : by + bh, bx : bx + bw] == nid)
            notch_coords.append((sy + by, sx + bx))

    return {
        "h": h,
        "w": w,
        "mask": m,
        "topo": topo,
        "nat_topo_info": nat_topo_info,
        "border_clipped_nat": border_clipped_nat,
        "bnd_pts": bnd_pts,
        "bnd_tree": bnd_tree,
        "small_comp_coords": small_comp_coords,
        "morph_r": morph_r,
        "tip_coords": tip_coords,
        "notch_coords": notch_coords,
        "_grid_cache": {},
    }


def _get_upsample_grid_cache(ref: Dict[str, Any], inner_h: int, inner_w: int) -> Dict[str, Any]:
    """Precomputes exact OpenCV INTER_NEAREST block-to-native mapping & cell foreground counts."""
    key = (inner_h, inner_w)
    cache = ref.setdefault("_grid_cache", {})
    if key in cache:
        return cache[key]

    h, w = ref["h"], ref["w"]
    row_map = cv2.resize(np.arange(inner_h, dtype=np.int32)[:, None], (1, h), interpolation=cv2.INTER_NEAREST).ravel()
    col_map = cv2.resize(np.arange(inner_w, dtype=np.int32)[None, :], (w, 1), interpolation=cv2.INTER_NEAREST).ravel()

    # Exact block spans [r_start, r_end) for each coarse r in 0..inner_h-1 (only meaningful when inner_h <= h)
    can_fast = (inner_h <= h) and (inner_w <= w) and np.all(np.diff(row_map) >= 0) and np.all(np.diff(col_map) >= 0)
    if can_fast:
        r_counts = np.bincount(row_map, minlength=inner_h)
        c_counts = np.bincount(col_map, minlength=inner_w)
        if np.all(r_counts > 0) and np.all(c_counts > 0):
            r_starts = np.concatenate(([0], np.cumsum(r_counts[:-1])))
            c_starts = np.concatenate(([0], np.cumsum(c_counts[:-1])))
            r_ends = r_starts + r_counts - 1
            c_ends = c_starts + c_counts - 1
            row_sums = np.add.reduceat(ref["mask"].view(np.uint8), r_starts, axis=0, dtype=np.uint32)
            cell_fg = np.add.reduceat(row_sums, c_starts, axis=1, dtype=np.uint32).astype(np.int64)
            cell_area = np.outer(r_counts.astype(np.int64), c_counts.astype(np.int64))
            info = {
                "fast": True,
                "row_map": row_map,
                "col_map": col_map,
                "r_starts": r_starts,
                "r_ends": r_ends,
                "c_starts": c_starts,
                "c_ends": c_ends,
                "cell_area": cell_area,
                "cell_fg": cell_fg,
            }
            cache[key] = info
            return info

    cache[key] = {"fast": False, "row_map": row_map, "col_map": col_map}
    return cache[key]


def _extract_upsampled_boundary_pts_fast(inner_bool: np.ndarray, grid: Dict[str, Any], h: int, w: int) -> np.ndarray:
    """Extracts 4-connected boundary coordinates of INTER_NEAREST(inner_bool, (h, w)) in O(bnd_len)."""
    if not np.any(inner_bool):
        return np.zeros((0, 2), dtype=np.float32)

    r_starts = grid["r_starts"]
    r_ends = grid["r_ends"]
    c_starts = grid["c_starts"]
    c_ends = grid["c_ends"]

    flat_segments: List[np.ndarray] = []

    def _add_h_edge(edge_mask: np.ndarray, y_rows: np.ndarray) -> None:
        rs, cs = np.nonzero(edge_mask)
        for idx in range(len(rs)):
            yy = int(y_rows[rs[idx]])
            c = int(cs[idx])
            xs = np.arange(int(c_starts[c]), int(c_ends[c]) + 1, dtype=np.int64)
            flat_segments.append(yy * w + xs)

    def _add_v_edge(edge_mask: np.ndarray, x_cols: np.ndarray) -> None:
        rs, cs = np.nonzero(edge_mask)
        for idx in range(len(rs)):
            r = int(rs[idx])
            xx = int(x_cols[cs[idx]])
            ys = np.arange(int(r_starts[r]), int(r_ends[r]) + 1, dtype=np.int64)
            flat_segments.append(ys * w + xx)

    top_edge = inner_bool.copy()
    top_edge[1:, :] &= ~inner_bool[:-1, :]
    bot_edge = inner_bool.copy()
    bot_edge[:-1, :] &= ~inner_bool[1:, :]
    left_edge = inner_bool.copy()
    left_edge[:, 1:] &= ~inner_bool[:, :-1]
    right_edge = inner_bool.copy()
    right_edge[:, :-1] &= ~inner_bool[:, 1:]

    _add_h_edge(top_edge, r_starts)
    _add_h_edge(bot_edge, r_ends)
    _add_v_edge(left_edge, c_starts)
    _add_v_edge(right_edge, c_ends)

    if not flat_segments:
        return np.zeros((0, 2), dtype=np.float32)
    uniq = np.unique(np.concatenate(flat_segments))
    pts = np.empty((len(uniq), 2), dtype=np.float32)
    pts[:, 0] = (uniq // w).astype(np.float32)
    pts[:, 1] = (uniq % w).astype(np.float32)
    return pts


def evaluate_mask_against_reference(
    ref: Dict[str, Any],
    proc_mask: np.ndarray,
    geom: LetterboxGeometry,
) -> Dict[str, Any]:
    """Evaluates preprocessed mask topology and full-resolution geometric preservation."""
    h, w = ref["h"], ref["w"]
    topo_nat = ref["topo"]
    topo_proc = compute_mask_topology(proc_mask)

    cc_diff = topo_proc["cc_8"] - topo_nat["cc_8"]
    holes_diff = topo_proc["holes_4"] - topo_nat["holes_4"]
    topo_exact = (cc_diff == 0) and (holes_diff == 0)

    inner_bool = np.ascontiguousarray(proc_mask[geom.y0 : geom.y1, geom.x0 : geom.x1] > 0)
    ih, iw = inner_bool.shape
    grid = _get_upsample_grid_cache(ref, ih, iw)

    area_nat = max(1, topo_nat["area_px"])
    if grid["fast"]:
        row_map = grid["row_map"]
        col_map = grid["col_map"]
        area_up = int(grid["cell_area"][inner_bool].sum())
        inter = int(grid["cell_fg"][inner_bool].sum())
        bnd_up_pts = _extract_upsampled_boundary_pts_fast(inner_bool, grid, h, w)
        _lookup = lambda ys, xs: inner_bool[row_map[ys], col_map[xs]]
    else:
        inner_crop = inner_bool.astype(np.uint8) * 255
        cand_up = cv2.resize(inner_crop, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        area_up = int(cand_up.sum())
        inter = int(np.logical_and(ref["mask"], cand_up).sum())
        bnd_up = _extract_boundary_4conn(cand_up)
        bnd_up_pts = np.argwhere(bnd_up).astype(np.float32)
        _lookup = lambda ys, xs: cand_up[ys, xs]

    fg_area_rel_change = float((area_up - area_nat) / area_nat)
    union_area = area_nat + area_up - inter
    iou = float(inter / union_area) if union_area > 0 else 1.0
    dice = float((2.0 * inter) / (area_nat + area_up)) if (area_nat + area_up) > 0 else 1.0

    # Full-resolution exact Euclidean boundary displacement & scale-normalized Boundary F1 via cKDTree
    if len(bnd_up_pts) > 0 and ref["bnd_tree"] is not None:
        d_up_to_ref, _ = ref["bnd_tree"].query(bnd_up_pts, workers=1)
        d_ref_to_up, _ = cKDTree(bnd_up_pts).query(ref["bnd_pts"], workers=1)

        assd_px = float((d_up_to_ref.sum() + d_ref_to_up.sum()) / (len(d_up_to_ref) + len(d_ref_to_up)))
        hd95_px = float(max(np.percentile(d_up_to_ref, 95), np.percentile(d_ref_to_up, 95)))
        hd_max_px = float(max(d_up_to_ref.max(), d_ref_to_up.max()))

        min_dim = float(min(h, w))
        assd_pct = 100.0 * assd_px / min_dim
        hd95_pct = 100.0 * hd95_px / min_dim
        hd_max_pct = 100.0 * hd_max_px / min_dim

        def _bf1(tol_px: float) -> float:
            prec = float((d_up_to_ref <= tol_px).mean())
            rec = float((d_ref_to_up <= tol_px).mean())
            return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0

        bf1_05pct = _bf1(0.005 * min_dim)
        bf1_10pct = _bf1(0.010 * min_dim)
    else:
        assd_px = hd95_px = hd_max_px = float("nan")
        assd_pct = hd95_pct = hd_max_pct = float("nan")
        bf1_05pct = bf1_10pct = 0.0

    # Small component retention
    small_coords = ref["small_comp_coords"]
    if small_coords:
        hits = [bool(np.any(_lookup(ys, xs))) for ys, xs in small_coords]
        small_comp_hit_rate = float(np.mean(hits))
        n_small_total = len(small_coords)
        n_small_hit = int(np.sum(hits))
    else:
        small_comp_hit_rate = float("nan")
        n_small_total = 0
        n_small_hit = 0

    # Narrow tip & inward notch retention
    tip_coords = ref["tip_coords"]
    if tip_coords:
        tip_recalls = [float(_lookup(ys, xs).mean()) for ys, xs in tip_coords]
        narrow_tip_recall = float(np.mean(tip_recalls))
        narrow_tip_lobe_retained = float(np.mean([r >= 0.50 for r in tip_recalls]))
    else:
        narrow_tip_recall = float("nan")
        narrow_tip_lobe_retained = float("nan")

    notch_coords = ref["notch_coords"]
    if notch_coords:
        notch_pres = [float((~_lookup(ys, xs)).mean()) for ys, xs in notch_coords]
        narrow_notch_bg_pres = float(np.mean(notch_pres))
        narrow_notch_lobe_retained = float(np.mean([r >= 0.50 for r in notch_pres]))
    else:
        narrow_notch_bg_pres = float("nan")
        narrow_notch_lobe_retained = float("nan")

    return {
        "cc_nat": topo_nat["cc_8"],
        "holes_nat": topo_nat["holes_4"],
        "euler_nat": topo_nat["euler_char"],
        "cc_proc": topo_proc["cc_8"],
        "holes_proc": topo_proc["holes_4"],
        "euler_proc": topo_proc["euler_char"],
        "cc_exact": cc_diff == 0,
        "holes_exact": holes_diff == 0,
        "euler_exact": topo_proc["euler_char"] == topo_nat["euler_char"],
        "topo_preserved": topo_exact,
        "artificial_split": (topo_nat["cc_8"] == 1) and (topo_proc["cc_8"] > 1),
        "lost_component": topo_proc["cc_8"] < topo_nat["cc_8"],
        "artificial_hole": topo_proc["holes_4"] > topo_nat["holes_4"],
        "lost_hole": topo_proc["holes_4"] < topo_nat["holes_4"],
        "fg_area_rel_change": fg_area_rel_change,
        "abs_fg_area_rel_change": abs(fg_area_rel_change),
        "iou_vs_nat": iou,
        "dice_vs_nat": dice,
        "assd_nat_px": assd_px,
        "hd95_nat_px": hd95_px,
        "hd_max_nat_px": hd_max_px,
        "assd_pct_min_dim": assd_pct,
        "hd95_pct_min_dim": hd95_pct,
        "hd_max_pct_min_dim": hd_max_pct,
        "bf1_05pct": bf1_05pct,
        "bf1_10pct": bf1_10pct,
        "n_small_comp": n_small_total,
        "n_small_hit": n_small_hit,
        "small_comp_hit_rate": small_comp_hit_rate,
        "n_tips": len(tip_coords),
        "narrow_tip_recall": narrow_tip_recall,
        "narrow_tip_lobe_retained": narrow_tip_lobe_retained,
        "n_notches": len(notch_coords),
        "narrow_notch_bg_pres": narrow_notch_bg_pres,
        "narrow_notch_lobe_retained": narrow_notch_lobe_retained,
    }


STAGE3_METHODS: Tuple[Tuple[str, str, int, str], ...] = (
    ("direct_nearest_128", "direct_nearest", 128, "128"),
    ("pad_nearest_128", "pad_nearest", 128, "128"),
    ("pad_area_t05_128", "pad_area_t05", 128, "128"),
    ("pad_linear_t05_128", "pad_linear_t05", 128, "128"),
    ("pad_topo_aware_128", "pad_topo_aware", 128, "128"),
    ("pad_nearest_256", "pad_nearest", 256, "256"),
    ("pad_area_t05_256", "pad_area_t05", 256, "256"),
    ("pad_topo_aware_256", "pad_topo_aware", 256, "256"),
)

# Predefined Stage 3 selection gates (applied separately per resolution cohort)
PROTOCOL_GATES = {
    "min_small_comp_hit_rate": 0.950,
    "max_abs_fg_area_rel_change": 0.020,
    "max_spurious_topo_corruption_rate": 0.020,
}


def summarize_stage3_results(per_image_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates per-image Stage 3 metrics by cohort slice and applies predefined selection gates."""
    slices: List[Tuple[str, pd.Series]] = [("all_2750", pd.Series(True, index=per_image_df.index))]
    for arch in ("train2000", "off_val150", "test_v2"):
        slices.append((arch, per_image_df["source_archive"] == arch))
    slices.extend(
        [
            ("multi_component_nat", per_image_df["cc_nat"] > 1),
            ("has_holes_nat", per_image_df["holes_nat"] > 0),
            ("border_clipped_nat", per_image_df["border_clipped_nat"] == True),  # noqa: E712
            ("has_tips_nat", per_image_df["n_tips"] > 0),
            ("has_notches_nat", per_image_df["n_notches"] > 0),
            (
                "clean_single_interior_nat",
                (per_image_df["cc_nat"] == 1)
                & (per_image_df["holes_nat"] == 0)
                & (per_image_df["border_clipped_nat"] == False),  # noqa: E712
            ),
            ("confirm_clean_n573", per_image_df["in_confirm_clean"] == True),  # noqa: E712
        ]
    )

    method_meta = {
        tag: {"method": method, "target_size": tsz, "res_cohort": fam, "uses_letterbox": method != "direct_nearest"}
        for tag, method, tsz, fam in STAGE3_METHODS
    }

    rows: List[Dict[str, Any]] = []
    for slice_name, mask_s in slices:
        sub_s = per_image_df.loc[mask_s]
        if sub_s.empty:
            continue
        for tag, _, _, _ in STAGE3_METHODS:
            g = sub_s[sub_s["method_tag"] == tag]
            if g.empty:
                continue
            meta = method_meta[tag]
            n_g = max(1, len(g))
            topo_rate = float(g["topo_preserved"].mean())
            small_rate = float(g["small_comp_hit_rate"].dropna().mean()) if g["small_comp_hit_rate"].notna().any() else 1.0
            abs_area_chg = float(g["abs_fg_area_rel_change"].mean())
            spurious_corrupt_cnt = int(
                (g["artificial_split"] | g["lost_hole"] | g["artificial_hole"]).sum()
            )
            spurious_corrupt_rate = float(spurious_corrupt_cnt / n_g)
            gate_geom = bool(meta["uses_letterbox"])
            gate_small = small_rate >= PROTOCOL_GATES["min_small_comp_hit_rate"]
            gate_area = abs_area_chg <= PROTOCOL_GATES["max_abs_fg_area_rel_change"]
            gate_corrupt = spurious_corrupt_rate <= PROTOCOL_GATES["max_spurious_topo_corruption_rate"]
            passes_all = gate_geom and gate_small and gate_area and gate_corrupt

            rows.append(
                {
                    "slice": slice_name,
                    "method_tag": tag,
                    "method": meta["method"],
                    "target_size": meta["target_size"],
                    "res_cohort": meta["res_cohort"],
                    "n_images": int(len(g)),
                    "uses_letterbox": gate_geom,
                    "topo_preserved_rate": topo_rate,
                    "cc_exact_rate": float(g["cc_exact"].mean()),
                    "holes_exact_rate": float(g["holes_exact"].mean()),
                    "euler_exact_rate": float(g["euler_exact"].mean()),
                    "n_multi_comp_proc": int((g["cc_proc"] > 1).sum()),
                    "n_holes_proc": int((g["holes_proc"] > 0).sum()),
                    "n_lost_component": int(g["lost_component"].sum()),
                    "n_artificial_split": int(g["artificial_split"].sum()),
                    "n_lost_hole": int(g["lost_hole"].sum()),
                    "n_artificial_hole": int(g["artificial_hole"].sum()),
                    "spurious_corrupt_rate": spurious_corrupt_rate,
                    "n_with_small_comp": int((g["n_small_comp"] > 0).sum()),
                    "small_comp_hit_rate": small_rate if g["small_comp_hit_rate"].notna().any() else float("nan"),
                    "fg_area_rel_change_mean": float(g["fg_area_rel_change"].mean()),
                    "abs_fg_area_rel_change_mean": abs_area_chg,
                    "dice_mean": float(g["dice_vs_nat"].mean()),
                    "dice_median": float(g["dice_vs_nat"].median()),
                    "iou_mean": float(g["iou_vs_nat"].mean()),
                    "assd_nat_px_mean": float(g["assd_nat_px"].mean()),
                    "assd_pct_min_dim_mean": float(g["assd_pct_min_dim"].mean()),
                    "hd95_nat_px_mean": float(g["hd95_nat_px"].mean()),
                    "hd95_pct_min_dim_mean": float(g["hd95_pct_min_dim"].mean()),
                    "bf1_05pct_mean": float(g["bf1_05pct"].mean()),
                    "bf1_10pct_mean": float(g["bf1_10pct"].mean()),
                    "narrow_tip_recall_mean": float(g["narrow_tip_recall"].mean()),
                    "narrow_tip_lobe_retained_mean": float(g["narrow_tip_lobe_retained"].mean()),
                    "narrow_notch_bg_pres_mean": float(g["narrow_notch_bg_pres"].mean()),
                    "narrow_notch_lobe_retained_mean": float(g["narrow_notch_lobe_retained"].mean()),
                    "passes_protocol_gates": passes_all,
                }
            )
    return pd.DataFrame(rows)


def _benchmark_shard_worker(payload: Tuple[int, str, str, str, List[Dict[str, Any]], int]) -> Tuple[int, List[Dict[str, Any]]]:
    """Worker process evaluating one archive shard of image-mask pairs."""
    shard_idx, data_dir_str, pzip_name, mzip_name, records, cv_threads = payload
    cv2.setNumThreads(int(cv_threads))
    data_dir = Path(data_dir_str)
    out_rows: List[Dict[str, Any]] = []
    with ZipFile(data_dir / pzip_name, "r") as pz, ZipFile(data_dir / mzip_name, "r") as mz:
        for rec in records:
            with pz.open(rec["photo_member"]) as pf:
                pw, ph = Image.open(pf).size
            mask_bytes = mz.read(rec["mask_member"])
            mask_arr = np.asarray(Image.open(io.BytesIO(mask_bytes)).convert("L"))
            mh, mw = mask_arr.shape[:2]
            if (mw, mh) != (pw, ph):
                raise ValueError(f"Photo/mask size mismatch on {rec['image_id']}: {(pw, ph)} vs {(mw, mh)}")

            ref = build_reference_structures(mask_arr > 127)
            nat_info = ref["nat_topo_info"]
            base_info = {
                "image_id": rec["image_id"],
                "source_archive": rec["source_archive"],
                "historical_split": rec["historical_split"],
                "split_v2": str(rec["split_v2"]),
                "in_confirm_clean": bool(rec["in_confirm_clean"]),
                "native_w": mw,
                "native_h": mh,
                "border_clipped_nat": bool(ref["border_clipped_nat"]),
            }
            for tag, method, tsz, _ in STAGE3_METHODS:
                m_proc, _, geom = preprocess_mask(
                    ref["mask"],
                    method=method,
                    target_size=tsz,
                    nat_topo_info=nat_info,
                )
                metrics = evaluate_mask_against_reference(ref, m_proc, geom)
                row = dict(base_info)
                row["method_tag"] = tag
                row["method"] = method
                row["target_size"] = tsz
                row.update(metrics)
                out_rows.append(row)
    return shard_idx, out_rows


def run_stage3_benchmark(
    data_dir: Path,
    metadata_root: Path,
    historical_split_csv: Path,
    split_v2_csv: Path,
    test_v2_manifest_csv: Path,
    output_dir: Path,
    max_images: Optional[int] = None,
    progress_every: int = 100,
    workers: int = 5,
) -> Dict[str, Any]:
    """Runs Stage 3 mask preprocessing & topology comparison directly against full-resolution ZIP masks."""
    from concurrent.futures import as_completed
    import json
    import time

    from src.data_audit import load_archive_index

    output_dir.mkdir(parents=True, exist_ok=True)
    index_df = load_archive_index(
        data_dir=data_dir,
        historical_split_csv=historical_split_csv,
        metadata_root=metadata_root,
    )
    if split_v2_csv.exists():
        sv2 = pd.read_csv(split_v2_csv)[["id", "split"]].rename(columns={"id": "image_id", "split": "split_v2"})
        index_df = index_df.merge(sv2, on="image_id", how="left")
    else:
        index_df["split_v2"] = ""
    if test_v2_manifest_csv.exists():
        t2m = pd.read_csv(test_v2_manifest_csv)[["image_id", "in_confirm_clean"]]
        index_df = index_df.merge(t2m, on="image_id", how="left")
        index_df["in_confirm_clean"] = index_df["in_confirm_clean"].fillna(False).astype(bool)
    else:
        index_df["in_confirm_clean"] = False

    if max_images is not None:
        index_df = index_df.iloc[:max_images].copy()

    t0 = time.perf_counter()
    total = len(index_df)
    shards: List[Tuple[int, str, str, str, List[Dict[str, Any]], int]] = []
    chunk_size = 8 if total > 100 else 5
    cv_threads = 0 if int(workers) <= 1 else max(1, (os.cpu_count() or 4) // max(1, int(workers)))
    shard_counter = 0
    for (pzip_name, mzip_name), grp in index_df.groupby(["photo_zip", "mask_zip"], sort=False):
        recs = grp[["image_id", "source_archive", "historical_split", "split_v2", "in_confirm_clean", "photo_member", "mask_member"]].to_dict("records")
        for i in range(0, len(recs), chunk_size):
            shards.append((shard_counter, str(data_dir), str(pzip_name), str(mzip_name), recs[i : i + chunk_size], cv_threads))
            shard_counter += 1

    cache_path = output_dir / ".stage3_resume_cache.jsonl" if max_images is None else None
    completed_by_shard: Dict[int, List[Dict[str, Any]]] = {}
    if cache_path is not None and cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sidx = int(obj["shard_idx"])
                if sidx < len(shards):
                    completed_by_shard[sidx] = obj["rows"]

    pending_shards = [sh for sh in shards if sh[0] not in completed_by_shard]
    resumed_done = sum(len(v) // len(STAGE3_METHODS) for v in completed_by_shard.values())
    done = resumed_done
    if done > 0:
        print(f"[Stage3] Resumed {done}/{total} masks from {len(completed_by_shard)} cached shards", flush=True)

    max_workers = max(1, min(int(workers), len(pending_shards) or 1, os.cpu_count() or 1))
    next_report = max(progress_every, done + progress_every)

    def _record_shard(sidx: int, sh_rows: List[Dict[str, Any]]) -> None:
        nonlocal done, next_report
        completed_by_shard[sidx] = sh_rows
        if cache_path is not None:
            with open(cache_path, "a", encoding="utf-8") as cf:
                cf.write(json.dumps({"shard_idx": sidx, "rows": sh_rows}) + "\n")
                cf.flush()
        done += len(sh_rows) // len(STAGE3_METHODS)
        if progress_every > 0 and (done >= next_report or done == total):
            elapsed = time.perf_counter() - t0
            newly = max(0, done - resumed_done)
            rate = max(1e-6, (newly / max(elapsed, 1e-6)))
            eta = max(0.0, (total - done) / rate)
            print(f"[Stage3] {done}/{total} masks evaluated ({rate:.2f} new img/s, elapsed {elapsed:.1f}s, ETA {eta:.1f}s)", flush=True)
            while next_report <= done:
                next_report += progress_every

    if pending_shards:
        if max_workers == 1:
            for sh in pending_shards:
                sidx, sh_rows = _benchmark_shard_worker(sh)
                _record_shard(sidx, sh_rows)
        else:
            from concurrent.futures import FIRST_COMPLETED, wait

            pending_iter = iter(pending_shards)
            active: Dict[Any, int] = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for _ in range(min(max_workers * 2, len(pending_shards))):
                    sh = next(pending_iter, None)
                    if sh is None:
                        break
                    active[pool.submit(_benchmark_shard_worker, sh)] = sh[0]
                while active:
                    done_futs, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        active.pop(fut)
                        sidx, sh_rows = fut.result()
                        _record_shard(sidx, sh_rows)
                        nxt = next(pending_iter, None)
                        if nxt is not None:
                            active[pool.submit(_benchmark_shard_worker, nxt)] = nxt[0]

    rows: List[Dict[str, Any]] = []
    for sidx in sorted(completed_by_shard):
        rows.extend(completed_by_shard[sidx])

    per_img_df = pd.DataFrame(rows).sort_values(["source_archive", "image_id", "method_tag"]).reset_index(drop=True)
    summary_df = summarize_stage3_results(per_img_df)

    if max_images is None:
        per_img_path = output_dir / "preprocessing_per_image.csv"
        summary_path = output_dir / "preprocessing_comparison.csv"
        per_img_df.to_csv(per_img_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        if cache_path is not None and cache_path.exists():
            cache_path.unlink()
    else:
        per_img_path = output_dir / f"preprocessing_per_image_sample{max_images}.csv"
        summary_path = output_dir / f"preprocessing_comparison_sample{max_images}.csv"
        per_img_df.to_csv(per_img_path, index=False)
        summary_df.to_csv(summary_path, index=False)

    return {
        "n_images": total,
        "workers_used": max_workers,
        "elapsed_sec": time.perf_counter() - t0,
        "per_image_csv": str(per_img_path),
        "comparison_csv": str(summary_path),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Stage 3 Preprocessing & Mask Topology Benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--metadata-root", type=Path, default=Path(r"d:\MLPP project\Dataset"))
    parser.add_argument("--historical-split-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--split-v2-csv", type=Path, default=Path("data/C311_REMEDIATION_V1/split_v2.csv"))
    parser.add_argument("--test-v2-manifest-csv", type=Path, default=Path("data/C311_REMEDIATION_V1/test_v2_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/C311_REMEDIATION_V1"))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    res = run_stage3_benchmark(
        data_dir=args.data_dir,
        metadata_root=args.metadata_root,
        historical_split_csv=args.historical_split_csv,
        split_v2_csv=args.split_v2_csv,
        test_v2_manifest_csv=args.test_v2_manifest_csv,
        output_dir=args.output_dir,
        max_images=args.max_images,
        progress_every=args.progress_every,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2))
