"""Stage 6 Phase 12: Blinded Two-Annotator Human Study Protocol & Multi-Shape Tracing Tool.

Keeps historical `src/trace.py` untouched while upgrading human boundary annotation to support:
  * Multiple disconnected foreground components (`outer_polygons`)
  * Multiple interior cutouts (`hole_polygons`)
  * Border-clipped open boundary polylines closed along `valid_box` edges (`open_curves`)
  * Explicit landmark clicks for convex outward tips (`tip_landmarks`) and concave inward notches
    (`notch_landmarks`) without clinical diagnostic prompts
  * Blinded randomized multi-model package export + separated sealed key (`key_do_not_open.csv`)
  * Two-annotator agreement analysis (pixel Cohen's kappa, Dice, IoU, ASSD, BF1, topology &
    tip/notch agreement, explicit high-disagreement reporting)
  * Strict anti-fabrication guard: reports `"pending_human_annotation"` whenever human trace files
    do not yet exist.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import stats

from src.border_handling import infer_valid_box
from src.metrics import compute_boundary_geometry_metrics, compute_segmentation_metrics


SHAPE_MODES = ("OUTER", "HOLE", "OPEN_CURVE", "TIP_LANDMARK", "NOTCH_LANDMARK")


@dataclass
class AnnotationRecord:
    """Structured multi-component human boundary & irregularity annotation for one image."""

    blind_file: str
    annotator_id: str
    image_shape: Tuple[int, int]
    outer_polygons: List[List[Tuple[float, float]]] = field(default_factory=list)
    hole_polygons: List[List[Tuple[float, float]]] = field(default_factory=list)
    open_curves: List[List[Tuple[float, float]]] = field(default_factory=list)
    open_curve_interior_points: List[Optional[Tuple[float, float]]] = field(default_factory=list)
    tip_landmarks: List[Tuple[float, float]] = field(default_factory=list)
    notch_landmarks: List[Tuple[float, float]] = field(default_factory=list)
    notes: str = ""
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blind_file": self.blind_file,
            "annotator_id": self.annotator_id,
            "image_shape": [int(self.image_shape[0]), int(self.image_shape[1])],
            "outer_polygons": [[[float(x), float(y)] for x, y in poly] for poly in self.outer_polygons],
            "hole_polygons": [[[float(x), float(y)] for x, y in poly] for poly in self.hole_polygons],
            "open_curves": [[[float(x), float(y)] for x, y in poly] for poly in self.open_curves],
            "open_curve_interior_points": [
                [float(pt[0]), float(pt[1])] if pt is not None else None for pt in self.open_curve_interior_points
            ],
            "tip_landmarks": [[float(x), float(y)] for x, y in self.tip_landmarks],
            "notch_landmarks": [[float(x), float(y)] for x, y in self.notch_landmarks],
            "notes": self.notes,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnnotationRecord":
        return cls(
            blind_file=str(data["blind_file"]),
            annotator_id=str(data["annotator_id"]),
            image_shape=(int(data["image_shape"][0]), int(data["image_shape"][1])),
            outer_polygons=[[(float(p[0]), float(p[1])) for p in poly] for poly in data.get("outer_polygons", [])],
            hole_polygons=[[(float(p[0]), float(p[1])) for p in poly] for poly in data.get("hole_polygons", [])],
            open_curves=[[(float(p[0]), float(p[1])) for p in curve] for curve in data.get("open_curves", [])],
            open_curve_interior_points=[
                (float(pt[0]), float(pt[1])) if pt is not None else None
                for pt in data.get("open_curve_interior_points", [])
            ],
            tip_landmarks=[(float(p[0]), float(p[1])) for p in data.get("tip_landmarks", [])],
            notch_landmarks=[(float(p[0]), float(p[1])) for p in data.get("notch_landmarks", [])],
            notes=str(data.get("notes", "")),
            timestamp_utc=str(data.get("timestamp_utc", "")),
        )


def _snap_point_to_valid_edge(pt: Tuple[float, float], box: Tuple[int, int, int, int]) -> Tuple[int, Tuple[float, float]]:
    """Snaps a polyline endpoint onto the nearest edge (0:top, 1:right, 2:bottom, 3:left) of `box`."""
    y0, y1, x0, x1 = box
    x, y = float(np.clip(pt[0], x0, x1 - 1)), float(np.clip(pt[1], y0, y1 - 1))
    dists = [abs(y - y0), abs((x1 - 1) - x), abs((y1 - 1) - y), abs(x - x0)]
    edge = int(np.argmin(dists))
    if edge == 0:
        return 0, (x, float(y0))
    if edge == 1:
        return 1, (float(x1 - 1), y)
    if edge == 2:
        return 2, (x, float(y1 - 1))
    return 3, (float(x0), y)


def _walk_box_perimeter(
    box: Tuple[int, int, int, int],
    start_edge: int,
    start_pt: Tuple[float, float],
    end_edge: int,
    end_pt: Tuple[float, float],
    clockwise: bool = True,
) -> List[Tuple[float, float]]:
    """Returns corners along `valid_box` walking from `start_pt` on `start_edge` to `end_pt` on `end_edge`."""
    y0, y1, x0, x1 = box
    corners = [(float(x1 - 1), float(y0)), (float(x1 - 1), float(y1 - 1)), (float(x0), float(y1 - 1)), (float(x0), float(y0))]
    # clockwise corner after edge e: edge 0 -> TR (c0), edge 1 -> BR (c1), edge 2 -> BL (c2), edge 3 -> TL (c3)
    pts: List[Tuple[float, float]] = [start_pt]
    if start_edge == end_edge:
        # Check whether walking straight along the edge stays on the requested side vs full perimeter
        def _pos_on_edge(e: int, p: Tuple[float, float]) -> float:
            if e == 0:
                return p[0]
            if e == 1:
                return p[1]
            if e == 2:
                return -p[0]
            return -p[1]

        same_dir = (_pos_on_edge(start_edge, end_pt) >= _pos_on_edge(start_edge, start_pt)) if clockwise else (
            _pos_on_edge(start_edge, end_pt) <= _pos_on_edge(start_edge, start_pt)
        )
        if same_dir:
            pts.append(end_pt)
            return pts
        step = 1 if clockwise else -1
        for k in range(4):
            e = (start_edge + step * k) % 4
            c_idx = e if clockwise else (e - 1) % 4
            pts.append(corners[c_idx])
        pts.append(end_pt)
        return pts

    cur = start_edge
    step = 1 if clockwise else -1
    for _ in range(4):
        c_idx = cur if clockwise else (cur - 1) % 4
        pts.append(corners[c_idx])
        cur = (cur + step) % 4
        if cur == end_edge:
            break
    pts.append(end_pt)
    return pts


def _close_open_curve_candidates(
    curve: Sequence[Tuple[float, float]],
    box: Tuple[int, int, int, int],
    shape_hw: Tuple[int, int],
    interior_hint: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Closes an open border-clipped curve along `box` perimeter, choosing side via hint or smaller enclosed lesion."""
    if len(curve) < 2:
        return np.zeros((0, 2), dtype=np.int32)
    e_end, p_end = _snap_point_to_valid_edge(curve[-1], box)
    e_start, p_start = _snap_point_to_valid_edge(curve[0], box)
    core = [(float(x), float(y)) for x, y in curve]

    cw_edge_pts = _walk_box_perimeter(box, e_end, p_end, e_start, p_start, clockwise=True)
    ccw_edge_pts = _walk_box_perimeter(box, e_end, p_end, e_start, p_start, clockwise=False)

    h, w = shape_hw
    cand_masks = []
    cand_polys = []
    for edge_pts in (cw_edge_pts, ccw_edge_pts):
        poly = np.round(np.array(core + edge_pts, dtype=np.float64)).astype(np.int32)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [poly], 1)
        cand_masks.append(m > 0)
        cand_polys.append(poly)

    if interior_hint is not None:
        hx = int(np.clip(round(interior_hint[0]), 0, w - 1))
        hy = int(np.clip(round(interior_hint[1]), 0, h - 1))
        if cand_masks[0][hy, hx] and not cand_masks[1][hy, hx]:
            return cand_polys[0]
        if cand_masks[1][hy, hx] and not cand_masks[0][hy, hx]:
            return cand_polys[1]

    # Default geometric tie-break: smaller enclosed sector cleanly corresponds to border-clipped foreground
    return cand_polys[0] if int(cand_masks[0].sum()) <= int(cand_masks[1].sum()) else cand_polys[1]


def rasterize_annotation_shapes(
    record: AnnotationRecord,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rasterizes multi-component outer polygons, open border-clipped curves, and interior holes."""
    h, w = record.image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    v_bool = np.ones((h, w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    box = infer_valid_box(v_bool) if v_bool.any() else (0, h, 0, w)

    for poly in record.outer_polygons:
        if len(poly) >= 3:
            pts = np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)

    for idx, curve in enumerate(record.open_curves):
        if len(curve) >= 2:
            hint = record.open_curve_interior_points[idx] if idx < len(record.open_curve_interior_points) else None
            closed_poly = _close_open_curve_candidates(curve, box=box, shape_hw=(h, w), interior_hint=hint)
            if len(closed_poly) >= 3:
                cv2.fillPoly(mask, [closed_poly], 1)

    for hole in record.hole_polygons:
        if len(hole) >= 3:
            pts = np.round(np.asarray(hole, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 0)

    return (mask > 0) & v_bool


def _write_annotator_instructions(out_path: Path, display_scale: int, image_res: int, models_count: int) -> None:
    text = f"""# Blinded Two-Annotator Human Study Instructions (`C311_REMEDIATION_V1`)

## 1. Scientific Scope & Blinding
- **Research question:** Do different image generation variants better preserve small lesion boundary irregularities (convex outward tips and concave inward notches) on generated dermoscopic skin images?
- **No medical diagnosis:** You are tracing visible pigmentation/texture boundaries strictly for boundary geometry comparison. **Do NOT score or record clinical diagnoses.**
- **Blinding:** Every PNG in `blind_images/` (`img_0000.png` ..) is randomized across `{models_count}` anonymized sources and stripped of model names, seeds, and ISIC IDs. Do **not** inspect `../sealed/key_do_not_open.csv` until all annotations from both annotators (`R1`, `R2`) are finalized.
- **Fixed display scale:** All images are rendered cleanly at `{image_res}×{image_res}` (`display_scale = {display_scale}×` over `{image_res // display_scale}×{image_res // display_scale}`). Trace at this exact window scale (`--scale {display_scale}`).

## 2. Boundary Tracing Criteria
1. **Outer Foreground Components (`OUTER`, yellow):** Click sequentially along the visible outer lesion border. Press `A` to commit each closed polygon if the lesion contains multiple separated islands.
2. **Interior Holes (`HOLE`, red):** If an uninvolved bright skin island lies completely inside the lesion loop, switch mode (`M`) to `HOLE`, click its inner boundary, and press `A` to cut it out.
3. **Border-Clipped Open Curves (`OPEN_CURVE`, cyan):** When a lesion exits the valid active skin frame (marked outside dark letterbox padding, if present), switch to `OPEN_CURVE`, start right on the valid boundary exit, trace strictly inside the visible skin border back to the second valid boundary exit, and press `A`. (Optionally click once inside the lesion side if prompted; do NOT trace along artificial outer canvas edges.)
4. **Inward Notches & Outward Tips (`NOTCH_LANDMARK` blue / `TIP_LANDMARK` green):**
   - **Outward tip:** Narrow convex protrusion jutting sharply outward from the main lesion perimeter into normal skin.
   - **Inward notch:** Sharp concave V/U indentation cutting inward from the lesion perimeter into pigmented territory.
   - Mark visible notches/tips cleanly using landmark clicks (`M` to toggle mode) so inter-annotator agreement can count both contour error (`sharp_px`, `inward_notch_px`, `outward_tip_px`) and landmark count agreement.

## 3. Running an Annotator Session
```bash
python -m src.human_eval trace --package <STUDY_DIR> --annotator R1 --scale {display_scale}
python -m src.human_eval trace --package <STUDY_DIR> --annotator R2 --scale {display_scale}
```
Controls: `Left-Click` add point | `M` cycle mode | `A` accept component | `U` undo | `R` reset image | `Enter` save & next | `Q` save & quit.
"""
    out_path.write_text(text, encoding="utf-8")


def export_blinded_study_package(
    output_dir: Path,
    image_items: Sequence[Dict[str, Any]],
    models: Sequence[str] = ("B", "C", "D", "H"),
    seed: int = 2026,
    display_scale: int = 6,
) -> Dict[str, Any]:
    """Exports shuffled blinded PNGs + sealed mapping key for independent 2-annotator tracing.

    Each item in `image_items` must contain: `image_id`, `model`, `seed`, `stratum`,
    `rgb_path` (or `rgb_array`), and optional `valid_box`.
    """
    output_dir = Path(output_dir)
    blind_dir = output_dir / "blind_images"
    sealed_dir = output_dir / "sealed"
    ann_root = output_dir / "annotations"
    blind_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)
    (ann_root / "R1").mkdir(parents=True, exist_ok=True)
    (ann_root / "R2").mkdir(parents=True, exist_ok=True)

    filtered = [dict(it) for it in image_items if str(it["model"]) in set(models)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(filtered))

    key_rows: List[Dict[str, Any]] = []
    first_shape: Tuple[int, int] = (128, 128)
    for out_idx, src_idx in enumerate(perm):
        item = filtered[int(src_idx)]
        blind_name = f"img_{out_idx:04d}.png"
        if "rgb_array" in item and item["rgb_array"] is not None:
            rgb = np.asarray(item["rgb_array"], dtype=np.uint8)
        else:
            with Image.open(item["rgb_path"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        first_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        Image.fromarray(rgb).save(blind_dir / blind_name)

        vbox = item.get("valid_box")
        key_rows.append(
            {
                "blind_file": blind_name,
                "image_id": str(item["image_id"]),
                "model": str(item["model"]),
                "seed": int(item.get("seed", 0)),
                "stratum": str(item.get("stratum", "unspecified")),
                "valid_box": json.dumps(list(vbox)) if vbox is not None else "",
                "img_h": int(rgb.shape[0]),
                "img_w": int(rgb.shape[1]),
            }
        )

    key_csv = sealed_dir / "key_do_not_open.csv"
    pd.DataFrame(key_rows).to_csv(key_csv, index=False)
    instr_path = output_dir / "ANNOTATOR_INSTRUCTIONS.md"
    _write_annotator_instructions(
        instr_path,
        display_scale=display_scale,
        image_res=first_shape[0] * display_scale,
        models_count=len(set(r["model"] for r in key_rows)),
    )
    meta = {
        "n_blinded_items": len(key_rows),
        "models": list(models),
        "seed": int(seed),
        "display_scale": int(display_scale),
        "base_resolution": list(first_shape),
        "status": "pending_human_annotation",
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def save_annotation_record(record: AnnotationRecord, annotator_dir: Path, valid_mask: Optional[np.ndarray] = None) -> Path:
    """Saves structured JSON + rasterized binary mask PNG and appends/updates CSV ledger."""
    annotator_dir = Path(annotator_dir)
    masks_dir = annotator_dir / "traced_masks"
    json_dir = annotator_dir / "json"
    masks_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(record.blind_file).stem
    mask = rasterize_annotation_shapes(record, valid_mask=valid_mask)
    Image.fromarray(np.where(mask, np.uint8(255), np.uint8(0)), mode="L").save(masks_dir / record.blind_file)

    json_path = json_dir / f"{stem}.json"
    json_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")

    csv_path = annotator_dir / f"annotations_{record.annotator_id}.csv"
    row = {
        "blind_file": record.blind_file,
        "annotator_id": record.annotator_id,
        "n_outer": len(record.outer_polygons),
        "n_holes": len(record.hole_polygons),
        "n_open_curves": len(record.open_curves),
        "n_tips": len(record.tip_landmarks),
        "n_notches": len(record.notch_landmarks),
        "mask_area_px": int(mask.sum()),
        "timestamp_utc": record.timestamp_utc,
        "json_path": str(json_path),
    }
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[df["blind_file"] != record.blind_file]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.sort_values("blind_file").to_csv(csv_path, index=False)
    return json_path


def run_annotator_session(
    package_dir: Path,
    annotator_id: str,
    scale: int = 6,
) -> int:
    """Runs interactive OpenCV blinded tracing UI supporting outer/hole/open-curve & tip/notch landmarks."""
    package_dir = Path(package_dir)
    blind_dir = package_dir / "blind_images"
    ann_dir = package_dir / "annotations" / annotator_id
    masks_dir = ann_dir / "traced_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    done_count = 0
    window_name = f"C311 Blinded Trace [{annotator_id}]"
    cv2.namedWindow(window_name)
    state: Dict[str, Any] = {
        "mode_idx": 0,
        "active_pts": [],
        "outer": [],
        "holes": [],
        "open_curves": [],
        "tips": [],
        "notches": [],
    }

    def _on_click(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pt = (float(x) / float(scale), float(y) / float(scale))
        mode = SHAPE_MODES[state["mode_idx"]]
        if mode == "TIP_LANDMARK":
            state["tips"].append(pt)
        elif mode == "NOTCH_LANDMARK":
            state["notches"].append(pt)
        else:
            state["active_pts"].append(pt)

    cv2.setMouseCallback(window_name, _on_click)
    try:
        for img_path in sorted(blind_dir.glob("img_*.png")):
            if (masks_dir / img_path.name).exists():
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            big = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
            for k in ("active_pts", "outer", "holes", "open_curves", "tips", "notches"):
                state[k] = []
            state["mode_idx"] = 0

            while True:
                view = big.copy()
                s = float(scale)
                for p in state["outer"]:
                    cv2.polylines(view, [np.round(np.array(p) * s).astype(np.int32)], True, (0, 240, 255), 2)
                for p in state["holes"]:
                    cv2.polylines(view, [np.round(np.array(p) * s).astype(np.int32)], True, (60, 60, 255), 2)
                for p in state["open_curves"]:
                    cv2.polylines(view, [np.round(np.array(p) * s).astype(np.int32)], False, (255, 220, 40), 2)
                if state["active_pts"]:
                    cv2.polylines(view, [np.round(np.array(state["active_pts"]) * s).astype(np.int32)], False, (255, 255, 255), 1)
                for tx, ty in state["tips"]:
                    cv2.circle(view, (int(round(tx * s)), int(round(ty * s))), 5, (80, 255, 80), -1)
                for nx, ny in state["notches"]:
                    cv2.circle(view, (int(round(nx * s)), int(round(ny * s))), 5, (255, 110, 40), -1)

                mode_lbl = SHAPE_MODES[state["mode_idx"]]
                cv2.putText(view, f"{img_path.name} | Mode: {mode_lbl} [M] | A=Commit | U=Undo | Enter=Save", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
                cv2.imshow(window_name, view)
                key = cv2.waitKey(20) & 0xFF
                if key == ord("q"):
                    return done_count
                if key == ord("m"):
                    state["mode_idx"] = (state["mode_idx"] + 1) % len(SHAPE_MODES)
                elif key == ord("r"):
                    for k in ("active_pts", "outer", "holes", "open_curves", "tips", "notches"):
                        state[k] = []
                elif key == ord("u"):
                    mode = SHAPE_MODES[state["mode_idx"]]
                    if state["active_pts"]:
                        state["active_pts"].pop()
                    elif mode == "TIP_LANDMARK" and state["tips"]:
                        state["tips"].pop()
                    elif mode == "NOTCH_LANDMARK" and state["notches"]:
                        state["notches"].pop()
                    elif mode == "HOLE" and state["holes"]:
                        state["holes"].pop()
                    elif mode == "OPEN_CURVE" and state["open_curves"]:
                        state["open_curves"].pop()
                    elif state["outer"]:
                        state["outer"].pop()
                elif key == ord("a"):
                    mode = SHAPE_MODES[state["mode_idx"]]
                    pts = list(state["active_pts"])
                    if mode == "OUTER" and len(pts) >= 3:
                        state["outer"].append(pts)
                        state["active_pts"] = []
                    elif mode == "HOLE" and len(pts) >= 3:
                        state["holes"].append(pts)
                        state["active_pts"] = []
                    elif mode == "OPEN_CURVE" and len(pts) >= 2:
                        state["open_curves"].append(pts)
                        state["active_pts"] = []
                elif key == 13:
                    # Commit active curve if left open cleanly
                    mode = SHAPE_MODES[state["mode_idx"]]
                    if mode == "OUTER" and len(state["active_pts"]) >= 3:
                        state["outer"].append(list(state["active_pts"]))
                        state["active_pts"] = []
                    elif mode == "OPEN_CURVE" and len(state["active_pts"]) >= 2:
                        state["open_curves"].append(list(state["active_pts"]))
                        state["active_pts"] = []
                    if state["outer"] or state["open_curves"]:
                        rec = AnnotationRecord(
                            blind_file=img_path.name,
                            annotator_id=annotator_id,
                            image_shape=(h, w),
                            outer_polygons=list(state["outer"]),
                            hole_polygons=list(state["holes"]),
                            open_curves=list(state["open_curves"]),
                            tip_landmarks=list(state["tips"]),
                            notch_landmarks=list(state["notches"]),
                        )
                        save_annotation_record(rec, ann_dir)
                        done_count += 1
                        break
    finally:
        cv2.destroyAllWindows()
    return done_count


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray, valid: Optional[np.ndarray] = None) -> float:
    """Computes pixel-level Cohen's kappa between two binary masks inside `valid`."""
    va = np.asarray(a, dtype=bool)
    vb = np.asarray(b, dtype=bool)
    if valid is not None:
        vm = np.asarray(valid, dtype=bool)
        va = va[vm]
        vb = vb[vm]
    else:
        va = va.ravel()
        vb = vb.ravel()
    n = float(len(va))
    if n == 0.0:
        return np.nan
    tp = float((va & vb).sum())
    fp = float((~va & vb).sum())
    fn = float((va & ~vb).sum())
    tn = float((~va & ~vb).sum())
    po = (tp + tn) / n
    p_yes_a = (tp + fn) / n
    p_yes_b = (tp + fp) / n
    pe = p_yes_a * p_yes_b + (1.0 - p_yes_a) * (1.0 - p_yes_b)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_inter_annotator_agreement(
    annotator1_dir: Path,
    annotator2_dir: Path,
    valid_masks_by_file: Optional[Dict[str, np.ndarray]] = None,
    dice_disagreement_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Computes two-annotator pixel, boundary, topology & landmark agreement and flags disagreements."""
    d1, d2 = Path(annotator1_dir), Path(annotator2_dir)
    j1 = {p.name: p for p in sorted((d1 / "json").glob("img_*.json"))}
    j2 = {p.name: p for p in sorted((d2 / "json").glob("img_*.json"))}
    m1 = {p.name: p for p in sorted((d1 / "traced_masks").glob("img_*.png"))}
    m2 = {p.name: p for p in sorted((d2 / "traced_masks").glob("img_*.png"))}

    shared_pngs = sorted(set(m1.keys()) & set(m2.keys()))
    if not shared_pngs:
        return {
            "status": "pending_human_annotation",
            "n_paired": 0,
            "summary": {},
            "per_item": pd.DataFrame(),
            "disagreements": pd.DataFrame(),
        }

    rows: List[Dict[str, Any]] = []
    for fname in shared_pngs:
        arr1 = np.asarray(Image.open(m1[fname]).convert("L"), dtype=np.uint8) > 127
        arr2 = np.asarray(Image.open(m2[fname]).convert("L"), dtype=np.uint8) > 127
        valid = valid_masks_by_file.get(fname) if valid_masks_by_file is not None else None

        seg = compute_segmentation_metrics(arr1, arr2, valid_mask=valid)
        geom = compute_boundary_geometry_metrics(arr1, arr2, valid_mask=valid)
        kappa = _cohens_kappa_binary(arr1, arr2, valid=valid)

        jname = f"{Path(fname).stem}.json"
        rec1 = AnnotationRecord.from_dict(json.loads(j1[jname].read_text(encoding="utf-8"))) if jname in j1 else None
        rec2 = AnnotationRecord.from_dict(json.loads(j2[jname].read_text(encoding="utf-8"))) if jname in j2 else None
        tips_1 = len(rec1.tip_landmarks) if rec1 is not None else np.nan
        tips_2 = len(rec2.tip_landmarks) if rec2 is not None else np.nan
        notches_1 = len(rec1.notch_landmarks) if rec1 is not None else np.nan
        notches_2 = len(rec2.notch_landmarks) if rec2 is not None else np.nan

        topo_match = bool(geom["topology_preserved"] == 1.0)
        is_disagree = bool((seg["dice"] < dice_disagreement_threshold) or (not topo_match))
        rows.append(
            {
                "blind_file": fname,
                "dice": float(seg["dice"]),
                "iou": float(seg["iou"]),
                "pixel_kappa": float(kappa),
                "assd_px": float(geom["assd_px"]) if np.isfinite(geom["assd_px"]) else np.nan,
                "hd95_px": float(geom["hd95_px"]) if np.isfinite(geom["hd95_px"]) else np.nan,
                "bf1_1": float(geom["bf1_1"]),
                "bf1_2": float(geom["bf1_2"]),
                "sharp_px": float(geom["sharp_px"]) if np.isfinite(geom["sharp_px"]) else np.nan,
                "inward_notch_px": float(geom["inward_notch_px"]) if np.isfinite(geom["inward_notch_px"]) else np.nan,
                "outward_tip_px": float(geom["outward_tip_px"]) if np.isfinite(geom["outward_tip_px"]) else np.nan,
                "r1_n_comp": int(geom["gt_n_components"]),
                "r2_n_comp": int(geom["pred_n_components"]),
                "r1_n_holes": int(geom["gt_n_holes"]),
                "r2_n_holes": int(geom["pred_n_holes"]),
                "topology_exact_match": topo_match,
                "r1_tips": tips_1,
                "r2_tips": tips_2,
                "r1_notches": notches_1,
                "r2_notches": notches_2,
                "disagreement_flag": is_disagree,
            }
        )

    df = pd.DataFrame(rows)
    disagreements = df[df["disagreement_flag"]].copy().reset_index(drop=True)
    summary: Dict[str, Any] = {
        "status": "evaluated",
        "n_paired": int(len(df)),
        "mean_dice": float(df["dice"].mean()),
        "median_dice": float(df["dice"].median()),
        "mean_pixel_kappa": float(df["pixel_kappa"].mean()),
        "mean_assd_px": float(df["assd_px"].mean()),
        "mean_bf1_2": float(df["bf1_2"].mean()),
        "topology_agreement_rate": float(df["topology_exact_match"].mean()),
        "n_disagreements": int(len(disagreements)),
        "disagreement_rate": float(len(disagreements) / float(len(df))),
    }
    if df["r1_tips"].notna().sum() >= 3 and df["r1_tips"].std() > 0 and df["r2_tips"].std() > 0:
        summary["tip_count_spearman_r"] = float(stats.spearmanr(df["r1_tips"], df["r2_tips"], nan_policy="omit").statistic)
    if df["r1_notches"].notna().sum() >= 3 and df["r1_notches"].std() > 0 and df["r2_notches"].std() > 0:
        summary["notch_count_spearman_r"] = float(stats.spearmanr(df["r1_notches"], df["r2_notches"], nan_policy="omit").statistic)
    return {
        "status": "evaluated",
        "n_paired": int(len(df)),
        "summary": summary,
        "per_item": df,
        "disagreements": disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Phase 12 Blinded Human Annotation Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("trace", help="Run interactive multi-shape blinded annotator session")
    p_tr.add_argument("--package", type=Path, required=True)
    p_tr.add_argument("--annotator", type=str, required=True)
    p_tr.add_argument("--scale", type=int, default=6)

    p_ag = sub.add_parser("agreement", help="Evaluate inter-annotator agreement on a completed study")
    p_ag.add_argument("--package", type=Path, required=True)
    p_ag.add_argument("--r1", type=str, default="R1")
    p_ag.add_argument("--r2", type=str, default="R2")
    args = parser.parse_args()

    if args.cmd == "trace":
        n_done = run_annotator_session(args.package, args.annotator, scale=args.scale)
        print(f"Annotated {n_done} images cleanly for {args.annotator}.")
    elif args.cmd == "agreement":
        res = compute_inter_annotator_agreement(
            args.package / "annotations" / args.r1,
            args.package / "annotations" / args.r2,
        )
        print(json.dumps({"status": res["status"], "n_paired": res["n_paired"], "summary": res["summary"]}, indent=2))


if __name__ == "__main__":
    main()
