"""Stage 7 (Phase 14): Standalone Validated Inference Module & CLI.

Supports both remediated self-contained checkpoints (`best.pt` / `resume.pt`) and legacy
historical generator `state_dict` files (`mae.pt`) with:
  * Strict input mask validation (chromatic RGB photo rejection, empty/corrupt checks, size guards)
  * Canonical Stage 3 `pad_area_t05` letterbox preprocessing + valid_mask isolation
  * Automatic metadata extraction from rich checkpoints + explicit `--device` handling
  * Batched GPU/CPU inference, `[-1, 1]` -> `uint8` normalization, optional native crop restore
  * Output PNG saving + machine-readable `inference_manifest.json` provenance log

CLI usage:
  python -m src.inference --checkpoint PATH --input MASK_PATH --output OUTPUT_DIR
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.config import resolve_training_device
from src.preprocessing import CANONICAL_PREPROCESS_METHOD, LetterboxGeometry, preprocess_mask
from src.training import make_generator, mask_tensor_to_valid


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class MaskValidationResult:
    source_path: str
    height: int
    width: int
    channels: int
    is_strict_binary: bool
    foreground_pixels: int
    foreground_fraction: float
    warnings: Tuple[str, ...]


def _load_raw_mask_array(path: Path) -> Tuple[np.ndarray, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Mask file does not exist: {path}")
    try:
        with Image.open(path) as im:
            im.load()
            arr = np.asarray(im)
    except Exception as exc:
        raise ValueError(f"Unable to read mask image {path}: {exc}") from exc

    if arr.ndim == 2:
        return arr, 1
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3].astype(np.int16)
        max_ch_diff = int(np.max(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
        if max_ch_diff > 15:
            raise ValueError(
                f"Input {path.name} appears to be a color RGB photo (max channel spread={max_ch_diff}), not a lesion mask."
            )
        gray = arr[..., 0] if max_ch_diff == 0 else np.round(rgb.mean(axis=2)).astype(np.uint8)
        return gray, int(arr.shape[2])
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0], 1
    raise ValueError(f"Unsupported mask shape {arr.shape} for {path}")


def validate_mask_input(
    mask_path: Path,
    threshold: int = 127,
    allow_empty_mask: bool = False,
    min_size: int = 16,
) -> Tuple[np.ndarray, MaskValidationResult]:
    """Loads and validates a candidate lesion segmentation mask before inference."""
    gray, n_ch = _load_raw_mask_array(Path(mask_path))
    h, w = int(gray.shape[0]), int(gray.shape[1])
    if min(h, w) < int(min_size):
        raise ValueError(f"Mask {mask_path.name} dimensions {(h, w)} smaller than minimum {min_size}px")

    uniq = np.unique(gray)
    is_strict_bin = bool(len(uniq) <= 2 and set(int(u) for u in uniq).issubset({0, 1, 255}))
    warnings: List[str] = []
    if not is_strict_bin:
        warnings.append(f"non_binary_intensity_values(n_unique={len(uniq)}, threshold>{threshold})")

    m_bool = gray > int(threshold)
    fg = int(m_bool.sum())
    frac = float(fg) / float(h * w)
    if fg == 0:
        if not allow_empty_mask:
            raise ValueError(f"Empty mask (0 foreground pixels after >{threshold} threshold): {mask_path}")
        warnings.append("empty_foreground_mask")
    elif frac >= 0.999:
        warnings.append(f"near_full_frame_mask(fg_frac={frac:.4f})")

    info = MaskValidationResult(
        source_path=str(mask_path),
        height=h,
        width=w,
        channels=n_ch,
        is_strict_binary=is_strict_bin,
        foreground_pixels=fg,
        foreground_fraction=frac,
        warnings=tuple(warnings),
    )
    return m_bool, info


def prepare_mask_for_inference(
    mask_bool: np.ndarray,
    target_size: int,
    preprocess_mode: str = "auto",
    explicit_valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, LetterboxGeometry, str]:
    """Preprocesses a validated mask to model resolution `(target_size, target_size)` cleanly."""
    h, w = int(mask_bool.shape[0]), int(mask_bool.shape[1])
    sz = int(target_size)

    if preprocess_mode not in ("auto", "letterbox", "direct"):
        raise ValueError(f"Unknown preprocess_mode {preprocess_mode!r}; expected auto|letterbox|direct")

    if preprocess_mode == "direct" or (preprocess_mode == "auto" and h == sz and w == sz):
        if (h, w) != (sz, sz):
            raise ValueError(f"Direct preprocessing requires {(sz, sz)}, got {(h, w)}")
        if explicit_valid_mask is not None:
            v = np.asarray(explicit_valid_mask, dtype=bool)
            if v.shape != (sz, sz):
                raise ValueError(f"explicit_valid_mask shape {v.shape} != {(sz, sz)}")
        else:
            v = np.ones((sz, sz), dtype=bool)
        m = mask_bool & v
        geom = LetterboxGeometry(w, h, sz, 1.0, w, h, 0, 0)
        return m, v, geom, "direct_identity"

    m_proc, v_proc, geom = preprocess_mask(
        mask_bool,
        method=CANONICAL_PREPROCESS_METHOD,
        target_size=sz,
    )
    if explicit_valid_mask is not None:
        v_exp, _, _ = preprocess_mask(
            np.asarray(explicit_valid_mask, dtype=bool),
            method=CANONICAL_PREPROCESS_METHOD,
            target_size=sz,
        )
        v_proc = v_proc & v_exp
        m_proc = m_proc & v_proc
    return m_proc, v_proc, geom, CANONICAL_PREPROCESS_METHOD


def load_generator_for_inference(
    checkpoint_path: Path,
    device: Any,
    override_gen_width: Optional[int] = None,
    override_image_size: Optional[int] = None,
    override_mask_outside_valid: Optional[bool] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Loads either a rich `C311_REMEDIATION_V1` checkpoint or a legacy bare `state_dict`."""
    import torch

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_p}")

    raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint payload type {type(raw).__name__} in {ckpt_p}")

    if "generator_state_dict" in raw:
        state_dict = raw["generator_state_dict"]
        ckpt_format = str(raw.get("checkpoint_format_version", "remediated_rich"))
        gen_width = int(override_gen_width or raw.get("gen_width", 32))
        image_size = int(override_image_size or raw.get("image_size", 128))
        mask_valid = bool(
            override_mask_outside_valid
            if override_mask_outside_valid is not None
            else raw.get("mask_outside_valid", True)
        )
        meta = {
            "checkpoint_path": str(ckpt_p),
            "checkpoint_format": ckpt_format,
            "experiment_id": raw.get("experiment_id"),
            "variant": raw.get("variant"),
            "seed": raw.get("seed"),
            "epoch": raw.get("epoch"),
            "config_hash": raw.get("config_hash"),
            "selection_metric": raw.get("selection_metric"),
            "selection_score": raw.get("selection_score"),
            "gen_width": gen_width,
            "image_size": image_size,
            "mask_outside_valid": mask_valid,
        }
    else:
        state_dict = raw
        gen_width = int(override_gen_width or 32)
        image_size = int(override_image_size or 128)
        mask_valid = bool(True if override_mask_outside_valid is None else override_mask_outside_valid)
        meta = {
            "checkpoint_path": str(ckpt_p),
            "checkpoint_format": "legacy_state_dict",
            "experiment_id": None,
            "variant": None,
            "seed": None,
            "epoch": None,
            "config_hash": None,
            "selection_metric": None,
            "selection_score": None,
            "gen_width": gen_width,
            "image_size": image_size,
            "mask_outside_valid": mask_valid,
        }

    model = make_generator(gen_width=gen_width)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval().requires_grad_(False)
    meta["param_count"] = int(sum(p.numel() for p in model.parameters()))
    return model, meta


def _gather_input_paths(input_path: Path) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No mask image files found inside directory: {p}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {p}")


def predict_mask_batch(
    model: Any,
    masks_bool: np.ndarray,
    valid_masks: np.ndarray,
    device: Any,
    batch_size: int = 16,
    mask_outside_valid: bool = True,
) -> np.ndarray:
    """Runs normalized batched generator inference returning `(N, H, W, 3)` uint8 images."""
    import torch

    n, h, w = masks_bool.shape
    if valid_masks.shape != (n, h, w):
        raise ValueError(f"valid_masks shape {valid_masks.shape} != {(n, h, w)}")

    out = np.zeros((n, h, w, 3), dtype=np.uint8)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, max(1, int(batch_size))):
            e = min(n, s + max(1, int(batch_size)))
            x = torch.from_numpy(np.ascontiguousarray(masks_bool[s:e, None].astype(np.float32))).to(device)
            v = torch.from_numpy(np.ascontiguousarray(valid_masks[s:e, None])).to(device)
            pred = model(x)
            if mask_outside_valid:
                pred = mask_tensor_to_valid(pred, v, fill_value=-1.0)
            rgb = ((pred + 1.0) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            out[s:e] = rgb
    return out


def _restore_native_crop(img_u8: np.ndarray, geom: LetterboxGeometry) -> np.ndarray:
    crop = img_u8[geom.y0 : geom.y1, geom.x0 : geom.x1]
    if (crop.shape[0], crop.shape[1]) == (geom.src_h, geom.src_w):
        return crop
    return np.asarray(
        Image.fromarray(crop, mode="RGB").resize((geom.src_w, geom.src_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )


def run_inference(
    checkpoint_path: Path,
    input_path: Path,
    output_dir: Path,
    device: str = "auto",
    batch_size: int = 16,
    preprocess_mode: str = "auto",
    mask_threshold: int = 127,
    allow_empty_mask: bool = False,
    restore_native_size: bool = False,
    valid_mask_path: Optional[Path] = None,
    gen_width: Optional[int] = None,
    image_size: Optional[int] = None,
    mask_outside_valid: Optional[bool] = None,
) -> Dict[str, Any]:
    """Full validated inference pipeline saving PNG outputs and provenance manifest."""
    import torch

    dev, dev_info = resolve_training_device(requested=device, require_cuda=(device == "cuda"))
    model, ckpt_meta = load_generator_for_inference(
        checkpoint_path=checkpoint_path,
        device=dev,
        override_gen_width=gen_width,
        override_image_size=image_size,
        override_mask_outside_valid=mask_outside_valid,
    )
    target_size = int(ckpt_meta["image_size"])
    apply_valid_mask = bool(ckpt_meta["mask_outside_valid"])

    explicit_valid: Optional[np.ndarray] = None
    if valid_mask_path is not None:
        v_raw, _ = _load_raw_mask_array(Path(valid_mask_path))
        explicit_valid = v_raw > 127

    input_files = _gather_input_paths(Path(input_path))
    prep_masks: List[np.ndarray] = []
    prep_valids: List[np.ndarray] = []
    geoms: List[LetterboxGeometry] = []
    validations: List[MaskValidationResult] = []
    prep_ops: List[str] = []

    for fpath in input_files:
        m_bool, val_info = validate_mask_input(
            fpath,
            threshold=mask_threshold,
            allow_empty_mask=allow_empty_mask,
        )
        m_proc, v_proc, geom, op = prepare_mask_for_inference(
            m_bool,
            target_size=target_size,
            preprocess_mode=preprocess_mode,
            explicit_valid_mask=explicit_valid,
        )
        prep_masks.append(m_proc)
        prep_valids.append(v_proc)
        geoms.append(geom)
        validations.append(val_info)
        prep_ops.append(op)

    masks_arr = np.stack(prep_masks, axis=0)
    valids_arr = np.stack(prep_valids, axis=0)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.monotonic()
    preds_u8 = predict_mask_batch(
        model=model,
        masks_bool=masks_arr,
        valid_masks=valids_arr,
        device=dev,
        batch_size=batch_size,
        mask_outside_valid=apply_valid_mask,
    )
    elapsed_sec = time.monotonic() - t0
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2), 3) if dev.type == "cuda" else 0.0

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for fpath, val_info, geom, op, pred_u8 in zip(input_files, validations, geoms, prep_ops, preds_u8):
        final_u8 = _restore_native_crop(pred_u8, geom) if restore_native_size else pred_u8
        out_file = out_dir / f"{fpath.stem}.png"
        Image.fromarray(final_u8, mode="RGB").save(out_file)
        with open(out_file, "rb") as fh:
            out_sha = hashlib.sha256(fh.read()).hexdigest()
        records.append(
            {
                **asdict(val_info),
                "preprocess_op": op,
                "output_path": str(out_file),
                "output_height": int(final_u8.shape[0]),
                "output_width": int(final_u8.shape[1]),
                "output_sha256": out_sha,
            }
        )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": ckpt_meta,
        "device": dev_info,
        "batch_size": int(batch_size),
        "preprocess_mode": preprocess_mode,
        "restore_native_size": bool(restore_native_size),
        "n_images": len(records),
        "total_inference_sec": round(elapsed_sec, 4),
        "ms_per_image": round((1000.0 * elapsed_sec) / max(1, len(records)), 3),
        "peak_vram_mb": peak_vram_mb,
        "items": records,
    }
    manifest_path = out_dir / "inference_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validated generator inference CLI for lesion masks.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt / mae.pt checkpoint")
    p.add_argument("--input", type=Path, required=True, help="Path to input binary mask PNG or folder")
    p.add_argument("--output", type=Path, required=True, help="Directory to save generated RGB images")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--preprocess-mode", type=str, default="auto", choices=("auto", "letterbox", "direct"))
    p.add_argument("--mask-threshold", type=int, default=127)
    p.add_argument("--allow-empty-mask", action="store_true")
    p.add_argument("--restore-native-size", action="store_true")
    p.add_argument("--valid-mask", type=Path, default=None, help="Optional explicit valid_mask PNG")
    p.add_argument("--gen-width", type=int, default=None, help="Override generator width (for legacy ckpts)")
    p.add_argument("--image-size", type=int, default=None, help="Override resolution (for legacy ckpts)")
    return p


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    summary = run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_dir=args.output,
        device=args.device,
        batch_size=args.batch_size,
        preprocess_mode=args.preprocess_mode,
        mask_threshold=args.mask_threshold,
        allow_empty_mask=args.allow_empty_mask,
        restore_native_size=args.restore_native_size,
        valid_mask_path=args.valid_mask,
        gen_width=args.gen_width,
        image_size=args.image_size,
    )
    print(
        f"[inference] Rendered {summary['n_images']} images in {summary['total_inference_sec']:.3f}s "
        f"({summary['ms_per_image']:.2f} ms/img) on {summary['device']['resolved']} -> {args.output}",
        flush=True,
    )
