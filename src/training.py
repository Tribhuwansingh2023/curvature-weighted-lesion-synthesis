"""Stage 7 (Phases 7 & 13): Reproducible Valid-Masked Training, Border-Weight Calibration & Checkpointing.

Fixes all training-side flaws identified in the Stage 1-6 audit while preserving every
historical notebook/checkpoint artifact unmodified:
  * Loads strictly leak-free groups from `data/C311_REMEDIATION_V1/split_v2.csv` (blocks all
    confirmation / excluded cohorts from training, validation, and kappa_ref calibration).
  * Preprocesses photo-mask pairs via Stage 3 canonical `pad_area_t05` (`canonical_preprocess_pair`)
    into isolated resolution-specific caches (`128x128` vs `256x256`).
  * Computes valid-confined, localized-border-buffered `RETR_TREE` weight maps via Stage 5
    `compute_buffered_border_weight_maps` with strict equal-budget conservation:
    `W[~valid] == 0.0` and `sum(W_B[valid]) == sum(W_C[valid]) == 1.0`.
  * Masks generator outputs outside `valid_mask` (`-1.0` padding), computes `valid_mask`-only L1
    reconstruction error, weights PatchGAN spatial scores by valid overlap, supports deterministic
    `DataLoader` workers (`num_workers == 0` and `> 0`), gradient accumulation, and AMP `GradScaler`
    unscaling before gradient clipping.
  * Selects `best.pt` strictly on `split_v2` `validation` via `val_composite_masked` (valid L1 +
    non-circular Stage 5 `otsu_rem` Dice & Boundary F1@2px) and saves rich self-contained checkpoints
    (`config`, `config_hash`, `manifest_hashes`, `environment_metadata`, `peak_vram_mb`,
    `training_duration_sec`, plus exact RNG-state `resume.pt`).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from src.border_handling import compute_buffered_border_weight_maps, extract_border_aware_contours
from src.config import (
    DEFAULT_PROJECT_ROOT,
    ExperimentConfig,
    apply_reproducibility,
    collect_environment_metadata,
    compute_config_hash,
    config_to_dict,
    estimate_vram_and_runtime,
    get_effective_geometry_params,
    load_experiment_config,
    make_torch_generator,
    make_worker_init_fn,
    resolve_training_device,
    save_experiment_config,
    validate_experiment_config,
)
from src.data_audit import load_archive_index
from src.evaluation import build_unet, evaluate_geometry_with_cached_gt, precompute_gt_cache
from src.metrics import compute_image_quality_metrics, compute_segmentation_metrics
from src.preprocessing import canonical_preprocess_pair
from src.vignette import otsu_segment_lesion


WEIGHT_CHANNEL_INDEX: Dict[str, int] = {
    "B": 0,  # Uniform border reconstruction weight
    "C": 1,  # Turning-angle weighted border reconstruction
    "S": 2,  # Single-scale Gaussian curvature blended
    "D": 3,  # Multi-scale Gaussian curvature blended
    "G": 0,  # Uniform border (+ optional critic)
    "H": 3,  # Multi-scale curvature (+ optional critic)
}


# ---------------------------------------------------------------------------
# Atomic & Rich Checkpointing Utilities (weights_only=True compatible)
# ---------------------------------------------------------------------------

def atomic_torch_save(obj: Any, path: Path) -> Path:
    """Atomically writes a PyTorch artifact without leaving half-written `.pt` files."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)
    return p


def _numpy_rng_to_plain(state: Tuple[Any, ...]) -> Dict[str, Any]:
    algo, arr, pos, has_gauss, cached = state
    return {
        "algo": str(algo),
        "keys": [int(x) for x in np.asarray(arr, dtype=np.uint32).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _plain_to_numpy_rng(plain: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(plain["algo"]),
        np.asarray(plain["keys"], dtype=np.uint32),
        int(plain["pos"]),
        int(plain["has_gauss"]),
        float(plain["cached_gaussian"]),
    )


def capture_rng_states() -> Dict[str, Any]:
    """Captures Python, NumPy, CPU Torch, and CUDA Torch RNG states as pure primitives/tensors."""
    import torch

    # random.getstate() contains (version, tuple_of_ints, gauss_next)
    py_ver, py_internal, py_gauss = random.getstate()
    out: Dict[str, Any] = {
        "python": [int(py_ver), [int(x) for x in py_internal], float(py_gauss) if py_gauss is not None else None],
        "numpy": _numpy_rng_to_plain(np.random.get_state()),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return out


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restores Python, NumPy, CPU Torch, and CUDA Torch RNG states saved by `capture_rng_states`."""
    import torch

    py_ver, py_internal, py_gauss = states["python"]
    random.setstate((int(py_ver), tuple(int(x) for x in py_internal), py_gauss))
    np.random.set_state(_plain_to_numpy_rng(states["numpy"]))
    torch.set_rng_state(states["torch_cpu"].cpu())
    cuda_states = states.get("torch_cuda") or []
    if torch.cuda.is_available() and len(cuda_states) > 0:
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


# ---------------------------------------------------------------------------
# Architecture & Valid-Mask Tensor Operations
# ---------------------------------------------------------------------------

def make_generator(gen_width: int = 32) -> Any:
    """Builds mask-conditioned UNet generator matching the historical 3.92M-param layout."""
    import torch.nn as nn

    return nn.Sequential(build_unet(1, 3, width=int(gen_width)), nn.Tanh())


def make_discriminator(base_width: int = 32, use_spectral_norm: bool = True) -> Any:
    """Builds conditional PatchGAN discriminator with optional spectral normalization."""
    import torch.nn as nn
    from torch.nn.utils import spectral_norm

    w = int(base_width)
    specs = [
        (4, w, 2),
        (w, w * 2, 2),
        (w * 2, w * 4, 2),
        (w * 4, w * 8, 1),
    ]
    layers: List[Any] = []
    for cin, cout, stride in specs:
        conv = nn.Conv2d(cin, cout, 4, stride, 1)
        layers.append(spectral_norm(conv) if use_spectral_norm else conv)
        if cin != 4:
            layers.append(nn.GroupNorm(min(8, cout), cout))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    head = nn.Conv2d(w * 8, 1, 4, 1, 1)
    layers.append(spectral_norm(head) if use_spectral_norm else head)
    return nn.Sequential(*layers)


def mask_tensor_to_valid(tensor: Any, valid_mask: Any, fill_value: float = -1.0) -> Any:
    """Replaces padded pixels outside `valid_mask` cleanly without breaking gradients inside valid."""
    import torch

    v = valid_mask > 0.5
    if v.shape[1] == 1 and tensor.shape[1] != 1:
        v = v.expand(-1, tensor.shape[1], -1, -1)
    return torch.where(v, tensor, tensor.new_full((), float(fill_value)).expand_as(tensor))


def compute_valid_patch_weights(valid_mask: Any, target_hw: Tuple[int, int]) -> Any:
    """Computes normalized per-sample PatchGAN weights proportional to valid pixel overlap."""
    import torch.nn.functional as F

    vp = F.adaptive_avg_pool2d(valid_mask.float(), target_hw)
    denom = vp.sum(dim=(1, 2, 3), keepdim=True)
    # Fallback cleanly if an entire dummy mask is empty during degenerate stress testing
    uniform = vp.new_full(vp.shape, 1.0 / float(max(1, target_hw[0] * target_hw[1])))
    valid_has_area = denom > 1e-6
    safe_norm = vp / denom.clamp(min=1e-6)
    return safe_norm.where(valid_has_area, uniform)


def compute_discriminator_loss(
    disc: Any,
    x_mask: Any,
    real_photo: Any,
    fake_photo: Any,
    valid_mask: Any,
    valid_patch_weighting: bool = True,
) -> Any:
    """Conditional PatchGAN Softplus loss weighted over overlapping valid image patches."""
    import torch
    import torch.nn.functional as F

    real_logits = disc(torch.cat([x_mask, real_photo], dim=1))
    fake_logits = disc(torch.cat([x_mask, fake_photo.detach()], dim=1))
    per_patch = 0.5 * (F.softplus(-real_logits) + F.softplus(fake_logits))
    if not valid_patch_weighting:
        return per_patch.mean()
    pw = compute_valid_patch_weights(valid_mask, (real_logits.shape[-2], real_logits.shape[-1]))
    return (per_patch * pw).sum(dim=(1, 2, 3)).mean()


def compute_generator_loss(
    variant: str,
    disc: Any,
    x_mask: Any,
    real_photo: Any,
    fake_photo: Any,
    valid_mask: Any,
    weight_maps: Optional[Any],
    cfg: ExperimentConfig,
    critic: Optional[Any] = None,
) -> Tuple[Any, Dict[str, float]]:
    """Computes strictly `valid_mask`-normalized generator loss matching `A/B/C` fairness."""
    import torch
    import torch.nn.functional as F

    fake_logits = disc(torch.cat([x_mask, fake_photo], dim=1))
    if cfg.training.valid_patch_weighting:
        pw = compute_valid_patch_weights(valid_mask, (fake_logits.shape[-2], fake_logits.shape[-1]))
        adv = (F.softplus(-fake_logits) * pw).sum(dim=(1, 2, 3)).mean()
    else:
        adv = F.softplus(-fake_logits).mean()

    pixel_err = (fake_photo - real_photo).abs().mean(dim=1)  # (B, H, W)
    v_f = valid_mask.squeeze(1).float()
    valid_counts = v_f.sum(dim=(1, 2)).clamp(min=1.0)
    l1_valid = ((pixel_err * v_f).sum(dim=(1, 2)) / valid_counts).mean()

    loss = adv + float(cfg.training.lambda_l1) * l1_valid
    edge_val = 0.0
    geo_val = 0.0

    if variant != "A":
        if weight_maps is None:
            raise ValueError(f"weight_maps required for border-weighted variant {variant!r}")
        ch_idx = WEIGHT_CHANNEL_INDEX[variant]
        w_border = weight_maps[:, ch_idx] * v_f
        edge_term = (w_border * pixel_err).sum(dim=(1, 2)).mean()
        loss = loss + float(cfg.training.lambda_edge) * edge_term
        edge_val = float(edge_term.detach())

        if variant in ("G", "H"):
            if critic is None or not cfg.model.use_critic:
                raise ValueError(f"Variant {variant!r} requires critic model and model.use_critic=True")
            bce = F.binary_cross_entropy_with_logits(critic(fake_photo), x_mask, reduction="none")[:, 0]
            geo_term = (w_border * bce).sum(dim=(1, 2)).mean()
            loss = loss + float(cfg.training.lambda_geo) * geo_term
            geo_val = float(geo_term.detach())

    return loss, {
        "adv": float(adv.detach()),
        "l1_valid": float(l1_valid.detach()),
        "edge": edge_val,
        "geo": geo_val,
    }


# ---------------------------------------------------------------------------
# Leak-Free Dataset Index, Preprocessing Cache & Train-Only Weight Maps
# ---------------------------------------------------------------------------

def load_dev_split_dataframe(
    cfg: ExperimentConfig,
    repo_root: Path = DEFAULT_PROJECT_ROOT,
) -> pd.DataFrame:
    """Loads `split_v2.csv` + archive index restricted strictly to non-confirmation splits."""
    data_dir = repo_root / cfg.dataset.data_dir
    split_path = repo_root / cfg.dataset.split_manifest
    conf_path = repo_root / cfg.dataset.confirm_manifest
    hist_split_csv = repo_root / "data" / "split.csv"

    idx_df = load_archive_index(
        data_dir=data_dir,
        historical_split_csv=hist_split_csv if hist_split_csv.exists() else None,
        metadata_root=data_dir,
    )
    sv2 = pd.read_csv(split_path)
    if "id" not in sv2.columns or "split" not in sv2.columns:
        raise ValueError(f"{split_path} missing required columns 'id' / 'split'")
    sv2_sub = sv2[["id", "split", "cluster_id"]].rename(columns={"id": "image_id", "split": "split_v2"})

    allowed = (
        cfg.dataset.train_split,
        cfg.dataset.val_split,
        cfg.dataset.internal_test_split,
        cfg.dataset.off_val_split,
    )
    dev_df = idx_df.merge(sv2_sub, on="image_id", how="inner")
    dev_df = dev_df[dev_df["split_v2"].isin(allowed)].copy()

    # Confirmation quarantine assertion
    if conf_path.exists():
        conf_ids = set(pd.read_csv(conf_path)["image_id"].astype(str).tolist())
        leaked = conf_ids.intersection(set(dev_df["image_id"].astype(str).tolist()))
        if leaked:
            raise RuntimeError(f"CRITICAL: Confirmation IDs detected inside development split: {sorted(leaked)[:5]}")
    if dev_df["image_id"].duplicated().any():
        raise RuntimeError("Duplicate image_id found in development split table")

    split_order = {name: i for i, name in enumerate(allowed)}
    dev_df["_split_rank"] = dev_df["split_v2"].map(split_order)
    dev_df = dev_df.sort_values(["_split_rank", "image_id"]).drop(columns=["_split_rank"]).reset_index(drop=True)
    return dev_df


def prepare_remediated_cache(
    cfg: ExperimentConfig,
    repo_root: Path = DEFAULT_PROJECT_ROOT,
    max_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Builds or loads isolated `pad_area_t05` memmap cache strictly from `split_v2` dev pairs."""
    df = load_dev_split_dataframe(cfg, repo_root=repo_root)
    if max_per_split is not None:
        parts = [df[df["split_v2"] == s].head(int(max_per_split)) for s in (
            cfg.dataset.train_split,
            cfg.dataset.val_split,
            cfg.dataset.internal_test_split,
            cfg.dataset.off_val_split,
        )]
        df = pd.concat(parts, ignore_index=True)

    sz = int(cfg.dataset.image_size)
    ids = df["image_id"].astype(str).tolist()
    splits = df["split_v2"].astype(str).tolist()
    key_payload = json.dumps(
        {
            "preprocess": cfg.dataset.preprocess_method,
            "size": sz,
            "pairs": list(zip(ids, splits)),
        },
        separators=(",", ":"),
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:10]
    cache_dir = repo_root / cfg.dataset.cache_root / f"dev_{sz}_{digest}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    m_path = cache_dir / "masks.npy"
    p_path = cache_dir / "photos.npy"
    v_path = cache_dir / "valid.npy"
    idx_path = cache_dir / "cache_index.csv"
    man_path = cache_dir / "cache_manifest.json"
    done_path = cache_dir / "done.txt"

    if not done_path.exists():
        n = len(df)
        m_mm = np.lib.format.open_memmap(m_path, "w+", bool, (n, sz, sz))
        p_mm = np.lib.format.open_memmap(p_path, "w+", np.uint8, (n, sz, sz, 3))
        v_mm = np.lib.format.open_memmap(v_path, "w+", bool, (n, sz, sz))

        data_dir = repo_root / cfg.dataset.data_dir
        row_lookup = {str(r.image_id): i for i, r in enumerate(df.itertuples(index=False))}
        for (pzip, mzip), grp in df.groupby(["photo_zip", "mask_zip"], sort=False):
            with ZipFile(data_dir / pzip, "r") as pz, ZipFile(data_dir / mzip, "r") as mz:
                for rec in grp.itertuples(index=False):
                    i = row_lookup[str(rec.image_id)]
                    photo_raw = np.asarray(Image.open(io.BytesIO(pz.read(rec.photo_member))).convert("RGB"), dtype=np.uint8)
                    mask_raw = np.asarray(Image.open(io.BytesIO(mz.read(rec.mask_member))).convert("L")) > 127
                    m_out, p_out, v_out, _ = canonical_preprocess_pair(photo_raw, mask_raw, target_size=sz)
                    m_mm[i] = m_out
                    p_mm[i] = p_out
                    v_mm[i] = v_out

        m_mm.flush()
        p_mm.flush()
        v_mm.flush()
        del m_mm, p_mm, v_mm
        df[["image_id", "split_v2", "cluster_id", "source_archive", "diagnosis"]].to_csv(idx_path, index=False)
        man_path.write_text(
            json.dumps(
                {
                    "image_size": sz,
                    "preprocess_method": cfg.dataset.preprocess_method,
                    "n_total": n,
                    "split_counts": {k: int((df["split_v2"] == k).sum()) for k in df["split_v2"].unique()},
                    "cache_digest": digest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        done_path.write_text("ok", encoding="utf-8")

    meta_df = pd.read_csv(idx_path)
    split_indices = {
        s: np.flatnonzero(meta_df["split_v2"].to_numpy() == s)
        for s in (
            cfg.dataset.train_split,
            cfg.dataset.val_split,
            cfg.dataset.internal_test_split,
            cfg.dataset.off_val_split,
        )
    }
    return {
        "cache_dir": cache_dir,
        "meta_df": meta_df,
        "split_indices": split_indices,
        "masks": np.load(m_path, mmap_mode="r"),
        "photos": np.load(p_path, mmap_mode="r"),
        "valid": np.load(v_path, mmap_mode="r"),
        "cache_digest": digest,
    }


def calibrate_kappa_refs_from_masks(
    train_masks: np.ndarray,
    train_valid: np.ndarray,
    cfg: ExperimentConfig,
) -> Tuple[float, float]:
    """Calibrates normalized curvature 95th-pct references strictly on training masks."""
    geom_p = get_effective_geometry_params(cfg)
    sigmas = geom_p["effective_sigmas"]
    refs: List[float] = []
    for sig in sigmas:
        k_vals: List[np.ndarray] = []
        for m, v in zip(train_masks, train_valid):
            res = extract_border_aware_contours(
                np.asarray(m, dtype=bool),
                valid_mask=np.asarray(v, dtype=bool),
                method=cfg.curvature.contour_method,
                sigma=float(sig),
                border_buffer_px=int(geom_p["effective_border_buffer_px"]),
                intersection_mode=cfg.curvature.intersection_mode,
            )
            if len(res.all_signed_curvature) > 0:
                k_vals.append(np.abs(res.all_signed_curvature))
        if not k_vals:
            refs.append(0.20)
        else:
            q = float(np.quantile(np.concatenate(k_vals), float(cfg.curvature.kappa_ref_quantile)))
            refs.append(max(q, 1e-4))
    return (float(refs[0]), float(refs[1]))


def compute_weight_stack_for_masks(
    masks: np.ndarray,
    valid: np.ndarray,
    cfg: ExperimentConfig,
    kappa_refs: Tuple[float, float],
) -> np.ndarray:
    """Computes strictly valid-confined `(N, 4, H, W)` `[U, C, S, D]` border weights."""
    n, h, w = masks.shape
    geom_p = get_effective_geometry_params(cfg)
    out = np.zeros((n, 4, h, w), dtype=np.float32)

    for i in range(n):
        m_i = np.asarray(masks[i], dtype=bool)
        v_i = np.asarray(valid[i], dtype=bool)
        res = compute_buffered_border_weight_maps(
            m_i,
            kappa_refs=kappa_refs,
            sigmas=geom_p["effective_sigmas"],
            valid_mask=v_i,
            method=cfg.curvature.contour_method,
            band_px=float(geom_p["effective_band_px"]),
            alpha=float(cfg.curvature.alpha),
            gain=float(cfg.curvature.gain),
            border_buffer_px=int(geom_p["effective_border_buffer_px"]),
            intersection_mode=cfg.curvature.intersection_mode,
            exclude_touched_rim_band=bool(cfg.curvature.exclude_touched_rim_band),
        )
        stack = np.stack([res["U"], res["C"], res["S"], res["D"]], axis=0).astype(np.float32)
        if not np.isfinite(stack).all() or (stack < 0.0).any():
            raise ValueError(f"Non-finite or negative border weight at sample index {i}")
        if np.any(~v_i) and np.max(stack[:, ~v_i]) > 0.0:
            raise AssertionError(f"Invalid padding weight leakage at sample index {i}")
        if not np.allclose(stack.sum(axis=(1, 2)), 1.0, atol=1e-4):
            raise AssertionError(f"Border weight conservation failed at sample index {i}: {stack.sum(axis=(1, 2))}")
        out[i] = stack

    return out


def build_or_load_train_weights(
    cache_bundle: Dict[str, Any],
    cfg: ExperimentConfig,
) -> Tuple[np.ndarray, Tuple[float, float], Dict[str, Any]]:
    """Calibrates train-only `kappa_refs` (if needed) and builds/loads `(N_train, 4, H, W)` weights."""
    train_idx = cache_bundle["split_indices"][cfg.dataset.train_split]
    train_masks = cache_bundle["masks"][train_idx]
    train_valid = cache_bundle["valid"][train_idx]

    if cfg.curvature.kappa_refs is None:
        kappa_refs = calibrate_kappa_refs_from_masks(train_masks, train_valid, cfg)
    else:
        kappa_refs = (float(cfg.curvature.kappa_refs[0]), float(cfg.curvature.kappa_refs[1]))

    geom_p = get_effective_geometry_params(cfg)
    w_sig = json.dumps(
        {
            "cache_digest": cache_bundle["cache_digest"],
            "n_train": int(len(train_idx)),
            "kappa_refs": list(kappa_refs),
            "sigmas": list(geom_p["effective_sigmas"]),
            "band_px": geom_p["effective_band_px"],
            "border_buffer_px": geom_p["effective_border_buffer_px"],
            "alpha": float(cfg.curvature.alpha),
            "gain": float(cfg.curvature.gain),
            "contour_method": cfg.curvature.contour_method,
            "intersection_mode": cfg.curvature.intersection_mode,
        },
        sort_keys=True,
    )
    w_digest = hashlib.sha256(w_sig.encode("utf-8")).hexdigest()[:10]
    w_path = cache_bundle["cache_dir"] / f"train_weights_{w_digest}.npy"
    w_meta = cache_bundle["cache_dir"] / f"train_weights_{w_digest}.json"

    if not w_path.exists():
        n, h, w = train_masks.shape
        tmp = w_path.with_suffix(".part.npy")
        mm = np.lib.format.open_memmap(tmp, "w+", np.float32, (n, 4, h, w))
        chunk = 100
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            mm[s:e] = compute_weight_stack_for_masks(train_masks[s:e], train_valid[s:e], cfg, kappa_refs)
        mm.flush()
        del mm
        os.replace(tmp, w_path)
        arr = np.load(w_path, mmap_mode="r")
        stats = {
            "kappa_refs": list(kappa_refs),
            "n_train": int(n),
            "max_sum_err": float(np.max(np.abs(np.asarray(arr).sum(axis=(2, 3)) - 1.0))),
            "weight_digest": w_digest,
        }
        w_meta.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    else:
        stats = json.loads(w_meta.read_text(encoding="utf-8"))

    return np.load(w_path, mmap_mode="r"), kappa_refs, stats


# ---------------------------------------------------------------------------
# Worker-Safe Deterministic Dataset & DataLoader
# ---------------------------------------------------------------------------

class LesionDataset:
    """Picklable map-style dataset with worker-order-invariant deterministic horizontal flips."""

    def __init__(
        self,
        masks: np.ndarray,
        photos_u8: np.ndarray,
        valid: np.ndarray,
        weights: Optional[np.ndarray] = None,
        horizontal_flip: bool = False,
        flip_seed: Optional[int] = None,
    ) -> None:
        self.masks = masks
        self.photos = photos_u8
        self.valid = valid
        self.weights = weights
        self.horizontal_flip = bool(horizontal_flip)
        self.epoch_seed = int(flip_seed) if flip_seed is not None else 0

    def set_epoch(self, seed: int, epoch: int) -> None:
        self.epoch_seed = int(seed) * 1000003 + int(epoch)

    def __len__(self) -> int:
        return int(self.masks.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        import torch

        i = int(idx)
        m = np.array(self.masks[i], dtype=np.float32)
        v = np.array(self.valid[i], dtype=bool)
        p = np.array(self.photos[i], dtype=np.float32) / 127.5 - 1.0
        m[~v] = 0.0
        p[~v] = -1.0

        do_flip = False
        if self.horizontal_flip:
            # Stateless per-(epoch_seed, sample_idx) RNG guarantees identical flips across num_workers
            sample_rng = np.random.default_rng(abs((self.epoch_seed * 2654435761) ^ i))
            do_flip = bool(sample_rng.random() < 0.5)

        x_t = torch.from_numpy(np.ascontiguousarray(m[None, ...]))
        y_t = torch.from_numpy(np.ascontiguousarray(p.transpose(2, 0, 1)))
        v_t = torch.from_numpy(np.ascontiguousarray(v[None, ...]))

        if do_flip:
            x_t = x_t.flip(-1)
            y_t = y_t.flip(-1)
            v_t = v_t.flip(-1)

        if self.weights is not None:
            w = np.array(self.weights[i], dtype=np.float32)
            w[:, ~v] = 0.0
            w_t = torch.from_numpy(np.ascontiguousarray(w))
            if do_flip:
                w_t = w_t.flip(-1)
            return x_t, y_t, v_t, w_t
        return x_t, y_t, v_t


def make_lesion_dataset(
    masks: np.ndarray,
    photos_u8: np.ndarray,
    valid: np.ndarray,
    weights: Optional[np.ndarray] = None,
    horizontal_flip: bool = False,
    flip_seed: Optional[int] = None,
) -> LesionDataset:
    """Constructs a Windows-spawn-picklable `LesionDataset` with deterministic flips."""
    return LesionDataset(
        masks=masks,
        photos_u8=photos_u8,
        valid=valid,
        weights=weights,
        horizontal_flip=horizontal_flip,
        flip_seed=flip_seed,
    )


def build_dataloader(
    dataset: Any,
    batch_size: int,
    shuffle: bool,
    seed: int,
    epoch: int = 0,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Any:
    """Builds a deterministically shuffled & worker-seeded `torch.utils.data.DataLoader`."""
    if int(num_workers) > 0:
        # Must be set before worker process spawn so OpenBLAS/OMP do not overcommit Windows pagefile
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

    from torch.utils.data import DataLoader

    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(seed, epoch)

    epoch_seed = int(seed) * 10000 + int(epoch)
    gen = make_torch_generator(epoch_seed)
    worker_fn = make_worker_init_fn(epoch_seed) if int(num_workers) > 0 else None
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=worker_fn,
        generator=gen,
        persistent_workers=False,
    )


# ---------------------------------------------------------------------------
# Non-Circular Valid-Masked Validation & Composite Checkpoint Selection
# ---------------------------------------------------------------------------

def _scalar_to_uint8_rgb(tensor_nchw: Any) -> np.ndarray:
    arr = ((tensor_nchw.detach() + 1.0) * 127.5).round().clamp(0, 255).byte()
    return arr.permute(0, 2, 3, 1).cpu().numpy()


def compute_selection_score(
    val_metrics: Dict[str, float],
    sel_cfg: Any,
) -> float:
    """Computes scalar checkpoint-selection score where higher is strictly better."""
    rule = sel_cfg.checkpoint_metric
    if rule == "val_mae_valid":
        return -float(val_metrics["val_mae_valid"])
    if rule == "val_otsu_dice":
        return float(val_metrics["val_otsu_dice"])
    if rule == "val_otsu_bf1_2":
        return float(val_metrics["val_otsu_bf1_2"])
    if rule == "val_composite_masked":
        mae_term = max(0.0, 1.0 - float(val_metrics["val_mae_valid"]) / max(float(sel_cfg.mae_scale_ref), 1e-6))
        return (
            float(sel_cfg.mae_weight) * mae_term
            + float(sel_cfg.otsu_dice_weight) * float(val_metrics["val_otsu_dice"])
            + float(sel_cfg.otsu_bf1_weight) * float(val_metrics["val_otsu_bf1_2"])
        )
    raise ValueError(f"Unsupported checkpoint_metric: {rule!r}")


def evaluate_generator_on_split(
    gen: Any,
    val_loader: Any,
    gt_cache: Sequence[Dict[str, Any]],
    cfg: ExperimentConfig,
    device: Any,
) -> Dict[str, float]:
    """Evaluates generator strictly inside `valid_mask` using non-learned Otsu + geometry cache."""
    import torch

    gen.eval()
    mae_norm_list: List[float] = []
    psnr_list: List[float] = []
    ssim_list: List[float] = []
    dice_list: List[float] = []
    bf1_list: List[float] = []
    sharp_list: List[float] = []

    sample_offset = 0
    with torch.no_grad():
        for batch in val_loader:
            x, y, v = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            fake = mask_tensor_to_valid(gen(x), v, fill_value=-1.0) if cfg.model.mask_outside_valid else gen(x)

            # Exact valid-region L1 in [-1, 1] pixel range
            pix_err = (fake - y).abs().mean(dim=1)
            vf = v.squeeze(1).float()
            mae_b = ((pix_err * vf).sum(dim=(1, 2)) / vf.sum(dim=(1, 2)).clamp(min=1.0)).cpu().numpy()

            real_u8 = _scalar_to_uint8_rgb(y)
            fake_u8 = _scalar_to_uint8_rgb(fake)
            valid_np = v.squeeze(1).cpu().numpy() > 0

            for j in range(x.shape[0]):
                gt_entry = gt_cache[sample_offset + j]
                v_j = valid_np[j]
                t_j = gt_entry["t_val"]
                iq = compute_image_quality_metrics(real_u8[j], fake_u8[j], valid_mask=v_j)
                pred_otsu = otsu_segment_lesion(fake_u8[j], v_j, use_remediated=True)
                seg = compute_segmentation_metrics(t_j, pred_otsu, valid_mask=v_j)
                geom = evaluate_geometry_with_cached_gt(
                    gt_entry,
                    pred_otsu,
                    method=cfg.curvature.contour_method,
                    sigma=float(cfg.curvature.sigmas[0]),
                    border_buffer_px=int(cfg.curvature.border_buffer_px),
                    intersection_mode=cfg.curvature.intersection_mode,
                )

                mae_norm_list.append(float(mae_b[j]))
                psnr_list.append(float(iq["psnr"]))
                ssim_list.append(float(iq["ssim"]))
                dice_list.append(float(seg["dice"]))
                bf1_list.append(float(geom["bf1_2"]) if np.isfinite(geom["bf1_2"]) else 0.0)
                if np.isfinite(geom["sharp_px"]):
                    sharp_list.append(float(geom["sharp_px"]))
            sample_offset += x.shape[0]

    metrics = {
        "val_mae_valid": float(np.mean(mae_norm_list)),
        "val_psnr_valid": float(np.nanmean(psnr_list)),
        "val_ssim_valid": float(np.nanmean(ssim_list)),
        "val_otsu_dice": float(np.mean(dice_list)),
        "val_otsu_bf1_2": float(np.mean(bf1_list)),
        "val_otsu_sharp_px": float(np.mean(sharp_list)) if sharp_list else float("nan"),
        "val_n_images": float(sample_offset),
    }
    metrics["val_composite_masked"] = compute_selection_score(
        metrics,
        type(cfg.selection)(**{**cfg.selection.__dict__, "checkpoint_metric": "val_composite_masked"}),
    )
    metrics["selection_score"] = compute_selection_score(metrics, cfg.selection)
    return metrics


# ---------------------------------------------------------------------------
# Single-Run Deterministic Trainer & Exact Resume Engine
# ---------------------------------------------------------------------------

def _unscale_and_clip_and_step(
    opt: Any,
    params: Any,
    scaler: Any,
    use_amp: bool,
    grad_clip_norm: float,
) -> bool:
    import torch

    step_skipped = False
    if use_amp and scaler is not None:
        scaler.unscale_(opt)
        if float(grad_clip_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip_norm))
        prev_scale = float(scaler.get_scale())
        scaler.step(opt)
        scaler.update()
        step_skipped = float(scaler.get_scale()) < prev_scale
    else:
        if float(grad_clip_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip_norm))
        opt.step()
    opt.zero_grad(set_to_none=True)
    return step_skipped


def train_single_run(
    cfg: ExperimentConfig,
    variant: str,
    seed: int,
    train_dataset: Any,
    val_loader: Any,
    val_gt_cache: Sequence[Dict[str, Any]],
    repo_root: Path = DEFAULT_PROJECT_ROOT,
    env_meta: Optional[Dict[str, Any]] = None,
    critic: Optional[Any] = None,
    verbose: bool = True,
    stop_after_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Trains one `(variant, seed)` GAN run with masked losses, AMP safety, and rich resume/best checkpoints."""
    import torch

    validate_experiment_config(cfg)
    if variant not in cfg.training.variants:
        raise ValueError(f"Variant {variant!r} not enabled in config {cfg.training.variants}")

    device, dev_info = resolve_training_device(cfg.training.device, require_cuda=cfg.training.require_cuda)
    repro_state = apply_reproducibility(cfg.reproducibility, seed)
    if env_meta is None:
        env_meta = collect_environment_metadata(cfg, repo_root=repo_root)

    run_dir = repo_root / cfg.checkpoint_root / cfg.experiment_id / f"{variant}_{seed}"
    log_dir = repo_root / cfg.log_root / cfg.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    G = make_generator(cfg.model.gen_width).to(device)
    D = make_discriminator(cfg.model.disc_base_width, use_spectral_norm=cfg.model.use_spectral_norm).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=float(cfg.training.lr_g), betas=cfg.training.betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=float(cfg.training.lr_d), betas=cfg.training.betas)
    t_max = max(int(cfg.training.epochs), 1)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=t_max, eta_min=float(cfg.training.min_lr))
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=t_max, eta_min=float(cfg.training.min_lr))

    use_amp = bool(cfg.training.mixed_precision and device.type == "cuda")
    if cfg.training.mixed_precision and device.type != "cuda":
        raise RuntimeError("training.mixed_precision=True requires CUDA device; CPU silent fallback forbidden.")
    scaler_g = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True) if use_amp else None
    scaler_d = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True) if use_amp else None

    if critic is not None:
        critic = critic.to(device).eval().requires_grad_(False)

    resume_path = run_dir / "resume.pt"
    best_path = run_dir / "best.pt"
    best_mae_path = run_dir / "best_mae_valid.pt"
    history_csv = log_dir / f"history_{variant}_{seed}.csv"

    history: List[Dict[str, Any]] = []
    best_sel_score = -float("inf")
    best_mae_valid = float("inf")
    best_epoch = 0
    best_mae_epoch = 0
    cumulative_sec = 0.0
    max_peak_vram_mb = 0.0

    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state.get("config_hash") != compute_config_hash(cfg):
            raise RuntimeError(
                f"Resume config_hash mismatch at {resume_path}: saved={state.get('config_hash')}, "
                f"current={compute_config_hash(cfg)}"
            )
        G.load_state_dict(state["generator_state_dict"])
        D.load_state_dict(state["discriminator_state_dict"])
        opt_g.load_state_dict(state["opt_g_state_dict"])
        opt_d.load_state_dict(state["opt_d_state_dict"])
        sched_g.load_state_dict(state["sched_g_state_dict"])
        sched_d.load_state_dict(state["sched_d_state_dict"])
        if use_amp and state.get("scaler_g_state_dict") is not None:
            scaler_g.load_state_dict(state["scaler_g_state_dict"])
            scaler_d.load_state_dict(state["scaler_d_state_dict"])
        history = list(state["history"])
        best_sel_score = float(state["best_selection_score"])
        best_mae_valid = float(state["best_mae_valid"])
        best_epoch = int(state["best_epoch"])
        best_mae_epoch = int(state["best_mae_epoch"])
        cumulative_sec = float(state["training_duration_sec"])
        max_peak_vram_mb = float(state["peak_vram_mb"])
        restore_rng_states(state["rng_states"])

    cfg_dict = config_to_dict(cfg)
    cfg_hash = compute_config_hash(cfg)
    accum = max(1, int(cfg.training.grad_accum_steps))
    total_epochs = int(cfg.training.epochs)
    target_end_epoch = total_epochs if stop_after_epoch is None else min(total_epochs, int(stop_after_epoch))
    start_epoch = len(history)

    for epoch in range(start_epoch, target_end_epoch):
        t_ep0 = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        loader = build_dataloader(
            train_dataset,
            batch_size=cfg.dataset.batch_size,
            shuffle=True,
            seed=seed,
            epoch=epoch,
            num_workers=cfg.dataset.num_workers,
            pin_memory=(cfg.dataset.pin_memory and device.type == "cuda"),
        )
        n_batches = len(loader)
        G.train()
        D.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        g_losses: List[float] = []
        d_losses: List[float] = []
        adv_losses: List[float] = []
        l1_losses: List[float] = []
        edge_losses: List[float] = []
        amp_skipped_steps = 0

        for step_idx, batch in enumerate(loader):
            # Determine exact microbatches in current accumulation window (handles trailing batches)
            win_start = (step_idx // accum) * accum
            cur_accum = min(accum, n_batches - win_start)
            is_step_boundary = ((step_idx + 1) % accum == 0) or (step_idx + 1 == n_batches)

            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)
            v = batch[2].to(device, non_blocking=True)
            maps = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None

            amp_ctx = torch.amp.autocast("cuda", enabled=True) if use_amp else nullcontext()

            # 1) Generate fake once per microbatch; strictly mask outside valid_mask
            with amp_ctx:
                raw_fake = G(x)
                fake = mask_tensor_to_valid(raw_fake, v, fill_value=-1.0) if cfg.model.mask_outside_valid else raw_fake

            # 2) Discriminator forward + backward
            D.train()
            D.requires_grad_(True)
            with amp_ctx:
                loss_d = compute_discriminator_loss(
                    D,
                    x,
                    y,
                    fake,
                    v,
                    valid_patch_weighting=cfg.training.valid_patch_weighting,
                )
            loss_d_scaled = loss_d / float(cur_accum)
            if use_amp:
                scaler_d.scale(loss_d_scaled).backward()
            else:
                loss_d_scaled.backward()

            # 3) Generator forward (through frozen D) + backward
            D.eval()
            D.requires_grad_(False)
            with amp_ctx:
                loss_g, g_parts = compute_generator_loss(
                    variant=variant,
                    disc=D,
                    x_mask=x,
                    real_photo=y,
                    fake_photo=fake,
                    valid_mask=v,
                    weight_maps=maps,
                    cfg=cfg,
                    critic=critic,
                )
            loss_g_scaled = loss_g / float(cur_accum)
            if use_amp:
                scaler_g.scale(loss_g_scaled).backward()
            else:
                loss_g_scaled.backward()

            d_losses.append(float(loss_d.detach()))
            g_losses.append(float(loss_g.detach()))
            adv_losses.append(g_parts["adv"])
            l1_losses.append(g_parts["l1_valid"])
            edge_losses.append(g_parts["edge"])

            if is_step_boundary:
                if _unscale_and_clip_and_step(opt_d, D.parameters(), scaler_d, use_amp, cfg.training.grad_clip_norm):
                    amp_skipped_steps += 1
                if _unscale_and_clip_and_step(opt_g, G.parameters(), scaler_g, use_amp, cfg.training.grad_clip_norm):
                    amp_skipped_steps += 1

        sched_g.step()
        sched_d.step()

        # Re-enable D grads cleanly before optional inspection/resume state
        D.requires_grad_(True)
        val_metrics = evaluate_generator_on_split(G, val_loader, val_gt_cache, cfg, device)

        ep_sec = time.monotonic() - t_ep0
        cumulative_sec += ep_sec
        if device.type == "cuda":
            ep_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            max_peak_vram_mb = max(max_peak_vram_mb, ep_peak_mb)
        else:
            ep_peak_mb = 0.0

        row: Dict[str, Any] = {
            "experiment_id": cfg.experiment_id,
            "variant": variant,
            "seed": int(seed),
            "epoch": epoch + 1,
            "lr_g": float(opt_g.param_groups[0]["lr"]),
            "lr_d": float(opt_d.param_groups[0]["lr"]),
            "loss_g": float(np.mean(g_losses)),
            "loss_d": float(np.mean(d_losses)),
            "loss_adv": float(np.mean(adv_losses)),
            "loss_l1_valid": float(np.mean(l1_losses)),
            "loss_edge": float(np.mean(edge_losses)),
            "amp_skipped_steps": int(amp_skipped_steps),
            "epoch_sec": round(ep_sec, 4),
            "cumulative_sec": round(cumulative_sec, 4),
            "peak_vram_mb": round(ep_peak_mb, 3),
            **val_metrics,
        }
        if not np.isfinite([row["loss_g"], row["loss_d"], row["val_mae_valid"], row["selection_score"]]).all():
            raise FloatingPointError(f"Non-finite training or validation value at {variant}_{seed} ep={epoch+1}: {row}")

        history.append(row)
        sel_score = float(row["selection_score"])
        cur_mae = float(row["val_mae_valid"])

        common_ckpt_meta = {
            "checkpoint_format_version": "c311_remediation_v1_ckpt_1.0",
            "experiment_id": cfg.experiment_id,
            "run_name": cfg.run_name,
            "variant": variant,
            "seed": int(seed),
            "epoch": epoch + 1,
            "image_size": int(cfg.dataset.image_size),
            "gen_width": int(cfg.model.gen_width),
            "mask_outside_valid": bool(cfg.model.mask_outside_valid),
            "selection_metric": cfg.selection.checkpoint_metric,
            "selection_score": sel_score,
            "val_metrics": val_metrics,
            "config": cfg_dict,
            "config_hash": cfg_hash,
            "manifest_hashes": env_meta["manifest_hashes"],
            "environment_metadata": env_meta,
            "reproducibility": repro_state,
            "device_info": dev_info,
            "training_duration_sec": round(cumulative_sec, 4),
            "peak_vram_mb": round(max_peak_vram_mb, 3),
        }

        if sel_score > best_sel_score:
            best_sel_score = sel_score
            best_epoch = epoch + 1
            atomic_torch_save(
                {**common_ckpt_meta, "generator_state_dict": G.state_dict()},
                best_path,
            )

        if cur_mae < best_mae_valid:
            best_mae_valid = cur_mae
            best_mae_epoch = epoch + 1
            atomic_torch_save(
                {**common_ckpt_meta, "generator_state_dict": G.state_dict()},
                best_mae_path,
            )

        if cfg.training.save_every_epoch_resume or (epoch + 1 == total_epochs):
            atomic_torch_save(
                {
                    **common_ckpt_meta,
                    "generator_state_dict": G.state_dict(),
                    "discriminator_state_dict": D.state_dict(),
                    "opt_g_state_dict": opt_g.state_dict(),
                    "opt_d_state_dict": opt_d.state_dict(),
                    "sched_g_state_dict": sched_g.state_dict(),
                    "sched_d_state_dict": sched_d.state_dict(),
                    "scaler_g_state_dict": scaler_g.state_dict() if use_amp else None,
                    "scaler_d_state_dict": scaler_d.state_dict() if use_amp else None,
                    "history": history,
                    "best_selection_score": best_sel_score,
                    "best_mae_valid": best_mae_valid,
                    "best_epoch": best_epoch,
                    "best_mae_epoch": best_mae_epoch,
                    "rng_states": capture_rng_states(),
                },
                resume_path,
            )

        pd.DataFrame(history).to_csv(history_csv, index=False)
        if verbose and ((epoch + 1) % 5 == 0 or epoch + 1 == total_epochs or epoch == 0):
            print(
                f"[{variant}_{seed}] ep {epoch + 1:02d}/{total_epochs} | G={row['loss_g']:.2f} "
                f"D={row['loss_d']:.3f} | mae_val={row['val_mae_valid']:.4f} "
                f"otsu_dice={row['val_otsu_dice']:.4f} bf1@2={row['val_otsu_bf1_2']:.4f} "
                f"sel={sel_score:.4f} | {ep_sec:.1f}s",
                flush=True,
            )

    return {
        "variant": variant,
        "seed": int(seed),
        "best_epoch": best_epoch,
        "best_selection_score": best_sel_score,
        "best_mae_epoch": best_mae_epoch,
        "best_mae_valid": best_mae_valid,
        "best_checkpoint": str(best_path),
        "best_mae_checkpoint": str(best_mae_path),
        "resume_checkpoint": str(resume_path),
        "history_csv": str(history_csv),
        "training_duration_sec": round(cumulative_sec, 4),
        "peak_vram_mb": round(max_peak_vram_mb, 3),
        "history": history,
    }


def run_experiment_from_config(
    config_path: Path,
    repo_root: Path = DEFAULT_PROJECT_ROOT,
    max_per_split: Optional[int] = None,
    variants_override: Optional[Sequence[str]] = None,
    seeds_override: Optional[Sequence[int]] = None,
    epochs_override: Optional[int] = None,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    """End-to-end deterministic runner for a machine-readable remediation experiment YAML."""
    cfg = load_experiment_config(config_path, validate=False)
    if variants_override is not None:
        cfg.training.variants = tuple(str(v) for v in variants_override)
    if seeds_override is not None:
        cfg.training.seeds = tuple(int(s) for s in seeds_override)
    if epochs_override is not None:
        cfg.training.epochs = int(epochs_override)
    if smoke_mode:
        cfg.training.smoke_mode = True
    advisories = validate_experiment_config(cfg)

    cache = prepare_remediated_cache(cfg, repo_root=repo_root, max_per_split=max_per_split)
    weights, kappa_refs, weight_stats = build_or_load_train_weights(cache, cfg)
    cfg.curvature.kappa_refs = kappa_refs

    out_dir = repo_root / cfg.output_root / cfg.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    save_experiment_config(cfg, out_dir / "resolved_experiment_config.yaml")
    env_meta = collect_environment_metadata(cfg, repo_root=repo_root)
    (out_dir / "environment_metadata.json").write_text(json.dumps(env_meta, indent=2), encoding="utf-8")

    tr_idx = cache["split_indices"][cfg.dataset.train_split]
    va_idx = cache["split_indices"][cfg.dataset.val_split]
    vram_est = estimate_vram_and_runtime(cfg, n_train=len(tr_idx))
    (out_dir / "preflight_estimate.json").write_text(
        json.dumps({"advisories": advisories, "weight_stats": weight_stats, "estimate": vram_est}, indent=2),
        encoding="utf-8",
    )

    train_ds = make_lesion_dataset(
        cache["masks"][tr_idx],
        cache["photos"][tr_idx],
        cache["valid"][tr_idx],
        weights=weights,
        horizontal_flip=cfg.dataset.horizontal_flip,
    )
    val_ds = make_lesion_dataset(
        cache["masks"][va_idx],
        cache["photos"][va_idx],
        cache["valid"][va_idx],
        weights=None,
        horizontal_flip=False,
    )
    val_loader = build_dataloader(val_ds, batch_size=cfg.dataset.batch_size, shuffle=False, seed=0, num_workers=0)
    val_gt_cache = precompute_gt_cache(
        cache["masks"][va_idx],
        cache["valid"][va_idx],
        method=cfg.curvature.contour_method,
        sigma=float(cfg.curvature.sigmas[0]),
        border_buffer_px=int(cfg.curvature.border_buffer_px),
        intersection_mode=cfg.curvature.intersection_mode,
    )

    run_summaries: List[Dict[str, Any]] = []
    for variant in cfg.training.variants:
        for seed in cfg.training.seeds:
            summary = train_single_run(
                cfg=cfg,
                variant=variant,
                seed=int(seed),
                train_dataset=train_ds,
                val_loader=val_loader,
                val_gt_cache=val_gt_cache,
                repo_root=repo_root,
                env_meta=env_meta,
            )
            run_summaries.append({k: v for k, v in summary.items() if k != "history"})

    summary_path = out_dir / "training_run_summary.csv"
    pd.DataFrame(run_summaries).to_csv(summary_path, index=False)
    return {
        "experiment_id": cfg.experiment_id,
        "resolved_config": str(out_dir / "resolved_experiment_config.yaml"),
        "preflight": vram_est,
        "weight_stats": weight_stats,
        "runs": run_summaries,
        "summary_csv": str(summary_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 7-9 Remediated Training & Pre-Flight CLI")
    p.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config")
    p.add_argument("--estimate-only", action="store_true", help="Print config validation + VRAM/runtime estimate only")
    p.add_argument("--smoke", action="store_true", help="Enable smoke_mode flag cleanly")
    p.add_argument("--max-per-split", type=int, default=None, help="Optional per-split sample limit for smoke runs")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs")
    p.add_argument("--variants", nargs="*", default=None, help="Subset/override variants")
    p.add_argument("--seeds", nargs="*", type=int, default=None, help="Subset/override seeds")
    return p


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    cfg_loaded = load_experiment_config(args.config, validate=False)
    if args.variants is not None:
        cfg_loaded.training.variants = tuple(args.variants)
    if args.seeds is not None:
        cfg_loaded.training.seeds = tuple(args.seeds)
    if args.epochs is not None:
        cfg_loaded.training.epochs = int(args.epochs)
    if args.smoke:
        cfg_loaded.training.smoke_mode = True
    adv = validate_experiment_config(cfg_loaded)
    if args.estimate_only:
        est = estimate_vram_and_runtime(cfg_loaded)
        print(json.dumps({"config_hash": compute_config_hash(cfg_loaded), "advisories": adv, "estimate": est}, indent=2))
    else:
        res = run_experiment_from_config(
            args.config,
            max_per_split=args.max_per_split,
            variants_override=args.variants,
            seeds_override=args.seeds,
            epochs_override=args.epochs,
            smoke_mode=args.smoke,
        )
        print(json.dumps(res, indent=2))
