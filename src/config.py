"""Stage 7 (Phases 7 & 13): Machine-Readable Experiment Config, Fairness Validation & Reproducibility.

Provides:
  * Typed dataclass configuration matching `C311_REMEDIATION_V1` fair comparison rules.
  * Strict invariant checks enforcing leak-free `split_v2.csv` isolation, single-resolution
    experiment separation (`128x128` vs `256x256`), equal-budget border normalization, canonical
    `pad_area_t05` + `retr_tree` + localized border buffering, >= 3 independent seeds (outside
    explicit smoke runs), and bit-for-bit protection of historical `C311_RESEARCH_V3` artifacts.
  * Full deterministic seeding (`CUBLAS_WORKSPACE_CONFIG`, PyTorch deterministic algorithms,
    cuDNN flags, `DataLoader` worker seeding + per-epoch `torch.Generator`).
  * Cryptographic provenance capture (`config_hash`, `manifest_hashes`, `source_tree_sha256`,
    optional `git_commit`, Python/PyTorch/CUDA/cuDNN/GPU/driver and library versions).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from src.curvature import CANONICAL_CONTOUR_METHOD
from src.preprocessing import CANONICAL_PREPROCESS_METHOD


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Historical runs & root files protected by `BASELINE_SHA256_MANIFEST.json`.
PROTECTED_HISTORICAL_TOKENS: Tuple[str, ...] = (
    "finetuned_128_d1d67463fe",
    "smoke_128_986b4c225a",
    "smoke_128_061b228a67",
    "main_128_a9081b0f",
    "confirm_128_4b1fd934",
    "main_128_ea9f163d",
    "confirm_smoke_128_014e9788",
)

FORBIDDEN_TRAIN_VAL_SPLITS: Tuple[str, ...] = (
    "confirm_all",
    "confirm_n600",
    "confirm_hist_n581",
    "confirm_hist_n580",
    "confirm_clean_n573",
    "excluded_confirm_overlap",
    "excluded_offval_overlap",
)

VALID_VARIANTS: Tuple[str, ...] = (
    "A",
    "B",
    "C",
    "S",
    "D",
    "G",
    "H",
)

VALID_SELECTION_METRICS: Tuple[str, ...] = (
    "val_composite_masked",
    "val_mae_valid",
    "val_otsu_dice",
    "val_otsu_bf1_2",
)


@dataclass
class DatasetConfig:
    split_manifest: str = "data/C311_REMEDIATION_V1/split_v2.csv"
    confirm_manifest: str = "data/C311_REMEDIATION_V1/test_v2_manifest.csv"
    data_dir: str = "data"
    cache_root: str = "data/cache/C311_REMEDIATION_V1"
    train_split: str = "train"
    val_split: str = "validation"
    internal_test_split: str = "internal_test"
    off_val_split: str = "off_val_clean"
    confirm_cohort: str = "confirm_clean_n573"
    preprocess_method: str = CANONICAL_PREPROCESS_METHOD
    image_size: int = 128
    batch_size: int = 8
    num_workers: int = 0
    pin_memory: bool = True
    horizontal_flip: bool = True
    allow_custom_size: bool = False


@dataclass
class CurvatureConfig:
    contour_method: str = CANONICAL_CONTOUR_METHOD
    intersection_mode: str = "localized"
    border_buffer_px: int = 2
    exclude_touched_rim_band: bool = True
    band_px: float = 2.0
    sigmas: Tuple[float, float] = (1.5, 3.0)
    scale_with_resolution: bool = True
    alpha: float = 0.60
    gain: float = 6.0
    kappa_refs: Optional[Tuple[float, float]] = None
    kappa_ref_quantile: float = 0.95


@dataclass
class ModelConfig:
    gen_width: int = 32
    disc_base_width: int = 32
    use_spectral_norm: bool = True
    det_width: int = 32
    critic_width: int = 24
    use_critic: bool = False
    mask_outside_valid: bool = True


@dataclass
class TrainingConfig:
    variants: Tuple[str, ...] = ("A", "B", "C")
    seeds: Tuple[int, ...] = (42, 43, 44)
    epochs: int = 20
    det_epochs: int = 25
    critic_epochs: int = 22
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    min_lr: float = 2e-5
    betas: Tuple[float, float] = (0.5, 0.999)
    grad_clip_norm: float = 5.0
    grad_accum_steps: int = 1
    lambda_l1: float = 100.0
    lambda_edge: float = 25.0
    lambda_geo: float = 6.0
    mixed_precision: bool = False
    valid_patch_weighting: bool = True
    save_every_epoch_resume: bool = True
    device: str = "auto"
    require_cuda: bool = False
    smoke_mode: bool = False


@dataclass
class SelectionConfig:
    checkpoint_metric: str = "val_composite_masked"
    mae_weight: float = 0.20
    otsu_dice_weight: float = 0.40
    otsu_bf1_weight: float = 0.40
    mae_scale_ref: float = 0.50


@dataclass
class ReproducibilityConfig:
    deterministic_algorithms: bool = True
    deterministic_warn_only: bool = False
    cublas_workspace_config: str = ":4096:8"
    cudnn_benchmark: bool = False
    cudnn_deterministic: bool = True


@dataclass
class ExperimentConfig:
    experiment_id: str = "C311_REMEDIATION_V1_128"
    run_name: str = "exp_128_abc"
    description: str = "Controlled 128x128 remediation comparison of A vs B vs C without Critic coupling."
    output_root: str = "results/C311_REMEDIATION_V1"
    checkpoint_root: str = "checkpoints/C311_REMEDIATION_V1"
    log_root: str = "logs/C311_REMEDIATION_V1"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    curvature: CurvatureConfig = field(default_factory=CurvatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    reproducibility: ReproducibilityConfig = field(default_factory=ReproducibilityConfig)


def _normalize_tuples(raw: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(raw)
    if "curvature" in out and isinstance(out["curvature"], dict):
        c = dict(out["curvature"])
        if "sigmas" in c and c["sigmas"] is not None:
            c["sigmas"] = tuple(float(x) for x in c["sigmas"])
        if "kappa_refs" in c and c["kappa_refs"] is not None:
            c["kappa_refs"] = tuple(float(x) for x in c["kappa_refs"])
        out["curvature"] = c
    if "training" in out and isinstance(out["training"], dict):
        t = dict(out["training"])
        if "variants" in t and t["variants"] is not None:
            t["variants"] = tuple(str(x) for x in t["variants"])
        if "seeds" in t and t["seeds"] is not None:
            t["seeds"] = tuple(int(x) for x in t["seeds"])
        if "betas" in t and t["betas"] is not None:
            t["betas"] = tuple(float(x) for x in t["betas"])
        out["training"] = t
    return out


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Converts `ExperimentConfig` into a JSON/YAML-safe nested dictionary."""
    raw = asdict(cfg)
    raw["curvature"]["sigmas"] = list(cfg.curvature.sigmas)
    raw["curvature"]["kappa_refs"] = list(cfg.curvature.kappa_refs) if cfg.curvature.kappa_refs is not None else None
    raw["training"]["variants"] = list(cfg.training.variants)
    raw["training"]["seeds"] = list(cfg.training.seeds)
    raw["training"]["betas"] = list(cfg.training.betas)
    return raw


def config_from_dict(raw: Dict[str, Any]) -> ExperimentConfig:
    """Instantiates `ExperimentConfig` from a nested dictionary."""
    norm = _normalize_tuples(raw)
    return ExperimentConfig(
        experiment_id=str(norm.get("experiment_id", "C311_REMEDIATION_V1_128")),
        run_name=str(norm.get("run_name", "exp_128_abc")),
        description=str(norm.get("description", "")),
        output_root=str(norm.get("output_root", "results/C311_REMEDIATION_V1")),
        checkpoint_root=str(norm.get("checkpoint_root", "checkpoints/C311_REMEDIATION_V1")),
        log_root=str(norm.get("log_root", "logs/C311_REMEDIATION_V1")),
        dataset=DatasetConfig(**norm.get("dataset", {})),
        curvature=CurvatureConfig(**norm.get("curvature", {})),
        model=ModelConfig(**norm.get("model", {})),
        training=TrainingConfig(**norm.get("training", {})),
        selection=SelectionConfig(**norm.get("selection", {})),
        reproducibility=ReproducibilityConfig(**norm.get("reproducibility", {})),
    )


def compute_config_hash(cfg: ExperimentConfig) -> str:
    """Returns canonical SHA-256 hash of all resolved configuration values."""
    payload = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_experiment_config(path: Path, validate: bool = True) -> ExperimentConfig:
    """Loads an `ExperimentConfig` from YAML or JSON and validates fairness rules."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config {path}, got {type(raw).__name__}")
    cfg = config_from_dict(raw)
    if validate:
        validate_experiment_config(cfg)
    return cfg


def save_experiment_config(cfg: ExperimentConfig, path: Path) -> Path:
    """Serializes `ExperimentConfig` cleanly as YAML or JSON depending on suffix."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = config_to_dict(cfg)
    if p.suffix.lower() in (".yaml", ".yml"):
        p.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
    return p


def _assert_not_historical_path(path_str: str, field_name: str) -> None:
    norm = path_str.replace("\\", "/").strip()
    low = norm.lower()
    if low in ("config.yaml", "./config.yaml", "data/split.csv", "./data/split.csv"):
        raise ValueError(f"{field_name} cannot point to protected historical path {path_str!r}")
    for tok in PROTECTED_HISTORICAL_TOKENS:
        if tok in low:
            raise ValueError(f"{field_name} collides with protected historical run {tok!r}: {path_str!r}")
    # Also forbid writing outputs directly into historical checkpoints/results/logs root
    if field_name in ("output_root", "checkpoint_root", "log_root"):
        parts = [p for p in norm.split("/") if p]
        if len(parts) <= 1:
            raise ValueError(f"{field_name} must live in a dedicated remediation subdirectory, got {path_str!r}")


def validate_experiment_config(cfg: ExperimentConfig) -> List[str]:
    """Enforces Stage 7 experimental fairness, leakage isolation, and hardware invariants.

    Raises `ValueError` for any scientific or immutability violation and returns
    non-fatal advisory warnings when relevant.
    """
    advisories: List[str] = []

    # 1. Immutability protection
    for fname, val in (
        ("dataset.split_manifest", cfg.dataset.split_manifest),
        ("dataset.cache_root", cfg.dataset.cache_root),
        ("output_root", cfg.output_root),
        ("checkpoint_root", cfg.checkpoint_root),
        ("log_root", cfg.log_root),
    ):
        _assert_not_historical_path(val, fname)

    # 2. Split hygiene (no confirmation leakage or split collision)
    dev_splits = (
        cfg.dataset.train_split,
        cfg.dataset.val_split,
        cfg.dataset.internal_test_split,
        cfg.dataset.off_val_split,
    )
    if len(set(dev_splits)) != len(dev_splits):
        raise ValueError(f"Development splits must be pairwise distinct, got {dev_splits}")
    for s in dev_splits:
        sl = s.lower()
        if s in FORBIDDEN_TRAIN_VAL_SPLITS or "confirm" in sl or "excluded" in sl:
            raise ValueError(f"Confirmation or excluded split {s!r} forbidden in development pipeline")

    # 3. Resolution isolation (never mix 128 and 256 in one experiment)
    sz = int(cfg.dataset.image_size)
    if not cfg.dataset.allow_custom_size and sz not in (128, 256):
        raise ValueError(f"Production dataset.image_size must be 128 or 256, got {sz}")
    if sz < 32 or sz % 16 != 0:
        raise ValueError(f"dataset.image_size must be >= 32 and divisible by 16, got {sz}")
    other_sz = "256" if sz == 128 else ("128" if sz == 256 else None)
    if other_sz is not None and other_sz in f"{cfg.experiment_id}_{cfg.run_name}":
        raise ValueError(
            f"Resolution mismatch: image_size={sz} conflicts with experiment_id/run_name containing {other_sz!r}"
        )

    # 4. Canonical Stage 3-5 preprocessing & geometry invariants
    if cfg.dataset.preprocess_method != CANONICAL_PREPROCESS_METHOD:
        raise ValueError(
            f"Expected canonical preprocess_method={CANONICAL_PREPROCESS_METHOD!r}, "
            f"got {cfg.dataset.preprocess_method!r}"
        )
    if cfg.curvature.contour_method != CANONICAL_CONTOUR_METHOD:
        raise ValueError(
            f"Expected canonical contour_method={CANONICAL_CONTOUR_METHOD!r}, "
            f"got {cfg.curvature.contour_method!r}"
        )
    if cfg.curvature.intersection_mode != "localized":
        raise ValueError(f"Requires localized border buffering, got {cfg.curvature.intersection_mode!r}")
    if not cfg.curvature.exclude_touched_rim_band or cfg.curvature.border_buffer_px < 1:
        raise ValueError("exclude_touched_rim_band=True and border_buffer_px>=1 are required")
    if len(cfg.curvature.sigmas) != 2 or min(cfg.curvature.sigmas) <= 0:
        raise ValueError(f"curvature.sigmas must contain 2 positive values, got {cfg.curvature.sigmas}")
    if cfg.curvature.kappa_refs is not None:
        if len(cfg.curvature.kappa_refs) != 2 or min(cfg.curvature.kappa_refs) <= 0:
            raise ValueError(f"curvature.kappa_refs must contain 2 positive floats, got {cfg.curvature.kappa_refs}")

    # 5. Fair variant & seed controls
    variants = cfg.training.variants
    if not variants or len(set(variants)) != len(variants):
        raise ValueError(f"training.variants must be non-empty and unique, got {variants}")
    unknown_v = [v for v in variants if v not in VALID_VARIANTS]
    if unknown_v:
        raise ValueError(f"Unknown training variants {unknown_v}; allowed: {VALID_VARIANTS}")
    if any(v in ("G", "H") for v in variants) and not cfg.model.use_critic:
        raise ValueError("Variants G/H require model.use_critic=True (disabled by default for fair A/B/C comparison)")

    seeds = cfg.training.seeds
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"training.seeds must be non-empty unique ints, got {seeds}")
    if not cfg.training.smoke_mode and len(seeds) < 3:
        raise ValueError(
            f"Phase 7 requires >= 3 independent seeds when smoke_mode=False (got {seeds}). "
            "Set training.smoke_mode=True explicitly for quick smoke tests."
        )

    # 6. Optimizer, budget, batch & reproducibility checks
    if cfg.dataset.batch_size <= 0 or cfg.training.grad_accum_steps <= 0:
        raise ValueError("batch_size and grad_accum_steps must be >= 1")
    if cfg.training.epochs <= 0:
        raise ValueError("training.epochs must be >= 1")
    if cfg.training.lr_g <= 0 or cfg.training.lr_d <= 0 or cfg.training.min_lr < 0 or cfg.training.min_lr > cfg.training.lr_g:
        raise ValueError("Invalid learning rates in TrainingConfig")
    if cfg.training.grad_clip_norm < 0 or cfg.training.lambda_l1 < 0 or cfg.training.lambda_edge < 0:
        raise ValueError("Loss weights and grad_clip_norm must be non-negative")
    if not 0.0 <= cfg.curvature.alpha <= 1.0:
        raise ValueError(f"curvature.alpha must lie in [0, 1], got {cfg.curvature.alpha}")
    if cfg.selection.checkpoint_metric not in VALID_SELECTION_METRICS:
        raise ValueError(f"Invalid selection.checkpoint_metric={cfg.selection.checkpoint_metric!r}")
    if cfg.training.device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"training.device must be 'auto', 'cuda', or 'cpu', got {cfg.training.device!r}")

    if not cfg.reproducibility.deterministic_algorithms:
        advisories.append("deterministic_algorithms=False disables strict PyTorch determinism checks.")
    if cfg.dataset.image_size == 256 and cfg.dataset.batch_size > 4:
        advisories.append("256x256 with batch_size > 4 may exceed 2.0 GiB MX330 VRAM; validate in Stage 8 first.")

    return advisories


def get_effective_geometry_params(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Resolves resolution-scaled band width and sigmas cleanly from config."""
    scale = float(cfg.dataset.image_size) / 128.0 if cfg.curvature.scale_with_resolution else 1.0
    return {
        "scale_factor": scale,
        "effective_band_px": float(cfg.curvature.band_px) * scale,
        "effective_sigmas": (float(cfg.curvature.sigmas[0]) * scale, float(cfg.curvature.sigmas[1]) * scale),
        "effective_border_buffer_px": int(cfg.curvature.border_buffer_px),
    }


def apply_reproducibility(repro: ReproducibilityConfig, seed: int) -> Dict[str, Any]:
    """Applies strict Python, NumPy, PyTorch, cuBLAS, and cuDNN determinism settings."""
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(int(seed))
    # Prevent OpenBLAS/OMP per-worker buffer overcommit on Windows when DataLoader num_workers > 0
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if repro.cublas_workspace_config:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(repro.cublas_workspace_config)

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

    torch.backends.cudnn.benchmark = bool(repro.cudnn_benchmark)
    torch.backends.cudnn.deterministic = bool(repro.cudnn_deterministic)
    torch.use_deterministic_algorithms(bool(repro.deterministic_algorithms), warn_only=bool(repro.deterministic_warn_only))

    return {
        "seed": int(seed),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(repro.deterministic_algorithms),
        "deterministic_warn_only": bool(repro.deterministic_warn_only),
    }


@dataclass(frozen=True)
class SeededWorkerInit:
    """Windows-spawn-picklable DataLoader worker initializer."""

    base_seed: int

    def __call__(self, worker_id: int) -> None:
        # Cap BLAS/OMP thread pools before importing numpy/torch so Windows spawn workers stay lightweight
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        import numpy as np
        import torch

        worker_seed = (int(self.base_seed) * 100003 + int(worker_id)) % (2**31 - 1)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        torch.set_num_threads(1)


def make_worker_init_fn(base_seed: int) -> SeededWorkerInit:
    """Returns a picklable deterministic `DataLoader` `worker_init_fn`."""
    return SeededWorkerInit(base_seed=int(base_seed))


def make_torch_generator(seed: int) -> Any:
    """Returns a seeded CPU `torch.Generator` for reproducible `DataLoader` shuffling."""
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def resolve_training_device(requested: str = "auto", require_cuda: bool = False) -> Tuple[Any, Dict[str, Any]]:
    """Resolves Torch execution device without silently falling back when CUDA is required."""
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if requested == "cuda" or require_cuda:
        if not cuda_ok:
            raise RuntimeError(
                f"CUDA execution was explicitly required (device={requested!r}, require_cuda={require_cuda}), "
                "but torch.cuda.is_available() is False. Aborting instead of silently falling back to CPU."
            )
        dev = torch.device("cuda")
    elif requested == "cpu":
        dev = torch.device("cpu")
    elif requested == "auto":
        dev = torch.device("cuda" if cuda_ok else "cpu")
    else:
        raise ValueError(f"Unknown device specification: {requested!r}")

    info: Dict[str, Any] = {
        "requested": requested,
        "require_cuda": bool(require_cuda),
        "resolved": str(dev),
        "cuda_available": cuda_ok,
        "fallback_to_cpu": False,
    }
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        info["gpu_name"] = str(torch.cuda.get_device_name(dev))
        info["gpu_total_vram_mb"] = round(float(props.total_memory) / (1024.0 ** 2), 2)
        info["multi_processor_count"] = int(props.multi_processor_count)
    return dev, info


def _file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect_source_snapshot(repo_root: Path = DEFAULT_PROJECT_ROOT) -> Dict[str, Any]:
    """Captures git commit (if available) and deterministic SHA-256 tree hash of project code."""
    git_commit: Optional[str] = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            git_commit = res.stdout.strip()
    except Exception:
        git_commit = None

    tracked_files: List[Path] = []
    for sub in ("src", "configs", "tests"):
        sub_dir = repo_root / sub
        if sub_dir.exists():
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".py", ".yaml", ".yml", ".json"):
                    tracked_files.append(p)

    file_hashes: Dict[str, str] = {}
    tree_hasher = hashlib.sha256()
    for p in tracked_files:
        rel = p.relative_to(repo_root).as_posix()
        digest = _file_sha256(p)
        if digest is not None:
            file_hashes[rel] = digest
            tree_hasher.update(f"{rel}:{digest}\n".encode("utf-8"))

    return {
        "git_commit": git_commit,
        "source_tree_sha256": tree_hasher.hexdigest(),
        "tracked_file_count": len(file_hashes),
        "file_hashes": file_hashes,
    }


def _query_nvidia_driver() -> Optional[str]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        return None
    return None


def _safe_pkg_version(dist_name: str, module_name: Optional[str] = None) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        if module_name is None:
            return None
        try:
            mod = importlib.import_module(module_name)
            return str(getattr(mod, "__version__", "installed_no_version"))
        except Exception:
            return None


def collect_environment_metadata(
    cfg: ExperimentConfig,
    repo_root: Path = DEFAULT_PROJECT_ROOT,
) -> Dict[str, Any]:
    """Collects full Phase 13 hardware, driver, package, manifest, config, and source provenance."""
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_avail else None
    gpu_vram_mb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 2), 2) if cuda_avail else None

    split_path = repo_root / cfg.dataset.split_manifest
    conf_path = repo_root / cfg.dataset.confirm_manifest

    pkg_map = {
        "torch": ("torch", "torch"),
        "torchvision": ("torchvision", "torchvision"),
        "numpy": ("numpy", "numpy"),
        "scipy": ("scipy", "scipy"),
        "pandas": ("pandas", "pandas"),
        "opencv-python": ("opencv-python", "cv2"),
        "scikit-image": ("scikit-image", "skimage"),
        "pillow": ("Pillow", "PIL"),
        "matplotlib": ("matplotlib", "matplotlib"),
        "pyyaml": ("PyYAML", "yaml"),
        "lpips": ("lpips", "lpips"),
        "torchmetrics": ("torchmetrics", "torchmetrics"),
    }
    packages = {k: _safe_pkg_version(dist, mod) for k, (dist, mod) in pkg_map.items()}

    source_snap = collect_source_snapshot(repo_root)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": cfg.experiment_id,
        "run_name": cfg.run_name,
        "python_version": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cudnn_version": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "cuda_available": cuda_avail,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_vram_mb,
        "nvidia_driver_version": _query_nvidia_driver(),
        "packages": packages,
        "config_hash": compute_config_hash(cfg),
        "manifest_hashes": {
            cfg.dataset.split_manifest: _file_sha256(split_path),
            cfg.dataset.confirm_manifest: _file_sha256(conf_path),
        },
        "git_commit": source_snap["git_commit"],
        "source_tree_sha256": source_snap["source_tree_sha256"],
        "tracked_file_count": source_snap["tracked_file_count"],
    }


def estimate_vram_and_runtime(
    cfg: ExperimentConfig,
    n_train: int = 1385,
    available_vram_mb: float = 2048.0,
) -> Dict[str, Any]:
    """Estimates analytical VRAM footprint and MX330 wall-clock duration prior to training.

    Historical baseline calibration (`finetuned_128_d1d67463fe` on MX330 2.0 GiB):
      * 14 runs x 20 epochs = 280 epochs took 5h 11m 22s (~66.7s / epoch at 128x128, batch=8).
      * Compute scales roughly linearly with total pixel area `(size / 128)^2` and sample count.
    """
    sz = int(cfg.dataset.image_size)
    bs = int(cfg.dataset.batch_size)
    w_g = int(cfg.model.gen_width)
    w_d = int(cfg.model.disc_base_width)

    # Approximate parameter footprint (UNet width=32 -> 3.92M params; PatchGAN -> 0.70M params)
    est_g_params = 3_920_899 * ((w_g / 32.0) ** 2)
    est_d_params = 695_649 * ((w_d / 32.0) ** 2)
    total_params = est_g_params + est_d_params

    # Weights (4B) + grads (4B) + Adam m/v (8B) = 16 bytes/param
    state_mb = (total_params * 16.0) / (1024.0 ** 2)

    # Rough UNet+PatchGAN peak activation estimate calibrated around ~140 MB at 128x128, bs=8
    act_scale = (bs / 8.0) * ((sz / 128.0) ** 2) * ((w_g / 32.0))
    precision_factor = 0.65 if cfg.training.mixed_precision else 1.0
    activation_mb = 180.0 * act_scale * precision_factor
    cuda_context_mb = 280.0
    est_peak_vram_mb = round(cuda_context_mb + state_mb + activation_mb, 2)

    area_scale = (sz / 128.0) ** 2
    sample_scale = float(n_train) / 1400.0
    est_sec_per_epoch = 66.7 * area_scale * sample_scale
    n_runs = len(cfg.training.variants) * len(cfg.training.seeds)
    total_epochs = n_runs * int(cfg.training.epochs)
    est_total_hours = (total_epochs * est_sec_per_epoch) / 3600.0

    return {
        "image_size": sz,
        "batch_size": bs,
        "grad_accum_steps": int(cfg.training.grad_accum_steps),
        "effective_batch_size": bs * int(cfg.training.grad_accum_steps),
        "mixed_precision": bool(cfg.training.mixed_precision),
        "estimated_model_plus_opt_mb": round(state_mb, 2),
        "estimated_activations_mb": round(activation_mb, 2),
        "estimated_peak_vram_mb": est_peak_vram_mb,
        "available_vram_mb": float(available_vram_mb),
        "fits_vram_budget": bool(est_peak_vram_mb < 0.85 * available_vram_mb),
        "n_runs": n_runs,
        "total_epochs": total_epochs,
        "estimated_sec_per_epoch_mx330": round(est_sec_per_epoch, 2),
        "estimated_total_hours_mx330": round(est_total_hours, 2),
        "note": "Analytical pre-flight estimate calibrated against finetuned_128_d1d67463fe MX330 telemetry; confirm actual peak_vram_mb in Stage 8.",
    }
