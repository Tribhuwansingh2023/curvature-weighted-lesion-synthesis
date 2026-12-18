# Stage 7 Report — Training Reproducibility, Experiment Configuration & Inference (`C311_REMEDIATION_V1`)

**Stage Scope:** Phases 7, 13 & 14 (Code, YAML Configs, Inference CLI, and Unit/Integration Verification)  
**Primary Modules:** [`src/config.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/config.py), [`src/training.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/training.py), [`src/inference.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/inference.py)  
**Machine-Readable Configs:** [`exp_128_abc.yaml`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/configs/remediation_v1/exp_128_abc.yaml), [`exp_256_abc.yaml`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/configs/remediation_v1/exp_256_abc.yaml)  
**Test Suites:** [`tests/test_config.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_config.py), [`tests/test_training.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_training.py), [`tests/test_inference.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_inference.py)  
**Execution Status:** **Modules Implemented & Unit/Integration Verified** (GPU real-data smoke runs = Stage 8; full multi-seed training = Stage 9, pending explicit approval).

---

## 1. Phase 13 Training Code Audit & Remediations Implemented

Comparing executed historical `C311_Curvature_Research_FineTuned.ipynb` against the new modular pipeline in [`src/config.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/config.py) and [`src/training.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/training.py):

| Review Item | Historical `FineTuned.ipynb` Defect | Stage 7 Remediation Implemented |
|---|---|---|
| **1. Configuration Provenance** | Ignored root `config.yaml` via hardcoded Cell 4 `CFG` dict. | YAML-backed typed dataclasses (`ExperimentConfig`), canonical `config_hash` (SHA-256), and `validate_experiment_config(...)` rejecting protected historical paths & protocol violations. |
| **2. Random Seed Control** | Only set `random`, `np.random`, `torch.manual_seed`, `cuda.manual_seed_all`. | `apply_reproducibility(...)` also sets `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` cleanly before CUDA ops. |
| **3. CUDA Determinism** | `cudnn.benchmark = True`, `cudnn.deterministic = False`, no deterministic algorithm enforcement. | Enforces `cudnn.benchmark = False`, `cudnn.deterministic = True`, and `torch.use_deterministic_algorithms(True, warn_only=False)`. Verified empirically on `PyTorch 2.6.0+cu124` + `NVIDIA GeForce MX330` (including `bilinear` backward, `GroupNorm`, and `spectral_norm`). |
| **4. DataLoader Worker Seeding** | Hardcoded `num_workers = 0` with single-process batch generator. | Windows-spawn-picklable `LesionDataset` + `SeededWorkerInit` (also capping `OPENBLAS/OMP/MKL_NUM_THREADS=1` and `torch.set_num_threads(1)` to avoid multi-worker BLAS memory overcommit) + seeded `torch.Generator` + stateless `(epoch_seed, sample_idx)` flip hash guaranteeing exact bit parity across `num_workers=0` and `num_workers=2`. |
| **5. Loss Normalization & Padding** | `baseline_loss` averaged L1 across entire `128×128` canvas (`~valid` black stripes included); `paint_band` spilled `1–2 px` outside `valid_mask`. | `mask_tensor_to_valid(G(x), valid, -1.0)` zeroes outside `valid_mask`; L1 divides strictly by valid pixel count per sample; PatchGAN spatial scores weight by valid patch coverage (`compute_valid_patch_weights`). |
| **6. Equal Border-Weight Budget (`B == C`)** | Canvas-normalized with minor `~valid` spill on clipped edges. | Stage 5 `compute_buffered_border_weight_maps` inside `RETR_TREE` + `border_buffer_px=2` guarantees `W[~valid] == 0.0` and `sum(W_B[valid]) == sum(W_C[valid]) == 1.0` per sample. |
| **7. Train-Only Curvature Calibration** | Calibrated `KAPPA_REF` on `train` with legacy `RETR_EXTERNAL` wrap. | `calibrate_kappa_refs_from_masks` calibrates exclusively on `split_v2 == "train"` using open-arc localized `RETR_TREE` contours (zero validation/internal_test/confirm access). |
| **8. Mixed Precision (`AMP`)** | No AMP path; naive `GradScaler()` default `init_scale=65536.0` overflows FP16 immediately when multiplied by `lambda_l1=100.0`. | Optional CUDA `torch.amp.autocast` + `GradScaler("cuda", init_scale=1024.0)` + `scaler.unscale_(opt)` strictly before `clip_grad_norm_` + `amp_skipped_steps` tracking (verified on MX330 CUDA). |
| **9. Gradient Accumulation** | Unsupported. | Exact window-normalized `grad_accum_steps` (handles remainder batches cleanly), enabling `exp_256_abc.yaml` to match `effective_batch_size=8` at `batch_size=4` explicitly. |
| **10. Checkpoint Selection** | Unmasked `val_mae` picked unstable epoch `16` for `D_42` (`val_sharp=3.3185 px`). | Primary `best.pt` selected via non-circular `val_composite_masked = 0.20 * mae_norm_term + 0.40 * val_otsu_dice + 0.40 * val_otsu_bf1_2` inside `valid_mask` on `split_v2["validation"]`, alongside diagnostic `best_mae_valid.pt`. |
| **11. Checkpoint Metadata & Exact Resume** | Saved bare `mae.pt` `state_dict` and unseeded `resume.pt` without RNG state or environment provenance. | `best.pt` & `resume.pt` (`weights_only=True` compatible) embed `config`, `config_hash`, `manifest_hashes`, `environment_metadata`, `training_duration_sec`, `peak_vram_mb`, plus full RNG states + `stop_after_epoch` pause/resume verified bit-for-bit identical to continuous runs. |
| **12. No Silent Fallbacks & Leakage Lock** | No hard guard against confirmation split usage or silent CPU fallback. | `resolve_training_device` fails loudly on unavailable required CUDA; `load_dev_split_dataframe` verifies zero confirmation IDs (`confirm_*`, `excluded_*`) and zero cross-split cluster overlap (`1,385 / 297 / 298 / 144`). |

---

## 2. Phase 7 Experiment Configurations (`128×128` vs. `256×256` Strictly Isolated)

| Setting | [`exp_128_abc.yaml`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/configs/remediation_v1/exp_128_abc.yaml) | [`exp_256_abc.yaml`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/configs/remediation_v1/exp_256_abc.yaml) |
|---|---|---|
| `experiment_id` / `config_hash[:12]` | `C311_REMEDIATION_V1_128` (`6569d31bd369`) | `C311_REMEDIATION_V1_256` (`a1a094d85a69`) |
| Split & Confirmation Guard | `split_v2.csv` (`1385 / 297 / 298 / 144`) | `split_v2.csv` (`1385 / 297 / 298 / 144`) |
| Variants & `use_critic` | **`A`, `B`, `C`** (`use_critic: false`) | **`A`, `B`, `C`** (`use_critic: false`) |
| Seeds | `[42, 43, 44]` (`3` matched seeds) | `[42, 43, 44]` (`3` matched seeds) |
| Preprocessing / Contour / Border | `pad_area_t05`, `retr_tree`, `localized`, `buf=2` | `pad_area_t05`, `retr_tree`, `localized`, `buf=2`, `scale_with_resolution=true` |
| `batch_size` × `grad_accum_steps` | `8 × 1` (`effective_batch_size = 8`) | `4 × 2` (`effective_batch_size = 8`) |
| Analytical Peak VRAM Est. (`MX330 2048 MiB`) | `530.44 MiB` *(analytical estimate; confirm Stage 8)* | `710.44 MiB` *(analytical estimate; confirm Stage 8)* |
| Analytical Runtime Est. (`9` runs × `20` ep) | `~3.30 hours` (`65.99 s/ep`) | `~13.20 hours` (`263.94 s/ep`) |

*(All values under VRAM/Runtime Est. are pre-flight analytical estimates from `python -m src.training --estimate-only`, calibrated to `finetuned_128_d1d67463fe` telemetry; actual peak VRAM & runtime will be measured directly in Stage 8 smoke tests.)*

---

## 3. Phase 14 Standalone Inference & CLI (`src/inference.py`)

```bash
python -m src.inference --checkpoint PATH --input MASK_PATH --output OUTPUT_DIR
```

- **Input Validation (`validate_mask_input`):** Rejects unreadable files, rejects chromatic RGB dermoscopic photos wrongly passed as masks (`max_ch_diff > 15`), enforces minimum spatial dimensions, flags empty or near-full-frame masks, and records intensity quantization metadata.
- **Canonical Preprocessing (`prepare_mask_for_inference`):** Defaults (`--preprocess-mode auto`) to canonical `pad_area_t05` letterboxing (`LetterboxGeometry`) when arbitrary native resolutions are supplied, or identity valid-mask mapping when pre-sized masks match target resolution.
- **Dual Checkpoint Loader (`load_generator_for_inference`):** Reads self-contained rich Stage 7 checkpoints (`config_hash`, `image_size`, `gen_width`, `mask_outside_valid`) via `weights_only=True` as well as historical bare `mae.pt` `state_dict` files (`3,920,899` params verified read-only on frozen `C_42/mae.pt`).
- **Provenance Output:** Masks `~valid` padding to `[0, 0, 0]`, supports optional `--restore-native-size` un-padding, and writes machine-readable `inference_manifest.json` with output SHA-256 digests, timing (`ms_per_image`), device info, and peak VRAM.

---

## 4. Verification Summary

Validated across **3 new test modules (`tests/test_config.py`, `tests/test_training.py`, `tests/test_inference.py`)** covering config immutability/leakage rejection, no silent CPU fallback, `split_v2` quarantine (`1385/297/298/144`), `W_B == W_C` weight parity, masked loss gradient isolation, Windows `num_workers=0 vs 2` DataLoader parity, end-to-end training/validation/resume bit-identity, CUDA strict determinism + AMP unscaling, mask validation rejection guards, CLI subprocess execution, and legacy checkpoint loading.

- Full verification command & final test counts are recorded in [`REPRODUCIBILITY.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/REPRODUCIBILITY.md) after Stage 7 completion.
- All `17,446` historical files and `254` baseline SHA-256 checksums remain completely untouched.
