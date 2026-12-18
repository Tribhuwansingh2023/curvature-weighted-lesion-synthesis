# Experiment Protocol (`C311_REMEDIATION_V1`)

**Historical Baseline (`finetuned_128_d1d67463fe` — Executed) vs. Controlled Remediation Protocol (`Stage 7–9` — Defined, Pending Training Approval)**

---

## 1. Historical vs. Remediated Configuration Comparison

| Parameter | Historical Draft (`config.yaml` / `v3.ipynb`) | Executed Historical (`finetuned_128_d1d67463fe`) | Planned Stage 7–9 Controlled Protocol (`C311_REMEDIATION_V1`) |
| --- | --- | --- | --- |
| **Split Source** | `data/split.csv` (unstratified; 20 `Test_v2` overlaps) | Same (`1,400 / 300 / 300` + `600` `Test_v2`) | [`split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv) (`1,385 / 297 / 298` Dev; `144` off-val) |
| **Preprocessing** | `pad_nearest` (`128×128`) | `pad_nearest` (`128×128`) | **`pad_area_t05`**; `128×128` & `256×256` strictly **separate** |
| **Contours / Borders** | `RETR_EXTERNAL`, `mode="wrap"` | `RETR_EXTERNAL`, `mode="wrap"` | **`RETR_TREE`**, open clipped arcs, `border_buffer_px=2` |
| **Weight Parity Constraint** | `sum(W_B) = sum(W_C)` unmasked | Canvas-level `sum(W) = 1.0` (`~valid` leak on `180` Train) | Strict valid-mask normalization: `W[~valid]=0`, `sum(W_B[valid]) == sum(W_C[valid]) == 1.0` |
| **GAN Loss Masking** | Unmasked canvas L1 | Unmasked canvas L1 (zero stripes weighted) | Masked inside `valid_mask` (`L1`, `edge_l1`) & valid PatchGAN masking |
| **Primary Comparison** | `D` vs. `B` | `A,B,C,S,D,G,H` | **`A` vs. `B` vs. `C`** (matched architecture, optimizer, budget, augmentation) |
| **Independent Seeds** | `[42, 43, 44]` | `[42, 43]` (only 2 seeds; `df=1` `t_crit=12.706`) | **`>= 3` seeds (`[42, 43, 44]`, prefer `5`)** identical across `A, B, C` |
| **Epochs & LR Schedule** | `40` ep / `Adam(2e-4)` | `20` ep / TTUR `2e-4,1e-4` CosineLR -> `2e-5` | Smoke-validated budget matched identically across `A, B, C` |
| **Checkpoint Selection** | `mae.pt` + `border.pt` | Unmasked `val_mae` (`mae.pt` only; picked `D_42` ep 16) | Masked valid-pixel composite (never `Test_v2`) |
| **CUDA Determinism** | `deterministic=True` | `benchmark=True, deterministic=False` | Explicit `deterministic=True`, `benchmark=False`, seeded `DataLoader` workers |
| **Segmenter Evaluation** | `DETECTOR` (`width=16`, 40 ep) | `DETECTOR` (`width=32`, 25 ep) + `CRITIC` (`22` ep) | Fresh independent `DETECTOR` trained strictly on `split_v2` `train` + `otsu_rem` |

---

## 2. Fairness & Contamination Invariants for Stage 7–9

1. **Equal Border-Weight Budget (`B == C`):** For every training mask $M$, `sum(W_B[valid_mask]) == sum(W_C[valid_mask]) == 1.0` (unit-tested for machine precision `<= 1e-6`). Differences between `B` and `C` therefore isolate **where** reconstruction penalty is allocated along the valid boundary (uniform vs. high-$|\kappa|$ zones), not total border loss magnitude.
2. **Confirmation Quarantine:** Neither `confirm_clean_n573` nor `confirm_n600` (`Test_v2`) may touch training, LR scheduling, curvature $\kappa_{\text{ref}}$ percentiles, vignette thresholds, or checkpoint selection. Model development iterates strictly on `split_v2` `train` (`1,385`), `validation` (`297`), and `off_val_clean` (`144`), followed by one-shot scoring on `internal_test` (`298`) and retrospective comparison on `confirm_clean_n573`.
3. **Strict Hardware/Smoke Gate (Stage 8):** Before any multi-seed training run on the **NVIDIA GeForce MX330 (`2.0 GiB` VRAM)**, an explicit smoke test (`batch_size=8` at `128×128`, verified safe batch size at `256×256` estimated first) must validate tensor shapes, peak GPU memory, forward/backward pass, optimizer step, checkpoint save/load round-trip, and inference CLI. Never silently change batch size or fall back to CPU.

---

## 3. Baseline Historical Runtime Telemetry (`finetuned_128_d1d67463fe`)

Observed from saved checkpoint timestamps (`MX330 2.0 GiB`, `num_workers=0`):
- `DETECTOR` (`25` epochs) + `CRITIC` (`22` epochs): `~12.9 min` for `CRITIC` (`~35.2 s/epoch`).
- `14` GAN runs (`7` models × `2` seeds × `20` epochs = `280` epochs): **`5h 11m 22s`** (`avg 22.24 min/run`, `~66.7 s/epoch`).
- A controlled 3-variant × 3-seed `128×128` run (`9` runs × `20` epochs = `180` epochs) estimates at `~3.3 hours` on MX330; `256×256` scales ~`3.5–4×` per batch (`~11–13 hours` or more), requiring explicit Stage 8 profiling and user approval.
