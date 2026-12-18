# Baseline Audit Report (`C311_REMEDIATION_V1`)

**Project:** `C311_RESEARCH_V3` — *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Audit Date:** 2026-12-17  
**Baseline Immutability Status:** Historical assets (`data/*.zip`, `data/split.csv`, historical notebooks, `config.yaml`, `checkpoints/finetuned_128_d1d67463fe`, `checkpoints/smoke_128_*`, `logs/`, `results/`, `figures/`, historical `reports/`, `REPORT.md`, `src/trace.py`) are preserved **bit-for-bit unchanged** and anchored in `reports/C311_REMEDIATION_V1/BASELINE_SHA256_MANIFEST.json`.

---

## 1. Executed vs. Draft Implementation Provenance

- **Executed Pipeline:** `C311_Curvature_Research_FineTuned.ipynb` (`49` cells total, `24` code cells executed `1..24`, `22` with embedded outputs) generated:
  - `results/smoke_128_986b4c225a` (`02:46:58`, `epochs=2, seeds=[42], 18 .pt`)
  - `results/smoke_128_061b228a67` (`02:49:49`, `epochs=2, seeds=[42], 18 .pt`)
  - `results/finetuned_128_d1d67463fe` (`03:15:54`–`09:07:54`, `20 epochs, seeds=[42, 43], 32 .pt`) and `REPORT.md`.
- **Draft Reference Pipeline:** `C311_Curvature_Research_v3.ipynb` (`60` cells, `28` code cells) has **0 executed cells** (`execution_count=None`) and zero saved outputs. Design documents (`README.md`, `Experiment_Protocol.md`, `Architecture_Explanation.md`, `Mathematical_Formulation.md`, `config.yaml`, `environment.yml`) describe `v3.ipynb`, not the actually executed `FineTuned.ipynb`.
- **Absent Historical Artifacts:** `Previous_Results_Audit.md` cites `research_128_94ac2eda95` and `curvature_v2_*` (Model D pilot values `sharp B 0.870, C 0.954, D 0.820`), which do **not** exist in this workspace and cannot be verified.

---

## 2. Historical Architecture & Training Configuration (`finetuned_128_d1d67463fe`)

Verified from `C311_Curvature_Research_FineTuned.ipynb`, `results/finetuned_128_d1d67463fe/experiment_config.json`, and checkpoint inspection:

- **Hardware & Runtime Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.12.0`, PyTorch `2.6.0+cu124`, CUDA `12.4`, **NVIDIA GeForce MX330 (`2.0 GiB` VRAM, 3 SMs)**, `torchvision 0.21.0+cu124`, `numpy 2.5.5`, `pandas 3.1.2`, `cv2 5.1.0`, `scipy 1.18.1`, `skimage 0.26.0`, `PIL 13.0.0`, `matplotlib 3.11.2`, `yaml 6.0.5`, `nbformat 5.11.1`. `lpips`, `torchmetrics`, and `pytest` are **not installed**; no TorchHub pretrained weights are cached.
- **Generator (`G`):** 4-level `UNet` (`gen_width=32`, `GroupNorm(min(8, cout), cout)`, `LeakyReLU(0.2)`, bilinear upsampling, `Tanh`), `29` tensors, **`3,920,899` parameters** (`14.97 MB` `mae.pt`).
- **Discriminator (`D`):** Conditional PatchGAN (`14×14` patch scores, `spectral_norm` on `Conv2d` + `GroupNorm`, Softplus loss), **`695,649` parameters**.
- **Evaluation `DETECTOR`:** Independent `UNet` (`det_width=32`, seed `42`, `25` epochs, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-4)`, flips + `rot90` + brightness jitter), `29` tensors, **`3,920,897` parameters**. Peaked at epoch `20/25` (`val_dice=0.8624, val_acc=0.9588`).
- **Training Geometric `CRITIC` (used by `G`/`H`):** Separate `UNet` (`critic_width=24`, seed `1042`, `22` epochs, identical `train_segmenter` routine & `IDX["train"]` split), `29` tensors, **`2,206,273` parameters**. Peaked at its **final epoch `22/22`** (`val_dice=0.8575, val_acc=0.9593`).
- **Training Hyperparameters:** `size=128`, `batch=8`, `epochs=20` (`3,500` gradient steps/run), `seeds=[42, 43]`, TTUR `Adam` (`lr_g=2e-4`, `lr_d=1e-4`, `min_lr=2e-5`, `CosineAnnealingLR`, gradient norm clip `5.0`), horizontal flip augmentation only (`maps.flip(-1)`), `num_workers=0`, `lambda_l1=100.0`, `lambda_edge=25.0`, `alpha=0.60`, `gain=6.0`, `lambda_geo=6.0`, `sigmas=[1.5, 3.0]`, `band_px=2.0`.
- **Determinism Flags:** `torch.backends.cudnn.benchmark = True`, `torch.backends.cudnn.deterministic = False` (Cell 3 L28–29).
- **Empirically Measured Run Times (from checkpoint `mtime`s):** `critic` (22 epochs): `12.9 min` (`~35.2 s/ep`); `A_42..H_43` (280 total GAN epochs across 14 runs): `5h 11m 22s` (`avg 22.24 min/run`, `~66.7 s/ep`); full evaluation + figure generation: `+24m 04s`.

---

## 3. Dataset Composition, Split Methodology & Preprocessing

- **Source Archives:** Official ISIC 2017 Challenge Task 1 ZIPs (`2,000` Training, `150` Validation [unused], `600` `Test_v2`; `0` corrupt entries, `0` image–mask shape mismatches, `100%` binary `{0, 255}` masks). Official metadata CSVs (`ISIC-2017_*_Data_metadata.csv`) contain only `image_id, age_approximate, sex` — **no `patient_id` or `lesion_id` exist**.
- **Existing Split (`data/split.csv`):** Splits `Train2000` into `1,400` train / `300` validation / `300` internal test (`unstratified`: `melanoma` class rates vary across `train 18.57%`, `validation 15.67%`, `test 22.33%`). `ISIC-2017_Validation` (`150` pairs) is completely excluded.
- **Confirmed Cross-Split & Internal Duplication:** Original files contain **6 exact raw-byte / decoded-RGB duplicate pairs** (all with distinct ground-truth masks, IoU `0.8120–0.9177`: 2 internal `Test_v2`, 2 `Train–Test_v2`, 1 `Train–OffVal`, 1 `OffVal–Test_v2`) plus perceptual near-duplicates across re-encodes, cross-resolution rescans, and shifted frames (cataloged independently in Stage 2).
- **Preprocessing (`read_pair`, Cell 6):** Aspect-preserving `ImageOps.pad` to `128×128` using `NEAREST` for (`valid`, `mask`) and `LANCZOS` for `photo`. Downsampling to `128×128` destroys topology (`Test_v2` goes from `0` full-res multi-component masks to `124–148` fragmented `128×128` masks depending on resize operator; `Train2000` drops from `100` full-res multi-component masks to `24–29`).

---

## 4. Checkpoint Selection, Contour Extraction & Evaluation Limitations

1. **Unmasked `~valid` Padding Contamination:** `baseline_loss` (Cell 20), `score_generator_val` (Cell 22 `val_mae`), and `train_segmenter` (Cell 18) compute losses over the full `128×128` canvas including zero-padded stripes (`~valid`). `paint_band` (Cell 14) does not intersect with `VALID`, allowing `1–2 px` of border weight to spill into `~valid` on padded-edge masks (`180` Train, `115` Test_v2). Note `train_weights.npy` `(1400, 4, 128, 128)` confirms per-image weight conservation (`sum = 1.000000` on canvas pixels for `U, C, S, D`).
2. **Contour Extraction (`resample_contour`, Cell 12):** Calls `cv2.findContours(..., RETR_EXTERNAL, ...)` and keeps only `max(contours, key=cv2.contourArea)` with periodic `mode="wrap"`. This discards secondary components, ignores interior holes/webbing, and wraps open endpoints on border-clipped lesions (`60` Test_v2, `75` Train, `13` OffVal at native resolution), producing `90°` corner curvature spikes along image edges.
3. **Suboptimal `val_mae` Checkpoint Selection:** Choosing `mae.pt` by unmasked `val_mae` selected geometrically degraded checkpoints in unstable seeds (e.g., `D_42` selected ep `16` with `val_sharp=3.3185 px, val_dice=0.8415`; `S_43` selected ep `11` with `val_sharp=3.0800 px, val_dice=0.8073`), inflating seed spread (`D_42=3.4974 px` vs `D_43=1.3302 px` on `Test_v2`).
4. **Protocol & Statistical Reporting Gaps:**
   - Pre-specified primary endpoint (`D vs B` on `sharp_px`, UNet) **failed** across all splits (`Test_v2 delta = +0.4684 px, holm_p = 2.05e-12`). `REPORT.md` pivoted post-hoc to `C vs B` (`-0.5624 px`) and `G/H`.
   - `Experiment_Protocol.md` Criterion #2 (*"Seed t-interval also below 0"*) was not implemented in `FineTuned.ipynb`. At `n=2` seeds (`df=1, t_0.975=12.706`), every variant's seed-level `t`-CI on `Test_v2` crosses zero (`C-B [-5.9810, +4.8562]`, `D-B [-17.1908, +18.1362]`, `G-B [-5.1131, +2.6689]`, `H-B [-9.4665, +7.6986]`).
   - `Test_v2` was labeled "Untouched" in `REPORT.md` despite being evaluated in two smoke runs (`02:46:58`, `02:49:49`) before the `finetuned` run.
5. **Detector Ceiling & `G`/`H` Halo Artifact:** `DETECTOR` achieves only `0.7899` Dice (`0.9140` Acc, `7` failed contours) on `REAL` `Test_v2` photos while scoring `0.9662` (`G`) / `0.9649` (`H`) on synthetic images. Quantitative border luma measurements on `Test_v2` (`seed 42`) confirm outer-rim brightening vs far skin: `REAL = -5.88 luma`, whereas **`H_42 = +8.75 luma` (`+14.62` excess)**, `G_42 = +1.81` (`+7.69` excess), `B_42 = +1.16`, `C_42 = -3.10`, matching visual halo inspection in `qualitative_generated_grid.png`.
6. **Vignette Flood-Fill Bug (`otsu_detector`, Cell 22):** Border seeds `[0,:], [-1,:], [:,0], [:,-1]` fail to reach interior corners of `valid_box` on landscape padded frames (`71` → `64` discrepancy on 7 `4:3`/`3:2` images).

---

## 5. Documentation vs. Implementation Discrepancy Matrix

| Item | `config.yaml` / `*.md` / `v3.ipynb` | Executed `FineTuned.ipynb` | `REPORT.md` |
|---|---|---|---|
| Config Loading | Loads `config.yaml` | Hardcoded `CFG` (Cell 4 ignores `config.yaml`) | Matches `FineTuned` |
| `epochs` / `det_ep` / `seeds` | `40` / `40` / `[42, 43, 44]` | `20` / `25` (`critic 22`) / `[42, 43]` | Matches `FineTuned` |
| Curvature Params (`α, gain, λ_geo`) | `0.25, 4.0, 5.0` | `0.60, 6.0, 6.0` | Matches `FineTuned` |
| Architecture / Opt / LR | Det `16`, no `SN`, `Adam(2e-4)`, no CosineLR | Det `32`, `SN`, TTUR `2e-4/1e-4`, `CosineLR`, clip `5.0` | Matches `FineTuned` |
| Determinism Flags | `benchmark=False, deterministic=True` | `benchmark=True, deterministic=False` | Omitted |
| Checkpoint Rules | `mae.pt` + `border.pt` | `mae.pt` only (unmasked `val_mae`) | Mentions `mae.pt` only |
| Primary Endpoint | `D vs B` + seed `t`-CI | `D vs B` failed (`+0.4684 px`); no seed `t`-CI | Pivoted post-hoc to `C` & `G/H` |
| `Test_v2` History | Run once | Run twice in smoke runs before `finetuned` | Labeled "Untouched" |
| Environment / Optional Tools | `python=3.11`; `lpips/kid/trace` hooks | Python `3.12.0`; `lpips/kid/trace` omitted | Listed under Future Work |
