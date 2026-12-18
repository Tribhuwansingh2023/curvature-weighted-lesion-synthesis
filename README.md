# curvature-weighted-lesion-synthesis

> Preserving small border irregularities in AI-generated skin lesion images using curvature-weighted training (ISIC-2017 conditional GAN & remediation suite).

**Project:** `C311_RESEARCH_V3` / `C311_REMEDIATION_V1` — *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Primary Analysis Notebook:** [`notebooks/C311_Curvature_Research_Remediation_V1.ipynb`](notebooks/C311_Curvature_Research_Remediation_V1.ipynb)  
**Consolidated Technical Report:** [`reports/C311_REMEDIATION_V1/REPORT_REMEDIATED_V1.md`](reports/C311_REMEDIATION_V1/REPORT_REMEDIATED_V1.md)

> **Important Scientific & Scope Disclosures**
> - **Research Use Only — Not for Medical Diagnosis:** All code, models, and metrics in this repository study mask-conditioned dermoscopic synthesis and geometric boundary reconstruction fidelity. Automated medical diagnosis, malignancy classification, and clinical decision support are strictly out of scope.
> - **Historical Experiments vs. Remediated Confirmation vs. Pending Retraining:** Quantitative model results currently reported in [`REPORT_REMEDIATED_V1.md`](reports/C311_REMEDIATION_V1/REPORT_REMEDIATED_V1.md) come from **re-evaluating frozen predictions of the historical run (`finetuned_128_d1d67463fe`, 2 seeds `{42, 43}`)** under the repaired Stage 6 evaluation engine on the deduplicated confirmation subset (`confirm_clean_n573`, $N=573$). Because prior smoke and finetuned runs had already scored `ISIC-2017_Test_v2`, these numbers represent a **retrospective cleaned confirmation analysis**, not an untouched prospective test set. **Stage 7 reproducibility, masked training, configuration, and inference modules are implemented and unit-verified; Stage 8 GPU smoke validation and Stage 9 multi-seed (`3–5` seeds) controlled retraining at `128×128` and `256×256` have NOT yet been executed.**
> - **No Improvement on Inward Notches in `C`:** Pure curvature weighting (`C`) improves convex outward tips (`outward_tip_px` $\Delta = -0.6608\text{ px}$, $\text{holm } p = 0.0000$), **but does NOT improve concave inward notches** relative to uniform border weighting `B` (`inward_notch_px` $\Delta = +0.0371\text{ px}$, $n=343$, $\text{holm } p = 1.0000$, non-significant).
> - **Un-Evaluated / Pending Benchmarks:** Perceptual metrics **`LPIPS`** and **`KID`** are **NOT EVALUATED** (absent offline dependencies/InceptionV3 weights), and the blinded two-annotator human tracing study is **PENDING (`pending_human_annotation`)**.
> - **No Patient/Lesion Identifiers:** Official ISIC-2017 metadata provides only `image_id`, `age_approximate`, and `sex`. Image-level duplicates, re-encodes, shifted frames, and cross-resolution rescans (`49` clusters) are quarantined, while patient-level independence is not claimed.

---

## 1. Problem Statement & Research Motivation

Mask-conditioned dermoscopic image synthesis models (such as Pix2Pix-style conditional GANs) typically optimize whole-image $L_1$ reconstruction alongside an adversarial loss. While global pixel averages and overlap metrics (`Dice`, `IoU`) can look high, they often obscure localized geometric failures along fine lesion boundary structures—specifically sharp **outward tips** ($\kappa > 0$) and narrow **inward notches** ($\kappa < 0$).

In addition, auditing the initial `C311` pipeline (`finetuned_128_d1d67463fe`, documented in [`docs/REPORT.md`](docs/REPORT.md)) uncovered methodological confounders that prevented clean causal interpretation:
1. **Cross-split image leakage** between ISIC-2017 `Training`, `Validation`, and `Test_v2` archives (`49` duplicate clusters / `98` images).
2. **Preprocessing topology distortion** at `128×128` under nearest-neighbor resizing (`124` artificial splits in `Test_v2`).
3. **Single-external contour extraction** (`RETR_EXTERNAL` + periodic `mode="wrap"`) that dropped interior holes/islands and introduced corner curvature spikes along border-clipped lesions.
4. **Canvas-edge blindness** in both border-clipping checks and vignette flood-fill seeding on letterboxed frames.
5. **Under-powered 2-seed comparisons**, unmasked `~valid` loss/checkpoint selection, and **detector–critic co-adaptation** producing bright outer-rim halos in `G`/`H`.

The `C311_REMEDIATION_V1` suite resolves data hygiene, geometry, preprocessing, border/vignette handling, evaluation (`Stages 1–6`), and reproducible config/training/inference tooling (`Stage 7`) before controlled Stage 8–9 smoke tests and multi-seed retraining.

---

## 2. Main Contributions

- **Multi-Signal Dataset & Leakage Audit ([`src/data_audit.py`](src/data_audit.py), [`DATASET_AUDIT.md`](reports/C311_REMEDIATION_V1/DATASET_AUDIT.md)):** Screened `3,779,875` ISIC-2017 pairs via SHA-256, `dHash`, DCT `pHash`, `thumb32`, `256×256` SSIM/ZNCC, and interior non-ruler ORB RANSAC, quarantining `49` verified duplicate clusters into a cluster-atomic stratified split ([`data/C311_REMEDIATION_V1/split_v2.csv`](data/C311_REMEDIATION_V1/split_v2.csv)) and nested `Test_v2` confirmation tiers ([`data/C311_REMEDIATION_V1/test_v2_manifest.csv`](data/C311_REMEDIATION_V1/test_v2_manifest.csv)).
- **Topology-Audited Preprocessing ([`src/preprocessing.py`](src/preprocessing.py), [`PREPROCESSING_PROTOCOL.md`](reports/C311_REMEDIATION_V1/PREPROCESSING_PROTOCOL.md)):** Benchmarked `8` transforms across all `2,750` full-resolution ISIC-2017 masks (`22,000` evaluations) and selected `pad_area_t05` over `pad_nearest` and experimental `pad_topo_aware`.
- **Inward-Normal `RETR_TREE` Curvature & Localized Border Buffering ([`src/curvature.py`](src/curvature.py), [`src/border_handling.py`](src/border_handling.py)):** Replaced `RETR_EXTERNAL` with full `RETR_TREE` hierarchy, continuous SDF inward-normal orientation, open-arc valid-rim splitting (`border_buffer_px=2`), and valid-mask confined `cKDTree` weight projection (`W[~valid] = 0`, $\sum W[\text{valid}] = 1.0$).
- **Valid-Region Vignette & Artifact Detection ([`src/vignette.py`](src/vignette.py)):** Fixed letterbox corner blindness and white scanner-frame insulation (`F1 = 1.000` on `dev_calibration` $N=51$, `0.900` on `confirm_test_holdout` $N=30$), boosting non-learned Otsu Dice by `+0.0447` overall (`+0.1009` on vignetted images).
- **Independent Multi-Evaluator & Bias Audit ([`src/metrics.py`](src/metrics.py), [`src/evaluation.py`](src/evaluation.py), [`src/human_eval.py`](src/human_eval.py)):** Decomposed sharp errors into `outward_tip_px` vs. `inward_notch_px`, proved `G`/`H` outer-rim halo artifacts via radial luminance profiling, reported `10` overlapping challenge strata, and built a blinded two-annotator multi-shape tracing workflow (`pending_human_annotation`).
- **Reproducible Config, Valid-Masked Training & Inference CLI ([`src/config.py`](src/config.py), [`src/training.py`](src/training.py), [`src/inference.py`](src/inference.py), [`TRAINING_REPRODUCIBILITY_REPORT.md`](reports/C311_REMEDIATION_V1/TRAINING_REPRODUCIBILITY_REPORT.md)):** Enforced `split_v2` quarantine, single-resolution YAML specs (`128×128` and `256×256`), `valid_mask` loss/PatchGAN masking, exact `sum(W_B[valid]) == sum(W_C[valid]) == 1.0` parity, CUDA determinism + Windows multi-worker BLAS safeguards, non-circular `val_composite_masked` checkpointing with RNG-exact resume, and a validated mask-to-image inference CLI.

---

## 3. Scientific Hypotheses & Experiment Definitions

### Primary Research Question
Given a binary lesion mask $M \in \{0, 1\}^{H \times W}$ under a matched total border reconstruction budget ($\sum_{p \in \text{valid}} W_p = 1.0$), does reallocating boundary $L_1$ weight toward high-curvature regions reduce geometric errors at sharp border bends without degrading smooth arcs, image realism, or topological fidelity?

### Model Variants (`A / B / C / S / D / G / H`) & `REAL` Floor

| Code | Variant | Training Objective & Weighting | Status |
|---|---|---|---|
| **`REAL`** | Ground-Truth Floor | Real ISIC-2017 photos scored by frozen `DETECTOR`, `CRITIC`, and `otsu_rem` | Audited (`N=573` clean) |
| **`A`** | Base cGAN (Pix2Pix-style) | Softplus adversarial loss + $100 \cdot L_1$ (whole canvas in baseline; masked planned in Stage 7+) | Historical run audited; Stage 9 planned |
| **`B`** | Uniform Border | Base `A` + $\lambda_{\text{edge}} \sum W_U e_p$ with uniform $2\text{ px}$ border band weight $W_U$ ($\lambda_{\text{edge}} = 25$) | Historical run audited; Stage 9 planned |
| **`C`** | Curvature-Weighted Border | Base `A` + $\lambda_{\text{edge}} \sum W_C e_p$ weighting high turning-angle / curvature zones ($\sum W_C = \sum W_U = 1$) | Historical run audited; Stage 9 planned |
| **`S`** | Negative Control (Single-Scale / Smoothed) | Base `A` + single-scale $\sigma=1.5\text{ px}$ $|\kappa|$ border weighting ($\alpha=0.60, \text{gain}=6.0$ in `finetuned`) | Historical run audited |
| **`D`** | Bounded Two-Scale Mixture | Base `A` + convex mixture $W_D = (1-\alpha) W_U + \alpha W_{\kappa,\text{multi}}$ ($\alpha=0.60, \text{gain}=6.0, \sigma=[1.5, 3.0]$ in `finetuned`) | Historical primary endpoint **failed** |
| **`G`** | Uniform + Frozen Critic | `B` + $\lambda_{\text{geo}} \sum W_U\,\text{BCE}(T(\hat{y}), M)$ using frozen `CRITIC` U-Net ($\lambda_{\text{geo}}=6.0$) | Audited — exhibits artificial rim halo |
| **`H`** | Curvature + Frozen Critic | `D` + $\lambda_{\text{geo}} \sum W_D\,\text{BCE}(T(\hat{y}), M)$ using frozen `CRITIC` U-Net ($\lambda_{\text{geo}}=6.0$) | Audited — strong rim halo & SSIM drop |

> **Historical vs. Remediated Protocol Distinction:**
> - **Historical (`finetuned_128_d1d67463fe`):** Used `data/split.csv`, `pad_nearest` (`128×128`), `RETR_EXTERNAL`, unmasked canvas `L1` / `val_mae` checkpoint selection, `2` seeds (`42, 43`), and hardcoded hyperparameters (`epochs=20, alpha=0.60, gain=6.0, lambda_geo=6.0`), overriding `config.yaml`.
> - **Planned Controlled Comparison (`Stages 7–9`, Not Yet Run):** Enforces `split_v2.csv`, `pad_area_t05`, `RETR_TREE` + `border_buffer_px=2`, `valid_mask`-restricted losses with `sum(W_B[valid]) == sum(W_C[valid]) == 1.0`, deterministic CUDA settings, composite valid-mask checkpointing, and `>= 3–5` matched seeds for **`A` vs. `B` vs. `C`** (excluding `CRITIC` coupling).

---

## 4. Curvature-Weighted Border Reconstruction

1. **Contour Extraction & Orientation ([`src/curvature.py`](src/curvature.py)):** Binary masks are traced with `cv2.findContours(..., cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)` inside `valid_mask`, preserving outer components, secondary islands, and interior holes. Contours touching the active `valid_box` rim are split into **open arcs** (`endpoint=True`) after trimming `border_buffer_px=2` around valid-rim intersections ([`src/border_handling.py`](src/border_handling.py)) rather than wrapping across artificial image borders.
2. **Signed Gaussian Curvature:** Along arc-length resampled coordinates $(u(s), v(s))$, smoothed derivatives yield:
   $$\kappa_\sigma = \frac{u' v'' - v' u''}{\left(u'^2 + v'^2\right)^{3/2}}$$
   oriented against the continuous subpixel signed distance field inward foreground normal ($\phi_{\text{SDF}} > 0$ inside lesion), so $\kappa > 0$ marks **convex outward tips** and $\kappa < 0$ marks **concave inward notches** and interior holes. Open arcs use tangent-linear endpoint extension (`_tangent_linear_pad`) instead of periodic wrapping.
3. **Normalized Border Band Projection:** Normalized curvature $r_\sigma = \min(|\kappa_\sigma| / \kappa^{\text{ref}}_\sigma, 1)$ (where $\kappa^{\text{ref}}_\sigma$ is the training-split 95th percentile) is projected onto the `2 px` border band via `cKDTree` nearest-contour lookup strictly inside `(dist <= band_px) & valid_mask`, guaranteeing $W[\sim\text{valid}] = 0$ and $\sum_{p \in \text{valid}} W_p = 1.0$ for both uniform $W_U$ and curvature-weighted maps.

---

## 5. Dataset, Split & Preprocessing Methodology

### ISIC-2017 Dataset & Leakage-Free `split_v2.csv`
All `2,750` image–mask pairs from official ISIC-2017 Challenge Task 1 archives (`Train2000`, `OffVal150`, `Test_v2`) were audited directly from untouched ZIP archives ([`DATA_LEAKAGE_REPORT.md`](reports/C311_REMEDIATION_V1/DATA_LEAKAGE_REPORT.md)):
- **49 Verified Duplicate Clusters (`98` images):** `6` byte-identical exact duplicates (each carrying distinct GT masks, IoU `0.8117–0.9138`), `7` re-encodes, `2` shifted captures, and `34` cross-resolution rescans (`8,419` dermoscope ruler/rim false positives filtered by interior-oval ORB RANSAC).
- **Cluster-Atomic Stratified Split ([`data/C311_REMEDIATION_V1/split_v2.csv`](data/C311_REMEDIATION_V1/split_v2.csv)):**
  - `train`: **1,385** (`18.70%` melanoma) | `validation`: **297** (`18.86%`) | `internal_test`: **298** (`18.79%`) | `off_val_clean`: **144**
  - Quarantined: `20` `Train2000` images overlapping `Test_v2` + `6` `OffVal150` overlapping images.
  - Confirmation Cohorts ([`test_v2_manifest.csv`](data/C311_REMEDIATION_V1/test_v2_manifest.csv)): `confirm_n600` ($600$) $\to$ `confirm_hist_n581` ($581$) $\to$ `confirm_hist_n580` ($580$) $\to$ **`confirm_clean_n573`** (**573** verified deduplicated images).

### Preprocessing & Contour Extraction
- **Aspect-Preserving Letterboxing (`LetterboxGeometry`):** Matches Pillow `ImageOps.pad(..., centering=(0.5, 0.5))` with `LANCZOS` RGB resizing and canonical **`pad_area_t05`** (`cv2.INTER_AREA >= 0.5`) for binary masks (`84.11%` exact topology at `128×128`, `84.36%` at `256×256`; lowest spurious splits/holes and highest Dice `0.9847` / `0.9918`).
- **Resolution Boundary:** `128×128` downsampling discards `~99.5%` of sub-pixel secondary components in `Train2000` and merges fine pinholes in `315` webbed `Test_v2` masks; `128×128` and `256×256` are maintained as strictly separate resolution cohorts.
- **Canonical Contours (`retr_tree`):** Achieves `0.0%` missed holes and `0.0%` missed components across `138` targeted real dev masks, whereas `marching_squares` and `sdf_hessian` miss `83.3%` of diagonal 8-connected holes ([`CONTOUR_AND_CURVATURE_REPORT.md`](reports/C311_REMEDIATION_V1/CONTOUR_AND_CURVATURE_REPORT.md)).

---

## 6. Evaluation Metrics & Key Audited Results (`confirm_clean_n573`)

### Evaluation Suite ([`EVALUATION_PROTOCOL.md`](reports/C311_REMEDIATION_V1/EVALUATION_PROTOCOL.md))
- **Image Quality (`valid_mask`-restricted):** `MAE`, `MSE`, `PSNR`, `SSIM`, plus radial border luminance `halo_excess_luma` (`mean(Luma[0..3 px]) - mean(Luma[>6 px])`).
- **Boundary Geometry (`RETR_TREE` + localized `border_buffer_px=1`):** `sharp_px`, `outward_tip_px` ($\kappa \ge 0.145\text{ px}^{-1}$), `inward_notch_px` ($\kappa \le -0.145\text{ px}^{-1}$), `smooth_px`, `smooth_reverse_px`, `assd_px`, `hd95_px`, `hd_px`, `boundary_disp_median_px`, `bf1_1..3`, `curv_w1_dist`, `topology_preserved`.
- **Segmentation Evaluators:** Frozen `DETECTOR` (`UNet` width 32), frozen `CRITIC` (`UNet` width 24), and non-learned vignette-masked `otsu_rem` reporting `Dice`, `IoU`, `Precision`, `Recall`, `Specificity`, `Accuracy`, `ROC-AUC`, `PR-AUC`.
- **Perceptual Metrics (`LPIPS` & `KID`):** Programmatically verified unavailable offline — explicitly **`NOT EVALUATED`**.
- **Human Evaluation:** `64`-image stratified blinded tracing package exported (`status: pending_human_annotation`) — **`PENDING`**.

### Retrospective Clean Confirmation Summary (`N = 573`, Frozen `finetuned_128_d1d67463fe` Predictions, `DETECTOR = UNet`)

| Model | `sharp_px` Mean (Med) | `outward_tip_px` Mean | `inward_notch_px` Mean | `assd_px` Mean | `bf1_1` Mean | `Dice` Mean (Med) | `topo_pres` | `PSNR` (dB) | `SSIM` | `halo_excess_luma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REAL` | 4.787 (2.230) | 4.994 | 2.521 | 4.697 | 0.3262 | 0.7849 (0.886) | 0.4695 | — | — | `-5.3014` |
| `A` | 1.847 (1.627) | 1.864 | 2.065 | 1.881 | 0.3716 | 0.9121 (0.928) | 0.6248 | 17.2846 | 0.5200 | `-4.7177` |
| `B` | 1.799 (1.434) | 1.788 | 1.970 | 2.012 | 0.3904 | 0.9145 (0.927) | 0.6457 | 17.0954 | 0.5076 | `+0.8672` |
| **`C`** | **1.297** (0.973) | **1.127** | **2.008** | **1.581** | **0.4803** | **0.9397** (0.952) | **0.6518** | **17.3897** | **0.5335** | **`-3.5860`** |
| `S` | 3.059 (2.734) | 2.701 | 4.112 | 3.496 | 0.0730 | 0.8453 (0.859) | 0.5698 | 17.0757 | 0.5150 | `-2.6689` |
| `D` | 2.288 (1.686) | 2.210 | 2.706 | 2.817 | 0.4343 | 0.8935 (0.920) | 0.5925 | 17.2575 | 0.5103 | `-1.5970` |
| `G` *(Halo)* | 0.708 (0.535) | 0.672 | 1.059 | 0.823 | 0.8516 | 0.9659 (0.981) | 0.6248 | 17.1907 | 0.5131 | `+1.5628` |
| `H` *(Halo)* | 0.775 (0.534) | 0.796 | 0.935 | 0.962 | 0.8576 | 0.9644 (0.980) | 0.6047 | 17.0197 | 0.4974 | `+5.2689` |

#### Paired Contrasts vs. Uniform `B` (`N = 573`, Image-Unit 5,000-Bootstrap 95% CIs & Holm-Bonferroni)
- **`C - B`:** `sharp_px Δ = -0.5027 px` `[-0.6089, -0.3661]` (`holm_p < 1e-39`), `outward_tip_px Δ = -0.6608 px` (`holm_p = 0.0000`), **`inward_notch_px Δ = +0.0371 px` (`n=343`, `holm_p = 1.0000` ns — no notch gain)**, `Dice Δ = +0.0252`, `PSNR Δ = +0.2942 dB`, `SSIM Δ = +0.0259`, cross-seed `1.2960 vs 1.2969 px`.
- **`D - B` (Historical Primary Endpoint Failed):** `sharp_px Δ = +0.4909 px` `[+0.3890, +0.5898]` (`holm_p < 1e-17`), with severe 2-seed divergence (`3.4668 vs 1.1185 px`; `df=1` `t`-CI `[-18.431, +19.420]`).
- **`G - B` / `H - B`:** Lower U-Net boundary distance (`-1.0860 / -1.0285 px`), but synthesize bright perilesional rim halos (`+1.56 / +5.27` vs `REAL = -5.30`), trail `A/S/C` under independent `otsu_rem`, and `H` degrades valid `SSIM` (`-0.0102`) and `PSNR` (`-0.0757 dB`).

![Stage 6 Detector-Critic Halo Proof](reports/C311_REMEDIATION_V1/review_sheets/stage6_detector_critic_halo.png)

---

## 7. Project Architecture & Repository Structure

### Model Architecture Summary
- **Generator (`UNet`):** 4-level encoder–decoder (`width=32`, `GroupNorm`, `LeakyReLU(0.2)`, bilinear upsampling, `Tanh`), `3,920,899` parameters.
- **Discriminator (Conditional `PatchGAN`):** 4 convolutional stages + head (`14×14` patch output, `spectral_norm`, `GroupNorm`, Softplus adversarial loss), `695,649` parameters.
- **Auxiliary Segmenters (`src/evaluation.py`):** `DETECTOR` (`UNet width=32`, `3,920,897` params) and training `CRITIC` (`UNet width=24`, `2,206,273` params) — both sharing `hist_train` (`1,400` images) and exhibiting `-9.81%` Dice shift from `hist_test` (`0.8830`) to clean `Test_v2` (`0.7849`).

### Repository Structure

```text
curvature-weighted-lesion-synthesis/
├── README.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── config.yaml
├── src/
│   ├── __init__.py
│   ├── data_audit.py          # Stage 2 duplicate/leakage audit & split_v2 generator
│   ├── preprocessing.py       # Stage 3 LetterboxGeometry & pad_area_t05 topology benchmark
│   ├── curvature.py           # Stage 4 RETR_TREE inward-normal signed curvature & weights
│   ├── border_handling.py     # Stage 5 localized valid-rim open-arc intersection buffering
│   ├── vignette.py            # Stage 5 valid-region vignette detector & masked Otsu
│   ├── metrics.py             # Stage 6 valid-masked image/seg/boundary/statistical engine
│   ├── evaluation.py          # Stage 6 multi-evaluator, radial halo & subgroup runner
│   ├── human_eval.py          # Stage 6 blinded two-annotator study & agreement analyzer
│   ├── config.py              # Stage 7 YAML config dataclasses, validators & provenance capture
│   ├── training.py            # Stage 7 valid-masked training, W_B==W_C parity & exact resume
│   ├── inference.py           # Stage 7 validated generator inference module & CLI
│   └── trace.py               # Legacy single-polygon OpenCV tracer (preserved untouched)
├── configs/
│   └── remediation_v1/
│       ├── exp_128_abc.yaml   # Primary 128×128 A vs B vs C controlled 3-seed config
│       └── exp_256_abc.yaml   # Controlled 256×256 config (grad_accum_steps=2, eff. batch=8)
├── tests/                     # Automated unit & integration tests (unittest, 66 local tests)
├── notebooks/
│   └── C311_Curvature_Research_Remediation_V1.ipynb
├── data/
│   ├── split.csv              # Historical 1,400 / 300 / 300 split manifest
│   └── C311_REMEDIATION_V1/
│       ├── split_v2.csv       # Cluster-atomic leakage-free stratified split
│       └── test_v2_manifest.csv
├── reports/
│   └── C311_REMEDIATION_V1/
│       ├── REPORT_REMEDIATED_V1.md
│       ├── RESEARCH_METHODOLOGY.md
│       ├── DATASET_AUDIT.md
│       ├── PREPROCESSING_PROTOCOL.md
│       ├── EXPERIMENT_PROTOCOL.md
│       ├── EVALUATION_PROTOCOL.md
│       ├── LIMITATIONS.md
│       ├── REPRODUCIBILITY.md
│       ├── TRAINING_REPRODUCIBILITY_REPORT.md
│       ├── CHANGELOG.md
│       ├── BASELINE_AUDIT.md
│       ├── DATA_LEAKAGE_REPORT.md
│       ├── topology_preservation_report.md
│       ├── CONTOUR_AND_CURVATURE_REPORT.md
│       ├── border_handling_report.md
│       ├── vignette_detection_report.md
│       ├── detector_critic_bias_report.md
│       ├── subgroup_comparison.md
│       ├── review_sheets/     # Stage 3–6 visual inspection contact sheets
│       ├── stage6_eval/       # Clean confirmation & subgroup summary CSVs
│       └── blinded_human_study/
│           ├── ANNOTATOR_INSTRUCTIONS.md
│           └── study_manifest.json
├── logs/
│   └── finetuned_128_d1d67463fe/   # Historical epoch training CSV logs
├── results/
│   └── finetuned_128_d1d67463fe/   # Historical experiment_config.json, split_used.csv, training_history.csv
└── docs/                           # Historical baseline report & reference design docs
```

*(Note: Raw ISIC-2017 ZIP archives, cached `.npy` tensors, `.pt` checkpoints, generated PNG outputs, bulk multi-MB per-image dumps, and the sealed blinded human study answer key are excluded via `.gitignore`.)*

---

## 8. Installation, Execution & Testing

### Installation
```bash
git clone https://github.com/Tribhuwansingh2023/curvature-weighted-lesion-synthesis.git
cd curvature-weighted-lesion-synthesis

# Option A: pip (install CUDA PyTorch first from https://pytorch.org/get-started/locally/)
pip install -r requirements.txt

# Option B: conda
conda env create -f environment.yml
conda activate c311
```
*(To re-execute [`notebooks/C311_Curvature_Research_Remediation_V1.ipynb`](notebooks/C311_Curvature_Research_Remediation_V1.ipynb), also install `seaborn` and `nbclient`.)*

### Running Automated Tests
```bash
python -u -m unittest discover -s tests -v
```
- The repository includes **`66` unit, integration, and baseline immutability tests** across `12` test modules (`data_audit`, `preprocessing`, `curvature`, `border_handling`, `vignette`, `metrics`, `evaluation`, `human_eval`, `config`, `training`, `inference`, and `historical_immutability`), verifying **`66 / 66` passing** in the full local research workspace.
- `tests/test_historical_immutability.py` (`2` tests) and legacy checkpoint checks automatically skip when local historical files or `BASELINE_SHA256_MANIFEST.json` are absent (`test_split_v2_quarantine_zero_confirmation_leakage` additionally requires the official ISIC-2017 ZIP archives in `data/`).

### Reproducing Pipeline Stages (Requires Official ISIC-2017 ZIP Archives)
Place the official ISIC-2017 Task 1 ZIP files (`ISIC-2017_Training_Data.zip`, `ISIC-2017_Training_Part1_GroundTruth.zip`, `ISIC-2017_Validation_Data.zip`, `ISIC-2017_Validation_Part1_GroundTruth.zip`, `ISIC-2017_Test_v2_Data.zip`, `ISIC-2017_Test_v2_Part1_GroundTruth.zip`) in `data/` and point `--metadata-root` to extracted metadata if stored externally:

```bash
python -m src.data_audit
python -m src.preprocessing --data-dir data --metadata-root <PATH_TO_ISIC_METADATA>
python -m src.curvature --data-dir data --metadata-root <PATH_TO_ISIC_METADATA>
python -m src.border_handling --data-dir data --metadata-root <PATH_TO_ISIC_METADATA>
python -m src.vignette --data-dir data --metadata-root <PATH_TO_ISIC_METADATA>
python -m src.evaluation --workers 3
```

### Stage 7 Training Pre-Flight & Validated Inference CLI
```bash
# Validate Stage 7 configs and print analytical MX330 VRAM/runtime estimates (no training)
python -m src.training --config configs/remediation_v1/exp_128_abc.yaml --estimate-only
python -m src.training --config configs/remediation_v1/exp_256_abc.yaml --estimate-only

# Run validated inference on a binary lesion mask PNG or folder
python -m src.inference --checkpoint PATH_TO_BEST_PT --input MASK_PATH --output OUTPUT_DIR
```

### Blinded Human Tracing Tool
```bash
python -m src.human_eval trace --package reports/C311_REMEDIATION_V1/blinded_human_study --annotator R1 --scale 4
python -m src.human_eval agreement --package reports/C311_REMEDIATION_V1/blinded_human_study
```

### Reproducibility Notes
- Fixed seeds: `split_seed = 20261217`, `visual_sample seed = 20261217`, `human_study seed = 20261218`, `5,000` bootstrap draws (`REPRODUCIBILITY.md`).
- Verified environment: Windows 11, Python `3.12.0`, PyTorch `2.6.0+cu124`, NVIDIA GeForce MX330 (`2,048 MiB` VRAM).
- Full executed analysis outputs and figures are embedded in [`notebooks/C311_Curvature_Research_Remediation_V1.ipynb`](notebooks/C311_Curvature_Research_Remediation_V1.ipynb) (run from repository root if re-executing).

---

## 9. Limitations, Research Status & Future Work

### Key Limitations ([`LIMITATIONS.md`](reports/C311_REMEDIATION_V1/LIMITATIONS.md))
1. **Retrospective `Test_v2` Evaluation:** Historical smoke/finetuned runs already evaluated `Test_v2`, so `confirm_clean_n573` is a retrospective cleaned confirmation rather than a blinded prospective test.
2. **Missing Patient/Lesion IDs:** ISIC-2017 CSVs lack `patient_id` and `lesion_id`; image-level deduplication does not guarantee patient-level independence.
3. **`128×128` Topology Collapse:** Coarse `128×128` masks lose sub-pixel secondary fragments (`multi_component` `topo_pres` `0.000–0.013` across all models) and merge dense `Test_v2` pinholes.
4. **Segmenter Domain Shift & Critic Halo:** Frozen `DETECTOR` drops `-9.81%` Dice from `hist_test` (`0.8830`) to clean `Test_v2` (`0.7849`); `G` and `H` synthesize bright perilesional rim halos (`+1.56` / `+5.27` vs. `REAL -5.30`).
5. **Under-Powered 2-Seed Baseline:** Historical `seeds={42, 43}` give `df=1` ($t_{0.975}=12.706$), leaving seed-level $t$-CIs wide and crossing zero.
6. **Tip vs. Notch Asymmetry in `C`:** Unsigned $|\kappa|$ weighting in `C` improves outward tips (`-0.6608 px`) but yields **zero improvement on concave inward notches** (`+0.0371 px`, $p=1.0000$) and degrades on unbuffered `border_clipped_nat` (`+0.2038 px`).
7. **Un-Evaluated Metrics & Pending Human Study:** `LPIPS` and `KID` are **NOT EVALUATED** offline, and the two-annotator human study remains **`pending_human_annotation`**.
8. **Out of Clinical Scope:** Does not validate diagnostic realism or clinical malignancy utility.

### Research Status & Next Roadmap (`Stages 8–9`)
- **Completed & Verified (`Stages 1–7`):** Audit, `split_v2.csv`, `pad_area_t05`, `RETR_TREE` curvature, localized `border_buffer_px=2`, vignette detector, Stage 6 confirmation & bias audit, blinded human study export, Stage 7 YAML configs / deterministic valid-masked training / inference CLI (`src/config.py`, `src/training.py`, `src/inference.py`), and `66 / 66` local unit/integration tests.
- **Pending Future Work (`Stages 8–9`):**
  1. Run Stage 8 GPU memory/shape/gradient smoke validation on `MX330 2.0 GiB` at `128×128` and `256×256` using `configs/remediation_v1/exp_128_abc.yaml` and `exp_256_abc.yaml`.
  2. Execute Stage 9 multi-seed (`3–5` seeds) controlled comparison of **`A` vs. `B` vs. `C`** (and signed $+\kappa / -\kappa$ notch-tip weighting), evaluate online `LPIPS`/`KID`, and complete the two-annotator blinded tracing study.

---

## Citation & License
Released under the [`LICENSE`](LICENSE) (MIT License, Copyright 2026 Tribhuwan Singh). See [`docs/SOURCE_ATTRIBUTION.md`](docs/SOURCE_ATTRIBUTION.md) and [`docs/References.bib`](docs/References.bib) for dataset and literature attributions.
