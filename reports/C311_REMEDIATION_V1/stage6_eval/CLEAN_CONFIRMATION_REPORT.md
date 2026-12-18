# Stage 6 Phases 9, 10 & 12 Report — Clean Confirmation Analysis & Metrics Protocol (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Evaluation Engine:** [`src/metrics.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/metrics.py) (`6` unit tests) & [`src/evaluation.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/evaluation.py) (`4` unit tests)  
**Blinded Human Protocol:** [`src/human_eval.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/human_eval.py) (`2` unit tests) -> [`reports/C311_REMEDIATION_V1/blinded_human_study/`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/blinded_human_study/study_manifest.json)  
**Primary Tables:** [`confirm_summary_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_summary_all_cohorts.csv), [`confirm_paired_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_paired_all_cohorts.csv), [`confirm_verdict_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_REMEDIATION_V1/stage6_eval/confirm_verdict_all_cohorts.csv), [`confirm_per_seed_clean.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_REMEDIATION_V1/stage6_eval/confirm_per_seed_clean.csv), [`remediated_per_image_metrics.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/remediated_per_image_metrics.csv)

> **Scientific Qualification:** Because saved outputs from `finetuned_128_d1d67463fe` were previously scored across `Test_v2`, all metrics reported here represent a **retrospective cleaned confirmation analysis** rather than an untouched external prospective test set. Additionally, official ISIC-2017 CSVs lack `patient_id` and `lesion_id`, so patient-level independence is not claimed. All historical archives, checkpoints, caches, and `N=600` tables remain untouched.

---

## 1. Remediated Evaluation Pipeline & Metric Scope (Phase 9)

Relative to historical notebook scoring (`RETR_EXTERNAL`, `mode="wrap"`, canvas-edge valid assumption, unmasked `PSNR/SSIM` box, missing `PR/ROC-AUC` & topology checks), [`src/metrics.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/metrics.py) enforces:
- **Valid-Region Pixel & Image Metrics:** `MAE`, `MSE`, `PSNR`, `SSIM`, `Accuracy`, `Precision`, `Recall`, `Specificity`, `Dice/F1`, `IoU`, tie-aware `ROC-AUC`, and exact step-function `PR-AUC` evaluated strictly inside `valid_mask`.
- **Perceptual Metrics Availability (`check_perceptual_metrics_availability()`):** `LPIPS` (`status: unavailable_not_installed`, package absent) and `KID` (`status: requires_weights_download`, `torchvision` installed but no cached InceptionV3 weights in offline `~/.cache/torch/hub/checkpoints`) are explicitly **NOT EVALUATED** offline; zero network requests or fabricated perceptual numbers were run.
- **Border-Aware Hierarchical Boundary Geometry:** `extract_border_aware_contours(..., method="retr_tree", intersection_mode="localized", border_buffer_px=1)` splits open clipped arcs without periodic wrapping, keeps multi-component islands & interior holes intact, decomposes signed curvature (`+κ >= 0.145` outward tips, `-κ <= -0.145` inward notches) alongside `sharp_px`, `smooth_px`, `smooth_reverse_px`, `assd_px`, `hd95_px`, `hd_px`, `bf1_1..3`, `curv_w1_dist`, signed displacement `boundary_disp_median_px`, `topology_preserved`, and `halo_excess_luma`.
- **Statistical Unit Discipline:** Image-unit pairing averages matched seeds `{42, 43}` per image (`N=573` independent images) prior to `5,000`-draw bootstrap 95% CIs, Wilcoxon tests, Cohen `dz`, rank-biserial `rb`, and Holm-Bonferroni correction; seed-level `df=1` `t` intervals (`seed_t_ci95_lo..hi`) are reported separately.

---

## 2. Confirmation Cohorts & Excluded ID Accounting (`600 -> 581 -> 580 -> 573`)

Re-scoring saved `finetuned_128_d1d67463fe` predictions separately across all four cohorts from [`test_v2_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/test_v2_manifest.csv):
1. `confirm_n600` (`N=600`): Full original `Test_v2` archive.
2. `confirm_hist_n581` (`N=581`): Excludes `19` historical leakage/duplicate candidates (`ISIC_0012989, 0013109, 0014698, 0014765, 0014826, 0015016, 0015023, 0015034, 0015071, 0015155, 0015310, 0015436, 0015979, 0015982, 0015987, 0016001, 0016002, 0016003, 0016018`).
3. `confirm_hist_n580` (`N=580`): Adds exclusion of secondary shifted capture `ISIC_0014575` (`DUP_C047`).
4. **`confirm_clean_n573` (`N=573`)**: Adds exclusion of `6` verified Stage 2 cross-split rescans (`ISIC_0014949, 0014957, 0014973, 0015202, 0015241, 0015395`) and `1` internal `Test_v2` shifted pair secondary (`ISIC_0015946`).

---

## 3. Clean Confirmation Results (`confirm_clean_n573`, `DETECTOR = UNet`)

### 3.1 Aggregate Distribution Metrics (Mean ± SD / Median [IQR] across `N=573` Images)
From [`confirm_summary_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_summary_all_cohorts.csv):

| Model | `sharp_px` Mean (Med, IQR) | `outward_tip_px` Mean | `inward_notch_px` Mean | `smooth_px` Mean | `assd_px` Mean (Med) | `bf1_1` Mean | `Dice` Mean (Med, IQR) | `topo_pres` | `PSNR` (dB) | `SSIM` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `REAL` | 4.787 (2.230, 4.020) | 4.994 | 2.521 | 4.378 | 4.697 (2.318) | 0.3262 | 0.7849 (0.886, 0.216) | 0.4695 | — | — |
| `A` | 1.847 (1.627, 0.642) | 1.864 | 2.065 | 1.907 | 1.881 (1.576) | 0.3716 | 0.9121 (0.928, 0.043) | 0.6248 | 17.2846 | 0.5200 |
| `B` | 1.799 (1.434, 0.985) | 1.788 | 1.970 | 1.766 | 2.012 (1.516) | 0.3904 | 0.9145 (0.927, 0.050) | 0.6457 | 17.0954 | 0.5076 |
| **`C`** | **1.297** (0.973, 0.801) | **1.127** | **2.008** | **1.549** | **1.581** (1.048) | **0.4803** | **0.9397** (0.952, 0.025) | **0.6518** | **17.3897** | **0.5335** |
| `S` | 3.059 (2.734, 1.891) | 2.701 | 4.112 | 3.506 | 3.496 (3.279) | 0.0730 | 0.8453 (0.859, 0.061) | 0.5698 | 17.0757 | 0.5150 |
| `D` | 2.288 (1.686, 2.437) | 2.210 | 2.706 | 2.280 | 2.817 (1.824) | 0.4343 | 0.8935 (0.920, 0.071) | 0.5925 | 17.2575 | 0.5103 |
| `G` *(Critic+Halo)* | 0.708 (0.535, 0.382) | 0.672 | 1.059 | 0.761 | 0.823 (0.547) | 0.8516 | 0.9659 (0.981, 0.034) | 0.6248 | 17.1907 | 0.5131 |
| `H` *(Critic+Halo)* | 0.775 (0.534, 0.301) | 0.796 | 0.935 | 0.774 | 0.962 (0.508) | 0.8576 | 0.9644 (0.980, 0.020) | 0.6047 | 17.0197 | 0.4974 |

### 3.2 Paired Hypothesis Tests vs. Uniform `B` (`confirm_clean_n573`, [`confirm_paired_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_paired_all_cohorts.csv))

| Pair (`DETECTOR`) | `sharp_px Δ` [95% Boot CI] | `holm_p` | `outward_tip_px Δ` | `inward_notch_px Δ` (`holm_p`) | `smooth_px Δ` / `rev Δ` | `Dice Δ` | `PSNR Δ` / `SSIM Δ` | 2-Seed `t` 95% CI (`sharp_px`) |
|---|---|---:|---:|---|---|---:|---|---|
| **`C - B`** | **`-0.5027`** `[-0.6089, -0.3661]` | `0.0000` | **`-0.6608`** | **`+0.0371`** (`1.0000` ns) | `-0.2174` / `-0.4967` | `+0.0252` | **`+0.2942 / +0.0259`** | `[-4.495, +3.490]` |
| `D - B` | `+0.4909` `[+0.3890, +0.5898]` | `0.0000` | `+0.4247` | `+0.7394` (`0.0000`) | `+0.5133` / `+0.8293` | `-0.0211` | `+0.1621 / +0.0026` | **`[-18.431, +19.420]`** |
| `S - B` | `+1.2599` `[+1.1228, +1.3935]` | `0.0000` | `+0.9132` | `+2.1413` (`0.0000`) | `+1.7391` / `+1.4272` | `-0.0692` | `-0.0197 / +0.0074` | `[-0.363, +2.883]` |
| `G - B` | `-1.0860` `[-1.2037, -0.9553]` | `0.0000` | `-1.1090` | `-0.9060` (`0.0000`) | `-1.0013` / `-1.1670` | `+0.0514` | `+0.0953 / +0.0055` | `[-5.189, +3.015]` |
| `H - B` | `-1.0285` `[-1.1218, -0.9427]` | `0.0000` | `-0.9954` | `-1.0298` (`0.0000`) | `-0.9965` / `-1.0750` | `+0.0499` | **`-0.0757 / -0.0102`** | `[-6.603, +4.584]` |

### 3.3 Core Scientific Findings Across Cohorts & Seeds
1. **Cohort Leakage Robustness:** Paired effect directions remain stable across `N=600 -> 581 -> 580 -> 573` (`C-B` `sharp_px`: `-0.4971 -> -0.5039 -> -0.5037 -> -0.5027`; `D-B`: `+0.4994 -> +0.4952 -> +0.4966 -> +0.4909`; `G-B`: `-1.0819 -> -1.0872 -> -1.0876 -> -1.0860`; `H-B`: `-1.0248 -> -1.0302 -> -1.0308 -> -1.0285`). All `4` verdict flags in [`confirm_verdict_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_verdict_all_cohorts.csv) are invariant across the three cleaned tiers and across all three segmenters (`unet`, `critic`, `otsu_rem`).
2. **Sharp Decomposition Exposes Tip vs. Notch Asymmetry in `C`:** Pure curvature `C` yields its improvement overwhelmingly via convex **outward tips** (`outward_tip_px`: `-0.6608 px`, `holm_p=0.0000`), while concave **inward notches** (`n=343` lesions) show **zero statistically significant improvement over `B`** (`+0.0371 px`, median `+0.1839 px`, `holm_p=1.0000`), motivating signed-curvature (`+κ` vs `-κ`) balancing in Stage 7+!
3. **2-Seed Training Instability vs. `C` Consistency ([`confirm_per_seed_clean.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_per_seed_clean.csv)):** Model `D` suffers extreme seed variance (`seed 42`: `sharp_px=3.4668, dice=0.8548, 2` failed contours vs `seed 43`: `sharp_px=1.1185, dice=0.9321`), inflating its `df=1` seed-level 95% `t`-CI to `[-18.43, +19.42] px` (`A` similarly jumps `2.3414 -> 1.3532`; `B` jumps `1.4845 -> 2.1138`). Conversely, `C` maintains sub-`0.001 px` cross-seed `sharp_px` stability (`1.2960` vs `1.2969 px`) — reinforcing Stage 7's requirement of `>= 3–5` seeds under matched valid-mask checkpoint selection.

---

## 4. Phase 12 Blinded Human Study Export (`pending_human_annotation`)

Exported a deterministic, stratified blinded tracing study package at [`reports/C311_REMEDIATION_V1/blinded_human_study/`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/blinded_human_study/study_manifest.json):
- **Design:** `16` verified `confirm_clean_n573` lesions spanning `clean_core`, `border_clipped`, `multi_component`, `holes_or_thin`, `tiny_lesion`, and `vignetted` × `4` models (`B, C, D, H`, seed `42`) = **`64` shuffled `128×128` PNGs** (`img_0000.png`–`img_0063.png`, displayed at fixed `4×` scale = `512×512`) with mapping key sealed in `sealed/key_do_not_open.csv` and instructions in [`ANNOTATOR_INSTRUCTIONS.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/blinded_human_study/ANNOTATOR_INSTRUCTIONS.md).
- **Status:** Strictly **`pending_human_annotation`** (no diagnostic questions; awaiting real two-annotator tracing via `python -m src.human_eval annotate`).
