# Consolidated Technical & Research Remediation Report (`C311_REMEDIATION_V1`)

**Project Title:** *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Primary Executed Notebook (Remediated Audit & Analysis):** [`C311_Curvature_Research_Remediation_V1.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_Remediation_V1.ipynb)  
**Historical Baseline Report (Preserved Unmodified via SHA-256 Lock):** [`REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/REPORT.md) (`finetuned_128_d1d67463fe`)  
**Phase 15 Documentation Suite:** [`RESEARCH_METHODOLOGY.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/RESEARCH_METHODOLOGY.md) | [`DATASET_AUDIT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/DATASET_AUDIT.md) | [`PREPROCESSING_PROTOCOL.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/PREPROCESSING_PROTOCOL.md) | [`EXPERIMENT_PROTOCOL.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/EXPERIMENT_PROTOCOL.md) | [`EVALUATION_PROTOCOL.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/EVALUATION_PROTOCOL.md) | [`LIMITATIONS.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/LIMITATIONS.md) | [`REPRODUCIBILITY.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/REPRODUCIBILITY.md) | [`CHANGELOG.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/CHANGELOG.md)

> **Mandatory Provenance & Scope Disclosure:**
> - Historical [`REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/REPORT.md), [`C311_Curvature_Research_FineTuned.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_FineTuned.ipynb), [`C311_Curvature_Research_v3.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_v3.ipynb), checkpoints, logs, and ISIC-2017 ZIPs are preserved **byte-for-byte unchanged** inside [`BASELINE_SHA256_MANIFEST.json`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/BASELINE_SHA256_MANIFEST.json).
> - Stages 1–6 (audit, leak-free split, preprocessing/topology selection, contour/curvature math, border/vignette handling, multi-evaluator retrospective confirmation & blinded study export) are **complete and unit-tested (`53 / 53` passing tests)**.
> - All quantitative GAN numbers below evaluate the frozen `finetuned_128_d1d67463fe` predictions (`seeds {42, 43}`) under the repaired Stage 6 engine. **Stage 7–9 multi-seed (`3–5` seeds) controlled retraining at `128×128` and `256×256` has NOT yet been executed** and awaits explicit approval.
> - **Medical diagnosis is strictly outside scope**, patient-level independence is not guaranteed without `patient_id`/`lesion_id`, `LPIPS`/`KID` are **NOT EVALUATED** offline, `Test_v2` scores represent a **retrospective cleaned confirmation analysis**, and human evaluation status is **`pending_human_annotation`**.

---

## 1. Executive Comparison: Historical `REPORT.md` (`N=600`) vs. Remediated Confirmation (`N=573`)

| Key Research Finding | Historical `REPORT.md` (`Test_v2 N=600`, `FineTuned.ipynb`) | Remediated Audit (`C311_REMEDIATION_V1`, `confirm_clean_n573`, `N=573`) |
|---|---|---|
| **Primary Endpoint (`D vs B`)** | **Failed** (`D-B sharp_px = +0.4684 px`) — `REPORT.md` pivoted post-hoc to `C` and `G/H` | **Confirmed Failure** (`+0.4909 px`, `[+0.3890, +0.5898]`, `holm_p < 1e-17`; severe `seed 42 vs 43` spread `3.4668 vs 1.1185 px`, `t-CI [-18.43, +19.42]`) |
| **Pure Curvature (`C vs B`)** | `C-B sharp_px = -0.5624 px` | **`-0.5027 px` `[-0.6089, -0.3661]`** (`holm_p < 1e-39`), `BF1@1` `0.4803 vs 0.3904`, `Dice` `0.9397 vs 0.9145`, `PSNR +0.2942 dB`, `SSIM +0.0259`, cross-seed `1.2960 vs 1.2969 px` |
| **Tip vs. Notch Asymmetry** | Not decomposed (`sharp_px` only) | **`C-B` improves convex outward tips (`-0.6608 px`, `holm_p=0.0000`) but NOT concave inward notches (`+0.0371 px`, `n=343`, `holm_p=1.0000`)** |
| **Critic Models (`G`, `H`)** | Highlighted for `-1.2153 / -0.8791 px` and high U-Net Dice | **Co-adaptation + Artificial Bright Outer Halo Confirmed:** `halo_excess_luma` `G=+1.5628`, `H=+5.2689` vs `REAL=-5.3014`; `H` lowers PSNR (`-0.0757 dB`) and SSIM (`-0.0102`); both trail `A/S/C` under independent `otsu_rem` |
| **`REAL` Detector Floor** | `0.7899` Dice (`7` failed contours, `N=600`) | `0.7849` Dice (`confirm_clean_n573`, `5` failed contours) — **`-9.81%` domain drop** from leak-free `hist_test` (`0.8830`), dropping to `0.5966` on `tiny_lesion` |
| **Dataset Hygiene & Split** | `Train2000` unstratified `1,400/300/300`; labeled `Test_v2` "Untouched" despite 2 prior smoke runs | **`49` verified duplicate clusters (`98` images; `22` touching `Test_v2`)** quarantined into group-aware [`split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv) (`1,385/297/298` + `144` `off_val_clean`) |

---

## 2. Historical Implementation Baseline & Provenance ([`BASELINE_AUDIT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/BASELINE_AUDIT.md))

- **Executed Pipeline:** `C311_Curvature_Research_FineTuned.ipynb` (`24` code cells) ran two 2-epoch smoke runs (`smoke_128_986b4c225a`, `smoke_128_061b228a67`) and `results/finetuned_128_d1d67463fe` (`5h 11m 22s` GAN training across `14` runs: `A, B, C, S, D, G, H` × `seeds [42, 43]`, `20` epochs, `batch=8`, TTUR `Adam` `lr_g=2e-4 / lr_d=1e-4`, `CosineAnnealingLR -> 2e-5`, gradient clip `5.0`, horizontal flip only). Draft `C311_Curvature_Research_v3.ipynb` had `0` executed cells, and `FineTuned.ipynb` overrode `config.yaml` (`40 ep`, `alpha=0.25, gain=4.0, lambda_geo=5.0`) with hardcoded `epochs=20, alpha=0.60, gain=6.0, lambda_geo=6.0, benchmark=True, deterministic=False`.
- **Models & Params:** Generator `UNet(width=32)` (`3,920,899` params, `GroupNorm` + bilinear up + `Tanh`); PatchGAN Discriminator (`695,649` params, `spectral_norm`); Evaluation `DETECTOR` `UNet(width=32)` (`3,920,897` params, seed `42`, best ep `20/25`, `val_dice=0.8624`); Training `CRITIC` `UNet(width=24)` (`2,206,273` params, seed `1042`, best on final ep `22/22`, `val_dice=0.8575`).
- **Missing External Artifacts:** References in `Previous_Results_Audit.md` to `research_128_94ac2eda95` / `curvature_v2_*` do not exist in the workspace and remain unverified.

---

## 3. Data Leakage, Preprocessing & Geometry Remediations (Stages 2–5)

### 3.1 Duplicate Detection & Leakage-Free Stratified Split ([`DATA_LEAKAGE_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/DATA_LEAKAGE_REPORT.md))
- Multi-signal matching across `2,750` ISIC-2017 pairs (`SHA-256` raw/RGB, `dHash`, DCT `pHash`, `thumb32`, `256×256` SSIM/ZNCC, interior non-ruler ORB RANSAC + 7 contact sheets) verified **`49` duplicate clusters (`98` images: `6` exact raw-byte duplicates with distinct GT masks `IoU 0.8117–0.9138`, `7` re-encodes, `2` shifted frames, `34` cross-res rescans)** and rejected `8,419` ruler/rim false positives.
- Historical leakage included `20` `Test_v2 <-> Train2000`, `2` `Test_v2 <-> OffVal150`, `5` internal `Test_v2`, `4` `OffVal150 <-> Train2000`, and `6` within-`Train2000` cross-split pairs. `100%` match diagnosis; `37/49` (`5/6` exact!) have jittered `age_approximate`.
- New [`split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv): **`1,385` `train` (`18.70%` melanoma) / `297` `validation` (`18.86%`) / `298` `internal_test` (`18.79%`) / `144` `off_val_clean`**, quarantining `26` overlapping `Train2000`/`OffVal150` items and creating nested `Test_v2` flags (`600 / 581 / 580 / 573`).

### 3.2 Preprocessing & Mask Topology Selection ([`topology_preservation_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/topology_preservation_report.md))
- Auditing all `2,750` native masks across `8` operators proved `Test_v2` has **`0` native multi-component masks** (`max cc_nat = 1`) and **`315` Swiss-cheese pinhole masks** (`med 365, max 5,377`). Historical `pad_nearest_128` artificially fragmented `124` `Test_v2` masks (`148` under `direct_nearest_128`), while `80 / 100` `Train2000` multi-component masks collapse at `128×128`.
- **Canonical Choice (`pad_area_t05`):** Beats alternatives on exact topology (`84.11%` at `128`, `84.36%` at `256`), lowest spurious corruption (`12.65%` / `13.02%`), highest Dice (`0.9847` / `0.9918`), and lowest ASSD (`5.060` / `2.569` native px), while rejecting `pad_topo_aware` (`-4.01%` `Test_v2` pinhole erosion). Upgrading `128 -> 256` halves ASSD and raises tip/notch retention (`70.4%/73.3% -> 88.8%/90.3%`).

### 3.3 Hierarchical Contours, Border Handling & Vignettes (Stages 4–5)
- **Stage 4 ([`CONTOUR_AND_CURVATURE_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/CONTOUR_AND_CURVATURE_REPORT.md)):** Selecting `retr_tree` (`CANONICAL_CONTOUR_METHOD`) cuts missed holes (`100% -> 0.0%`) and missed components (`93.3% -> 0.0%`) across `138` real dev masks where `marching_squares` / `sdf_hessian` miss `83.3%` of holes.
- **Stage 5 Border ([`border_handling_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_handling_report.md)):** Localized `border_buffer_px=2` flags all `318` `pad_area_128` (`315` `pad_near_128`, `267` `256`, `148` native vs `104` naive canvas-edge) border-clipped lesions and eliminates rim/padding curvature spikes (`dev N=202` worst-case `max|κ|` drops `22.8110 -> 5.5961 px^-1`, mean `1.0651 -> 0.8005 px^-1`, `0.0000` pad weight leak).
- **Stage 5 Vignettes ([`vignette_detection_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_detection_report.md)):** Fixing interior padded corner seeding raises vignette detection F1 from `0.8364 -> 1.0000` (`dev_calibration N=51`), `0.7778 -> 0.9000` (`confirm_test_holdout N=30`), and `0.8081 -> 0.9550` (`all N=86`), lifting downstream Otsu Dice by `+0.0447` overall and `+0.1009` on detected vignettes.

---

## 4. Clean Confirmation Results (`confirm_clean_n573`, `DETECTOR = UNet`)

### 4.1 Aggregate Distributions Across `N=573` Verified Images ([`confirm_summary_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_summary_all_cohorts.csv))

| Model | `sharp_px` Mean (Med, IQR) | `outward_tip_px` Mean | `inward_notch_px` Mean | `smooth_px` Mean | `assd_px` Mean (Med) | `bf1_1` Mean | `Dice` Mean (Med, IQR) | `topo_pres` | `PSNR` (dB) | `SSIM` | `halo_excess_luma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REAL` | 4.787 (2.230, 4.020) | 4.994 | 2.521 | 4.378 | 4.697 (2.318) | 0.3262 | 0.7849 (0.886, 0.216) | 0.4695 | — | — | `-5.3014` |
| `A` | 1.847 (1.627, 0.642) | 1.864 | 2.065 | 1.907 | 1.881 (1.576) | 0.3716 | 0.9121 (0.928, 0.043) | 0.6248 | 17.2846 | 0.5200 | `-4.7177` |
| `B` | 1.799 (1.434, 0.985) | 1.788 | 1.970 | 1.766 | 2.012 (1.516) | 0.3904 | 0.9145 (0.927, 0.050) | 0.6457 | 17.0954 | 0.5076 | `+0.8672` |
| **`C`** | **1.297** (0.973, 0.801) | **1.127** | **2.008** | **1.549** | **1.581** (1.048) | **0.4803** | **0.9397** (0.952, 0.025) | **0.6518** | **17.3897** | **0.5335** | **`-3.5860`** |
| `S` | 3.059 (2.734, 1.891) | 2.701 | 4.112 | 3.506 | 3.496 (3.279) | 0.0730 | 0.8453 (0.859, 0.061) | 0.5698 | 17.0757 | 0.5150 | `-2.6689` |
| `D` | 2.288 (1.686, 2.437) | 2.210 | 2.706 | 2.280 | 2.817 (1.824) | 0.4343 | 0.8935 (0.920, 0.071) | 0.5925 | 17.2575 | 0.5103 | `-1.5970` |
| `G` *(Halo)* | 0.708 (0.535, 0.382) | 0.672 | 1.059 | 0.761 | 0.823 (0.547) | 0.8516 | 0.9659 (0.981, 0.034) | 0.6248 | 17.1907 | 0.5131 | **`+1.5628`** |
| `H` *(Halo)* | 0.775 (0.534, 0.301) | 0.796 | 0.935 | 0.774 | 0.962 (0.508) | 0.8576 | 0.9644 (0.980, 0.020) | 0.6047 | 17.0197 | 0.4974 | **`+5.2689`** |

*(Full Std, Mode, Accuracy, Precision, Recall, Specificity, IoU, ROC-AUC, and PR-AUC tables are rendered directly inside [`C311_Curvature_Research_Remediation_V1.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_Remediation_V1.ipynb); `LPIPS` & `KID` remain **NOT EVALUATED**.)*

### 4.2 Paired Hypothesis Tests vs. Uniform `B` ([`confirm_paired_all_cohorts.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_paired_all_cohorts.csv))

| Contrast (`DETECTOR`) | `sharp_px Δ` [95% Boot CI] | `holm_p` | `outward_tip_px Δ` | `inward_notch_px Δ` (`holm_p`) | `Dice Δ` | `PSNR Δ` / `SSIM Δ` | 2-Seed `t` 95% CI |
|---|---|---:|---:|---|---:|---|---|
| **`C - B`** | **`-0.5027`** `[-0.6089, -0.3661]` | `0.0000` | **`-0.6608`** | **`+0.0371`** (`1.0000` ns) | `+0.0252` | **`+0.2942 / +0.0259`** | `[-4.495, +3.490]` |
| `D - B` | `+0.4909` `[+0.3890, +0.5898]` | `0.0000` | `+0.4247` | `+0.7394` (`0.0000`) | `-0.0211` | `+0.1621 / +0.0026` | `[-18.431, +19.420]` |
| `S - B` | `+1.2599` `[+1.1228, +1.3935]` | `0.0000` | `+0.9132` | `+2.1413` (`0.0000`) | `-0.0692` | `-0.0197 / +0.0074` | `[-0.363, +2.883]` |
| `G - B` | `-1.0860` `[-1.2037, -0.9553]` | `0.0000` | `-1.1090` | `-0.9060` (`0.0000`) | `+0.0514` | `+0.0953 / +0.0055` | `[-5.189, +3.015]` |
| `H - B` | `-1.0285` `[-1.1218, -0.9427]` | `0.0000` | `-0.9954` | `-1.0298` (`0.0000`) | `+0.0499` | **`-0.0757 / -0.0102`** | `[-6.603, +4.584]` |

- **Cohort Stability:** Paired verdict directions hold across `N=600 -> 581 -> 580 -> 573` and all three evaluators (`unet`, `critic`, `otsu_rem`), while `confirm_per_seed_clean.csv` exposes severe `D` seed collapse (`3.4668` vs `1.1185`) vs. `C` stability (`1.2960` vs `1.2969`).
- **Stratified Failures ([`subgroup_comparison.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/subgroup_comparison.md)):** `multi_component (n=116)` collapses to `0.000–0.013` topology preservation across all models; `holes_or_thin (n=296)` scores `0.274–0.370`; `border_clipped_nat (n=58)` reverses `C-B` (`+0.2038 px`); `full_frame (n=15)` fractures `H` (`Dice -0.1406`, `halo +11.77`); `tiny_lesion (n=6)` degrades `D` (`-0.1953` Dice).

---

## 5. Verification, Deliverables & Pending Stages

- **Automated Verification (`python -u -m unittest discover -s tests -v`):** **`53 / 53` tests pass** covering `data_audit`, `preprocessing`, `curvature`, `border_handling`, `vignette`, `metrics`, `evaluation`, `human_eval`, and `historical_immutability`.
- **Visual Inspection Contact Sheets:** [`stage3_topology_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage3_topology_comparison.png), [`stage4_curvature_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage4_curvature_comparison.png), [`stage5_vignette_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage5_vignette_comparison.png), [`stage6_detector_critic_halo.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_detector_critic_halo.png), [`stage6_subgroups_qualitative.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_subgroups_qualitative.png).
- **Pending Work (`Stages 7–9`, Awaiting Approval):** Build `src/config.py`, `src/inference.py` CLI, masked `valid_mask` training + balanced `W_B == W_C` normalization, Stage 8 MX330 smoke tests (`128×128` and `256×256`), Stage 9 multi-seed (`3–5` seeds) controlled runs for `A vs B vs C`, online `LPIPS`/`KID`, and two-annotator human study completion.
