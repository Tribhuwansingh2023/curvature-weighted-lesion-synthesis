# Evaluation Protocol (`C311_REMEDIATION_V1`)

**Evaluation Modules:** [`src/metrics.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/metrics.py) (`6` unit tests), [`src/evaluation.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/evaluation.py) (`4` unit tests), [`src/human_eval.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/human_eval.py) (`2` unit tests)  
**Stage 6 Reports:** [`detector_critic_bias_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/detector_critic_bias_report.md), [`CLEAN_CONFIRMATION_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/CLEAN_CONFIRMATION_REPORT.md), [`subgroup_comparison.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/subgroup_comparison.md)

---

## 1. Metric Suite & Explicit Limitations

### A. Image & Perceptual Quality (Restricted Strictly to `valid_mask`)
- **`MAE`, `MSE`, `PSNR`, `SSIM`:** Computed strictly on unpadded `valid_mask` pixels (`compute_valid_image_quality`). Note: pixelwise `MAE`/`MSE` and `SSIM` reward slightly blurred averages and can penalize crisp realistic skin texture (`texture variance` vs. blurry `smooth`).
- **`halo_excess_luma` & Radial Luminance Profile (`r = -6..+8 px`):** `mean(Luma[0 <= d_out <= 3]) - mean(Luma[d_out > 6])` inside `valid_mask`. Physical dermoscopic images darken monotonically approaching the lesion border (`REAL = -5.3014`); positive `halo_excess_luma` detects artificial perilesional brightening halos (`G = +1.5628`, `H = +5.2689`).
- **`LPIPS` & `KID`:** Checked programmatically via `check_perceptual_metrics_availability()`. Because `lpips` is not installed offline and InceptionV3 TorchHub weights are absent locally, both are explicitly marked **`NOT EVALUATED`** (never fabricated or estimated).

### B. Boundary Geometry (`RETR_TREE` + Localized `valid_box` Buffer)
- Extracted via `extract_border_aware_contours(..., method="retr_tree", intersection_mode="localized", border_buffer_px=1)`:
  - `sharp_px`, `outward_tip_px` ($\kappa \ge 0.145\text{ px}^{-1}$), `inward_notch_px` ($\kappa \le -0.145\text{ px}^{-1}$), `smooth_px`, `smooth_reverse_px`.
  - `assd_px`, `hd95_px`, `hd_px`, `boundary_disp_mean_px`, `boundary_disp_median_px`, `bf1_1`, `bf1_2`, `bf1_3` (`1, 2, 3 px` tolerances), `curv_err`, `signed_curv_err`, `curv_w1_dist` (Wasserstein-1 distance over aligned contour $|\kappa|$ histograms), and binary `topology_preserved` (`(pred_cc == gt_cc) & (pred_holes == gt_holes) & (pred_euler == gt_euler)`).

### C. Segmentation / Detector Metrics (`DETECTOR UNet`, `CRITIC UNet`, `otsu_rem`, `otsu_legacy`)
- Evaluated strictly on `valid_mask`: `Dice`, `IoU`, `Precision`, `Recall`, `Specificity`, `F1`, `Accuracy`, `TP/FP/FN/TN`, tie-aware Mann–Whitney `ROC-AUC`, and exact step-function `PR-AUC` (`accuracy`/`ROC-AUC`/`PR-AUC` for continuous U-Net probability maps; deterministic binary `Otsu` baseline excludes ROC/PR ranking where not meaningful).
- **Mandatory Detector Independence Disclosure:** `DETECTOR` (`UNet` width `32`) and `CRITIC` (`UNet` width `24`) share architecture and `hist_train` (`N=1,400`), exhibiting a `REAL` `confirm_clean_n573` ceiling of `0.7849` Dice (`DETECTOR`) / `0.7620` (`CRITIC`) vs. `0.8830` on `hist_test`. Consequently, every detector-derived boundary metric is co-reported with non-learned `otsu_rem` and radial border luminance.

---

## 2. Confirmation Cohorts & Excluded Images (`Test_v2`)

Every evaluation preserves historical `N=600` alongside three cleaned confirmation subsets in [`test_v2_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/test_v2_manifest.csv):
1. **`confirm_n600` (`N=600`):** Original `Test_v2`.
2. **`confirm_hist_n581` (`N=581`):** Excludes `19` historical candidates.
3. **`confirm_hist_n580` (`N=580`):** Excludes the `19` + secondary shifted frame `ISIC_0014575`.
4. **`confirm_clean_n573` (`N=573`, Primary Audited Cohort):** Further excludes `6` newly verified Stage 2 cross-split rescans (`ISIC_0014949, 0014957, 0014973, 0015202, 0015241, 0015395`) and `1` internal `Test_v2` shifted pair secondary (`ISIC_0015946`).

---

## 3. Stratified Subgroup Reporting Rules (`10` Overlapping Strata)

Subgroups are explicitly **non-mutually-exclusive** unless defined as complement (`clean_core`):
`all_cohort (573)`, `clean_core (133)`, `border_clipped (111)`, `border_clipped_nat (58)`, `tiny_lesion (6, <1% valid)`, `full_frame (15, >80% valid)`, `vignetted (179)`, `blurry (30, bottom 5% native laplacian)`, `multi_component (116, cache128 cc>1)`, and `holes_or_thin (296)`. Poor-performing strata are reported in full without masking.

---

## 4. Statistical Aggregation & Paired Inference Rules

- **Experimental Unit = Image:** Paired models share identical conditioning masks; matched seeds (`{42, 43}`) are averaged per image prior to `5,000`-draw bootstrap 95% CIs (`lower95, upper95`), two-sided Wilcoxon signed-rank tests (`wilcoxon_p`), paired Cohen's $d_z$, rank-biserial correlation, and Holm–Bonferroni multiple-comparison adjustment (`holm_p`). Seed-level variation (`seed_delta_sd`, `seed_t_ci95_lo..hi`) is reported separately (`n=2` yields `df=1`, `t=12.706`, flagging under-powered seed replication until `3–5` seeds in Stage 9).
- **Distribution Summary:** Every metric reports **Mean, SD, Median, IQR (`q75 - q25`), KDE Mode, and 95% Boot CI**.

---

## 5. Blinded Two-Annotator Human Study (`reports/C311_REMEDIATION_V1/blinded_human_study/`)

- **Setup:** `16` verified `confirm_clean_n573` lesions stratified across challenge types × `4` models (`B, C, D, H`, seed `42`) = **`64` shuffled PNGs**, `4×` (`512×512`) fixed display, sealed mapping key in `sealed/key_do_not_open.csv`, polygon/hole/open-curve/tip-notch tracing via `python -m src.human_eval annotate`, non-diagnostic criteria only ([`ANNOTATOR_INSTRUCTIONS.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/blinded_human_study/ANNOTATOR_INSTRUCTIONS.md)).
- **Status:** **`pending_human_annotation`** (analyzer computes inter-annotator boundary F1, ASSD, tip/notch agreement, and Cohen/Fleiss κ only when two completed annotator directories exist).
