# Dataset Audit & Leakage Protocol (`C311_REMEDIATION_V1`)

**Project:** `C311_RESEARCH_V3` — *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Scope:** Independent cryptographic, perceptual, geometric, metadata, vignette, border-clipping, and blur audit of all **`2,750` ISIC-2017 Challenge Task 1** image–mask pairs read directly from untouched official ZIP archives.  
**Audit Modules:** [`src/data_audit.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/data_audit.py), [`src/vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py), [`src/border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py)  
**Primary Reports & Artifacts:** [`DATA_LEAKAGE_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/DATA_LEAKAGE_REPORT.md), [`duplicate_clusters.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/duplicate_clusters.csv), [`duplicate_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/duplicate_manifest.csv), [`split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv), [`test_v2_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/test_v2_manifest.csv), [`vignette_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_manifest.csv), [`border_clipped_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_clipped_manifest.csv)

---

## 1. Official Source Inventory & Integrity

| Archive Split | Verified Pairs | Binary Masks (`{0,255}`) | Native Multi-Component (`cc_nat > 1`) | Native Holed Masks (`holes_nat > 0`) | Native Border-Clipped (`bc_nat`) | Remediated Vignette (`rem128_has`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Train2000` | 2,000 | 100% | 100 (`max 971`) | 4 (`max 1`) | 75 | — *(see `all_2750`: 820)* |
| `OffVal150` | 150 | 100% | 2 (`max 2`) | 4 (`max 261`) | 13 | — |
| `Test_v2` | 600 | 100% | **0** (`max 1`) | **315** (`med 365, max 5,377`) | 60 | 183 (`179` in clean `N=573`) |
| **Total** | **2,750** | **100%** | **102** | **323** | **148** | **820 (`29.82%`)** |

Zero corrupt ZIP entries and zero photo–mask dimension mismatches exist across the `2,750` pairs.

---

## 2. Duplicate & Cross-Split Leakage Audit

Multi-signal screening across `3,779,875` image pairs (`SHA-256` raw & decoded RGB, `dHash <= 8`, DCT `pHash <= 10`, padded `dHash <= 6`, `thumb32 >= 0.975`, `256×256` SSIM/ZNCC, and interior non-ruler/non-vignette ORB RANSAC with visual contact-sheet audit across [`duplicate_review_sheet_01.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/duplicate_review_sheet_01.png)–`07.png`) resolved `8,468` candidate pairs into:

- **`6` exact duplicates** (`SHA-256` raw-JPEG & RGB `SSIM=1.0000`, yet **all 6 carry distinct manual segmentation masks**, `mask_iou_256` `0.8117–0.9138`).
- **`7` re-encoded same images** (`SSIM >= 0.9625, ZNCC >= 0.9852, ORB >= 285`).
- **`2` same-session shifted frames** inside `Test_v2` (`ISIC_0015945/0015946` and `ISIC_0014574/0014575`).
- **`34` cross-resolution rescans/crops** (ISIC-2016 vs. ISIC-2017 re-ingestions).
- **`8,419` false positives** eliminated by excluding shared lower-border dermoscope millimeter reticles and dark aperture borders.

**Total confirmed duplicate graph:** **`49` disjoint clusters (`98` images, all size 2)**, including **`20` `Test_v2 ↔ Train2000` leaks**, **`2` `Test_v2 ↔ OffVal150` exact/re-encoded leaks**, **`5` internal `Test_v2` duplicate pairs**, **`4` `OffVal150 ↔ Train2000` pairs**, and **`6` cross-split leaks inside historical [`data/split.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/split.csv)**.

### Metadata Limitation & Patient/Lesion Independence
- **`49 / 49` (`100%`)** duplicate pairs share exact `Part3` clinical diagnosis (`melanoma`, `seborrheic_keratosis`, `nevus_or_other`), whereas `age_approximate` differs on `37 / 49` pairs—including `5 / 6` byte-identical exact duplicates—due to ISIC-2017 anonymization jitter.
- Official ISIC-2017 metadata contains **`image_id`, `age_approximate`, and `sex` only** (`patient_id_available=False`, `lesion_id_available=False`). **Patient-level independence is NOT claimed or guaranteed**; `C311_REMEDIATION_V1` enforces image/acquisition cluster isolation only.

---

## 3. Group-Aware Stratified Split (`split_v2.csv`) & Confirmation Tiers (`test_v2_manifest.csv`)

Historical [`data/split.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/split.csv) remains untouched. [`data/C311_REMEDIATION_V1/split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv) was built deterministically (seed `20261217`) keeping every duplicate cluster atomic and quarantining cross-archive leaks:

| `split_v2` Partition | Total | `melanoma` | `seborrheic_keratosis` | `nevus_or_other` | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | **1,385** | 259 (`18.70%`) | 178 (`12.85%`) | 948 (`68.45%`) | Cluster-atomic stratified dev (~70%) |
| `validation` | **297** | 56 (`18.86%`) | 38 (`12.79%`) | 203 (`68.35%`) | Cluster-atomic stratified dev (~15%) |
| `internal_test` | **298** | 56 (`18.79%`) | 38 (`12.75%`) | 204 (`68.46%`) | Held-out Stage 9 internal test (~15%) |
| `off_val_clean` | **144** | — | — | — | Clean external validation (`OffVal150` minus `6` leaks) |
| `excluded_confirm_overlap` | **20** | — | — | — | `Train2000` images in clusters touching `Test_v2` |
| `excluded_offval_overlap` | **6** | — | — | — | `OffVal150` images touching Dev or `Test_v2` |
| `confirm_all` (`Test_v2`) | **600** | — | — | — | Full `Test_v2` (`573` clean deduplicated subset) |

Four nested confirmation cohort flags are tracked in [`test_v2_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/test_v2_manifest.csv): `confirm_n600` (`600`), `confirm_hist_n581` (`581`), `confirm_hist_n580` (`580`), and **`confirm_clean_n573` (`573`)**.

---

## 4. Vignette, Border-Clipping & Native Blur Diagnostics

- **Vignette Flood-Fill Remediation ([`vignette_detection_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_detection_report.md)):** Historical border flood-fill missed interior padded corners on landscape images (`71` raw vs. `64` cached). Using valid-box boundary seeding (`dev_calibration N=51`: F1 `0.8364 -> 1.0000`; held-out `confirm_test_holdout N=30`: F1 `0.7778 -> 0.9000`) flags `820 / 2,750` (`29.82%`) images at `128×128`, `868` at `256×256`, and `898` native, improving Otsu Dice by `+0.0447` overall and `+0.1009` inside detected vignettes.
- **Border-Clipped Lesions ([`border_handling_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_handling_report.md)):** Historical canvas-edge checks flagged only `104` `Test_v2` images, whereas valid-region checks detect `315` (`pad_nearest_128`), `318` (`pad_area_t05_128`), `267` (`256×256`), and `148` native (`60` in `Test_v2`).
- **Native Blur Tracking:** Native Laplacian variance (`lap_native <= 7.0254`, bottom 5%, `n=30` in `Test_v2`) is tracked separately from `128×128` valid-box Laplacian variance (`lap_valid128_crop <= 77.7968`); resized blur variance is never used to claim native focus sharpness.
