# Data Leakage & Duplicate Audit Report (`C311_REMEDIATION_V1`)

**Pipeline:** `src/data_audit.py`  
**Audit Date:** 2026-12-17  
**Input Archives Verified (Read-Only):** `2,750` paired images and binary masks (`2,000` `Train2000`, `150` `OffVal150`, `600` `Test_v2`, `0` corrupt files, `0` photo/mask ID mismatches) alongside official ISIC-2017 `Part3` diagnosis and demographic metadata CSVs (`age_approximate`, `sex`).

---

## 1. Multi-Signal Duplicate Detection Pipeline

Across the `3,779,875` unique image pairs in `2,750` official ISIC-2017 images, pairwise candidate screening (`SHA-256` exact bytes/decoded pixels, `dHash <= 8`, DCT `pHash <= 10`, combo `dHash <= 11 & pHash <= 16`, padded `dHash <= 6`, `thumb32 cosine >= 0.975`) yielded **`8,468` candidate pairs** across `1,480` unique images. (An initial broader sweep with `dHash <= 12` covering `31,586` candidates was also executed and confirmed zero additional matches with `orb_interior_inliers >= 10` among rejected candidates.)

Each candidate was scored and visually audited using:
1. **Cryptographic Hashes:** Raw JPEG `SHA-256` (`jpeg_sha256`), decoded pixel array `SHA-256` (`rgb_sha256`), and mask `SHA-256` (`mask_sha256`).
2. **Photometric Similarity (`256×256`):** RGB SSIM (`ssim_raw256`), global zero-mean normalized cross-correlation (`zncc_256`), central `64%×64%` ROI ZNCC (`zncc_center`), and binary mask IoU (`mask_iou_256`).
3. **Geometric RANSAC Verification (`max_side=1024` ORB, `1500` features):** Total RANSAC homography inliers (`orb_ransac_inliers`), non-ruler/non-vignette interior-oval inliers (`orb_interior_inliers` inside central `0.08<=x<=0.92, 0.08<=y<=0.72` oval with `gray > 28`), inlier purity (`orb_inlier_ratio`), warp scale/shift/rotation, and aligned overlap SSIM/ZNCC (`ssim_orb_aligned`, `zncc_orb_aligned`).
4. **Visual Contact-Sheet Review:** All `49` verified non-false-positive pairs were visually inspected across `reports/C311_REMEDIATION_V1/review_sheets/duplicate_review_sheet_01.png` through `_07.png`.

### Why Interior-ROI Filtering Was Essential
Visual inspection of initial whole-frame ORB matches revealed that shared dermoscope millimeter reticles (`mm | | | | |`) along the lower border and dark lens aperture rims generated `30–87` spurious ORB RANSAC inliers across completely unrelated `3008×2000`, `3872×2592`, and `4288×2848` lesions. Restricting geometric consensus to interior non-ruler/non-vignette keypoints plus aligned ZNCC/SSIM eliminated **`8,419` false positives** cleanly while preserving **`49 / 49` verified image-duplicate pairs** (`100%` visual precision).

---

## 2. Classification Summary & Verified Counts

| Classification | Count | Confidence & Evidence Basis | Clustered into Groups? |
|---|---:|---|---|
| `exact_duplicate` | **6** | Cryptographic raw-JPEG & decoded-pixel `SHA-256` match (`SSIM=1.0000`), all with distinct segmentation masks (`mask_iou_256` `0.8117–0.9138`) | Yes (`6` clusters) |
| `reencoded_same_image` | **7** | Same resolution (`3008×2000` or `3872×2592`), `SSIM >= 0.9625`, `ZNCC >= 0.9852`, `ORB >= 285` | Yes (`7` clusters) |
| `same_session_shifted_frame` | **2** | Internal `Test_v2` shifted dermoscope captures (`ISIC_0015945/0015946`, `ORB_int=71/91, SSIM_al=0.797, ZNCC=0.946`; `ISIC_0014574/0014575`, `dHash=3, SSIM_raw=0.852, ZNCC=0.972`) | Yes (`2` clusters) |
| `cross_resolution_rescan_or_crop` | **34** | ISIC-2016 vs ISIC-2017 multi-resolution rescans (`30` high, `4` medium/`needs_visual_review`: `0014698/0000186`, `0000416/0011292`, `0000444/0011166`, `0000451/0010216` — all visually confirmed) | Yes (`34` clusters) |
| `possible_same_lesion_diff_acq` | **0** | All ambiguous candidates (`5` flagged in `duplicate_review_required.csv`) resolved cleanly via visual + interior ORB audit | — |
| `false_positive` | **8,419** | Rejected ruler/vignette/skin-texture coincidences | No |

Total connected duplicate components: **`49` disjoint clusters (`98` images, all size `2`)**, recorded in `reports/C311_REMEDIATION_V1/duplicate_manifest.csv` and `reports/C311_REMEDIATION_V1/duplicate_clusters.csv`.

---

## 3. Metadata Audit & Patient/Lesion Independence Limitation

- **Clinical Diagnosis Concordance:** **`49 / 49` (`100.0%`)** of verified pairs have identical `Part3` diagnosis (`melanoma`, `seborrheic_keratosis`, or `nevus_or_other`).
- **Sex Metadata Concordance:** `39 / 39` known pairs agree; `10` ISIC-2016 rescans carry `"unknown"` on one member; `0` male/female contradictions exist.
- **Perturbed Approximate Age:** `age_approximate` differs on `37 / 49` verified pairs — **including `5 / 6` byte-identical exact duplicates** (e.g., `ISIC_0016018` lists `40` vs `ISIC_0012271` listing `30`; `ISIC_0012221` lists `50` vs `ISIC_0016002` listing `60`), proving that official ISIC-2017 age tags underwent anonymization jitter and cannot verify identity.
- **Explicit Limitation:** Official ISIC-2017 metadata CSVs contain only `image_id, age_approximate, sex` and lack `patient_id` or `lesion_id` (`patient_id_available=False`, `lesion_id_available=False`). Consequently, **patient-level independence is NOT claimed or guaranteed**; this remediation strictly eliminates image-level duplicates, re-encodes, shifted consecutive frames, and multi-resolution rescans.

---

## 4. Historical Leakage (`data/split.csv` + `Test_v2`)

Across the `49` verified duplicate pairs:
- **`26` cross-archive pairs** and **`32` cross-historical-split pairs**:
  - **`Test_v2 ↔ Train2000`: `20` pairs** (`12` `train`, `4` `validation`, `4` historical `test`)
  - **`Test_v2 ↔ OffVal150`: `2` pairs** (`ISIC_0012221/0016002` exact, `ISIC_0012222/0016003` re-encoded)
  - **`Test_v2 ↔ Test_v2` (internal duplicates): `5` pairs** (`0012152/0015979`, `0012216/0016001`, `0015986/0015987`, `0014574/0014575`, `0015945/0015946`)
  - **`OffVal150 ↔ Train2000`: `4` pairs** (`0012127/0012970`, `0015313/0000215`, `0014946/0000157` in `train`; `0015124/0000171` in `validation`)
  - **Within-`Train2000` cross-split leaks: `6` pairs** (`4` `test↔train`: `0000204/0014748`, `0000206/0014739`, `0000222/0014846`, `0000225/0014778`; `2` `train↔validation`: `0000165/0014788`, `0000229/0014771`)
  - **Same-split intra-archive duplicates: `12` pairs** (`11` `train↔train`, `1` `test↔test`: `0012290/0013594`)

### Reconciliation with Historical `Test_v2` Candidate Cohorts (`N=581` / `N=580` vs. Verified `N=573`)
All `19` (`+1` `ISIC_0014575`) candidates cited in prior audits are confirmed (`0` false alarms), **plus `7` newly discovered `Test_v2` overlaps** bringing the deduplicated confirmation cohort to **`N=573`**:
- **Six newly verified `Test_v2 ↔ Train2000` cross-resolution rescans:** `ISIC_0014949` (↔ `0000226`), `ISIC_0014957` (↔ `0000196`), `ISIC_0014973` (↔ `0000217`), `ISIC_0015202` (↔ `0000220`), `ISIC_0015241` (↔ `0000218`), `ISIC_0015395` (↔ `0000182`).
- **One newly verified internal `Test_v2` same-session shifted pair:** `ISIC_0015946` (secondary of `ISIC_0015945/0015946`).

`data/C311_REMEDIATION_V1/test_v2_manifest.csv` preserves boolean flags for all four confirmation cohorts side by side:
1. `in_confirm_n600` (`N=600` — full original `Test_v2`)
2. `in_confirm_hist_n581` (`N=581` — excludes the 19 historical candidates)
3. `in_confirm_hist_n580` (`N=580` — excludes the 19 + `ISIC_0014575`)
4. `in_confirm_clean` (`N=573` — excludes all `22` cross-split overlap items + `5` secondary internal `Test_v2` duplicates)

*(Because prior `smoke_128_*` and `finetuned_128_d1d67463fe` pipelines already evaluated `Test_v2`, all `Test_v2` confirmation metrics remain a retrospective cleaned confirmation analysis rather than an untouched prospective external test set.)*

---

## 5. New Group-Aware Stratified Split (`data/C311_REMEDIATION_V1/split_v2.csv`)

Generated strictly from original archives (leaving `data/split.csv` untouched) using fixed seed `20261217`, keeping every duplicate cluster atomic and quarantining all `Train2000`/`OffVal150` items that belong to clusters touching `Test_v2`:

| `split_v2` Assignment | Total Images | `melanoma` | `seborrheic_keratosis` | `nevus_or_other` | Cluster Overlap Across Active Splits |
|---|---:|---:|---:|---:|---|
| `train` (Dev ~70%) | **1,385** | `259` (`18.70%`) | `178` (`12.85%`) | `948` (`68.45%`) | `0` |
| `validation` (Dev ~15%) | **297** | `56` (`18.86%`) | `38` (`12.79%`) | `203` (`68.35%`) | `0` |
| `internal_test` (Dev ~15%) | **298** | `56` (`18.79%`) | `38` (`12.75%`) | `204` (`68.46%`) | `0` |
| `off_val_clean` | **144** | — | — | — | `0` |
| `excluded_confirm_overlap` (`Train2000` touching `Test_v2`) | **20** | — | — | — | Quarantined from Dev |
| `excluded_offval_overlap` (`OffVal150` touching Dev/`Test_v2`) | **6** | — | — | — | Quarantined from Dev/`off_val` |
| `confirm_all` (`Test_v2`) | **600** | — | — | — | `0` (`N=573` deduplicated subset) |
