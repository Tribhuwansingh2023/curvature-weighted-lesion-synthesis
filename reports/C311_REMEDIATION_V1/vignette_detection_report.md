# Stage 5 Phase 6 Report — Valid-Region-Aware Vignette & Border-Artifact Detection (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Module:** [`src/vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py)  
**Unit Test Suite:** [`tests/test_vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_vignette.py)  
**Visual Audit Ground Truth (`N = 86`):** [`vignette_visual_audit_sample.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_visual_audit_sample.csv) (`57` positive optical vignettes, `29` negative controls including dark border-clipped lesions, bold rulers, dead sensor lines, clean controls, and `ISIC_0000160` solid top scanner frame bar)  
**Deliverables:** [`vignette_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_manifest.csv) (`2,750` ISIC-2017 images), [`vignette_audit_evaluation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_audit_evaluation.csv), [`vignette_audit_per_image.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_audit_per_image.csv), [`vignette_cache_reconciliation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_cache_reconciliation.csv), [`stage5_vignette_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage5_vignette_comparison.png)

> **Methodology Transparency Statement:** Because pixel-level vignette ground-truth masks do not exist across all `2,750` ISIC-2017 images, detection outside the visually audited `N = 86` reference sample is explicitly reported as **heuristic**. Threshold and morphological design rules were calibrated exclusively against the non-confirmation `dev_calibration` slice (`N = 51`; `31` positive, `20` negative), while `confirm_test_holdout` (`N = 30`) and `internal_test_holdout` (`N = 5`) remained sealed until post-freeze evaluation.

---

## 1. Failure Modes of Legacy Vignette Detection

Auditing the historical border-seeded flood fill in `otsu_detector` (`C311_Curvature_Research_FineTuned.ipynb` Cell 22; `(gray <= 15) & valid`, 4-border seeded across `[0,:], [-1,:], [:,0], [:,-1]`) identified four systematic defects:

1. **Landscape Padding Blindness (Outer Canvas vs. Valid-Region Rim):** For letterboxed `3:2` and `4:3` dermoscopy images (`2,743 / 2,750` images in ISIC-2017), valid pixels start inside rows `y0` and end at `y1 - 1` (`21:107` or `16:112`). Top/bottom optical lens bezels along `y = y0` and `y = y1 - 1` never touch canvas rows `0` or `127`, while `[:, 0]` / `[:, -1]` seeding misses isolated top/bottom corner wedges (`ISIC_0012109`, `ISIC_0013529`, `ISIC_0013738`, `ISIC_0014618`, `ISIC_0014647`).
2. **Dark Border-Clipped Lesion False Positives:** Hard gray thresholding (`<= 15`) without neutral-chroma, rim-gradient, or radial-luminance-drop validation floods dark melanomas and pigmented seborrheic keratoses that contact image edges (`ISIC_0014790` flagged `2,826 px` — `100%` overlapping GT lesion; `ISIC_0015372` flagged `33 px` — `100%` overlapping GT lesion).
3. **White Scanner Frame & Metallic/Blurred Aperture Under-Detection:** `1–2 px` bright white frames around scanned slides (`ISIC_0000030/031/036/044/045`) insulate the dark circular aperture from the `valid_rim`, causing raw native rim seeding (`raw_nat_rim15`) to miss all `5` examples completely (`0 px`). Faint dark bezels attenuated above luma `15` during anti-aliased `INTER_AREA` / `LANCZOS` downsampling are also missed.
4. **Full-Canvas `valid_mask` Blur Contamination:** Computing `cv2.GaussianBlur` on padded `128×128` RGB canvases without masking zero-padded borders bleeds artificial black padding into top and bottom valid rows (`y0` and `y1 - 1`), shifting valid-rim intensities downward.

---

## 2. Remediated Detector Design ([`detect_vignette`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py#L287-L448))

Key remediated components implemented in [`src/vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py):
- **Normalized Valid-Box Gaussian Smoothing (`_valid_normalized_blur`):** Divides blurred grayscale by blurred `valid` mask inside the inferred tight `(y0, y1, x0, x1)` valid region, eliminating `0`-padding bleed along top/bottom letterbox boundaries.
- **Explicit Constant-Border Rim Erosion:** Uses `cv2.erode(np.pad(v_u8, 1, constant_values=0), ..., borderType=cv2.BORDER_CONSTANT, borderValue=0)` on the unpadded valid box so portrait and landscape `1-px` active rims are treated symmetrically.
- **Valid-Rim + 3.5% White-Frame Inset Corner Seeding:** Seeds dark candidates from `valid_rim_0` AND inward corner insets behind thin bright scanner frames, bounded on `valid_mask` working resolution (`<= 512 px` long side for native inference to avoid `227+ MiB` high-res allocation bursts).
- **Aperture & Frame Separation (`has_vignette` vs. `has_border_artifact`):** Evaluates radial illumination rise (`interior_luma > rim_luma`), neutral saturation (`HSV S`), center-brightness margin, corner-anchor geometry, and full-width flat rectangular bars (`scanner_frame_bar`, e.g., [`ISIC_0000160`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage5_vignette_comparison.png)), separating optical lens bezels (`vignette_mask`) from non-radial scanner bars (`border_artifact_mask`) while masking both out during remediated Otsu thresholding (`otsu_segment_lesion(..., use_remediated=True)`).

---

## 3. Visually Audited Reference Evaluation (`N = 86` Stratified Sample)

Results verified in [`vignette_audit_evaluation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_audit_evaluation.csv):

| Subset | Method | Target | `N` (`+ / -`) | `TP` | `FP` | `FN` | `TN` | Precision | Recall | Specificity | FPR | **F1** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev_calibration`** | `legacy_128` | `visual_is_vignette` | `51 (31 / 20)` | 23 | 1 | 8 | 19 | 0.9583 | 0.7419 | 0.9500 | 0.0500 | 0.8364 |
| `dev_calibration` | `valid_rim_128` | `visual_is_vignette` | `51 (31 / 20)` | 29 | 3 | 2 | 17 | 0.9062 | 0.9355 | 0.8500 | 0.1500 | 0.9206 |
| `dev_calibration` | `raw_native_rim15` | `visual_is_vignette` | `51 (31 / 20)` | 27 | **10** | 4 | 10 | 0.7297 | 0.8710 | 0.5000 | **0.5000** | 0.7941 |
| `dev_calibration` | **`remediated_128 / 256 / nat`** | `visual_is_vignette` | `51 (31 / 20)` | **31** | **0** | **0** | **20** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** |
| **`confirm_test_holdout`** *(Untouched)* | `legacy_128` | `visual_is_vignette` | `30 (21 / 9)` | 14 | 1 | 7 | 8 | 0.9333 | 0.6667 | 0.8889 | 0.1111 | 0.7778 |
| `confirm_test_holdout` *(Untouched)* | `valid_rim_128` | `visual_is_vignette` | `30 (21 / 9)` | 19 | 2 | 2 | 7 | 0.9048 | 0.9048 | 0.7778 | 0.2222 | 0.9048 |
| `confirm_test_holdout` *(Untouched)* | `raw_native_rim15` | `visual_is_vignette` | `30 (21 / 9)` | 19 | **6** | 2 | 3 | 0.7600 | 0.9048 | 0.3333 | **0.6667** | 0.8261 |
| `confirm_test_holdout` *(Untouched)* | **`remediated_128 / 256 / nat`** | `visual_is_vignette` | `30 (21 / 9)` | **18** | **1** | 3 | **8** | **0.9474** | **0.8571** | **0.8889** | **0.1111** | **0.9000** |
| `confirm_test_holdout` *(Untouched)* | `remediated_256 / nat_any_art` | `visual_has_dark_frame_artifact` | `30 (21 / 9)` | **19** | **1** | 2 | **8** | **0.9500** | **0.9048** | **0.8889** | **0.1111** | **0.9268** |
| `internal_test_holdout` | `legacy_128` vs **`remediated_*`** | `visual_is_vignette` | `5 (5 / 0)` | 3 -> **4** | 0 | 2 -> 1 | 0 | 1.0000 | 0.60 -> **0.80** | — | — | 0.75 -> **0.8889** |
| **`all_visual_audit_86`** | **`remediated_128 / 256 / nat`** | `visual_is_vignette` | `86 (57 / 29)` | **53** | **1** | 4 | **28** | **0.9815** | **0.9298** | **0.9655** | **0.0345** | **0.9550** |

### Audited Error Inspection (Zero Hidden Failures)
In [`vignette_audit_per_image.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_audit_per_image.csv):
- **Single False Positive (`ISIC_0014961`, `confirm_test_holdout`):** `1–2 px` black top camera sensor dead row (`rem128_px = 18`, correctly clean `False` at `256` and `native`).
- **Four Held-Out False Negatives at `128×128`:** `ISIC_0015447` (`rem128=False`, correctly `True` at `256×256` and `native`), `ISIC_0013034` (metallic gray/brown octagonal bezel), and two wide `Test_v2` dark apertures (`ISIC_0015133`, `ISIC_0015142`) that failed radial/color aperture checks under `remediated_128` despite large `legacy128` area.
- **Scanner Bar (`ISIC_0000160`, `dev_calibration`):** `has_vignette=False`, `has_border_artifact=True` (`630` bar pixels removed from Otsu ROI -> Otsu Dice improved from `0.8648` to `0.9172`).

---

## 4. Full `2,750`-Image Manifest & Downstream Otsu Impact

From [`vignette_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_manifest.csv) (`pad_area_t05`):

| Cohort (`N`) | `legacy128` (`>=50px`) | `validrim128` (`>=50px`) | `rem128` (`>=50px`) | `rem256` (`>=50px`) | `rem_nat` | `raw_nat_rim15` *(noisy)* | Otsu Legacy Dice -> Remediated Dice (`Δ`) | Otsu `Δ` on `rem128 == True` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `train2000` (`2,000`) | 380 (`63`) | 408 (`64`) | **594** (`132`) | 613 (`408`) | 635 | 678 (`581`) | `0.5487 -> 0.5929` (**`+0.0442`**) | `0.4266 -> 0.5227` (**`+0.0961`**, `n=594`) |
| `off_val150` (`150`) | 29 (`1`) | 33 (`2`) | **43** (`5`) | 49 (`33`) | 50 | 66 (`58`) | `0.5002 -> 0.5418` (**`+0.0416`**) | `0.4127 -> 0.4487` (**`+0.0359`**, `n=43`) |
| `test_v2` (`600`) | 138 (`21`) | 147 (`22`) | **183** (`38`) | 206 (`129`) | 213 | 380 (`362`) | `0.5538 -> 0.6011` (**`+0.0473`**) | `0.3717 -> 0.5035` (**`+0.1318`**, `n=183`) |
| `confirm_clean` (`573`) | 135 (`21`) | 144 (`22`) | **179** (`36`) | 201 (`126`) | 209 | 362 (`345`) | `0.5485 -> 0.5954` (**`+0.0469`**) | `0.3746 -> 0.5060` (**`+0.1314`**, `n=179`) |
| **All ISIC-2017 (`2,750`)** | **547 (`85`)** | **588 (`88`)** | **820 (`175`)** | **868 (`570`)** | **898** | **1,124 (`1,001`)** | **`0.5472 -> 0.5919` (`+0.0447`)** | **`0.4136 -> 0.5145` (`+0.1009`, `n=820`)** |

### Resolution Consistency, Lesion Overlap Reduction, & Historical Cache Reconciliation
1. **Landscape & Portrait Support:** `2,743` landscape (`legacy=544`, `vrim=585`, `rem128=817`, `rem256=865`, `rem_nat=895`), `6` portrait (`legacy=3`, `rem128=3`, `rem256=3`, `rem_nat=3`), `1` square (`0`). Across `2,750` images, `rem256` reaches **`97.3%`** native concordance (`845` both `True`, `1,829` both `False`, `53` nat-only, `23` 256-only), while `rem128` catches **`296`** real vignetted cases missed by `legacy128` and suppresses **`23`** false positives where `legacy128` flooded into dark lesions or borders (lowering mean GT-mask overlap from `0.54%` down to `0.16%`).
2. **Historical Cache Reconciliation ([`vignette_cache_reconciliation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_cache_reconciliation.csv)):** Evaluating directly on historical read-only caches (`main_128_a9081b0f`, `confirm_128_4b1fd934`) reproduces exact historical `otsu_legacy` baseline Dice (`0.554055` on `confirm_128`, matching `table_otsu_crosscheck.csv` `0.55405511...` to 6 decimal places) and lifts it to **`0.599698` (`+0.0456`)**; on `main_128_a9081b0f`, `train (1400)` moves from `282(47) -> 421(93)` (`Otsu 0.5479 -> 0.5921`), `validation (300)` `61(12) -> 91(23)` (`0.5147 -> 0.5517`), and `test (300)` `64(13) -> 85(18)` (`0.5872 -> 0.6350`). *(Minor count differences vs `vignette_manifest.csv` reflect `pad_nearest`/Pillow-`LANCZOS` vs `pad_area_t05`/OpenCV-`INTER_AREA` anti-aliasing along `15` luma boundary pixels.)*
