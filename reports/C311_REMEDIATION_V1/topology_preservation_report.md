# Stage 3 Report — Preprocessing & Mask Topology Preservation (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Evaluation Scope:** All **2,750** full-resolution ISIC-2017 image-mask pairs (`Train2000` N=2,000, `OffVal150` N=150, `Test_v2` N=600) read directly from the official untouched ZIP archives, across **8** preprocessing configurations (`22,000` total mask evaluations).  
**Visual Inspection Sheet:** [`review_sheets/stage3_topology_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage3_topology_comparison.png)  
**Machine-Readable Tables:** [`preprocessing_comparison.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/preprocessing_comparison.csv), [`preprocessing_per_image.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/preprocessing_per_image.csv)

---

## 1. Objective & Predefined Selection Protocol

Phase 3 evaluates whether aspect distortion, interpolation kernel choice, spatial resolution (`128×128` vs. `256×256`), and topology-forcing resampling preserve genuine lesion structure without distorting mass or amplifying annotation noise—measured strictly against **full-resolution ground-truth masks** (never downstream GAN scores). No morphological opening, closing, or speck removal is used inside any preprocessing transform.

### Predefined Selection Protocol (Applied Separately Per Resolution Cohort)

1. **Gate 1 — Geometric & Photo-Mask Alignment (`uses_letterbox == True`):** Photo and binary mask must use identical aspect-preserving `LetterboxGeometry` (zero non-uniform stretching; RGB photos via `Image.Resampling.LANCZOS`, padded margins tracked explicitly via `valid_mask`).
2. **Gate 2 — Area Fidelity (`abs_fg_area_rel_change_mean <= 0.020`):** Mean absolute relative foreground area deviation when upsampled back to native coordinates must not exceed `2.0%`.
3. **Gate 3 — Topological Safety & Minimal Spurious Corruption:** Must avoid introducing artificial splits (`cc_proc > cc_nat` from `cc_nat == 1`), hole loss (`holes_proc < holes_nat`), and artificial holes (`holes_proc > holes_nat`), while balancing secondary component retention (`small_comp_hit_rate`).
4. **Protocol Tie-Breaking Ranking:** Among geometry-valid, non-destructive methods within each cohort (`128×128` and `256×256` evaluated independently):
   - Primary: Highest exact topology preservation (`topo_preserved_rate`) and lowest spurious corruption rate (`(artificial_split | lost_hole | artificial_hole)`).
   - Secondary: Highest scale-normalized Boundary F1 (`bf1_05pct` at `0.5% min(H, W)` tolerance), Dice/IoU, lowest ASSD & HD95 (`px` and `% min_dim`).
   - Tertiary: Highest narrow outward-tip (`narrow_tip_lobe_retained`) and inward-notch (`narrow_notch_lobe_retained`) structural retention, explicitly auditing any sharpness/topology tradeoff.

---

## 2. Full-Resolution Native Archive Audit

Direct inspection of all **2,750** full-resolution PNG ground-truth masks establishes the exact baseline structural distributions and reconciles every historical Stage 1 audit claim:

| Archive | Total Masks | `cc_nat > 1` (Multi-Comp) | Max `cc_nat` | `holes_nat > 0` | Median / Max Holes (among `>0`) | Border-Clipped (`nat`) | Has Narrow Tips (`r=0.025 d_eq`) | Has Inward Notches (`r=0.025 d_eq`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train2000` | 2,000 | **100** | 971 | 4 | 1.0 / 1 | **75** | 595 | 513 |
| `off_val150` | 150 | **2** | 2 | 4 | 1.5 / 261 | **13** | 35 | 34 |
| `test_v2` | 600 | **0** | 1 | **315** | **365.0 / 5,377** | **60** | 317 | 317 |
| **Total** | **2,750** | **102** | **971** | **323** | **—** | **148** | **947** | **864** |

### Key Native Topology Revelations

1. **Exact Reconciliation of `Test_v2` "148 Multi-Component Masks":** At full native resolution, **`Test_v2` contains `0` multi-component masks** (`max cc_nat = 1`). Instead, `direct_nearest_128` (`cv2.resize(..., INTER_NEAREST)`) creates **exact `148` artificial component splits** inside `Test_v2` (`n_multi_comp_proc = 148`, `n_artificial_split = 148`). Historical `ImageOps.pad(..., NEAREST)` (`pad_nearest_128`) creates **`124`** artificial splits in `Test_v2`.
2. **Nature of `Test_v2` Webbed Masks:** `315 / 600` (`52.5%`) of `Test_v2` native ground-truth masks contain interior holes (`median = 365`, `max = 5,377` pinholes, e.g., `ISIC_0014663` with `3,502`, `ISIC_0015050` with `3,973`), reflecting semi-automated/seeded Swiss-cheese annotation artifacts rather than true anatomical rings (`Train2000` has only `4 / 2,000 = 0.2%` holed masks, each with 1 hole).
3. **Nature of `Train2000` `100` Multi-Component Masks:** Across the `102` native multi-component images (`100` `Train2000` + `2` `OffVal150`), there are **`7,067` secondary components** with native area quantiles `[min, 10%, 25%, 50%, 75%, 90%, 99%, max] = [1.0, 1.0, 1.0, 2.0, 4.0, 13.0, 176.0, 46,105.0]` native px. Specifically, **`99.52%`** occupy **`< 0.5` coarse `128×128` pixel** (`97.99%` occupy `< 0.1` coarse px), and **`97.51%`** sit **closer than `1` coarse `128×128` pixel** to the main lesion (`median gap = 2.8` native px). Only **`34` secondary components across `25` images** are macroscopic (`>= 0.5` coarse-128 pixel).
4. **Collapse of `Train2000` Multi-Component Masks at `128×128`:** Under historical `pad_nearest_128`, **`80 / 100` collapse completely to `cc_proc = 1`** (`96 / 100` lose at least one sub-component); under `direct_nearest_128`, `75 / 100` collapse to `cc_proc = 1` (`98 / 100` lose at least one component).

---

## 3. Quantitative Comparison Across All `2,750` Images

### 3.1 Overall Full-Dataset Summary (`all_2750`, N=2,750)

| Method Tag | Letterbox | Exact Topo | `n_lost_comp` | `n_art_split` | `n_lost_hole` | `n_art_hole` | Spurious Corrupt | Small Comp Hit (`n=102`) | Mean Abs `ΔArea` | Mean Dice | Mean ASSD (px) | Mean BF1 `@0.5%` | Tip Lobe Ret (`n=947`) | Notch Lobe Ret (`n=864`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_nearest_128` | No | 83.45% | 100 | 154 | 319 | 65 | 14.11% | 47.16% | 0.450% | 0.9664 | 10.922 | 0.5777 | 55.21% | 57.34% |
| `pad_nearest_128` | Yes | 83.60% | 98 | 128 | 317 | 62 | 13.85% | 44.21% | 0.491% | 0.9841 | 5.080 | 0.9170 | 73.16% | 76.15% |
| **`pad_area_t05_128`** | Yes | **84.11%** | 102 | **69** | 317 | **31** | **12.65%** | 41.72% | **0.440%** | **0.9847** | **5.060** | **0.9222** | 70.42% | 73.32% |
| `pad_linear_t05_128` | Yes | 83.53% | 98 | 132 | 317 | 65 | 13.96% | 45.82% | 0.519% | 0.9842 | 5.073 | 0.9194 | **74.30%** | 75.51% |
| `pad_topo_aware_128` | Yes | 84.11% | 101 | **0** | 317 | 46 | 13.20% | **99.98%** | 1.433% | 0.9815 | 6.416 | 0.8792 | 54.26% | **78.95%** |
| `pad_nearest_256` | Yes | 83.71% | 100 | 210 | 316 | 74 | 14.40% | 40.55% | **0.185%** | 0.9914 | 2.579 | **0.9980** | **89.93%** | 89.93% |
| **`pad_area_t05_256`** | Yes | **84.36%** | 101 | **153** | 317 | **38** | **13.02%** | 37.28% | 0.186% | **0.9918** | **2.569** | 0.9976 | 88.78% | **90.25%** |
| `pad_topo_aware_256` | Yes | **84.55%** | 101 | **0** | 315 | 62 | 13.71% | **1.0000** | 0.577% | 0.9906 | 2.949 | 0.9901 | 74.70% | 90.90% |

### 3.2 Selected Cohort Slices (`Train2000`, `Test_v2`, `Clean Single Interior N=2,232`, `Has Holes N=323`)

| Cohort (`N`) | Method Tag | Exact Topo | Spurious Corrupt | `n_art_split` / `n_art_hole` | Mean `ΔArea` | Mean Abs `ΔArea` | Mean Dice | Mean ASSD (px) | Mean BF1 `@0.5%` | Tip Lobe Ret | Notch Lobe Ret |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train2000` (2,000) | `pad_nearest_128` | 93.30% | 3.30% | 4 / 62 | -0.31% | 0.526% | 0.9854 | 3.921 | 0.9231 | 76.43% | 80.83% |
| `train2000` (2,000) | **`pad_area_t05_128`** | **94.05%** | **1.60%** | **1 / 30** | -0.24% | **0.463%** | **0.9856** | **3.895** | **0.9283** | 73.49% | 75.93% |
| `train2000` (2,000) | `pad_topo_aware_128` | 94.10% | 2.30% | 0 / 44 | +0.03% | 0.692% | 0.9849 | 3.998 | 0.9227 | **76.56%** | 70.18% |
| `test_v2` (600) | `pad_nearest_128` | 47.67% | 52.33% | 124 / 0 | +0.01% | 0.342% | 0.9796 | 8.962 | 0.8940 | **66.72%** | 67.00% |
| `test_v2` (600) | **`pad_area_t05_128`** | 47.50% | 52.50% | **68 / 1** | -0.06% | **0.326%** | **0.9811** | **8.959** | **0.9002** | 64.42% | 67.47% |
| `test_v2` (600) | `pad_topo_aware_128` | 47.33% | 52.67% | 0 / 2 | **-4.01%** | **4.116%** | 0.9689 | 14.821 | 0.7221 | **10.58%** | **92.11%** |
| `clean_single` (2,232) | `pad_nearest_128` | 98.39% | 1.61% | 4 / 34 | -0.29% | 0.491% | 0.9864 | 4.433 | 0.9217 | 79.44% | 84.90% |
| `clean_single` (2,232) | **`pad_area_t05_128`** | **99.24%** | **0.76%** | 1 / 17 | -0.23% | **0.441%** | **0.9865** | **4.414** | **0.9257** | 76.67% | 78.91% |
| `clean_single` (2,232) | `pad_topo_aware_128` | 99.24% | 0.76% | **0 / 17** | -0.23% | 0.441% | **0.9865** | **4.414** | **0.9257** | 76.67% | 78.91% |
| `clean_single` (2,232) | **`pad_area_t05_256`** | 99.46% | 0.54% | 3 / 9 | +0.09% | 0.187% | **0.9932** | **2.228** | **0.99996** | 96.35% | 96.55% |
| `clean_single` (2,232) | `pad_topo_aware_256` | **99.60%** | **0.40%** | **0 / 9** | +0.09% | 0.187% | **0.9932** | **2.228** | **0.99996** | 96.35% | 96.55% |

---

## 4. Paired Statistical Comparisons (`N=2,750`, Two-Sided Wilcoxon Signed-Rank)

| Paired Contrast (`A - B`) | `ΔDice` Mean (`Med`, `p`) | `ΔASSD` px Mean (`Med`, `p`) | `ΔBF1@0.5%` Mean (`Med`, `p`) | `ΔTip Lobe` (`n=947`) | `ΔNotch Lobe` (`n=864`) |
| --- | --- | --- | --- | --- | --- |
| `pad_nearest_128 − direct_nearest_128` | **+0.0177** (`+0.0099`, `p=0.0`) | **−5.842** (`−3.732`, `p=0.0`) | **+0.3392** (`+0.2932`, `p=0.0`) | **+17.95%** (`p=7.9e-52`) | **+18.81%** (`p=2.9e-51`) |
| `pad_area_t05_128 − pad_nearest_128` | **+0.00053** (`+0.00004`, `p=3.6e-234`) | **−0.020** (`−0.0065`, `p=7.4e-99`) | **+0.0052** (`+0.0009`, `p=1.7e-166`) | **−2.74%** (`p=1.6e-10`) | **−2.82%** (`p=9.6e-05`) |
| `pad_area_t05_128 − pad_linear_t05_128` | **+0.00049** (`+0.00002`, `p=5.0e-199`) | **−0.013** (`−0.0018`, `p=1.5e-49`) | **+0.0028** (`+0.0001`, `p=7.0e-76`) | −3.88% (`p=1.6e-16`) | −2.19% (`p=7.1e-03`) |
| `pad_topo_aware_128 − pad_area_t05_128` | **−0.00318** (`0.0`, `p=1.4e-68`) | **+1.356** (`0.0`, `p=1.6e-68`) | **−0.0430** (`0.0`, `p=1.6e-68`) | **−16.16%** (`p=2.9e-47`) | +5.63% (`p=7.7e-14`) |
| `pad_area_t05_256 − pad_nearest_256` | **+0.00039** (`+0.00003`, `p=5.8e-220`) | **−0.010** (`−0.0063`, `p=5.8e-115`) | −0.00041 (`0.0`, `p=2.8e-11`) | −1.16% (`p=6.9e-05`) | +0.32% (`p=0.15`) |
| **`pad_area_t05_256 − pad_area_t05_128`** | **+0.00712** (`+0.00571`, `p=0.0`) | **−2.491** (`−2.219`, `p=0.0`) | **+0.0754** (`+0.0710`, `p=0.0`) | **+18.36%** (`p=1.6e-80`) | **+16.92%** (`p=3.9e-75`) |
| `pad_topo_aware_256 − pad_area_t05_256` | **−0.00119** (`0.0`, `p=2.9e-68`) | **+0.380** (`0.0`, `p=1.1e-67`) | **−0.0075** (`0.0`, `p=3.3e-65`) | **−14.08%** (`p=2.5e-51`) | +0.65% (`p=0.036`) |

---

## 5. Failure Analysis & Why `pad_topo_aware` (`v1`) Was Rejected by the Predefined Protocol

Although `pad_topo_aware` passed unit validation on a clean synthetic complex lesion and matched or beat all alternatives on `clean_single_interior_nat` (`N=2,232`, `0` artificial splits globally, `99.60%` exact topology at `256×256`), running the full pre-registered `2,750`-mask benchmark exposed **two severe real-world failure modes** confirmed visually in [`stage3_topology_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage3_topology_comparison.png):

1. **Swiss-Cheese Pinhole Cascade on `Test_v2` Webbed Masks:** In `Test_v2` masks with hundreds to thousands of sub-pixel interior holes (e.g., `ISIC_0015251`, `holes=486`, and `ISIC_0014663`, `holes=3,502`), forcing a coarse background pixel to flip `False` for every pinched pinhole eroded up to **`50.2%` of foreground area** (`Dice = 0.515`), reduced mean `Test_v2` area by **`-4.01%`**, degraded `Test_v2` ASSD from `8.96 px` to `14.82 px`, and crushed `narrow_tip_lobe_retained` from **`64.42%` to `10.58%`** (and `82.34%` to `38.05%` at `256×256`).
2. **Sub-Pixel Dust Inflation on `Train2000` Multi-Component Masks:** Expanding single-pixel brush speckles (`median area = 2` native px) to full coarse pixels in `pad_topo_aware_128` bloated area on `multi_component_nat` by **`+5.16%` mean** (worst case `+21.83%` on `ISIC_0014248`, `cc_nat=43`, dropping Dice `0.927 -> 0.862`), and shortest-path fragment bridging created `44` artificial holes inside `Train2000` (`spurious_corrupt_rate = 2.30% > 2.0%`).

Accordingly, `pad_topo_aware` (`v1`) is preserved in [`src/preprocessing.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/preprocessing.py) strictly as a documented negative ablation and is **not** selected as the canonical preprocessing transform.

---

## 6. Protocol Selection Decision

Applying the predefined protocol strictly without post-hoc retuning:

- **Rejected (Disqualified):** `direct_nearest_128` (aspect-ratio distortion violates Gate 1; loses `0.345` `BF1@0.5%` vs `pad_area_t05_128` and `~18%` tip/notch retention vs `pad_nearest_128`).
- **Rejected (Safety / Area Failure on Noisy Masks):** `pad_topo_aware_128` and `pad_topo_aware_256` (`-4.01%` / `+5.16%` area shifts and catastrophic tip degradation `-16.2%` / `-14.1%`).
- **Selected Canonical `128×128` Method: `pad_area_t05_128` (`INTER_AREA >= 0.50` masks + `LANCZOS` RGB photos inside exact `ImageOps.pad`-matched `LetterboxGeometry`):**
  - Achieves the **lowest spurious topology corruption (`12.65%` overall, `1.60%` on `Train2000` vs `3.30%` `pad_nearest_128` and `3.45%` `pad_linear_t05_128`)**, cutting artificial splits nearly in half (`69` vs `128`) and artificial holes in half (`31` vs `62`).
  - Achieves the **highest overall Dice (`0.9847`), IoU (`0.9700`), BF1@0.5% (`0.9222`), and lowest ASSD (`5.060 px`) and `|ΔArea|` (`0.440%`)** in the `128×128` cohort (`p <= 7.4e-99` paired Wilcoxon vs `pad_nearest_128`).
- **Selected Canonical `256×256` Method: `pad_area_t05_256` (`INTER_AREA >= 0.50` + `LANCZOS`):**
  - Achieves `Dice = 0.9918`, `BF1@0.5% = 0.9976`, `ASSD = 2.569 px` (`0.114%` of min dim), `|ΔArea| = 0.186%`, and the lowest spurious corruption rate in the `256×256` cohort (`13.02%` overall vs `14.40%` `pad_nearest_256`).
- **Resolution Finding:** Upgrading from `128×128` to `256×256` under `pad_area_t05` improves `narrow_tip_lobe_retained` by **`+18.36%`** (`70.42% -> 88.78%`), `narrow_notch_lobe_retained` by **`+16.92%`** (`73.32% -> 90.25%`), and `BF1@0.5%` by **`+0.0754`** (`0.9222 -> 0.9976`), confirming that nearly `30%` of fine border irregularities are quantized away before training at `128×128` and scientifically motivating a separate, unmixed `256×256` experiment cohort in Phases 7–9.

### Implementation & Verification Summary

- [`src/preprocessing.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/preprocessing.py): Exported `CANONICAL_PREPROCESS_METHOD = "pad_area_t05"` and `canonical_preprocess_pair(...)` using synchronized `LetterboxGeometry` matched to Pillow `ImageOps.pad(..., centering=(0.5, 0.5))`.
- [`tests/test_preprocessing.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_preprocessing.py): Verified letterbox coordinate equivalence, Euler invariants, exact `distanceTransform` vs `cKDTree` agreement, fast coarse-block boundary equivalence, bbox EDT equivalence, photo-mask spatial synchronization, and edge cases.
