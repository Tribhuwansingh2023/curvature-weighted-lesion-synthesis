# Stage 6 Phase 11 Report — Stratified Subgroup Performance & Qualitative Audit (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Primary Cohort:** Retrospective cleaned confirmation set `confirm_clean_n573` (`N = 573`, deduplicated from `Test_v2 N = 600`; all strata are explicitly **non-mutually-exclusive** / overlapping unless stated otherwise)  
**Machine-Readable Tables:** [`confirm_subgroup_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/confirm_subgroup_manifest.csv) (`N = 600`), [`subgroup_metrics.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/subgroup_metrics.csv), [`subgroup_paired_comparisons.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/subgroup_paired_comparisons.csv)  
**Qualitative Figure:** [`stage6_subgroups_qualitative.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_subgroups_qualitative.png) *(median-difficulty non-cherry-picked cases sorted by Model B ASSD per stratum)*

---

## 1. Overlapping Subgroup Definitions & Verified Counts (`Test_v2 N=600` vs `Clean N=573`)

| Subgroup Column | Exact Auditable Rule | `N` (`Test_v2 600`) | `N` (`Clean 573`) |
|---|---|---:|---:|
| `all_cohort` | Entire evaluation cohort | 600 | 573 |
| `clean_core` | Complement of the 7 challenge strata below | 138 | 133 |
| `border_clipped` | Mask contacts evaluated `128×128` `valid_box` 1-px rim (`bc_pad_near_128`) | 115 | 111 |
| `border_clipped_nat` | Mask contacts native full-resolution image frame (`bc_nat`) | 60 | 58 |
| `tiny_lesion` | Conditioning mask area `< 1.0%` of `valid_mask` | 6 | 6 |
| `full_frame` | Conditioning mask area `> 80.0%` of `valid_mask` | 15 | 15 |
| `vignetted` | Stage 5 optical lens vignette detected at `128×128` (`rem128_has`) | 183 | 179 |
| `blurry` *(Native)* | Bottom `5%` raw native Laplacian variance (`lap_native <= 7.0254`)* | 30 | 30 |
| `multi_component` | Conditioning `128×128` mask has `cc_8 > 1` (due to `pad_nearest` fragmenting) | 124 | 116 |
| `holes_or_thin` | Native or cached mask contains interior holes/web loops (`holes > 0`) | 315 | 296 |

*\*Note: Native blur (`lap_native`) and normalized `128×128` valid-box blur (`blur_valid128_p5 <= 77.7968`, `n=30/27`) are tracked as separate manifest columns; resized variance is never used as a claim of native image sharpness.*

---

## 2. Stratified Performance Across Subgroups (`confirm_clean_n573`, `DETECTOR = UNet`)

All poor-performing strata and failures are reported verbatim from [`subgroup_metrics.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/subgroup_metrics.csv) and [`subgroup_paired_comparisons.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/subgroup_paired_comparisons.csv):

| Subgroup (`N`) | `B` `sharp_px` (`Dice`) | **`C - B` `sharp Δ` (`Dice Δ`)** | `D - B` `sharp Δ` (`Dice Δ`) | `G - B` `sharp Δ` (`Dice Δ`) | `H - B` `sharp Δ` (`Dice Δ`) | `halo_excess` (`REAL / C / H`) | Worst Topology (`topo_pres` range) |
|---|---:|---:|---:|---:|---:|---|---|
| `all_cohort` (573) | 1.799 (0.9145) | **`-0.503`** (`+0.0252`) | `+0.491` (`-0.0211`) | `-1.086` (`+0.0514`) | `-1.029` (`+0.0499`) | `-5.30 / -3.59 / +5.27` | `S`: `0.570`, `C`: `0.652` |
| `clean_core` (133) | 1.482 (0.9272) | **`-0.551`** (`+0.0277`) | `+0.544` (`-0.0190`) | `-1.140` (`+0.0542`) | `-1.055` (`+0.0596`) | `-1.99 / -5.16 / +4.10` | `D`: `0.868`, `C`: `0.955` |
| **`border_clipped` (111)** | 2.659 (0.9470) | `-0.143` (`+0.0054`) | `+0.883` (`-0.0247`) | `-1.243` (`+0.0306`) | `-1.056` (`-0.0074`) | `-5.82 / -8.23 /` **`+10.59`** | **`H`: `0.428` (`-0.158` vs B)** |
| **`border_clipped_nat` (58)** | 3.003 (0.9325) | **`+0.204`** (`+0.0058`) | `+0.739` (`-0.0311`) | `-0.935` (`+0.0332`) | `-1.034` (`+0.0017`) | `-10.12 / -7.86 /` **`+9.70`** | **`REAL`: `0.052`, `H`: `0.138`** |
| **`tiny_lesion` (6)** | 1.625 (0.5992) | `+0.012` (`+0.0051`) | `+1.126` (**`-0.1953`**) | `-0.059` (`+0.0645`) | `-0.324` (`+0.0782`) | **`-3.42 / +11.96 / +7.82`** | `S`: `0.083`, `D`: `0.333`, `A`: `0.444` Dice |
| **`full_frame` (15)** | 7.017 (0.9097) | **`-2.721`** (`+0.0421`) | `+0.069` (`+0.0014`) | `-5.331` (`+0.0777`) | `-3.081` (**`-0.1406`**) | `-3.96 / -7.51 /` **`+11.77`** | **`H`: `0.600` (`-0.267` vs B)** |
| `vignetted` (179) | 1.771 (0.9040) | **`-0.410`** (`+0.0249`) | `+0.280` (`-0.0282`) | `-0.910` (`+0.0530`) | `-0.980` (`+0.0541`) | `+0.25 / -1.21 / +5.32` | `S`: `0.573`, `D`: `0.617` |
| `blurry` (30) | 1.537 (0.8982) | **`-0.612`** (`+0.0279`) | `+0.284` (`-0.0134`) | `-1.044` (`+0.0694`) | `-1.024` (`+0.0709`) | `-2.94 / -1.56 / +3.75` | `S`: `0.667`, `D`: `0.700` |
| **`multi_component` (116)** | 2.406 (0.9062) | `-0.174` (`+0.0218`) | `+0.786` (`-0.0263`) | `-0.967` (`+0.0475`) | `-1.073` (`+0.0413`) | `-10.47 / -4.57 / +5.97` | **`0.000`–`0.013` across ALL models** |
| **`holes_or_thin` (296)** | 1.839 (0.8976) | **`-0.395`** (`+0.0249`) | `+0.405` (`-0.0230`) | `-0.872` (`+0.0533`) | `-0.946` (`+0.0582`) | `-9.49 / -1.60 / +4.79` | **`0.274`–`0.370` across ALL models** |

---

## 3. Subgroup Failure Modes & Qualitative Observations ([`stage6_subgroups_qualitative.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_subgroups_qualitative.png))

1. **Severe Collapse on `multi_component` (`N=116`) & `holes_or_thin` (`N=296`):** At `128×128`, `topology_preserved` collapses to **`0.00%`** (`REAL, A, B, D`) and `0.43%–1.29%` (`G, H, C, S`) on `multi_component`, and `27.4%–37.0%` on `holes_or_thin`. Even visual inspection of median-ASSD `ISIC_0012178` (`Multi-Comp`) and `ISIC_0012656` (`Holes/Thin`) confirms that generators fill or bridge fine interior islets and thin neck indentations.
2. **Boundary Clipping & Full-Frame Degeneracy (`H` Fracture):** On `border_clipped_nat` (`N=58`), pure curvature `C` loses its `sharp_px` advantage (`+0.204 px` worse than `B`), confirming Stage 5's finding that unbuffered historical `Test_v2` models suffered boundary chord distortion along clipped frame edges. Meanwhile `H` exhibits severe failure on `full_frame` (`N=15`, `Dice` falls `0.9097 -> 0.7691`, `topology_preserved` drops `86.7% -> 60.0%`, `halo_excess = +11.77`) and visually renders dark bar artifacts along top padded borders (`ISIC_0015537`, `ISIC_0015255`).
3. **Tiny Lesions (`N=6`):** Small `<1%` masks suffer poor foreground Dice across non-Critic baselines (`D=0.4039`, `A=0.4436`, `B=0.5992`, `C=0.6043`) and extreme rim halo instability (`D: +18.16`, `C: +11.96`, `G: +11.75`; `ISIC_0014588`).
4. **Vignetted & Blurry Subsets:** `C` improves cleanly over `B` on both `vignetted` (`-0.410 px`, `Dice +0.0249`) and natively `blurry` (`-0.612 px`, `Dice +0.0279`) images while preserving negative natural `halo_excess_luma`, unlike `H` (`+5.32` and `+3.75`).
5. **`C - B` Tip vs. Notch Consistency:** Across nearly every stratum except `tiny_lesion` and `full_frame`, `C` strongly improves `outward_tip_px` (`clean_core: -0.584 px`, `vignetted: -0.570 px`, `blurry: -0.693 px`, `holes_or_thin: -0.617 px`, `border_clipped: -0.407 px`), whereas `inward_notch_px` stagnates (`clean_core: +0.086`, `vignetted: +0.261`, `border_clipped: +0.754`), confirming a geometric limitation of unsigned `|κ|` weighting.
