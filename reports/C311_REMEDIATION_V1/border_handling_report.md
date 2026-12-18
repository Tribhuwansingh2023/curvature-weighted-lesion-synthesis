# Stage 5 Phase 5 Report — Valid-Region Border-Clipped Mask Handling (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Module:** [`src/border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py)  
**Unit Test Suite:** [`tests/test_border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_border_handling.py) (`5` tests passing in `0.54s`)  
**Machine-Readable Deliverables:** [`border_clipped_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_clipped_manifest.csv) (`2,750` ISIC-2017 images), [`border_curvature_tests.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_curvature_tests.csv) (`1,656` synthetic + real dev rows)

---

## 1. Native vs. Processed Border-Clipped Manifest (`N = 2,750`)

Using [`audit_valid_region_borders`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py#L97-L221), all `2,750` ISIC-2017 ground-truth PNG masks were audited directly against both native image bounds and active `LetterboxGeometry` `valid_mask` rims (`y0:y1, x0:x1`) at `128×128` (`pad_area_t05`, `pad_nearest`) and `256×256` (`pad_area_t05`):

| Cohort | `N` | Native Border-Clipped (`bc_nat`) | Canonical `256×256` (`bc_pad_area_256`) | Canonical `128×128` (`bc_pad_area_128`) | Historical `128×128` (`bc_pad_near_128`) | Naive Canvas Edge `128×128` (`legacy_canvas_touch_128`) | Missed by Canvas Edge (`pad128`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train2000` | 2,000 | **75** (`3.75%`) | 146 (`7.30%`) | 182 (`9.10%`) | 180 (`9.00%`) | 59 (`2.95%`) | **123** (`67.6%`) |
| `off_val150` | 150 | **13** (`8.67%`) | 20 (`13.33%`) | 20 (`13.33%`) | 20 (`13.33%`) | 11 (`7.33%`) | **9** (`45.0%`) |
| `test_v2` (all) | 600 | **60** (`10.00%`) | 101 (`16.83%`) | 116 (`19.33%`) | 115 (`19.17%`) | 34 (`5.67%`) | **82** (`70.7%`) |
| **Total ISIC-2017** | **2,750** | **148** (`5.38%`) | **267** (`9.71%`) | **318** (`11.56%`) | **315** (`11.45%`) | **104** (`3.78%`) | **214** (`67.3%`) |
| `confirm_clean` (`Test_v2`) | 573 | **58** (`10.12%`) | 98 (`17.10%`) | 112 (`19.55%`) | 111 (`19.37%`) | 34 (`5.93%`) | **78** (`69.6%`) |
| `confirm_hist_n581` / `n580` | 581 / 580 | **59** / **59** | 100 / 100 | 114 / 114 | — | — | — |

### Key Manifest Findings
1. **Canvas-Edge Blindness (`104` vs. `318`):** Checking only outer canvas borders (`[0,:], [-1,:], [:,0], [:,-1]`) misses **`214 / 318` (`67.3%`)** of border-clipped lesions at `128×128` (`123` `Train2000`, `9` `OffVal150`, `82` `Test_v2`) because landscape `3:2` and `4:3` images terminate along internal letterbox rows `y0` and `y1 - 1` rather than canvas row `0` or `127`. (`104` is the exact canvas-edge contact count across the three archives, while `115` in `Test_v2` matches the historical `pad_nearest` valid-box contact count reported in `BASELINE_AUDIT.md`.)
2. **Resolution-Induced Quantization Contacts:** Zero natively clipped masks become unclipped after downsampling (`nat=True, pad128=False: 0`), whereas sub-pixel margins near the frame edge quantize onto the `1-px` `valid_rim` for **`170`** additional masks at `128×128` (`318 - 148`) and **`119`** additional masks at `256×256` (`267 - 148`).
3. **Native Contact Edge Breakdown (`bc_nat`, `n=148`):** Top `99` (`45 train2000, 11 off_val150, 43 test_v2`), Bottom `64` (`24, 5, 35`), Left `34` (`19, 4, 11`), Right `18` (`3, 2, 13`), with multi-edge corner clips present across all three archives. Among `bc_pad_area_128 = True` (`318` images), the artificial frame contact averages `55.6 px` (`Train2000`), `105.4 px` (`OffVal150`), and `71.3 px` (`Test_v2` / `73.1 px` `confirm_clean`), averaging `3.5–5.5` entry/exit intersection transitions and `1.7–2.4` open lesion arcs per clipped mask.
4. **Retention Policy:** All border-clipped masks are **retained** in both `split_v2` (`train=51` native / `126` `pad128`, `validation=13/27`, `internal_test=11/28`, `off_val_clean=12/19`) and `confirm_clean` (`58` native / `112` `pad128`) and are stratified explicitly as a reporting subgroup rather than hidden or discarded.

---

## 2. Localized Boundary-Intersection Buffering vs. Global Rim Erosion

Auditing Stage 4's global `_valid_frame_rim(valid_mask, border_buffer_px)` exposed a structural defect whenever `border_buffer_px > 0`: eroding all four edges of `valid_mask` indiscriminately truncates **non-touching interior holes and near-wall satellite islands** that merely pass within `1–2 px` of an untouched wall.

In [`src/border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py), [`extract_border_aware_contours`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py#L298-L425) and [`compute_buffered_border_weight_maps`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py#L428-L547) replace global rim erosion with **localized boundary-intersection buffering (`intersection_mode="localized"`)**:
1. Extract full `RETR_TREE` hierarchy inside `valid_mask` using Stage 4's inward-normal SDF sign.
2. Detect exact artificial cut chords via the `1-px` active rim `rim_0 = _valid_frame_rim(valid_mask, 0)` and record all entry/exit transition coordinates `intersection_points_xy`.
3. Leave non-touching contours (`not any(on_rim)`), interior holes, and near-wall satellites completely closed (`is_closed=True`) and unbuffered.
4. Split ONLY rim-touching contours into open curves (`is_closed=False`), discard artificial frame arcs, and trim `border_buffer_px` pixels strictly around both open-arc intersection endpoints (`_trim_open_arc_near_intersections`).
5. When `exclude_touched_rim_band=True`, mask `touched_rim_mask` and pixels within `border_buffer_px` of `intersection_points_xy` out of the `border_band` domain prior to `U/C/S/D` normalization (`W[~valid] == 0.0`, `sum(W[valid]) == 1.0`).

---

## 3. Quantitative Benchmark (`border_curvature_tests.csv`, `1,656` Rows)

Evaluated across `5` synthetic ground-truth geometries and all **`202` non-confirmation ISIC-2017 `bc_pad_area_128` dev/off_val masks** (`Test_v2` remains untouched during method design):

### 3.1 Real ISIC-2017 Dev Border-Clipped Subset (`N = 202`, `128×128`, `σ = 1.5`)

| Configuration | `mean n_outer` | `mean n_holes` | `mean n_open` | `mean pts` | `mean max\|κ\|` | `median max\|κ\|` | `max max\|κ\|` | `touched_rim_wt` | `invalid_pad_wt` | `min sum(W[valid])` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `legacy_external` | 1.000 | **0.0000** | 0.0000 | 342.95 | **1.0651** | 0.5909 | **22.8110** | **0.0482** | **0.0404** | **0.8231** |
| `retr_tree_global_buf0` | 0.005 | 0.0198 | 1.7475 | 281.31 | 0.8072 | 0.4461 | 6.5672 | 0.0036 | 0.0000 | 1.0000 |
| `retr_tree_global_buf1` | 0.005 | **0.0149** | 1.8812 | 258.73 | 0.7285 | 0.3894 | 5.5961 | 0.0003 | 0.0000 | 1.0000 |
| `retr_tree_global_buf2` | 0.005 | **0.0099** | **2.0198** | 248.82 | 0.7504 | 0.3835 | 6.0727 | 0.0000 | 0.0000 | 1.0000 |
| `retr_tree_local_buf0` | 0.005 | **0.0198** | 1.7475 | 281.31 | 0.8072 | 0.4461 | 6.5672 | **0.0000** | **0.0000** | **1.0000** |
| `retr_tree_local_buf1` | 0.005 | **0.0198** | 1.7426 | 280.74 | 0.8055 | 0.4461 | 6.5672 | **0.0000** | **0.0000** | **1.0000** |
| **`retr_tree_local_buf2`** | **0.005** | **0.0198** | **1.6881** | **277.00** | **0.8005** | **0.4412** | **5.5961** | **0.0000** | **0.0000** | **1.0000** |
| `retr_tree_local_buf3` | 0.005 | **0.0198** | 1.6485 | 272.92 | 0.7866 | 0.4431 | 6.0727 | **0.0000** | **0.0000** | **1.0000** |

### 3.2 Selected Synthetic Ground-Truth Checks (`σ = 2.5`)

- **`clipped_circle_landscape` (`R = 36`, exact `1/R = 0.02778 px^-1`):** `legacy_external` wraps the horizontal letterbox chord with `max|κ| = 0.3306 px^-1`, `touched_rim_wt = 8.56%`, and `invalid_pad_wt = 9.56%`. `retr_tree_local_buf2` eliminates the artificial chord (`136` open-arc pts), drops `max|κ|` to `0.0652 px^-1` (`5×` reduction), lowers `interior_mean_abs_err` from `0.00593` (`buf=0`) to `0.00445 px^-1`, and achieves `0.0000` rim/padding weight leakage.
- **`clipped_corner_landscape` (`R = 32`, clipped at both `x0` & `y0`):** `legacy_external` exhibits `max|κ| = 0.4541 px^-1` and `15.02%` rim weight (`8.64%` invalid pad leak); `retr_tree_local_buf2` reduces `max|κ|` to `0.0652 px^-1` (`7×` reduction) with `0.0000` rim/pad leakage.
- **`clipped_plus_near_wall_island` (main clipped at `y0`, island `1 px` from `y1 - 1`):** `retr_tree_global_buf1` and `_buf2` fracture the untouched satellite island (`n_outer: 1 -> 0, n_open_arcs: 1 -> 2`), whereas `retr_tree_local_buf0..3` keep the island intact (`n_outer = 1, n_open_arcs = 1`).
- **`clipped_notch_portrait`:** Interior concavity spike (`|κ| = 0.9971 px^-1`) is preserved cleanly while artificial frame edge curvature is completely removed (`touched_rim_wt = 0.0000`).

### 3.3 Recommended Stage 5 Default Rule

- **Default Border Rule:** `intersection_mode = "localized"`, `border_buffer_px = 2`, `exclude_touched_rim_band = True` (`border_buffer_px = 2` spans diagonal `√2 ≈ 1.414 px` 8-connected boundary exits cleanly where `border_buffer_px = 1` misses diagonal intersection steps, lowering real worst-case `max|κ|` from `6.567` to `5.596 px^-1` while preserving `100%` of holes and keeping `mean total_points = 277.00`).
