# Stage 4 Report — Contour Extraction & Curvature Estimation (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Module:** [`src/curvature.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/curvature.py)  
**Unit Test Suite:** [`tests/test_curvature.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_curvature.py) (`12` test methods covering all `10` synthetic geometries + hierarchy depth + orientation invariance + weight conservation)  
**Machine-Readable Tables:** [`stage4_synthetic_comparison.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage4_synthetic_comparison.csv), [`stage4_real_isic_comparison.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage4_real_isic_comparison.csv), [`stage4_summary_comparison.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage4_summary_comparison.csv)  
**Visual Comparison Sheet:** [`review_sheets/stage4_curvature_comparison.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage4_curvature_comparison.png)

---

## 1. Flaws in Historical `resample_contour()` & `curvature()`

Audit of `C311_Curvature_Research_FineTuned.ipynb` (Cells 12 & 14) and `C311_Curvature_Research_v3.ipynb` (Cells 16, 18, 22) confirmed five structural failures:

1. **Single External Contour Selection:** `cv2.findContours(..., RETR_EXTERNAL, ...)` followed by `max(contours, key=cv2.contourArea)` discards interior holes, drops all secondary components (`missed_comp_rate = 93.3%` on `multi_comp_proc`), and eliminates zero-area 1-pixel thin filaments/protuberances.
2. **Minimum Perimeter Drop (`arc < 8.0`):** Discards legitimate small contour loops (`2–8 px`).
3. **Forced Periodic Endpoint Wrapping (`mode="wrap"`):** Even when a lesion mask is clipped by the image frame or padding boundary (`~valid_mask`), historical code traces along the cut wall and wraps across `90°` corners, producing artificial border curvature spikes (`max|k| = 1.985 px^-1` on real `touches_valid_rim` masks vs `1.36–1.41 px^-1` open-arc).
4. **Shoelace Sign Assumption:** `np.sign(sum(x * roll(y, -1) - y * roll(x, -1)))` is undefined for open contours and reverses or breaks across interior holes.
5. **Unmasked Rasterized Border Band (`paint_band`):** Truncated integer `(row, col)` contour coordinates overwrite overlapping components and spill `6.8%` of border weights onto invalid `~valid` padding pixels on border-clipped lesions (`band_IoU = 0.810` vs remediated).

---

## 2. Remediated Orientation, Resampling & Derivative Design

- **Canonical Coordinate & Sign Convention:** All coordinates are continuous floating-point `(x=col, y=row)`. Signed curvature `kappa` is oriented against the **inward foreground normal** $\mathbf{n}_{\text{in}}$ probed via the continuous subpixel signed distance field (`compute_subpixel_sdf`, $\phi > 0$ inside foreground):
  - **$\kappa > 0$:** convex protrusion curving toward foreground (circle outer boundary $\approx +1/R$, outward peninsula tips).
  - **$\kappa < 0$:** concave indentation curving away from foreground into background (inward notches, interior holes $\approx -1/R_{\text{hole}}$).
  - This sign definition is completely invariant to contour traversal order, works identically on closed loops, nested holes, and open border-clipped arcs.
- **Open vs. Closed Resampling & Derivatives:**
  - **Closed contours:** Uniform arc-length resampling (`endpoint=False`, `spacing=1.0 px`, `min_arc_len=2.0 px`) with periodic Gaussian derivatives (`mode="wrap"`), plus an adaptive micro-loop scale cap $\sigma_{\text{eff}} = \min(\sigma, \max(0.35\,\Delta s, 0.22\,L))$ and unit-speed denominator floor $\|\mathbf{p}'\| \ge 0.25$ preventing sub-pixel hairpin $0/0$ singularities.
  - **Open border-clipped arcs:** Valid-frame rim intersections split closed loops cleanly after rotating the cyclic path to start on the rim (never cutting one interior arc in two); open arcs resample with `endpoint=True` and differentiate via **tangent-linear endpoint extension** (`_tangent_linear_pad`) with `mode="nearest"` (zero periodic endpoint wrapping or reflection cusps).
- **Subpixel Band Weight Projection:** [`project_contour_values_to_band`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/curvature.py#L690-L716) maps all extracted contours onto `(dist <= band_px) & valid_mask` via exact `cKDTree` without integer collision loss or padding leakage (`W[~valid] = 0`, `sum(W[valid]) = 1.0`).

---

## 3. Comparative Evaluation of Five Contour / Curvature Representations

All five representations—`legacy_external`, `retr_ccomp`, `retr_tree`, `marching_squares` (`skimage.measure.find_contours` level `0.5`), and `sdf_hessian` ($\kappa_{\text{SDF}} = -\text{div}(\nabla\phi_\sigma / \|\nabla\phi_\sigma\|)$)—were evaluated on **11 synthetic geometric shapes** (`stage4_synthetic_comparison.csv`) and **138 targeted non-confirmation ISIC-2017 dev/off_val masks** (`multi_comp_proc` N=15, `has_holes_proc` N=30, `touches_valid_rim` N=44, `clean_interior` N=57 preprocessed via Stage 3 canonical `pad_area_t05_128`).

### 3.1 Real ISIC-2017 Comparison Summary (`128×128`, `sigma = 1.5`)

| Method | Speed (`ms/mask`) | Mean Cmp (`all`) | Mean Holes (`has_holes`, n=30) | Mean Open (`touches_rim`, n=44) | `missed_hole_rate` (`has_holes`) | `missed_comp_rate` (`multi_comp`, n=15) | Mean `p95 |κ|` (`all`) | Mean `max |κ|` (`touches_rim`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy_external` | 0.68 | 1.00 | 0.00 | 0.00 | 100.0% | 93.3% | 0.402 | 1.985 |
| `retr_ccomp` | 4.07 | 1.89 | **1.30** | 2.32 | **0.0%** | **0.0%** | 0.541 | 1.407 |
| **`retr_tree`** | **3.30** | 1.89 | **1.30** | **2.32** | **0.0%** | **0.0%** | 0.541 | 1.407 |
| `marching_squares` | 3.73 | 1.86 | 0.20 | 2.30 | **83.3%** | **0.0%** | 0.719 | **1.356** |
| `sdf_hessian` | 6.58 | 1.86 | 0.20 | 2.30 | **83.3%** | **0.0%** | 0.259 | 0.438 |

### 3.2 Selected Synthetic Geometry Observations (`sigma = 1.5` unless noted, `128×128`)

| Test Shape | Key Diagnostic Observation |
| --- | --- |
| **Circle (`R=30`)** | `sdf_hessian` has lowest bias at $\sigma=1.5$ (`2.0%` rel err vs `+1/30`) because subpixel grid noise on 1-px steps adds `+12–13%` mean bias at $\sigma=1.5$; at $\sigma=3.0$ (unit test) all 4 remediated methods match $+1/30$ within `< 0.005`. |
| **Inward Notch & Outward Tip** | `sdf_hessian` severely blurs sharp features (`inward_notch` min `-0.69` vs `-1.21` `retr_tree` / `-1.82` `marching_squares`; `outward_tip` max `+0.69` vs `+1.79` `marching_squares`). OpenCV jagged pixel-center tip overshoots slightly (`+6.32` vs subpixel `+1.79`). |
| **Multiple Components (3 islands)** | `legacy_external` finds only `1` outer contour; all 4 remediated extractors recover all `3` components. |
| **Ring (`R_out=42, R_in=16`)** | `legacy_external` drops the inner hole (`n_holes=0`); `retr_ccomp`, `retr_tree`, and `marching_squares` extract outer (`+0.030 px^-1`) and inner hole (`-0.061` to `-0.063 px^-1` vs exact `-1/16 = -0.0625`). `sdf_hessian` damps outer (`+0.0235`). |
| **Thin Bridges & 1-px Structures** | Both `retr_tree` and `marching_squares` preserve the 2-px bridge and antenna without breaking; `sdf_hessian` washes out curvature along thin tips (`0.69` vs `1.98`). On isolated 1-px filaments, `marching_squares` avoids OpenCV doubled-back `180°` foldbacks cleanly. |
| **Border-Clipped (`native` & `valid_mask`)** | `legacy_external` keeps artificial border chords (`max|k| = 0.43–0.47` at cut corners); `retr_ccomp`, `retr_tree`, and `marching_squares` produce 1 open arc (`kappa_mean = 0.032–0.035` vs exact `1/38 = 0.026–0.034`) with **zero corner spikes**. On `border_clipped_letterbox` & `ISIC_0009995`, `sdf_hessian` leaks fake `-0.29` to `-0.32` negative curvature along the cropped valid rim. |

---

## 4. Representation Selection Rationale

1. **Selected Canonical Contour & Curvature Estimator (`CANONICAL_CONTOUR_METHOD = "retr_tree"`):**
   - **Topological Exactness:** `cv2.findContours(RETR_TREE)` uses `(8-connected foreground, 4-connected background holes)`, matching [`compute_mask_topology`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/preprocessing.py#L406) with **`0.0%` missed holes** and **`0.0%` missed components** across all 138 real ISIC-2017 images—whereas `marching_squares` and `sdf_hessian` miss **`83.3%`** of holes in `has_holes_proc` (and split diagonally connected lobes on `ISIC_0000415`) because `0.5`-level linear interpolation breaks 8-connected diagonal bridges.
   - **Full Nesting Hierarchy:** Strictly dominates `RETR_CCOMP` by tracking arbitrary depth (`depth = 0 -> 1 -> 2`) and explicit `parent_idx` pointers (verified on concentric disk-ring-island unit test), while running faster (`3.30 ms/mask`, ~`4.6s` for `1,400` masks).
   - **Documented Limitation:** Pixel-center traces exaggerate sharp 1-px acute needle curvature (`max |k| ≈ 6.3 px^-1` on synthetic tip vs subpixel `1.8 px^-1`). In bounded training weights (`r = clip(|kappa| / kappa_ref, 0, 1)`), values above the 95th percentile saturate cleanly at `1.0`. `marching_squares` remains available in `src/curvature.py` for subpixel curvature visualization or isolated clean-loop analysis when topological 8-connectivity is not required.
2. **Rejected as Primary Representation:**
   - `sdf_hessian`: Blurs narrow notches/tips/thin bridges by ~2–3× and introduces fake border rim spikes (`-0.32 px^-1`).
   - `legacy_external`: Discards holes/components and leaks border-frame curvature spikes and invalid padding weights.

---

## 5. Verification

Executed `python -m unittest discover -s tests -v` (`test_curvature.py` 12 tests, `test_data_audit.py` 7 tests, `test_preprocessing.py` 7 tests, `test_historical_immutability.py` 2 tests):
- **Outcome:** **`Ran 28 tests in 32.276s — OK`** (zero failures, zero skipped assertions; all `17,446` historical files and `254` SHA-256 baseline hashes verified unmodified).
