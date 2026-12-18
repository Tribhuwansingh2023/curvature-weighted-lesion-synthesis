# Canonical Preprocessing, Contour & Border Protocol (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Core Modules:** [`src/preprocessing.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/preprocessing.py), [`src/curvature.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/curvature.py), [`src/border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py), [`src/vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py)  
**Benchmark Reports:** [`topology_preservation_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/topology_preservation_report.md), [`CONTOUR_AND_CURVATURE_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/CONTOUR_AND_CURVATURE_REPORT.md), [`border_handling_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/border_handling_report.md), [`vignette_detection_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/vignette_detection_report.md)

---

## 1. Synchronized Letterbox Geometry & Canonical Resizing (`pad_area_t05`)

1. **Aspect-Preserving Transform (`LetterboxGeometry`):** Photos and masks undergo identical aspect-preserving scaling (`scale = min(S/W, S/H)`) and centered placement into an `S × S` canvas (`S=128` and `S=256` evaluated as strictly separate resolution cohorts), recording exact binary `valid_mask` coordinates (`valid_box`).
2. **Interpolation Rules:**
   - **Photos:** RGB resized with `Image.Resampling.LANCZOS` (anti-aliased downsampling), padded outside `valid_mask` with constant zero stripes.
   - **Binary Masks:** Canonical **`pad_area_t05`** (`cv2.INTER_AREA` float box averaging on `[0, 1]` followed by threshold `>= 0.5`). No morphological opening, closing, or speck removal is performed.
3. **Why `pad_area_t05` Replaced Historical `pad_nearest` & Experimental `pad_topo_aware`:**
   - Across all `2,750` native masks (`preprocessing_comparison.csv`), `pad_area_t05` achieves highest exact topology preservation (**`84.11%`** at `128×128`, **`84.36%`** at `256×256`), fewest spurious splits (`69` vs. `128` `pad_nearest` and `154` `direct_nearest`), fewest artificial holes (`31` vs. `62`/`65`), highest Dice (`0.9847` / `0.9918`), and lowest ASSD (`5.060` / `2.569` native px).
   - Experimental `pad_topo_aware` (`v1`) failed predefined Gate 2/3 because sub-pixel brush pinholes in `315 / 600` `Test_v2` webbed masks triggered up to `-50.2%` area erosion (`-4.01%` `Test_v2` mean area change, `64.42% -> 10.58%` tip retention) and dust-speck inflation in `Train2000`.
   - **128×128 Topology Limitation:** Any `128×128` transform still collapses `~99.5%` of sub-pixel secondary components in `Train2000` (`100` -> `15` retained multi-component masks) and merges dense `Test_v2` web pinholes (`315` -> `99` retained holed masks). Upgrading from `128` to `256` cuts ASSD in half (`5.06 -> 2.57 px`) and improves tip/notch retention (`70.4%/73.3% -> 88.8%/90.3%`).

---

## 2. Canonical Contour Hierarchy & Signed Curvature (`retr_tree`)

Implemented in [`src/curvature.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/curvature.py) (`CANONICAL_CONTOUR_METHOD = "retr_tree"`):

- **Full Hierarchy Extraction:** Uses `cv2.findContours(..., cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)` rather than `RETR_EXTERNAL` + largest area, capturing outer lesions, secondary islands, nesting depth (`depth`), and interior hole loops with **`0.0%` missed holes** and **`0.0%` missed components** across `138` targeted real dev masks (`stage4_summary_comparison.csv`) vs. `83.3%` missed holes for `marching_squares` / `sdf_hessian` on 8-connected diagonal bridges.
- **Inward-Normal Sign Convention:** Signed curvature $\kappa$ is oriented against the subpixel SDF inward foreground normal ($\phi > 0$ inside lesion):
  - **$\kappa > 0$:** Convex outward protrusion / tip toward background (outer circle $= +1/R$).
  - **$\kappa < 0$:** Concave inward notch / interior hole (inner ring $= -1/R_{\text{in}}$).
- **Open Border-Clipped Arc Handling ([`src/border_handling.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/border_handling.py)):**
  - Intersections against the padded `valid_box` boundary (plus configurable `border_buffer_px`, `2 px` canonical) split closed traces after rotating to a rim point so interior lesion curves become **open curves** (`endpoint=True` resampling + tangent-linear `_tangent_linear_pad` derivative extension, never periodic `mode="wrap"`).
  - Real dev benchmark (`N=202` clipped masks) confirms worst-case `max|κ|` drops from `22.8110 px^-1` (legacy wrap) to `5.5961 px^-1` (mean `1.0651 -> 0.8005 px^-1`) with **`0.0000`** weight leak onto the clipped rim or invalid padding.
- **Valid-Mask Confined Border Weights:** `project_contour_values_to_band` restricts `(U, C, S, D)` reconstruction weights strictly to `(dist <= band_px) & valid_mask` with `W[~valid] = 0` and exact `sum(W[valid]) = 1.0`.

---

## 3. Vignette Masking for Classical Segmentation Baselines

Implemented in [`src/vignette.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/vignette.py):
- Separates outer `~valid_mask` padding stripes from genuine inside-valid-box optical lens vignettes and corner white frames via normalized blur + border-seeded `cv2.floodFill` inside `valid_box`.
- Used during classical Otsu evaluation (`otsu_segment_lesion`) so independent thresholding is not distorted by black aperture borders. *(Deep U-Net generators and segmenters continue to receive unmasked valid dermoscopic RGB pixels.)*
