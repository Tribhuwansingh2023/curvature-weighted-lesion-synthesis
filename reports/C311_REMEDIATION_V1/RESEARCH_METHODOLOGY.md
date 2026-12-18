# Research Methodology (`C311_REMEDIATION_V1`)

**Project:** `C311_RESEARCH_V3` — *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Status Summary (Strict Evidence Boundary):**
1. **Completed Historical Baseline (`finetuned_128_d1d67463fe`):** Executed in `C311_Curvature_Research_FineTuned.ipynb` (`128×128`, `20 epochs`, `seeds={42, 43}`, variants `A, B, C, S, D, G, H`). Preserved untouched via [`BASELINE_SHA256_MANIFEST.json`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/BASELINE_SHA256_MANIFEST.json).
2. **Implemented & Verified Remediation Infrastructure (`Stages 1–6`):** Complete audit, leak-free stratified split (`split_v2.csv`), topology-audited preprocessing (`pad_area_t05`), `RETR_TREE` inward-normal open/hole curvature (`src/curvature.py`), valid-region border & vignette remediation (`src/border_handling.py`, `src/vignette.py`), valid-restricted multi-evaluator suite (`src/metrics.py`, `src/evaluation.py`), retrospective confirmation re-evaluation across `N=600 / 581 / 580 / 573`, blinded human study export (`src/human_eval.py`), and executed notebook [`C311_Curvature_Research_Remediation_V1.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_Remediation_V1.ipynb). All `53` unit/integration/immutability tests pass.
3. **Executed Experiments vs. Pending Retraining:** All quantitative model comparisons currently reported derive from **re-evaluating frozen `finetuned_128_d1d67463fe` outputs** under the repaired Stage 6 pipeline. **Retraining variants `A, B, C` (and multi-seed `128×128` / `256×256` controlled experiments) on `split_v2.csv` is Stage 7–9 and remains PENDING explicit approval.**

---

## 1. Scientific Objective & Hypotheses

The sole task is **mask-conditioned synthesis fidelity**: given a binary lesion mask $M \in \{0, 1\}^{H \times W}$, synthesize a dermoscopic image $\hat{I}$ that matches the real photograph $I$ inside `valid_mask` while preserving fine geometric border structure—specifically convex **outward tips** ($\kappa > 0$) and concave **inward notches** ($\kappa < 0$). **Automated medical diagnosis is explicitly out of scope.**

### Architecture & Variant Families
- **Generator (`UNet`, `3,920,899` params):** 4-level encoder–decoder (`gen_width=32`, `GroupNorm`, `LeakyReLU(0.2)`, bilinear upsampling, `Tanh`).
- **Discriminator (Conditional `PatchGAN`, `695,649` params):** `14×14` patch output (`spectral_norm` `Conv2d` + `GroupNorm`, Softplus adversarial loss).
- **Evaluated & Historical Variants:**
  - `A`: Standard cGAN + uniform whole-image L1 ($\lambda_{L1} = 100.0$).
  - `B`: cGAN + Uniform border reconstruction weight $\lambda_{\text{edge}} W_U$ ($\lambda_{\text{edge}} = 25.0$).
  - `C`: cGAN + High-curvature border weighting $W_C$ ($\sum W_C = \sum W_U = 1$ per image for exact total border-weight parity).
  - `S`: Negative control — smoothed/low-curvature border weighting $W_S$ ($\sum W_S = 1$).
  - `D`: Convex linear combination $W_D = (1-\alpha) W_U + \alpha W_C$ ($\alpha = 0.60$).
  - `G` / `H`: `B` / `D` augmented with frozen `CRITIC` geometric BCE+Dice loss ($\lambda_{\text{geo}} = 6.0$).

---

## 2. Methodological Findings Supporting Next-Stage Experimental Design

1. **Primary Endpoint (`D vs B`) Falsified; Pure Curvature `C` Shows True Signal:** Across `confirm_clean_n573`, `D - B` fails (`+0.4909 px`, `holm_p < 1e-17`) with severe 2-seed variance (`3.4668 vs 1.1185 px`), whereas `C - B` achieves `-0.5027 px` (`holm_p < 1e-39`), `Dice +0.0252`, `PSNR +0.2942 dB`, `SSIM +0.0259`, and sub-millipixel cross-seed consistency (`1.2960 vs 1.2969 px`).
2. **Unsigned `|κ|` Tip vs. Notch Asymmetry:** `C` improves outward convex tips (`-0.6608 px`, `holm_p=0.0000`) but fails to improve concave inward notches (`+0.0371 px`, `n=343`, `holm_p=1.0000`), motivating separate signed `κ+` and `κ-` weight ablations in future runs.
3. **CRITIC Regularization Induces Artificial Rim Halos & Biased UNet Scores:** `G` (`+1.56`) and `H` (`+5.27`) create bright outer-rim halos (`REAL = -5.30` darkening), inflate frozen UNet Dice to `~0.965` while trailing `A`/`S`/`C` on non-learned `otsu_rem`, and degrade valid-pixel `SSIM` (`H-B: -0.0102`, `holm_p=0.0000`). Consequently, frozen `CRITIC` training is rejected for the primary Stage 9 causal comparison (**`A` vs. `B` vs. `C`** without Critic coupling).
4. **Statistical Unit Discipline & Hypotheses Pending Validation:** Statistical inference pairs matched image units (`N=573` or `internal_test N=298`) rather than contour vertices. Multi-seed causal superiority of `C` over `B` (under `3–5` seeds, masked `valid_mask` loss, composite valid-mask checkpoint selection, online `LPIPS`/`KID`, and blinded two-annotator tracing) remains a **hypothesis requiring Stage 9 execution**.
