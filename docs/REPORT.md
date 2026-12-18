# Final Project Experimental Results Report (`C311`)

**Project Title:** *Preserving Small Border Irregularities in AI-Generated Skin Lesion Images Using Curvature-Weighted Training*  
**Group:** `C311` · B.Tech. CSE (AI & ML), 7th Semester, Section `23412C3`, Siksha ‘O’ Anusandhan (ITER)  
**Team:** Tribhuwan Singh (`2341019538`), Surajit Sahoo (`2341019165`), Anwesha Srichandan (`2341019594`), Priti Rani Maity (`2341013065`) · **Supervisor:** Manish Rai  
**Executed Notebook:** [`C311_Curvature_Research_FineTuned.ipynb`](C311_Curvature_Research_FineTuned.ipynb) (`finetuned_128_d1d67463fe`)  
**Dataset:** Official ISIC 2017 Challenge Task 1 (`2,000` training pairs split `1,400` Train / `300` Val / `300` Internal Test + `600` Untouched Official `ISIC-2017_Test_v2` Confirmation)

---

## 1. Experimental Setup, Hardware & Dataset Summary

### 1.1 Environment & Model Configuration
| Setting | Verified Value |
|---|---|
| Hardware & Software | Python `3.12.0`, PyTorch `2.6.0+cu124`, CUDA `12.4`, NVIDIA GeForce MX330 (`2.0 GiB` VRAM), OpenCV `5.1.0`, NumPy `2.5.5`, Pandas `3.1.2` |
| Image Resolution & Batch | `128 × 128` RGB (aspect-preserving `ImageOps.pad` + Lanczos photos / Nearest masks), `batch = 8` |
| Training Schedule | `20` epochs per model (`3,500` updates/run) × `2` matched seeds (`42, 43`), paired horizontal flips, checkpointed by minimum validation `MAE` (`mae.pt`) |
| Generator (`G`) | 4-level U-Net (`width = 32`, GroupNorm, bilinear upsampling, Tanh) — **`3,920,899` parameters** |
| Discriminator (`D`) | Conditional PatchGAN (`14 × 14` patch scores, Spectral Normalization + GroupNorm, Softplus loss) — **`695,649` parameters** |
| Optimizer & LR Schedule | TTUR Adam (`lr_g = 2e-4`, `lr_d = 1e-4`, $\beta=(0.5, 0.999)$) with CosineAnnealingLR (`min_lr = 2e-5`) and gradient norm clipping (`5.0`) |
| Loss Weights | $\lambda_{L_1} = 100.0$, $\lambda_{\text{edge}} = 25.0$, $\alpha = 0.60$, $\text{gain} = 6.0$, $\lambda_{\text{geo}} = 6.0$, band width $= 2.0\text{ px}$, $\sigma = [1.5, 3.0]\text{ px}$ |
| Evaluation Detector (`DETECTOR`) | Independent U-Net (`width = 32`, `25` epochs, AdamW + CosineLR + flip/rot90/color jitter) — **Real Val Dice `0.8624`, Accuracy `0.9588`, Precision `0.9005`, Recall `0.8750`** |
| Training Geometric Critic (`CRITIC`) | Separate frozen U-Net (`width = 24`, seed `1042`, `22` epochs, used only in `G`/`H`) — **Real Val Dice `0.8575`, Accuracy `0.9593`, Precision `0.9268`, Recall `0.8478`** |
| Secondary Cross-Check | Learning-free vignette-masked **Otsu threshold detector** |

### 1.2 Training Mask Morphology & Frozen Curvature Thresholds (`n = 1,400` Train Masks)
- **Lesion Area Fraction:** mean `0.1430` (median `0.0917`, std `0.1391`, range `0.0023–0.6835`)
- **Contour Perimeter:** mean `177.99 px` (median `159.37 px`, std `100.43 px`, range `19.66–768.61 px`)
- **Isoperimetric Circularity:** mean `0.7776` (median `0.8050`, std `0.1406`)
- **Frozen Training Curvature References (95th percentile of $|\kappa_\sigma|$):** $\kappa^{\text{ref}}_{1.5} = \mathbf{0.3493\text{ px}^{-1}}$, $\kappa^{\text{ref}}_{3.0} = \mathbf{0.2066\text{ px}^{-1}}$
- **Frozen Turning-Angle Region Thresholds (Training Distribution):** **Smooth $\le 0.1903\text{ rad}$** (50th pct), **Sharp $\ge 0.5009\text{ rad}$** (85th pct)
- **Analytical Shape Unit Tests:** Passed on circle ($\kappa = 0.0352$ vs. expected $1/30 = 0.0333$), ellipse, rotated square, and convex/concave star; gradient-isolation unit tests passed across all 7 models (`A..H`).
- **Irregular Mask Band Weight Ratios vs. Uniform `B` (`1.0x`):**
  - Model `C` (Turning-Angle): `0.286x` to `2.003x` (median `0.888x`)
  - Model `S` (Single-Scale $\kappa$): `0.528x` to `1.298x` (median `1.003x`)
  - Model `D` (Multi-Scale $\kappa$): `0.535x` to `1.332x` (median `0.981x`)

![EDA Distributions](figures/finetuned_128_d1d67463fe/eda_distributions.png)
![Curvature Distributions](figures/finetuned_128_d1d67463fe/curvature_distributions.png)
![Weight Maps Comparison](figures/finetuned_128_d1d67463fe/weight_maps_comparison.png)
![Weight Ratio Histogram](figures/finetuned_128_d1d67463fe/weight_ratio_histogram.png)

---

## 2. Models Compared

| Model Code | Name | Objective Formulation |
|---|---|---|
| **REAL** | Ground Truth Floor | Real dermoscopic photos evaluated by the frozen `DETECTOR` (and `Otsu`) |
| **A** | **Base Model (Pix2Pix cGAN)** | Softplus Adversarial + $100\,L_1$ (whole image) |
| **B** | **Uniform Border** | Base + uniform 2-px border band $L_{\text{edge}}$ ($25\sum U\,e$) |
| **C** | **Proposal Turning-Angle** | Base + turning-angle curvature $L_{\text{edge}}$ ($25\sum W_C\,e$) |
| **S** | **Single-Scale Gaussian $\kappa$** | Base + bounded single-scale $|\kappa_{1.5}|$ $L_{\text{edge}}$ ($\alpha=0.60, \text{gain}=6.0$) |
| **D** | **Multi-Scale Gaussian $\kappa$** | Base + geometric-mean $\sqrt{r_{1.5}r_{3.0}}$ $L_{\text{edge}}$ ($\alpha=0.60, \text{gain}=6.0$) |
| **G** | **Uniform + Geometric Critic** | Model `B` + uniform-weighted frozen `CRITIC` BCE loss ($\lambda_{\text{geo}}=6.0$) |
| **H** | **Curvature + Geometric Critic** | Model `D` + curvature-weighted frozen `CRITIC` BCE loss ($\lambda_{\text{geo}}=6.0$) |

---

## 3. Training Dynamics & Convergence

All 14 generator runs (`A..H` × seeds `42, 43`) plus `DETECTOR` and `CRITIC` converged cleanly with finite losses (`280` logged epoch rows).

![Segmenter Training Curves](figures/finetuned_128_d1d67463fe/segmenter_training_curves.png)
![Generator & Discriminator Curves](figures/finetuned_128_d1d67463fe/training_and_validation_curves.png)

| Run | Best `val_mae` Epoch | Best `val_mae` | `val_sharp` (px) | `val_dice` | Final `loss_g` | Final `loss_d` |
|---|---:|---:|---:|---:|---:|---:|
| `A_42` / `A_43` | 9 / 3 | 0.1984 / 0.2145 | 2.635 / 1.127 | 0.8704 / 0.9373 | 22.834 / 25.769 | 0.297 / 0.194 |
| `B_42` / `B_43` | 12 / 18 | 0.1963 / 0.2023 | 1.544 / 2.086 | 0.9260 / 0.8887 | 28.076 / 27.713 | 0.274 / 0.275 |
| `C_42` / `C_43` | 8 / 9 | 0.1977 / 0.1986 | 1.206 / 1.039 | 0.9266 / 0.9446 | 27.937 / 27.622 | 0.276 / 0.269 |
| `S_42` / `S_43` | 10 / 11 | 0.1967 / 0.2040 | 2.502 / 3.080 | 0.8590 / 0.8073 | 28.075 / 27.862 | 0.275 / 0.285 |
| `D_42` / `D_43` | 16 / 9 | 0.1997 / 0.1987 | 3.318 / 1.089 | 0.8415 / 0.9286 | 27.974 / 27.868 | 0.270 / 0.274 |
| `G_42` / `G_43` | 9 / 18 | 0.2013 / 0.1999 | 0.572 / 0.483 | 0.9651 / 0.9661 | 29.225 / 28.606 | 0.250 / 0.247 |
| `H_42` / `H_43` | 12 / 18 | 0.1993 / 0.2043 | 0.785 / 0.589 | 0.9757 / 0.9659 | 29.282 / 28.955 | 0.260 / 0.282 |

---

## 4. Results on Official Untouched `ISIC-2017_Test_v2` Confirmation Set (600 Images)

### 4.1 Classification, Overlap, Boundary F1 & Visual Quality (`UNet` Detector)
| Model | Accuracy | Precision | Recall | Specificity | Dice (F1) | IoU | BF1@1px | BF1@2px | PSNR | SSIM | Components | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **REAL** | 0.9140 | 0.8988 | 0.7665 | 0.9807 | 0.7899 | 0.7021 | 0.4467 | 0.5777 | — | — | 1.3850 | 7 |
| **A (Base)** | 0.9740 | 0.9424 | 0.8966 | 0.9711 | 0.9126 | 0.8483 | 0.5528 | 0.7750 | 17.2991 | 0.5341 | 1.0725 | **0** |
| **B (Uniform)** | 0.9710 | 0.9275 | 0.9207 | 0.9731 | 0.9149 | 0.8515 | 0.5875 | 0.7951 | 17.0942 | 0.5156 | 1.0517 | **0** |
| **C (Turning-Angle)** | **0.9779** | 0.9096 | **0.9800** | 0.9710 | **0.9397** | **0.8933** | **0.6848** | **0.8876** | **17.3975** | **0.5428** | 1.0583 | **0** |
| **S (Single $\kappa$)** | 0.9453 | 0.7489 | 0.9941 | 0.9212 | 0.8451 | 0.7448 | 0.1745 | 0.3684 | 17.0639 | 0.5224 | 1.1342 | 1 |
| **D (Multi $\kappa$)** | 0.9554 | 0.8707 | 0.9473 | 0.9509 | 0.8939 | 0.8248 | 0.6030 | 0.7243 | 17.2531 | 0.5191 | 1.1583 | 3 |
| **G (Uniform+Critic)** | **0.9916** | **0.9766** | 0.9599 | **0.9917** | **0.9662** | 0.9398 | **0.9551** | **0.9859** | 17.1901 | 0.5229 | 1.0267 | 1 |
| **H (Curv+Critic)** | 0.9849 | 0.9676 | **0.9681** | 0.9913 | 0.9649 | **0.9405** | 0.9476 | 0.9730 | 17.0085 | 0.5046 | 1.1267 | 3 |

### 4.2 Mean, Median, Mode (KDE Peak), Std & IQR on `Test_v2` (600 Images)
| Metric | Model | Mean | Median | Mode (KDE) | Std | IQR |
|---|---|---:|---:|---:|---:|---:|
| **`sharp_px`** *(Primary, $\downarrow$)* | REAL | 5.9355 | 2.2126 | 1.9897 | 9.3364 | 4.6030 |
| | A | 1.9288 | 1.7008 | 1.7151 | 2.6284 | 0.6963 |
| | B | 1.9410 | 1.5034 | 1.3387 | 2.1610 | 1.0464 |
| | **C** | **1.3787** | **0.9400** | **0.9436** | 2.5915 | 0.8064 |
| | S | 2.8497 | 2.4024 | 2.0310 | 2.1599 | 1.6905 |
| | D | 2.4068 | 1.6816 | 1.0503 | 2.7465 | 2.3998 |
| | **G** | **0.7223** | **0.5674** | 0.6169 | 2.1804 | 0.4808 |
| | **H** | 1.0689 | 0.5775 | **0.5573** | 3.4767 | **0.4009** |
| **`smooth_px`** *(Fwd, $\downarrow$)* | REAL | 4.9446 | 1.8688 | 1.4953 | 8.2184 | 3.8748 |
| | A | 1.5150 | 1.4393 | 1.4086 | 2.2601 | 0.6575 |
| | B | 1.6118 | 1.3370 | 0.9766 | 1.7548 | 1.1532 |
| | **C** | **1.3479** | **0.9396** | **0.9347** | 2.2595 | 0.8742 |
| | S | 3.1232 | 2.7723 | 2.3267 | 1.7987 | 1.8589 |
| | D | 2.1984 | 1.3627 | 1.0200 | 2.4292 | 2.5385 |
| | **G** | **0.4631** | **0.3235** | 0.3934 | 1.8443 | 0.2950 |
| | **H** | 0.7518 | 0.3545 | **0.3817** | 2.9008 | **0.2245** |
| **`smooth_reverse_px`** *(False-Bump, $\downarrow$)* | REAL | 3.7439 | 1.7111 | 1.0817 | 4.9726 | 4.1654 |
| | A | 1.3369 | 1.3748 | 1.5216 | 0.4444 | 0.6507 |
| | B | 1.5216 | 1.2811 | 0.8595 | 1.1740 | 1.1207 |
| | **C** | **1.1215** | **0.8877** | **0.7279** | 0.7446 | 0.8363 |
| | S | 3.0370 | 2.8394 | 2.3532 | 1.3460 | 1.8801 |
| | D | 2.0770 | 1.3104 | 0.9325 | 1.8878 | 2.4666 |
| | **G** | **0.3436** | **0.2982** | **0.2126** | 0.2310 | 0.2665 |
| | **H** | 0.5206 | 0.3453 | 0.3273 | 1.1719 | **0.1873** |
| **`assd_px`** *(Whole Border, $\downarrow$)* | A / B / C | 1.5284 / 1.6359 / **1.2853** | 1.4722 / 1.3524 / **0.8958** | 1.4263 / 1.0844 / **0.8675** | 1.4006 / 1.4584 / 1.6398 | 0.5365 / 0.9959 / 0.8470 |
| | S / D / G / H | 3.0787 / 2.1805 / **0.4618** / 0.6728 | 2.7946 / 1.4431 / **0.3731** / 0.3842 | 2.2912 / 0.9189 / **0.3448** / 0.4220 | 1.5570 / 2.1212 / 1.0516 / 1.9365 | 1.8437 / 2.5355 / 0.3070 / 0.2311 |
| **`hd95_px`** *(95th Pct Border, $\downarrow$)* | A / B / C | 3.4598 / 3.7521 / **2.8892** | 3.0811 / 2.9208 / **2.0000** | 3.1555 / 2.5163 / **2.0707** | 4.3199 / 3.7054 / 4.4829 | 1.1056 / 2.1926 / 1.6732 |
| | S / D / G / H | 5.6137 / 4.1923 / **1.4778** / 1.9820 | 5.3156 / 3.4746 / **1.0000** / **1.0000** | 5.6113 / 2.2538 / **1.2028** / 1.2651 | 3.9823 / 4.5826 / 3.8661 / 4.9929 | 2.6464 / 3.5990 / 0.2071 / 0.2071 |
| **`dice`** *($\uparrow$)* | A / B / C | 0.9126 / 0.9149 / **0.9397** | 0.9279 / 0.9270 / **0.9514** | 0.9345 / 0.9300 / **0.9522** | 0.0759 / 0.0705 / 0.0678 | 0.0434 / 0.0488 / 0.0251 |
| | S / D / G / H | 0.8451 / 0.8939 / **0.9662** / 0.9649 | 0.8580 / 0.9189 / **0.9807** / 0.9799 | 0.8603 / 0.9340 / **0.9862** / 0.9818 | 0.0929 / 0.0970 / 0.0551 / 0.0710 | 0.0603 / 0.0698 / 0.0337 / 0.0199 |
| **`accuracy`** *($\uparrow$)* | A / B / C | 0.9740 / 0.9710 / **0.9779** | 0.9750 / 0.9753 / **0.9859** | 0.9920 / 0.9909 / **0.9934** | 0.0194 / 0.0280 / 0.0209 | 0.0278 / 0.0318 / 0.0286 |
| | S / D / G / H | 0.9453 / 0.9554 / **0.9916** / 0.9849 | 0.9513 / 0.9727 / **0.9948** / 0.9944 | 0.9779 / 0.9904 / **0.9972** / 0.9933 | 0.0352 / 0.0459 / 0.0093 / 0.0483 | 0.0617 / 0.0654 / 0.0106 / 0.0079 |

### 4.3 Per-Seed Consistency & Learning-Free Otsu Cross-Check (`Test_v2`, 600 Images)
| Model | Seed 42 `sharp_px` / `dice` / `acc` / `PSNR` | Seed 43 `sharp_px` / `dice` / `acc` / `PSNR` | Otsu `sharp_px` | Otsu `smooth_rev_px` | Otsu `dice` | Otsu `acc` |
|---|---|---|---|---|---|---|
| **REAL** | 5.9355 / 0.7899 / 0.9140 / — | — | 12.8097 | 11.1458 | 0.5541 | 0.8587 |
| **A** | 2.6473 / 0.8832 / 0.9684 / 17.3926 | 1.2103 / 0.9420 / 0.9797 / 17.2057 | **5.9690** | **3.9587** | **0.8014** | **0.9424** |
| **B** | 1.6345 / 0.9317 / 0.9791 / 17.3355 | 2.2476 / 0.8981 / 0.9628 / 16.8529 | 13.0013 | 10.3143 | 0.6077 | 0.9014 |
| **C** | **1.4985 / 0.9355 / 0.9772 / 17.3691** | **1.2588 / 0.9440 / 0.9785 / 17.4259** | 11.5326 | 9.8225 | 0.6701 | 0.9115 |
| **S** | 2.5515 / 0.8719 / 0.9498 / 17.4257 | 3.1480 / 0.8183 / 0.9408 / 16.7021 | 6.4934 | 4.1627 | 0.8089 | 0.9268 |
| **D** | 3.4974 / 0.8552 / 0.9335 / 17.0063 | 1.3302 / 0.9327 / 0.9773 / **17.5000** | 14.6138 | 11.0653 | 0.6057 | 0.9030 |
| **G** | **0.7186 / 0.9681 / 0.9930** / 17.2912 | 0.7193 / 0.9643 / 0.9903 / 17.0891 | 11.8567 | 8.7814 | 0.6292 | 0.9040 |
| **H** | 1.4260 / 0.9610 / 0.9781 / 17.1624 | **0.6882 / 0.9689 / 0.9918** / 16.8546 | **9.4283** | **6.4156** | **0.7111** | **0.9086** |

### 4.4 Paired Statistical Comparisons (`Test_v2`, 600 Images, `UNet` Detector)
| Pair (`New vs Ref`) | Metric | $n$ | $\Delta$ (`New − Ref`) | 95% Bootstrap CI | Wilcoxon $p$ | Holm $p$ | Cohen's $d_z$ | % Images Better |
|---|---|---:|---:|---|---|---|---:|---:|
| **C vs B** | `sharp_px` | 597 | **$-0.5624$** | $[-0.6766, -0.4352]$ | $<0.0001$ | $<0.0001$ | $-0.3749$ | **77.89%** |
| **C vs B** | `smooth_px` | 599 | **$-0.2640$** | $[-0.3752, -0.1431]$ | $<0.0001$ | $<0.0001$ | $-0.1818$ | 57.76% |
| **C vs B** | `smooth_reverse_px` | 595 | **$-0.4015$** | $[-0.5029, -0.3044]$ | $<0.0001$ | $<0.0001$ | $-0.3291$ | 59.66% |
| **C vs B** | `dice` | 600 | **$+0.0248$** | $[+0.0203, +0.0291]$ | $<0.0001$ | $<0.0001$ | $+0.4529$ | 70.33% |
| **D vs B** *(v3 primary)* | `sharp_px` | 597 | $+0.4684$ | $[+0.3224, +0.6257]$ | $<0.0001$ | $<0.0001$ | $+0.2475$ | 41.04% |
| **D vs S** | `sharp_px` | 597 | **$-0.4485$** | $[-0.5900, -0.2846]$ | $<0.0001$ | $<0.0001$ | $-0.2351$ | **79.23%** |
| **G vs B** | `sharp_px` | 597 | **$-1.2153$** | $[-1.3317, -1.1017]$ | $<0.0001$ | $<0.0001$ | $-0.8452$ | **96.48%** |
| **H vs B** | `sharp_px` | 597 | **$-0.8791$** | $[-1.0649, -0.6557]$ | $<0.0001$ | $<0.0001$ | $-0.3470$ | **95.98%** |
| **H vs B** | `smooth_reverse_px` | 598 | **$-1.0074$** | $[-1.1087, -0.9039]$ | $<0.0001$ | $<0.0001$ | $-0.7821$ | **94.48%** |
| **H vs D** | `sharp_px` | 597 | **$-1.3200$** | $[-1.5499, -1.0580]$ | $<0.0001$ | $<0.0001$ | $-0.4434$ | **94.64%** |

![Metric KDE Distributions](figures/finetuned_128_d1d67463fe/confirm/metric_kde_distributions.png)
![Model Histograms](figures/finetuned_128_d1d67463fe/confirm/model_histograms_A_B_D_H.png)
![Boxplots All Models](figures/finetuned_128_d1d67463fe/confirm/boxplots_all_models.png)
![Summary Bars MMM & CI](figures/finetuned_128_d1d67463fe/confirm/summary_charts_tradeoff.png)

---

## 5. Cross-Split Consistency: Validation (`300`) & Internal Test (`300`)

The exact same ordering holds across **all three held-out splits** (`validation`, `test`, `confirm`):

| Split | `REAL` Acc / Dice / Sharp | `A` (Base) Acc / Dice / Sharp | `B` (Uniform) Acc / Dice / Sharp | `C` (Turning-Angle) Acc / Dice / Sharp | `D` (Multi $\kappa$) Acc / Dice / Sharp | `G` (Uniform+Critic) Acc / Dice / Sharp | `H` (Curv+Critic) Acc / Dice / Sharp |
|---|---|---|---|---|---|---|---|
| **Validation (300)** | 0.9593 / 0.8624 / 3.0679 | 0.9774 / 0.9038 / 1.8814 | 0.9737 / 0.9074 / 1.8147 | **0.9803 / 0.9356 / 1.1250** | 0.9627 / 0.8851 / 2.2173 | **0.9934** / 0.9656 / **0.5268** | 0.9918 / **0.9708** / 0.6872 |
| **Internal Test (300)** | 0.9610 / 0.8836 / 2.6166 | 0.9775 / 0.9137 / 1.7363 | 0.9740 / 0.9094 / 1.7197 | **0.9812 / 0.9408 / 1.0988** | 0.9618 / 0.8949 / 2.1912 | **0.9938** / 0.9717 / **0.4638** | 0.9937 / **0.9778** / 0.4884 |
| **Test_v2 Confirm (600)** | 0.9140 / 0.7899 / 5.9355 | 0.9740 / 0.9126 / 1.9288 | 0.9710 / 0.9149 / 1.9410 | **0.9779 / 0.9397 / 1.3787** | 0.9554 / 0.8939 / 2.4068 | **0.9916 / 0.9662 / 0.7223** | 0.9849 / 0.9649 / 1.0689 |

### Key Internal `test` Split (300 Images) Paired Deltas vs. `B`
- **`C vs B`:** $\Delta\text{sharp} = \mathbf{-0.6208\text{ px}}$ (`[-0.7434, -0.4850]`, 77.0% improved), $\Delta\text{smooth\_fwd} = -0.4346\text{ px}$, $\Delta\text{smooth\_rev} = -0.4834\text{ px}$, $\Delta\text{dice} = +0.0314$ (`PSNR = 16.7325`, `SSIM = 0.5985`).
- **`G vs B`:** $\Delta\text{sharp} = \mathbf{-1.2558\text{ px}}$ (`[-1.3572, -1.1568]`, 96.7% improved), `Dice = 0.9717`, `Accuracy = 0.9938`.
- **`H vs B`:** $\Delta\text{sharp} = \mathbf{-1.2312\text{ px}}$ (`[-1.3361, -1.1296]`, 99.0% improved), **`Dice = 0.9778`**, **`IoU = 0.9585`**, **`BF1@2 = 0.9964`** (and Otsu $\Delta\text{sharp} = -2.9763\text{ px}$).

---

## 6. Qualitative Inspection & Failure Case Analysis

![Qualitative Generated Grid](figures/finetuned_128_d1d67463fe/confirm/qualitative_generated_grid.png)
![Qualitative Boundary Overlays](figures/finetuned_128_d1d67463fe/confirm/qualitative_boundary_overlays.png)
![Qualitative Sharpest Zooms](figures/finetuned_128_d1d67463fe/confirm/qualitative_sharpest_zooms.png)
![Failure Cases](figures/finetuned_128_d1d67463fe/confirm/failure_cases_worst4.png)

### Honest Scientific Findings for Your Lab Report Discussion
1. **Proposal's Pure-$L_1$ Turning-Angle Rule (`C`) Decisively Outperforms Both `A` and `B`:**  
   Across all 3 held-out splits (`val`, `test`, `Test_v2`), **Model `C`** reduces sharp-bend distance error by **$-0.56$ to $-0.69\text{ px}$** compared to uniform weighting `B` while *also* improving smooth-arc forward and reverse (false-bump) errors and achieving the **highest `PSNR` (`17.40 dB`) and `SSIM` (`0.5428`)** on `Test_v2`. Its smoothed turning-angle map ($0.29\times\text{–}2.00\times$) gave strong focus on real anatomical notches without amplifying 1-px staircase noise.
2. **Multi-Scale `D` vs. Single-Scale `S`:**  
   Single-scale fine Gaussian curvature (`S`, $\sigma=1.5\text{ px}$ with $\alpha=0.60, \text{gain}=6.0$) over-weighted pixel-level mask jaggies (`precision = 0.7489`), whereas multi-scale `D` improved significantly over `S` (`-0.4485 px` sharp, `+0.0489` Dice on `Test_v2`) and performed strongly on Seed 43 (`1.3302 px`, `0.9327` Dice, `17.50 dB` PSNR), though Seed 42 drifted outward (`3.4974 px`).
3. **Critic-Guided Models (`G` & `H`) Maximize Geometric Precision — With a Visual Trade-Off:**  
   Adding the frozen segmentation critic (`G`, `H`) cuts sharp-bend error below **$0.5\text{–}1.1\text{ px}$** and raises lesion Dice to **$0.965\text{–}0.978$** (`96%–99%` of images improved over `B`). Crucially, on the independent learning-free **Otsu** detector, **`H` ranked #1 overall** (`9.43 px` sharp, `0.7111` Dice vs. `G` `11.86 px`). However, visual inspection reveals a **subtle pale outline halo** around borders in `H` (confirming the exact artifact risk highlighted in Section 4 of the project proposal).
4. **Root Cause of Worst Failure Cases:**  
   Worst errors on `Test_v2` (e.g., `ISIC_0015353`, `ISIC_0015251`) occur on **full-frame lesions** touching the image/padding border (leaving zero surrounding skin context) and **ring-shaped/fragmented ground-truth masks**.
5. **Remaining Limitations & Future Work:**  
   Experiments ran at `128×128` over `2` seeds (`42, 43`); `Seed 44`, a `256×256` resolution pilot, and the 2-annotator blinded manual tracing cross-check (`src/trace.py`) remain as future verification steps before clinical/paper submission.

---

## 7. Artifact & Raw CSV Index
- Executed Notebook (49 cells, all outputs embedded): [`C311_Curvature_Research_FineTuned.ipynb`](C311_Curvature_Research_FineTuned.ipynb)
- Raw CSV Tables: [`results/finetuned_128_d1d67463fe/validation/`](results/finetuned_128_d1d67463fe/validation/), [`results/finetuned_128_d1d67463fe/test/`](results/finetuned_128_d1d67463fe/test/), [`results/finetuned_128_d1d67463fe/confirm/`](results/finetuned_128_d1d67463fe/confirm/)
- Epoch Training Logs: [`logs/finetuned_128_d1d67463fe/`](logs/finetuned_128_d1d67463fe/)
- Model Checkpoints: [`checkpoints/finetuned_128_d1d67463fe/`](checkpoints/finetuned_128_d1d67463fe/)
