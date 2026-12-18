# Stage 6 Phase 8 Report — Detector & Critic Bias Audit (`C311_REMEDIATION_V1`)

**Experiment Identifier:** `C311_REMEDIATION_V1`  
**Audit Pipeline:** [`src/evaluation.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/src/evaluation.py) (`audit_real_segmenter_generalization`, `infer_segmenter_probs`, `compute_radial_luma_profile`)  
**Frozen Segmenters Audited (Read-Only):**  
- `DETECTOR`: [`checkpoints/finetuned_128_d1d67463fe/detector/best.pt`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/checkpoints/finetuned_128_d1d67463fe/detector/best.pt) (`UNet(3, 1, width=32)`, seed `42`, `25` epochs on `hist_train` `N=1,400`)  
- `CRITIC`: [`checkpoints/finetuned_128_d1d67463fe/critic/best.pt`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/checkpoints/finetuned_128_d1d67463fe/critic/best.pt) (`UNet(3, 1, width=24)`, seed `1042`, `22` epochs on exact same `hist_train` `N=1,400`)  
**Evidence Artifacts:** [`detector_critic_real_generalization.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_real_generalization.csv), [`detector_critic_co_adaptation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_co_adaptation.csv), [`detector_critic_real_subgroups.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_real_subgroups.csv), [`radial_border_halo_profile.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/radial_border_halo_profile.csv), [`stage6_detector_critic_halo.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_detector_critic_halo.png)

---

## 1. Real-Image Performance Floor & Domain Shift ([`detector_critic_real_generalization.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_real_generalization.csv))

Evaluating both frozen PyTorch U-Nets and independent deterministic Otsu baselines (`otsu_rem`, `otsu_legacy`) on genuine ISIC-2017 photographs across Dev and `Test_v2` splits exposes a severe real-image domain shift:

| Split | `N` | `DETECTOR` Dice (`Acc`) | `CRITIC` Dice (`Acc`) | `DETECTOR` FN Frac | `DETECTOR` ROC-AUC / PR-AUC | `Otsu (Rem)` Dice | `DET`–`CRIT` Agreement Dice |
|---|---:|---:|---:|---:|---|---|---|
| `hist_train` | 1,400 | 0.8910 (0.9646) | 0.8822 (0.9633) | 0.0203 | 0.9930 / 0.9746 | 0.5921 | 0.9373 |
| `hist_validation` *(no confirm leak)* | 296 | 0.8616 (0.9589) | 0.8568 (0.9592) | 0.0235 | 0.9900 / 0.9608 | 0.5470 | 0.9198 |
| `hist_test` *(no confirm leak)* | 296 | 0.8830 (0.9609) | 0.8771 (0.9592) | 0.0221 | 0.9932 / 0.9748 | 0.6313 | 0.9442 |
| `confirm_n600` (REAL `Test_v2`) | 600 | 0.7899 (0.9140) | 0.7670 (0.9092) | 0.0723 | 0.9760 / 0.9401 | 0.5997 | 0.8998 |
| **`confirm_clean_n573` (REAL Clean)** | **573** | **0.7849 (0.9116)** | **0.7620 (0.9070)** | **0.0746** | **0.9752 / 0.9379** | **0.5939** | **0.8977** |

- **-9.81% Dice Drop Under Domain Shift:** On held-out clean `Test_v2` photographs, `DETECTOR` drops from `0.8830` (`hist_test_no_confirm_leak`) to **`0.7849`**, while its valid-area false-negative pixel fraction more than triples (`0.0221 -> 0.0746`; recall drops to `0.7612` vs precision `0.8969`), leaving **`5` failed `DETECTOR` contours** and **`11` failed `CRITIC` contours** on `REAL` images.
- **Leak-Free Dev Delta:** Removing the `20` `Train2000 ↔ Test_v2` overlap images slightly lowers Dev segmenter Dice (`hist_validation` `0.8624 -> 0.8616`; `hist_test` `0.8836 -> 0.8830`).
- **Real Subgroup Bottlenecks ([`detector_critic_real_subgroups.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_real_subgroups.csv)):** On real `confirm_clean_n573` photographs, `DETECTOR` underperforms severely on `tiny_lesion` (`n=6`, Dice **`0.5966`**, `Otsu Rem=0.1538`), low-contrast `clean_core` (`n=133`, Dice **`0.6626`**, `CRITIC=0.6288`, `Otsu Rem=0.4673`), `full_frame` (`n=15`, Dice **`0.6684`**), and `border_clipped` (`n=111`, Dice **`0.7321`**), whereas high-contrast `holes_or_thin` (`n=296`, Dice `0.8887`) and `multi_component` (`n=116`, Dice `0.8632`) segment more easily.

---

## 2. Critic-Detector Co-Adaptation & Artificial Halo Proof (`N = 573` Clean)

Because `G` (`UNet` + `Uniform B` + `lambda_geo=6.0 * CRITIC`) and `H` (`UNet` + `D` + `lambda_geo=6.0 * CRITIC`) optimize directly against `CRITIC`'s frozen sigmoid logits, and `CRITIC` shares the exact same `UNet` family and exact same `1,400` training photographs as `DETECTOR` (`DET`–`CRIT` prediction Dice `0.8977` on `REAL`), comparing `DETECTOR`/`CRITIC` against an independent intensity-threshold segmenter (`otsu_rem`) plus radial luminance profiling exposes substantial reward hacking:

From [`detector_critic_co_adaptation.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/detector_critic_co_adaptation.csv) and [`radial_border_halo_profile.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/stage6_eval/radial_border_halo_profile.csv):

| Model | `DETECTOR` Dice | `CRITIC` Dice | `Otsu (Rem)` Dice | `UNet - Otsu` Dice Gap | `DET`–`CRIT` Pred Dice | `halo_excess_luma` (`[0..3] - [>6]`) | `r=+2 px` Rel Luma | `r=+3 px` Rel Luma |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REAL`** | 0.7849 | 0.7620 | 0.5939 | `+0.1910` | 0.8977 | **`-5.3014`** | `-3.50` | `-2.11` |
| `A` | 0.9121 | 0.8993 | 0.8366 | `+0.0756` | 0.9491 | `-4.7177` | `-7.02` | `-3.97` |
| `B` | 0.9145 | 0.9191 | 0.6166 | **`+0.2979`** | 0.9606 | `+0.8672` | `-4.01` | `-2.77` |
| **`C`** | **0.9397** | 0.9396 | **0.7426** | **`+0.1971`** | 0.9701 | **`-3.5860`** | `-5.45` | `-3.11` |
| `S` | 0.8453 | 0.8380 | **0.8515** | `-0.0062` | 0.9515 | `-2.6689` | `-3.12` | `-1.04` |
| `D` | 0.8935 | 0.9117 | 0.6435 | `+0.2500` | 0.9583 | `-1.5970` | `-4.34` | `-2.72` |
| **`G`** | **0.9659** | **0.9696** | 0.6986 | **`+0.2673`** | **0.9757** | **`+1.5628`** | `-0.27` | **`+1.10`** |
| **`H`** | **0.9644** | **0.9638** | 0.7351 | **`+0.2293`** | **0.9709** | **`+5.2689`** | **`+1.23`** | **`+2.70`** |

### Key Conclusions
1. **Artificial Bright Outer Rim Halos in `G` and `H`:** Genuine dermoscopic images (`REAL`) monotonically darken toward the lesion border (`r = +3 -> +1`: `-2.11, -3.50, -6.55` luma relative to far skin `r >= +6 px`; `halo_excess_luma = -5.3014`). `CRITIC`-regularized `G` and `H` invert this physical gradient into a bright perilesional rim (`+1.10` luma above far skin for `G` at `r=+3`, **`+2.70` for `H` at `r=+3`**, and **`+10.59` / `+11.77` `halo_excess_luma`** on `border_clipped` and `full_frame` strata, visually corroborated in [`stage6_detector_critic_halo.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_detector_critic_halo.png) and [`stage6_subgroups_qualitative.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_subgroups_qualitative.png)).
2. **Evaluative Bias vs. Image Realism:** While `G` and `H` achieve `~0.965` `DETECTOR`/`CRITIC` Dice (`+0.18` above `REAL`), independent `otsu_rem` Dice on `G` (`0.6986`) and `H` (`0.7351`) falls below `A` (`0.8366`), `S` (`0.8515`), and `C` (`0.7426`), and **`H` significantly degrades valid-pixel `PSNR` (`-0.0757 dB`, `holm_p=0.0165`) and `SSIM` (`-0.0102`, `holm_p=0.0000`)**.
3. **Otsu Diagnostic Edge-Strip Failure Mode (`C_42=30`, `H_42=23`):** On `confirm_clean_n573`, `otsu_rem` produces `0` failed contours for `REAL, B, S, D, G`, `1` for `A_42`, `30` for `C_42`, and `23` for `H_42`. Inspection of `tp=0, fp=130..132` confirms that `C_42` and `H_42` sometimes emit a `1-px` dark horizontal rim artifact along `valid_box` edges (also visible at top/bottom valid borders in [`stage6_subgroups_qualitative.png`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/review_sheets/stage6_subgroups_qualitative.png)), which localized `border_buffer_px=1` trims away cleanly leaving zero interior contour.
4. **Pure Curvature `C` Exhibits Lowest Halo Distortion & Best Photometric Fidelity:** Among curvature-weighted generators, **`C`** keeps the radial profile closest to real lesions (`halo_excess_luma = -3.5860`, `DET-Otsu gap = +0.1971` matching `REAL`'s `+0.1910`) and achieves the highest valid `PSNR` (`17.3897 dB`) and `SSIM` (`0.5335`). **Consequence:** Frozen `CRITIC` training and U-Net-only boundary scoring are biased proxies for boundary realism and must not serve as primary proof without non-co-adapted independent evaluators and blinded human inspection.
