# Fine-Tuned Research Run Report (research_all)
- **Evaluation Detector on REAL Validation Photos:** Dice=0.8624, Acc=0.9588, Prec=0.9005, Rec=0.8750

## Internal Test Split (300 images) Summary vs Uniform Border Model B
- **C vs B:** Δsharp = -0.6208 px (95% CI upper=-0.4850, improved=True) | Δsmooth_fwd = -0.4346 px | Δsmooth_rev = -0.4834 px (both non-inferior=True)
- **D vs B:** Δsharp = +0.4740 px (95% CI upper=+0.6970, improved=False) | Δsmooth_fwd = +0.6016 px | Δsmooth_rev = +0.4861 px (both non-inferior=False)
- **G vs B:** Δsharp = -1.2558 px (95% CI upper=-1.1568, improved=True) | Δsmooth_fwd = -1.2537 px | Δsmooth_rev = -1.3382 px (both non-inferior=True)
- **H vs B:** Δsharp = -1.2312 px (95% CI upper=-1.1296, improved=True) | Δsmooth_fwd = -1.2387 px | Δsmooth_rev = -1.3218 px (both non-inferior=True)
- **S vs B:** Δsharp = +1.1144 px (95% CI upper=+1.2894, improved=False) | Δsmooth_fwd = +1.5941 px | Δsmooth_rev = +1.5864 px (both non-inferior=False)

## Official Confirmation Set (`ISIC-2017_Test_v2`, 600 images) Summary vs Uniform Border Model B
- **C vs B:** Δsharp = -0.5624 px (95% CI upper=-0.4352, improved=True) | Δsmooth_fwd = -0.2640 px | Δsmooth_rev = -0.4015 px (both non-inferior=True)
- **D vs B:** Δsharp = +0.4684 px (95% CI upper=+0.6257, improved=False) | Δsmooth_fwd = +0.5856 px | Δsmooth_rev = +0.5605 px (both non-inferior=False)
- **G vs B:** Δsharp = -1.2153 px (95% CI upper=-1.1017, improved=True) | Δsmooth_fwd = -1.1454 px | Δsmooth_rev = -1.1760 px (both non-inferior=True)
- **H vs B:** Δsharp = -0.8791 px (95% CI upper=-0.6557, improved=True) | Δsmooth_fwd = -0.8621 px | Δsmooth_rev = -1.0074 px (both non-inferior=True)
- **S vs B:** Δsharp = +0.9087 px (95% CI upper=+1.0442, improved=False) | Δsmooth_fwd = +1.5114 px | Δsmooth_rev = +1.5013 px (both non-inferior=False)