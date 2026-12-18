# Protocol (fix before the research run)

**Primary comparison:** D vs B. **Metric:** sharp_px. **Detector:** unet. **Checkpoint:** minimum validation L1.

**Success requires all of:**
1. Image-bootstrap 95 % interval of D − B sharp_px below 0.
2. Seed t-interval also below 0.
3. Upper bound of D − B smooth_px below 0.10 px.
4. Otsu and manual traces do not point the other way.

The 0.10 px margin is an engineering tolerance chosen after seeing earlier results and before any v3 result. Get your mentor's agreement, and if B's seed spread on **validation** shows it is unrealistic, change it before opening the confirmation set.

**Ablation:** A, B, C, S, D (same everything except W); G, H add the critic term. **Seeds:** 42, 43, 44; more if effects are small. **Split:** your 1400/300/300.

**Tuning:** validation only. Settings λ_geo, α and σ are part of the run identity, so changing them retrains every model. Never tune on `test` or `confirm`.

**Confirmation set:** the official ISIC 2017 test data (600 images), unused in your earlier work. Archive names expected by the notebook: `ISIC-2017_Test_v2_Data.zip` and `ISIC-2017_Test_v2_Part1_GroundTruth.zip`; confirm them on the official data page. Run it once.

**256 × 256:** separate experiment with `size: 256`, all models retrained. Do not mix with 128 results.

**Manual check:** 20 images × B, S, D, shuffled and coded; trace without seeing labels. Better if a second person traces too.

**Reporting:** all seeds, all images, failure counts, the REAL floor, and negative results.
