# Audit of earlier results

## Verified from your files (test split, 300 images, 3 seeds)
| Model | Dice | Sharp px | Smooth px (old reverse direction) |
|---|---|---|---|
| A | 0.9153 | 1.624 | 1.216 |
| B | 0.9505 | 1.197 | 0.833 |
| C | 0.9432 | 1.323 | 1.057 |

| Seed | B sharp | C sharp | C − B |
|---|---|---|---|
| 42 | 1.477 | 1.142 | −0.335 |
| 43 | 0.872 | 0.814 | −0.058 |
| 44 | 1.243 | 2.014 | +0.771 |

B alone varies across seeds (SD about 0.31 px). C − B has mean +0.13 and SD about 0.58 px.

## Not verifiable
The Model D pilot values you listed (sharp B 0.870, C 0.954, D 0.820; smooth 0.525, 0.833, 0.758; Dice 0.972, 0.949, 0.955) are not in the upload: `curvature_v2_*` is absent and that notebook has no saved outputs. **Taken at face value**, D is 0.05 px better than B at sharp points, 0.23 px (about 44 %) worse on smooth arcs, and lower in Dice. That does not support D.

## Problems found
1. **Detector:** 0.847 Dice on real validation photos, but 0.92–0.96 on generated images. Its best epoch was the last one (15), so it was probably under-trained. Generated images are easier to segment than real ones.
2. **Mixed directions:** sharp error was mask→detection, smooth error detection→mask.
3. **Weighted L1 is indirect:** it matches photo pixels near the border; where the photo edge is soft or differs from the tracing, it does not ask for an edge at the mask.
4. **Selection:** the v2 "border" rule picks checkpoints using the evaluation detector and the measured error.
5. **Image quality:** saved comparisons show smooth, nearly textureless images. Border scores say nothing about realism.
6. **Test reuse:** the test split has been examined.

## Causes of the seed-44 result
Not established. GAN instability, curvature-weight noise, detector bias and checkpoint choice are all possible. S/D (bounded weights), several seeds, the Otsu check and manual tracing are there to separate them.
