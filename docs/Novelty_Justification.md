# Novelty and how to defend it

| Type | Item |
|---|---|
| Established | cGAN, U-Net, PatchGAN, L1, boundary weighting, curvature, curvature scale space |
| Adaptation | curvature-scaled boundary weights inside a generator's L1 loss; frozen-segmenter consistency term (as in structure-aware GANs) |
| Proposed contribution | bounded, two-scale mixture (model D) |
| Experimental contribution | A/B/C/S/D(/G/H) ablation over seeds, separate sharp/smooth errors, real-photo floor, second detector, manual check |

**Never say** "first", "novel loss that preserves borders", or "clinically valid".

**30-second pitch:** "Boundary weighting is known. We ask a narrower question: if a mask-to-lesion GAN is told where the border bends, does it follow those bends better without harming smooth parts? We isolate that with identical models that differ only in the weight map, and we report it even if the answer is no."

## Likely questions
- **Why not C?** It improved two seeds and failed badly on one. It has no floor on per-pixel weight.
- **Why α = 0.25?** A conservative starting value, not an optimum: at least 75 % of uniform weight stays everywhere.
- **Then D is almost B?** Yes. Weights differ by only about ±20–65 %, so expect a small effect. That is why seed variation matters.
- **Is multiscale useful?** Only D vs S answers this.
- **Is 3 seeds enough?** No for small effects. With seed spread near 0.3 px, a 0.05 px gain cannot be established. More seeds are needed.
- **If D loses?** The contribution becomes a controlled negative result plus the evaluation protocol. That is defensible.
