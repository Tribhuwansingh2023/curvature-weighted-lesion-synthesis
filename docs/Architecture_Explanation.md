# Architecture

| Part | Your project (kept) | Official Pix2Pix defaults (recalled; check the repo) |
|---|---|---|
| Generator | 4-level U-Net, width 32, GroupNorm, bilinear up | 8-level `unet_256`, BatchNorm, dropout |
| Discriminator | conditional PatchGAN, 4 conv stages + head, GroupNorm | 70×70 PatchGAN, BatchNorm |
| Losses | softplus GAN + 100·L1 | vanilla GAN + 100·L1 |
| Optimiser | Adam 2e-4, β = (0.5, 0.999) | same |

So it is a **Pix2Pix-style** model, not a reproduction of the official one. Keeping it isolates the effect of the weight map and keeps your earlier work relevant.

## Changes in v3
- Same for all models: unchanged generator, discriminator, preprocessing, split, batch order, flips.
- New maps S and D; optional critic term (G, H).
- New evaluation detector (40 epochs, augmentation) and matching critic. Old and new numbers are therefore **not** directly comparable.
- Metrics: both regions measured mask→detection; ASSD, HD95, BF1, IoU, curvature error, SSIM, PSNR.
- Primary checkpoint: minimum validation L1.

The unchanged seed does not guarantee bit-identical GPU training (bilinear upsampling on CUDA is not deterministic).
