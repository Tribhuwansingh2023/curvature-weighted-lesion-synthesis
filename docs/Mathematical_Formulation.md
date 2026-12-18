# Mathematical formulation

## In simple words
Look at the mask outline. Find where it turns sharply. Give generator mistakes near those places a bit more weight. Keep the **total** weight the same as uniform weighting, so only its distribution changes.

## Symbols
x mask; y real photo; ŷ = G(x); D discriminator; e_p mean absolute RGB error at pixel p; B band of pixels within 2 px of the contour (at 128); σ smoothing scale.

## Losses
    L_D = ½[ sp(−D(x,y)) + sp(D(x,ŷ)) ],  sp(z) = log(1+eᶻ)
    L_A = sp(−D(x,ŷ)) + 100·mean(e)
    L_B, C, S, D = L_A + 25·Σ_p W_p e_p
    L_G, H = L_B or L_D + λ_geo·Σ_p W_p BCE(T(ŷ)_p, x_p)      (W = U for G, D's map for H)

## Curvature and weights
    κ_σ = (u′v″ − v′u″) / (u′² + v′²)^{3/2}     (Gaussian derivatives along arc length)
    r_σ = min(|κ_σ| / κref_σ, 1),   κref_σ = 95th percentile on training masks
    single: r = r_σ1        multi: r = √(r_σ1 · r_σ2)
    U = B/ΣB,   R = B(1+4r),   W = (1−α)U + α·R/ΣR

Each contour value is copied to band pixels by nearest contour point. ΣW = 1 and W ≥ 0.75·U.

## Pseudocode
    for each training mask:
        contour = resample(largest external contour, 1 px)
        for σ in (1.5, 3.0): r[σ] = clip(|curvature(contour, σ)| / κref[σ], 0, 1)
        r = r[1.5] (S)  or  sqrt(r[1.5]·r[3.0]) (D)
        band = pixels within 2 px of contour
        R = band·(1 + 4·r_of_nearest_contour_point)
        W = 0.75·band/sum(band) + 0.25·R/sum(R)

## Why these choices
- |κ|: convex and concave bends count equally.
- Gaussian derivatives: κ has a known value on a circle (1/r), so it can be tested.
- Geometric mean: asks for support at both scales; it can also suppress real fine spikes.
- λ_L1 = 100 follows Pix2Pix. 25, α, gain 4, σ and λ_geo are design choices to validate, not literature optima.

## Does weighted L1 enforce geometry?
Not directly. It enforces colour agreement near the border. G and H test a term that directly rewards an edge at the mask position, through a frozen critic. The critic resembles the evaluation detector (same data and family), so G/H gains need the Otsu and manual checks.
