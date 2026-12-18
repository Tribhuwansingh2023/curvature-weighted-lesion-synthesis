# Research gap

**Statement to use:** "In the literature we searched, we did not find a study that applies curvature-weighted training to mask-conditioned skin lesion synthesis and reports border error separately for high-curvature and smooth regions."

Search: web search on 16 Dec 2026, mostly abstracts and excerpts. It was **not** a systematic review of IEEE Xplore, PubMed, Scopus or Google Scholar. Do that before submission.

| Question | Finding |
|---|---|
| Has the problem been addressed? | Partly. Mask2Lesion reports lesions staying inside the mask; Mask2Derm (preprint) reports shape consistency by Dice/IoU. Overlap scores can hide small border errors. |
| Curvature weighting for lesion synthesis before? | Not found in this search. |
| Curvature methods mainly for segmentation? | Yes, in what was found (DACMC, bending loss, weighted curvature). |
| Sharp and smooth regions evaluated separately? | Not found in the synthesis papers checked (excerpts only). |
| Is multiscale curvature weighting defensible? | As an adaptation to test, not as a new curvature method (CSS dates to 1992). |
| Distinct from boundary-aware losses? | Distance and Hausdorff losses weight by distance to the border; D weights by where the border bends. The difference is narrow. |

The hypothesis that ordinary cGANs smooth away fine border detail is **not yet shown** for your setup. Test it: compare sharp and smooth errors of A on real-mask inputs with the REAL detector floor.
