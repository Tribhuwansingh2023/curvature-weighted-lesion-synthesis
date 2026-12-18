# Blinded Two-Annotator Human Study Instructions (`C311_REMEDIATION_V1`)

## 1. Scientific Scope & Blinding
- **Research question:** Do different image generation variants better preserve small lesion boundary irregularities (convex outward tips and concave inward notches) on generated dermoscopic skin images?
- **No medical diagnosis:** You are tracing visible pigmentation/texture boundaries strictly for boundary geometry comparison. **Do NOT score or record clinical diagnoses.**
- **Blinding:** Every PNG in `blind_images/` (`img_0000.png` ..) is randomized across `4` anonymized sources and stripped of model names, seeds, and ISIC IDs. Do **not** inspect `../sealed/key_do_not_open.csv` until all annotations from both annotators (`R1`, `R2`) are finalized.
- **Fixed display scale:** All images are rendered cleanly at `512×512` (`display_scale = 4×` over `128×128`). Trace at this exact window scale (`--scale 4`).

## 2. Boundary Tracing Criteria
1. **Outer Foreground Components (`OUTER`, yellow):** Click sequentially along the visible outer lesion border. Press `A` to commit each closed polygon if the lesion contains multiple separated islands.
2. **Interior Holes (`HOLE`, red):** If an uninvolved bright skin island lies completely inside the lesion loop, switch mode (`M`) to `HOLE`, click its inner boundary, and press `A` to cut it out.
3. **Border-Clipped Open Curves (`OPEN_CURVE`, cyan):** When a lesion exits the valid active skin frame (marked outside dark letterbox padding, if present), switch to `OPEN_CURVE`, start right on the valid boundary exit, trace strictly inside the visible skin border back to the second valid boundary exit, and press `A`. (Optionally click once inside the lesion side if prompted; do NOT trace along artificial outer canvas edges.)
4. **Inward Notches & Outward Tips (`NOTCH_LANDMARK` blue / `TIP_LANDMARK` green):**
   - **Outward tip:** Narrow convex protrusion jutting sharply outward from the main lesion perimeter into normal skin.
   - **Inward notch:** Sharp concave V/U indentation cutting inward from the lesion perimeter into pigmented territory.
   - Mark visible notches/tips cleanly using landmark clicks (`M` to toggle mode) so inter-annotator agreement can count both contour error (`sharp_px`, `inward_notch_px`, `outward_tip_px`) and landmark count agreement.

## 3. Running an Annotator Session
```bash
python -m src.human_eval trace --package <STUDY_DIR> --annotator R1 --scale 4
python -m src.human_eval trace --package <STUDY_DIR> --annotator R2 --scale 4
```
Controls: `Left-Click` add point | `M` cycle mode | `A` accept component | `U` undo | `R` reset image | `Enter` save & next | `Q` save & quit.
