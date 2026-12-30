# London V19 lighting, texture and shadows

**Selected London baseline for subsequent experiments: V19Mix.** Use the complete profile in `v19/V19Mix.scene.json` and compare against `v19/V19Mix-English.mp4`. Keep the V18 A+B plate, original English window, 85% placement and 24 fps delivery fixed. V18 A+B remains the control for reproducing the V19 trials. Production defaults are unchanged.

This experiment uses the existing V18 A+B London plate, Parth's original English window at frame 437, the prepared 25 Hz source analysis and a 24 fps delivery with the baseline audio packets. The unchanged plate includes all four V18 pigeon performances. The photographic guide is used only for comparison. These are shot-specific controls for a locked presenter crop, disabled by default in the renderer.

| Version | Additional profile values | What to inspect |
| --- | --- | --- |
| V19A | face_light 1.0 | Smooth scalar lighting from the surface normals, skin mask and vertical falloff. Reduce chin and wall-side cheek exposure and lift dark under-jaw skin. |
| V19B | supported_texture 1.0 | Two bands of current-frame luma limited by matching five-frame evidence from the original 60 fps source. Suppress strong edges, eyes, mouth, unsupported and fast-moving regions. |
| V19C | cloth_depth 1.0 | Reshape navy midtones using normals, cloth folds and darker pixels next to bright accessories. Preserve the black floor. |
| V19Mix | A 0.90, B 1.00, C 0.80 | Balance the lighting shift and the increased visibility of knit. |

A and C require normals. B requires the native detail cache. None of the controls changes alpha, retimes the performance or generates facial features. Feature protection uses calibrated row ranges and soft source masks. Recalibrate before changing the source or crop. The C contact term is an image-space estimate, not a geometric shadow simulation.

## Reproduce

1. Copy profiles.py, render.sh and the updated shared/scene_render package into /data/scene-dec10/scenes/london-e5-v19 on the XE7740, alongside the existing london-e5-v18 directory. Check GPU availability and adjust the slots in render.sh if needed. Run bash render.sh there. For a single treatment use bash render.sh V19B 2 with the desired label and GPU.
2. Copy the four MP4s and matching scene JSONs into the v19 review folder beside v18 and reference. With EXP pointing to this directory of scripts, run the following from that review folder using FFmpeg, ffprobe, NumPy and OpenCV.

```sh
python "$EXP/publish.py"
python "$EXP/reference.py"
python "$EXP/motion.py"
cp "$EXP/review.html" index.html
```

The publisher compares the complete source and scene audit against V18 with just the requested profile changes, then checks exact audio packet hashes, duration, dimensions, fps and frame count. The grid uses frame 115. The separate motion comparison uses synchronized crops and a static photo.

## Interpretation

Reference JSON pairs the median Rec. 709 luma and high-pass standard deviation in each patch after matching the photo resolution. The expression differs in the AI reference. High-frequency variation can include noise. Treat this as a guide to tonal and texture differences.

Stability JSON uses all 359 adjacent pairs for the largest mean step relative to V18. For each region the other temporal measures use the same 180 lowest-change V18 pairs across the five videos. Head patches follow a V18 template and sweater patches are fixed. The correlation of high-pass patches normalized by their standard deviation helps distinguish extra texture contrast from pattern changes. Genuine motion and encoding still influence these measures. The photo has no temporal score.

Mix was the closest overall. At the comparison pose the shaded cheek moved from 137 to 131 against 131 in the photo. The sweater showed stronger texture, with a small increase in the risk of shimmer. In the outer knit patch, normalized adjacent-frame correlation was 0.898 for V18 and 0.896 for Mix. The chin remained brighter and the skin and sleeves softer than the reference. No default profile was promoted.
