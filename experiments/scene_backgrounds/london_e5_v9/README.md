# London E5 V9

**Approved London baseline — V9E.** Use the 30-second `v9/motion/London-E5-V9E.mp4` as the reference for future London tests. Retain the updated Parth translation at 85%, the 36 px rightward shift, V4C half-strength facial grain, V8C daylight timing and all four V9 treatments. V8C remains the historical control for reproducing the comparisons below.

## Proposed independent tests against V9E

- **V10A — Terrace lighting.** Test a broad lift on sky-facing stone and sill tops to motivate the existing frontal fill. Keep the grade fixed to scene geometry and off the presenter.
- **V10B — Reflected light on clothing.** Replace part of the narrow edge wrap with broad sky and paving reflections on the knit, protected by skin and accessory masks.
- **V10C — Motion at the silhouette.** Test velocity-directed exposure integration on moving sleeve boundaries using aligned foreground color and coverage. Preserve stationary edges and fall back to V9E where tracking is uncertain.

Keep V9E's face and hands unchanged. Compare each treatment separately at identical timestamps before combining any changes.

Use the staged E5 V8 experiment and updated 85% Parth input. The renderer runs sequentially from frame zero through 560 to preserve temporal state, writing six lossless 1920×1080 frames per sample at 25 fps (120, 200, 320 and 560). V8C is a fresh render of the H pass before video compression. All treatments retain V4C half facial grain and the V8C daylight curve.

| Pass | Change relative to V8C | Still review |
| --- | --- | --- |
| V9A | Focus by region, estimated from this locked terrace shot | Best isolated improvement. More texture in local brick and rail, softer distant bridge. |
| V9B | Directional light from the open side and bounce from the wall | Subtle on face, easier to see on dark sleeves. |
| V9C | Adaptive edge recovery and softness driven by nearby mattes | Small effect at viewing size. Check motion before adoption. |
| V9D | Tone response and vignette | Slightly flatter sweater. |
| V9E | A through D with Parth shifted 36 px right | Preferred framing. The shift also changes the background behind the silhouette, so this comparison cannot isolate its effect. |

## Reproduce

From the project root with the generated V8 files in place, run locally with Python 3, OpenCV and NumPy.

```sh
scene=artifacts/review/scene-dec10/london-wan-stills/london-e5-05
mkdir -p "$scene/v9/stills"
cp experiments/scene_backgrounds/london_e5_v9/{build.py,look.py,run.sh,review.py,viewer.html} "$scene/v9/"
cd "$scene"
python3 v9/build.py
```

The builder derives the renderer from the generated v8/render.py, passes.py, variants.py and weather.csv. Copy v9/{render.py,passes.py,variants.py,weather.csv,look.py,run.sh} to /data/scene-dec10/scenes/london-e5-v9 on the XE7740 with V8 assets staged as in run.sh. Run `bash run.sh` there. Copy stills/*.png back to local v9/stills/. From the local scene directory run `python3 v9/review.py` with v8/London-E5-V8C-H.mp4 available.

Open v9/London-E5-V9.html offline. Space toggles the control and arrow keys cycle treatments. Use full-frame toggling for V9E because the shift breaks alignment across the divider. The ZIP contains all original PNGs. These stills cannot establish temporal stability.

## 30-second motion test

Copy motion.py, motion.sh, check_motion.py, verify_motion.py and motion.html alongside the local v9 scripts. After running build.py, run `python3 v9/motion.py` from the scene directory. Transfer motion_render.py and motion.sh alongside the staged V9 files on the XE7740. Run `bash motion.sh` there. This retains the V8 writer and audio mapping and renders V9A and V9E from the same sequential pass.

Retrieve motion/London-E5-V9{A,E}.mp4 to local v9/motion/. Run `python3 v9/verify_motion.py` and `python3 v9/check_motion.py` from the local scene directory with FFmpeg and ffprobe on PATH. Open v9/motion.html with the sibling v8 and v9 media in place. The aligned comparison video uses a crop offset by 36 pixels for V9E and a single shared timeline. Use that file for frame-accurate review if simultaneous playback in the browser stutters.

The changes.csv rows correspond to transitions into frames 1 through 749. Each value measures mean absolute change of lightly blurred 8-bit grayscale pixels in a fixed rectangle. Presenter rectangles move with the V9E offset. Background rectangles remain fixed. The metric includes intentional motion and codec noise. Inspect peaks visually before attributing them to flicker.
