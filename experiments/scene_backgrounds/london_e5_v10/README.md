# London E5 V10 motion tests

V9E is the approved baseline. These are three independent trials at 1920 × 1080, 25 fps using the same 750-frame updated translation, 85% scale, 36 px placement offset, half facial grain, bird motion, daylight and audio. No Wan generation is required.

| Trial | What changes | Limitation |
| --- | --- | --- |
| V10A | Apply diffuse fill to the paving, sill tops, parapet and brick, synchronized to the V8C weather curve. | The masks follow this locked shot. They approximate the planes and can also affect objects passing through them. |
| V10B | Add up to 0.10 EV of cool sky, warm brick and neutral paving bounce on dark blue fabric. | The mask limits the test to outer shoulders and sleeves above the watch. It conservatively excludes the lower arms and center of the torso. |
| V10C | Integrate five samples of premultiplied sleeve color and opacity along the existing DIS flow. Keep the background fixed and use V9E at low confidence or low speed. | The 180° target assumes 90° of existing motion blur. Source shutter is unknown. |

All three reuse the V9E result on protected face and skin pixels before encoding. H.264 can still introduce small differences. Treatment masks are in treatments.py. The existing translation and facial animation are unchanged.

## Reproduce

From the repository root with generated V9 files as documented in ../london_e5_v9/README.md, including motion_render.py, motion.sh and the baseline video, run the following commands.

```sh
scene=artifacts/review/scene-dec10/london-wan-stills/london-e5-05
mkdir -p "$scene/v10/motion"
cp experiments/scene_backgrounds/london_e5_v10/*.{py,html} "$scene/v10/"
cd "$scene"
python3 v10/build.py
```

Copy v10/{render.py,variants.py,treatments.py,passes.py,look.py,weather.csv,run.sh} to /data/scene-dec10/scenes/london-e5-v10 on the XE7740. Run bash run.sh there with the staged V8 inputs. Retrieve all three motion MP4s and motion/render.log into local v10/motion. Run the following commands from the scene directory with FFmpeg, ffprobe, NumPy and OpenCV available.

```sh
python3 v10/verify.py
python3 v10/review.py
python3 v10/evidence.py
```

Open v10/motion.html with the relative V9 and V10 media in place. Keys 1–4 switch treatments, holding B shows the baseline, and arrows step frames. Use Comparison.mp4 for guaranteed synchronization on slower machines.

The render log records the frame, treatment, largest absolute channel difference, changed pixel count and count exceeding two values on the 8-bit scale relative to a same-pass V9E reference before compression. The CSV stores mean absolute changes between decoded adjacent frames in lightly smoothed grayscale regions. Motion, exposure and compression all contribute. The contact sheets show five consecutive frames, with V9E, V10A, V10B and V10C from top to bottom.
