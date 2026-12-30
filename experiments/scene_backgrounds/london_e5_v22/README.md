# London E5 · V22

These are opt-in experiments on the V21 original English shot. No production preset changed. The review folder is `artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v22`. Open `index.html` there to compare any take to V21 and the generated reference. The reference is a look target with a different expression. Its pixels do not enter the presenter pipeline.

## Controls and assessment

All trials retain the V21 source digest, unedited speech, matte, normal maps, camera placement at 85%, face track, cached V21 restoration, pigeon takes and timeline. Source analysis frames 437–811 at 25 Hz yield 360 delivery frames at 24 fps. The comparison movies carry the selected clip's audio. Inspect grain in the full clips, since comparison movies have a second encode. The still comparisons use output frame 115.

| Trial | Intervention | Assessment against V21 and the reference |
|---|---|---|
| A | Increase the existing sensor noise amplitude in the plate by 1.8×, feather through alpha and keep the opaque presenter gain at unity. Deliver directly to Rec.709 H.264 at 24 fps with grain tuning. | The wall looks less frozen. Measured luma noise rises from 0.14–0.19 to 0.84–0.94 levels. The encode retains more moving facial texture as well. This trial tests the combination of encoding and grain. |
| B | Reduce blue excess within dark borders, apply restrained local bounce, soften sheen and lift cheek, jaw and badge shadows selectively. | Less saturated rim, stable expressions. The high-percentile blue excess over green fell from 24 to 18 levels at the hair and from 23 to 19 at the shoulder. The overcast reference has gentler face modeling and less color variation under the eyes. |
| C | Set nominal filter sigma to 0.8 px on near paving, 1.0 on the wall, 1.2 at distance, plus light haze. | Tower masonry reads closer to the reference, with a steadier sense of depth. Paving is calmer. Some tower detail was already soft in the source. |
| D | Composite premultiplied leaves once over a continuous sky, use the actual branch mask in the depth map, limit excursion and extend the water field using retimed Wan footage plus moving ripples. | The vertical sky discontinuity drops from 8.51 to 0.83 luma levels. River correlation at 103 frames goes from 0.88 to −0.08. Branch motion is reduced vertically, while horizontal travel stays similar. Leaves are still softer than the reference. |
| E | Use the built-in image generation tool for a [brick and paving atlas](warehouse.png) with [this exact prompt](atlas-prompt.txt). Map surface detail onto the existing architecture under its original shading. | The courses measure about 12 px versus 15.8 in V21 and 15.5 in the reference. Stable, cleaner paving, but the wall looks too uniform. This is a texture test with fixed geometry, without a physical camera recalibration. |
| F | Copy V21 video packets, retain the English voice, raise the V17 outdoor bed by 6 dB and add filtered reflections at 17 and 32 ms. | No visual change. The floor rises from −47.0 to −41.2 dBFS. Speech is intelligible but the steady air sound is conspicuous during pauses. |
| Mix | Combine A–F. | Better environmental continuity and bridge focus, though less faithful brickwork and a busy sound bed. Fine texture movement is slightly more apparent. The pigeon departure around 10 s still attracts attention. |

**Recommended viewing cut — V22Pier.** V22Select uses A–D, V21 masonry and F with the ambience lowered 3 dB. V22Pier adds only the structural correction to Select. The riveted mount moves 103 px right and 42 px up onto the masonry pier. The missing arch and jamb come from the intact side of the same opening. The patch is computed on the fixed plate before subject compositing, optics and grain. Its region is clear of pigeon action. The gap to the first sustained dark hair pixels is estimated at 58–81 px. The original seven clips retain the original bracket to keep the trials isolated. Compare the two supplemental cuts or open `bracket.png`. A quieter copy of Mix isolates the audio change with matching video packets.

## How to read the measurements

`summary.json` reports decoded-frame diagnostics. Grain uses median spatial standard deviation of frame differences divided by √2 in three static wall patches. The second patch includes steel in Pier. The seam is the median luma difference between x 420–429 and x 407–411 at y 15–104. The water statistic is normalized correlation of temporally centered active pixels at lag 103, a check for the known loop. Brick pitch uses the dominant vertical frequency over x 1000–1159 and y 0–122. Audio floor is the fifth percentile of 50 ms RMS windows. The reflected and ambient stems are documented in `audio.json`.

The tracked forehead high-pass frame difference rises from 1.57 in V21 to 1.92 in Mix. This includes noise, compression and natural motion. It flags more texture activity, without establishing facial deformation. On the blink, speech and gesture samples I see fine grain, stable features and a residual cool cast on the image-left side of the face. The maximum single-frame change in a static wall patch mean was below 0.25 levels in every delivery. These measurements cover 15 seconds only.

## Reproduction

Use the existing scene workspace, original E5 assets, local V17 stems, V18 takes and XE7740 V18–V21 directories with the validated V21 restoration cache. The local scripts need NumPy, OpenCV, soundfile, FFmpeg and FFprobe. The render uses the established XE7740 container. No additional Wan or face model inference is needed.

```bash
EXP="$PWD/experiments/scene_backgrounds/london_e5_v22"
JOB="$PWD/artifacts/review/scene-dec10/london-wan-stills/london-e5-05"
REMOTE=/data/scene-dec10/scenes/london-e5-v22
mkdir -p "$JOB/v22"
(cd "$JOB" && python "$EXP/plates.py")
rsync -a --exclude __pycache__ --exclude .ruff_cache "$EXP/" shared/scene_render "xe7740:$REMOTE/"
cd "$JOB/v22"
rsync -a coverage.npy V22*-plate.mp4 "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh V22A 1 V22B 2 V22C 4 V22D 5 V22E 6 V22Mix 7 && bash run.sh V22Select 1 V22Pier 2"
rsync -a "xe7740:$REMOTE/V22*.mp4" "xe7740:$REMOTE/V22*.scene.json" .
python "$EXP/publish.py"
python "$EXP/inspect_clips.py"
python "$EXP/report.py"
```

V22F is a local remux. The scene metadata records the visual treatment flags. The delivery script checks timing, packet hashes and parity with V21 metadata, including the restoration and source window. The review script checks the exports again. For local tests, add `shared`, the repository root and `experiments/scene_backgrounds/london_e5_v20` to PYTHONPATH.
