# Lake Kawaguchi V4 experiments

Run these cumulative variants against the **locked V3** plate. The previous render and its inputs remain unchanged. These are opt-in experiments on the current branch. They do not change live translation defaults.

| Pass | Increment |
|---|---|
| A | Smoothly mix three linear-light Gaussian filters (0.80, 1.35, 2.07 px standard deviation) on the clean plate. A fixed depth approximation distinguishes the pine, bank, reed bed, water and far landscape. This is tuned to this particular tripod shot. |
| B | Retain the V3 grade and add broad lighting gains from filtered normals and sky, water and grass samples, with temporal smoothing and a 0.30 stop cap on the exposure term. Protect the tracked eye, brow and lip regions. |
| C | Estimate fractional coverage from original blue-screen pixels and local inside/outside colors around the temporally filtered matte. Reduce light wrap and blue excess on dark sleeve edges. This can recover visible source contours but cannot restore missing hair. |
| D | Apply a common mild lens blur, toe, highlight rolloff and signal-dependent grain to the entire result. Replace the previous skin-excluding grain. |

## Rendering on XE7740

Copy this directory into a fresh writable run folder on the XE7740. The host needs the original scene tree at /data/scene-dec10 (or set SCENE_ROOT), patch, Docker and the existing wow-gen:trailer image. The run folder should contain no results you need to keep. The launcher writes render_v4.py and v4-A.mp4 through v4-D.mp4 there.

```sh
docker run --rm -v "$PWD:/check:ro" -w /check wow-gen:trailer python -B test_passes.py -v
GPU=1 bash run.sh
```

The small patch adapts scenes/kawa-c85-r21/locked_comp.py at its writer and final blend. It retains the V3 light fit, face and hand tracks, normals, frame ordering, motion history and seed. All variants run together and take the audio from kawaguchi-v3.mp4. The original translation was already scaled to 1632 × 918 at (514,162) in the 1920 × 1080 canvas. No second scale is applied. The old plate is used for the existing light fit and scene21.mp4 supplies the visible background. No Wan generation is needed.

## Review locally

Use a sibling output folder to kawaguchi-wan-v3. Copy in the four MP4s. Place the original src/parth-gu.mp4, src/parth-gu-85.mp4, relight/tfull85.npz and out/parth-alpha-85.mkv into its inputs subfolder. Supply Python with OpenCV and NumPy plus ffmpeg and ffprobe on PATH. Run from the repository root.

```sh
code="$PWD/experiments/scene_backgrounds/kawaguchi_v4"
cd artifacts/review/scene-dec10/kawaguchi-v4
python3 "$code/audit.py" source
python3 "$code/audit.py"
python3 "$code/edges.py"
python3 "$code/compare.py"
cp "$code/compare.html" .
```

The comparison reel changes the right side at 12, 24 and 36 seconds. Each vs-*.mp4 contains the full duration. Use the HTML viewer for full-size wipes. The paired videos have frame-accurate synchronization, while browser playback can drift slightly.

The audit checks dimensions, timing, decoded frame counts and copied AAC payloads. Detail is mean absolute deviation from a 1.5 px Gaussian in coded luma, sampled every 12 frames in the order face, eyes, hair interior, town, lawn, lake. It includes noise and compression. Edge results use the median blue-channel 10–90% transition across a 70 px strip at the top of the head, then the median blue excess over the mean of red and green in the viewer-left sleeve boundary. These are diagnostics, not a calibrated measure of focus.
