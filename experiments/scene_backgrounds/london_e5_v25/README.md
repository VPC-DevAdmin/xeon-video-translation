# London E5 V25

This shot uses V24Mix with V23I audio as its control. The profile, 85% placement, original English take, window, drift, shared exposure, grain, V23H traffic plate and pigeon cues are checked or inherited unchanged. The generated reference appears only in the review.

## Changes

- Rebuild the V17 sound bed deterministically after checking it against the archived stem. Replace its four departures with one left-biased cue driven by output frame 185. Keep speech and early reflections. Add 5 dB to the ambient gain relative to the quieter V24 mix. The resulting 15-second bed is −38.42 dBFS RMS. The flutter spans 7.725–8.538 seconds.
- On the image-right cheek, isolate the source fine band and 80% of the original V21 restored luminance residual. Warp the four neighbors to the center using optical flow and weight by match confidence. Use five samples at offsets −5, −2, 0, 2, 5 on the native 60 Hz track. Reinsert over center-frame color and shading. Roll off small positive excursions by up to 30%. The skin mask excludes the eye, eyelid and lip areas.
- Apply tracked chroma-only treatment to the left temple, dark violet iris samples and forehead. Keep the V24 profile contrast. Estimate the badge lighting over visible paper and lift the cast shadow with a separate print mask.
- Feather the existing wall repairs into the bottom courses, repair the short vertical join and vary three bricks. Darken the left portal return. Use the same Wan branch take at reduced excursion, adding only its signed difference over the same sky. Recompute its coverage for the inherited focus model. Disable all falling leaves, including the elbow crossing. Keep foliage on the branch and the ground.
- The review checks the source and settings against V24Mix. The moving comparison switches close-ups during playback. The photo remains static. Use the full delivery for fine texture. The branch statistic uses the 90th percentile of tracked feature ranges between percentiles 1 and 99, including camera motion. It excludes poor matches and brief obstructions. The motion-compensated cheek diagnostic measures high-pass variation after optical flow and includes grain and encoding.

## Reproduction

Use the V24 workspace, its local Python environment and the existing V21–24 XE7740 scene directories. Start in the repository root and select an available GPU.

```bash
EXP=$PWD/experiments/scene_backgrounds/london_e5_v25
JOB=$PWD/artifacts/review/scene-dec10/london-wan-stills/london-e5-05
REMOTE=/data/scene-dec10/scenes/london-e5-v25
mkdir -p "$JOB/v25"
(cd "$JOB" && python "$EXP/assets.py")
rsync -a --exclude __pycache__ "$EXP/" "$EXP/../london_e5_v23/fall.py" "$JOB/v25/branch.npz" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 2 cheek && bash run.sh 2 v25"
rsync -a "xe7740:$REMOTE/V25.mp4" "xe7740:$REMOTE/V25.scene.json" "$JOB/v25/"
(cd "$JOB/v25" && python "$EXP/deliver25.py" && python "$EXP/continuity.py")
PYTHONPATH=$PWD/shared:$EXP:$EXP/../london_e5_v24:$EXP/../london_e5_v23 python -m pytest -q "$EXP/test_v25.py" "$EXP/../london_e5_v24/test_variants.py" "$EXP/../london_e5_v23/test_study.py"
```
