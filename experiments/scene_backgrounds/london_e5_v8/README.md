# London E5 V8 weather experiments

Run from artifacts/review/scene-dec10/london-wan-stills/london-e5-05 with these scripts in v8/. Keep the existing London plate, Wan layers, r2, v5, v7 and v7b in place. This experiment uses the existing animated assets and the H variant of the V4C renderer. The 30-second control is a new render because the approved V7b clip ends after 15 seconds.

| Test | Variables |
| --- | --- |
| V7b | Extend the traffic, cloud, canopy and river layers to 750 frames. Use the V7b departures once, with the original ten pavement leaves settling by 13 seconds. |
| V8A | Time the Wan canopy footage and the ten pavement leaves from seven gusts. Offset the response by position and shelter. |
| V8B | Add thirteen leaf instances, three brief disturbances at liftoff and a rolling leaf that passes behind the presenter. |
| V8C | Use V8B's plate with diffuse daylight applied in linear light before V4C optics and grain. Protect sky highlights, attenuate the wall response and vary the presenter response with surface orientation. |

## Reproduction

1. Run `bash v8/source.sh`. This checks the Gujarati native-accent V2 source, takes frames 437–1186 and applies the approved 85% scale and placement. Run `python3 v8/build.py` to adapt the existing v5/job scripts. Keep the same tracking, normals, matte and half-grain H variant.
2. Run `python3 v8/wind.py` and `python3 v8/test_weather.py`. Use `python3 v8/check.py` to review plate crops and motion measurements. The weather CSV columns are seconds, shared linear gain, daylight stops and wind strength.
3. Transfer new85.mp4, V7b.mp4, V8A.mp4, V8B.mp4, weather.csv, render.py, passes.py, variants.py and run.sh from v8 to /data/scene-dec10/scenes/london-e5-v8 on the XE7740. The jobs share the control for estimating lighting. Verify GPU availability and run `bash run.sh` there. Slots 1, 2, 4 and 5 run in parallel.
4. Retrieve the four London-E5-*-H.mp4 files into v8. Run `python3 v8/check_final.py` to check the four birds against V7b and `python3 v8/compare.py` to validate all 750 decoded frames and matching encoded audio per file, produce a synchronized two-by-two comparison with sound, and prepare a muted detail reel with native crops of canopy, left pavement, right pavement and face.

The extended control samples the short sky clip in reverse after the midpoint, and dissolves the river across its loop. The canopy uses the original short Wan branch take with eased reversals. The scatter uses rotated and graded instances of one extracted leaf with its contact shadow. These are shot-specific techniques for a locked camera.

## Review of the 30-second renders

The first trial resolved the older v5 actor module through Python's search path. The corrected version loads v7b/actors.py explicitly. All four final renders were rebuilt. Their median crop correlations against each visible bird in the approved V7b export were above 0.97. Each render has 750 frames at 25 fps and matches the prepared translation audio.

- V7b preserves the recognizable flight but there is little pavement activity after 13 seconds.
- V8A adds intermittent motion in the second half. The variable speed canopy is easier to see than the ten moving pavement leaves.
- V8B has the clearest visual improvement. The crossing leaf moves from left to right between 19 and 23 seconds. The presenter covers its centre from 20.40 to 21.88 seconds. Individual leaf shapes repeat on close examination.
- V8C keeps V8B motion and adds a small coordinated exposure change. Compared with V8B, the mean face crop value is 2.67 levels darker at 20 seconds and 3.20 brighter at 28 seconds on an 8-bit scale. This helps integrate the lighting without a prominent change in appearance. Some separation remains around the presenter.

Review V8C first and compare with V8B at 19–28 seconds. The original V7b is preserved separately.
