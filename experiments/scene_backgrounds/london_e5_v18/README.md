# London E5 V18 A+B

This is a 15-second test against V17Mix. It reuses the original English performance, the V17Mix profile and terrace mix, and the existing weather generator. Parth remains at scale 0.85 with source offset 437. The four birds receive new ground and airborne motion.

## Generation

Run local commands in the existing london-e5-05 review directory with EXP set to the absolute path of this folder. Use Python with OpenCV and NumPy, FFmpeg and ffprobe. The ground anchor is a single 1280×720 frame from the earlier London peck2 reference. No older pigeon video is played in the new plate.

1. Create v18/wan. Fetch london-e5-v5-wan/peck2-a.mp4 from the XE7740 scene root as v18/anchor.mp4. Retain v5/wan/air.png and v7/wan/p5.json.
2. Run `python "$EXP/jobs.py"`. Upload the resulting PNG and JSON files from v18/wan plus launch.sh and runner.py to /data/scene-dec10/scenes/london-e5-v18 on the XE7740. Verify the configured GPUs are free. Run `bash launch.sh` there. For an individual take use `bash launch.sh GPU_INDEX TAKE_NAME`. Completed names are skipped. Use new names for new seeds.
3. Retrieve the thirteen *-a.mp4 files in v18/wan. Run `python "$EXP/wan_takes.py"` and inspect the sheets in v18. The cut is specific to these takes. Check toes, eye, beak, head outline, contact with the ground and wing occlusion on every frame before replacing a take.

Wan2.2 I2V A14B uses both noise models at 40 steps. The original experiment used the installed i2v3.py with local overrides for frame count, cadence and encoding quality. The included standalone runner records the same inference settings. Wan's pipeline takes a frame count and has no FPS conditioning parameter here. Walks have 65 generated samples for 64 intervals, other actions have 49 samples for 48 intervals. Encode at 24 fps and play one pose per output frame. There is no 16 fps intermediate, optical-flow frame synthesis or pose crossfade.

The upright reference spans about 400 pixels on the ground stage. The camera is wider for launch to make room for wings. The ground cuts share upright endpoints, with a partial first action to land exactly on each launch cue. The compositor translates the walks onto their marks. The flight uses reviewed torso tracks, a rigid whole-bird pitch, depth scale and screen paths based on V7b. Fly1 folds its wings in flight and is excluded. Fly4 has a constrained airborne endpoint. Each visible departure is a different, unbroken Wan performance.

## Assembly

1. Keep the calibrated V8 weather layers and London scene assets beside v17. Run `python "$EXP/plate.py"` followed by `python "$EXP/check.py"`. This writes v18/plate.mp4, tracks.csv and geometry.json. The tests cover 24 Hz sample order, frame continuity, projected railing and right-hand clearance, and exits. They cannot certify anatomy or 3D collision clearance.
2. On the XE7740 put plate.mp4 inside london-e5-v18/V18AB and the matching v13/original.mp4 plus render.sh in london-e5-v18. Run `bash render.sh` there with GPU set to an available device. It uses the original V17 renderer snapshot, V16 source analysis and V13 defocus map. Copy V18AB.mp4 and V18AB.scene.json back to local v18.
3. Run `python "$EXP/compare.py"` to verify the presenter analysis, profile, depth, speech window and streams. V18AB-English.mp4 and control.mp4 use the same 24 fps conversion, 15 s audio segment and encoding settings. side-by-side.mp4 shows both full frames. birds-half-speed.mp4 tracks each pigeon independently, so assess speed relative to the pavement in the wide shot.

The original analysis and intermediate plate stay on the project's 25 Hz grid. The extra plate sample per second duplicates a bird tick where the final FFmpeg conversion drops a presenter frame. The 360 retained ticks show the generated movement in order. The outdoor audio uses the same takeoff cues within half an output frame.

Run `python "$EXP/poses.py"` to inspect the delivered pecks and takeoffs separately. Both sheets use wall, nearest, rear and right bird order. The matched-time grid alone compares different actions in places.

## Review of the 15-second test

The old walking collapse around 4.3 seconds and its mirrored repetition at 6.5 seconds are absent in the inspected V18 frames. The nearest bird now tips its body toward the pavement and its beak remains distinct through the 5.17–5.88 second feeding sequence. The rear bird has less separation between head and neck around 3.83 seconds. The nearest pigeon retains a recognizable head through its first wingbeats but its feet stay forward for several frames. The right bird's near-vertical departure is the least convincing trajectory. Favor V18 A+B for ground motion and head continuity. Keep V17Mix available as the control.
