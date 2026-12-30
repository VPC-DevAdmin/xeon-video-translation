# Seine at blue hour

**Selected version — Seine F.** The owner reported the first human realism pass for [the original English delivery](../../../artifacts/review/scene-benchmarks/seine-f/SeineF-English.mp4). Keep the [benchmark and review evidence](../benchmark/README.md) separate from the working renders. F uses B’s 100% placement, C’s departure and stone, D’s exposure and lights, the rail repair, E Flare and the source-supported skin correction. The commands below document the experiments in order.

An independent Paris-inspired test based on the supplied eight-second bridge-parth.mp4. The architecture is illustrative. This is not a survey of an identifiable bridge. Lounge M remains the selected lounge scene.

The reference combines a cool sky, warm lamps, one foreground stone rail, opposite traffic and a low boat leaving to the left over roughly five seconds. At the lower right, bright gold patches appear to run across the stone. The indoor voices behind the Gujarati speech also work against the open river. Keep the contrast of warm and cool and the timing of the exit. The new speech is the project's original English control with its native lip motion. The eight-second comparison is silent because the speech segments differ.

## Rendering

A uses the established 85% scale and preserves the lower crop at (174,162). B uses 100% at (0,0), close to the attached framing. Both use the exact same animated plate, 25 Hz source frames 437 through 811, V25 restoration, grade, exposure-dependent grain, common camera and outdoor soundtrack. The tracked badge is converted to the new placement in both axes. All presenter pixels originate from the source pipeline. Neither output uses a generated portrait. Only the central rail support is obscured by the speaker. A leaves a large strip of sky. B better matches the reference.

The built-in image tool produced [the empty view](quay.png) and [the occupied view](cruise.png) with [these prompts](prompts.md). The second supplies only the boat and its light pattern. The motion is computed in river.py. There is no full-frame video diffusion or cyclic reverse playback.

- In 1672 × 941 native coordinates, the stern travels left from x 319 at 55.8 px/s. It clears the image at 5.72 seconds. The wake expands, then decays behind it. A projected reflection follows the rigid hull, with independent wave distortion. The assumed vessel length is approximately 23 m. Its movement and the right boat's tethered pitch are approximations.
- One wave field drives the open surface and gaps between balusters. Reject displacements close to masonry. Headlights and tails travel on opposing paths behind lamp bases. The rendering does not model each vehicle or passenger in 3D. Check for overly uniform flow and any apparent sliding around the stern at 4–6 seconds.
- The existing English dialogue is isolated by subtracting its matched terrace bed. Use a new outdoor mix without pigeon cues. The 15-second mix has a −39 dBFS ambience bed with a low boat sound fading toward the left.
- Review motion.json for camera-aligned luma changes from 7 to 15 seconds. The diagnostic includes grain. It is a check for frozen motion or discontinuities and does not certify realism. For longer productions extend the traffic schedule and review the entire take.

## Reproduce after the V25 and Lounge M jobs

Use the existing review Python environment. Run the commands from project root with available worker GPUs. The short proof can be rendered before the full job by adding --preview to both the river and presenter commands for A.

```bash
EXP=$PWD/experiments/scene_backgrounds/seine_bridge
JOB=$PWD/artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01
REMOTE=/data/scene-dec10/scenes/seine-bridge-01
REF=$HOME/Downloads/bridge-parth.mp4
mkdir -p "$JOB"
ffmpeg -v error -y -i "$REF" -frames:v 1 "$JOB/ref-1.png"
rsync -a --exclude __pycache__ --exclude .ruff_cache "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 river && bash run.sh 1 presenter && bash run.sh 2 presenter --full"
rsync -a "xe7740:$REMOTE/Seine[AB].mp4" "xe7740:$REMOTE/Seine[AB].scene.json" "$JOB/"
(cd "$JOB" && python "$EXP/review_seine.py" && python "$EXP/compare_reference.py" "$REF")
PYTHONPATH="$EXP" python -m pytest -q "$EXP"
```

## Seine C

C keeps B's 100% presenter, camera and English audio. Three changes are confined to the scenery.

- Add warm streetlamp cores and broad spill in linear light before defocus. Strengthen the amber returns on moving water and the cabin lights.
- Match the observed departure in the supplied clip. The stern starts about 46–48 output pixels per second to the left, descends slightly as the boat approaches, then clears the frame at about 5.5 s. Use the hull's earlier positions for the wake. The hull remains a projection with pitch and heave.
- Vary the stone with mineral stains, runoff and darker bases in plate coordinates. Keep the water visible between balusters.

The reviewed 15 s test was rendered locally while the XE7740 was unreachable. Use the variables above with SeineB-English.mp4 in JOB.

```bash
(cd "$JOB" && python "$EXP/render_local.py" && python "$EXP/review_c_seine.py" "$REF")
```

The local renderer projects both animated plates through B's camera and applies their difference outside a protected presenter region. It copies the audio and re-encodes video once. SeineC.local.json records provenance. SeineC-review.json contains first-frame lamp and stone statistics and frame comparisons over the 360-frame take. The reference comparison covers the first eight seconds without sound.

For a fresh render from the English master, sync the updated experiment as above and use the following worker path. This path was not exercised for the local review. Keep the worker result separate for comparison.

```bash
ssh xe7740 "cd $REMOTE && bash run.sh 1 river --evening && bash run.sh 1 presenter --evening"
mkdir -p "$JOB/worker"
rsync -a "xe7740:$REMOTE/SeineC.mp4" "xe7740:$REMOTE/SeineC.scene.json" "$JOB/worker/"
(cd "$JOB/worker" && ffmpeg -i SeineC.mp4 -i ../SeineB-English.mp4 -map 0:v -map 1:a -c copy -movflags +faststart SeineC-English.mp4)
```

Review the left edge from 4 to 6 seconds for duplicate hulls and residual wake. C's lamps are closer to the reference in peak brightness. The reference still has a broader bright area, paler water and more varied traffic highlights. The masonry texture is more distinct in C than in either comparison.

## Seine D and fresh C control

Both renders were completed on XE7740 from the same original English source window, 100% presenter profile and restoration. Keep the local C test intact. The source-cd folder contains the fresh control, D and comparisons. Both use the earlier English audio packets without re-encoding. The eight-second original has a different speech take so its comparison is silent.

- Silver raises the open sky and its diffuse return on the water. It uses the same mask in the openings between balusters. Bridge shadow, the moored boat and the carved stone constrain the lift. The original feathered waterline includes rows 485–488 of the native plate. The color changes there but the edge stays fixed.
- Fixed per-fixture output, radius and color control the bright centers and bloom before defocus. The nearest lights influence existing amber returns in the wave texture.
- Cars keep their lane and ordered spacing. Speed changes, warm and cool headlights, brief braking and post occlusion keep the moving light clusters distinct. The building geometry, cruise timing, wake and moored launch motion come from C.

Use the rendering variables above and sync the experiment folder before running. The local review expects the existing SeineB.scene.json and SeineC-English.mp4 in JOB.

```bash
ssh xe7740 "cd $REMOTE && bash run.sh 1 river --evening && bash run.sh 1 presenter --evening"
ssh xe7740 "cd $REMOTE && bash run.sh 2 river --silver && bash run.sh 2 presenter --silver"
mkdir -p "$JOB/source-cd"
rsync -a "xe7740:$REMOTE/Seine[CD].mp4" "xe7740:$REMOTE/Seine[CD].scene.json" "$JOB/source-cd/"
(cd "$JOB/source-cd" && python "$EXP/review_d_seine.py" "$REF")
```

Opening frame median luma in x 325–504, y 470–523 was 117.4 for fresh C, 175.3 for D and 190.6 for the supplied clip. These are composition checks in a fixed patch, not calibrated scene exposure. The reference has a brighter cabin and more irregular light shapes. Inspect the bridge traffic at 4–6 s, then compare the water after the boat has exited.

## Seine D rail repair and presenter assessment

D used a repeated symmetric profile to brighten water in the balustrade. The visible sides of the rectangular plinths vary across the frame. The blue wedges came from the gap between the approximate and real outlines. SeineDRail measures each opening on the ungraded, stationary plate. The dark right opening with amber highlights uses a surveyed contour. These coordinates depend on quay.png. Recalibrate them for a new plate. The same coverage drives color, weathering and ripple sampling. Normalized filtering defocuses only the water samples before applying the common near focus across the entire railing. Keep the repaired background independent of any presenter decision.

SeineE and SeineEFlare share the repaired plate and depth assets. Both use the original English at 100%, the existing shared 0.60% push and pan, and shared post-move grain. The two alternatives are a shadow curve starting at RGB 11, 13, 17 and fading by 128, or a 5% screen of a diffuse plate sampled at sigma 150. They are mutually exclusive. Other trial settings are minus one third stop, one pixel erosion on an upsampled matte with sigma 0.8 feather, bright-background wrap, sigma 0.65 cloth filtering, slight cool shift limited to neutral fabric, a 25% dark grain boost and a highlight taper ending at 230. Native source detail is unchanged. The matte is supersampled for erosion only. Alpha is refined before the lighting callback as required by the existing source pipeline.

Use the setup above with the previous source-cd delivery preserved. Sync the experiment files to the worker first.

```bash
ssh xe7740 "cd $REMOTE && bash run.sh 2 river --rail && bash run.sh 2 presenter --rail"
ssh xe7740 "cd $REMOTE && bash run.sh 1 presenter --tint && bash run.sh 4 presenter --flare"
for v in DRail E EFlare; do
    rsync -a "xe7740:$REMOTE/Seine$v.mp4" "xe7740:$REMOTE/Seine$v.scene.json" "$JOB/source-cd/"
done
(cd "$JOB/source-cd" && python "$EXP/review_rail.py" --rail && python "$EXP/review_rail.py")
```

Presenter.json measures the opening frame in matched crops. Sleeve floor is the fifth percentile. Knit detail is the standard deviation of the luma residual against a 1 px Gaussian. Neither is directly comparable with a measurement that uses a different crop or method. The alpha statistic counts partial coverage between 10% and 90% across sleeve scanlines, averaged over the 375 source frames. It is measured before camera sampling and compression. The 0.8 px feather moves this from 2.3 to 3.6 px. The goal of 4–5 px would require more filtering. Judge the collar and hair at 1:1 before increasing it.

## Seine F skin detail trial

Use E Flare as the control with the same 100% English speaker, repaired rail and lighting. F reuses all the existing restoration. Its only additional signal comes from the verified 60 Hz track of the original camera frames. At each 25 Hz render tick, motion-align samples at offsets −4, −2, +2 and +4 around the center. Require same-sign detail on both sides of the center, attenuate high contrast and motion, and bound the brightness adjustment to five 8-bit levels before finishing. Limit support to the tracked forehead and cheeks. Do not add catchlights, synthesize pores or move color samples between frames.

Sync the updated experiment folder and use the variables above. Run after the E Flare deliveries.

```bash
ssh xe7740 "cd $REMOTE && bash run.sh 1 seine_skin && bash run.sh 1 presenter --skin"
rsync -a "xe7740:$REMOTE/SeineF.mp4" "xe7740:$REMOTE/SeineF.scene.json" "xe7740:$REMOTE/../london-e5-v21/track.json" "$JOB/source-cd/"
(cd "$JOB/source-cd" && python "$EXP/review_skin.py")
```

Skin.json uses the same 26 × 20 pixel tracked crops for both deliveries. Detail is the median over 360 frames of the standard deviation of luma minus a sigma 1 px Gaussian. The temporal check measures median absolute change in this same band after compensating motion using the control. Both statistics include grain, encoding and residual motion. Use the eye, mouth and hair as control regions. A watch edge or hair strand has intrinsically different contrast from skin and should not set the skin target.
