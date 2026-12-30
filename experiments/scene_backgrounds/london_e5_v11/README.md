# London E5 V11 photographic matching plan

**Decision** — Keep [V9E](../london_e5_v9/README.md) as the control. First recover the recorded detail in the terrace and the presenter, then test edge and lighting corrections separately. Promote a version only if independent viewers find the speaker more convincing in motion. All five 30-second trials have been rendered. The independent viewer review is still pending.

[Compare the two frames](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/reference/compare.html) · [Generated photographic target](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/reference/London-E5-target.png) · [V9E video](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v9/motion/London-E5-V9E.mp4)

## Motion results

[Full-resolution player](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v11/index.html) · [Blind comparison](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v11/blind.html) · [Measurements](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v11/qa.txt)

A restored the most visible scene detail. B improved knit depth but darkened the wall-side sleeve a little too much. C made little visible difference, including on the dark shoulder. D improved the paving but raised the sampled wall-side knit from 30.54 to 37.64 versus 29.52 in the generated still. E is the strongest candidate. Its 28.88 wall-side knit mean is closer to the reference. Brick contrast improved from 6.99 to 8.43 versus 9.41. The paving and fine knit still lack reference texture. The protected face retains the original lighting.

All three control runs reproduced the four lossless stills exactly. Every video has 750 continuous 25 fps timestamps and identical AAC payloads. The largest 95th-percentile increase in motion-compensated residual was 5.4% on E’s moving sleeve. All seven sampled regions stayed below the proposed 10% flag in all variants. Inspected sequences showed no clear new chatter. No independent viewer test has been conducted, so V9E remains the approved baseline.

## What the target establishes

The reference shows how hair, collar, knit and architecture could share one lens and one overcast light source. The lanyard and microphone have convincing weight. The right shoulder blends into the dark window, which could conceal a poor matte. Test that boundary in isolation as well as in the finished scene.

The generated still changes facial details, hair, hands, weave, signs, masonry and pigeon positions. Use it for visual relationships only. Do not paste its pixels into the presenter, train on its face, warp Parth toward its proportions or use it as a video keyframe. Keep the translated source, lip movements, pose, 85% scale, +36 px shift, V4C half facial grain, V8C daylight timing, pigeon and leaf trajectories, camera framing and audio. Use existing tensor and OpenCV operations, with no new vendor-specific dependency.

## What the inputs can supply

Run `python3 experiments/scene_backgrounds/london_e5_v11/measure.py` with OpenCV and NumPy. The [script](measure.py) expects the local London E5 review files linked above, v8/new85.mp4, v8/V8B.mp4, v9/stills/V9E-120.png and reference/V9E-4.8s.png. It reads frame 120 at 4.80 s, shifts the source speaker 36 px and compares at the reference size of 1672 × 941.

Local contrast below is the standard deviation of the difference between 1 px and 4 px Gaussian blurs of 8-bit luma. Higher values can reflect more texture, stronger shading or different geometry. This single-frame comparison is diagnostic. The target redraws the scene and cannot supply exact pixel or sharpness goals.

| Region | Source layer | V9E before encode | V9E decoded | Generated still |
| --- | ---: | ---: | ---: | ---: |
| Brick | 9.60 | 7.01 | 6.99 | 9.41 |
| Distant bridge | 14.97 | 7.48 | 7.47 | 11.01 |
| Dark window | 5.90 | 4.21 | 4.21 | 6.73 |
| Paving | 4.37 | 3.35 | 3.36 | 8.59 |
| River-side sweater | 1.82 | 1.65 | 1.61 | 3.07 |
| Wall-side sweater | 1.59 | 1.18 | 1.17 | 1.71 |
| Collar and microphone | 16.40 | 14.15 | 14.14 | 16.99 |

The brick loses about 27% of measured contrast before encoding. The bridge has ample detail available and needs some distance softness. The paving and river-side knit start well below the reference. Trying to force a match with sharpening risks halos, noise and crawling weave. The river-side knit also gets brighter from 27.3 in the source to 35.4 in V9E, versus 29.0 in the reference. Test reducing shadow lift before adding more bounce.

[The V10 trials](../london_e5_v10/README.md) left a small lighting improvement on the terrace, roughly 0.3 luma levels of change on the knit, and no pre-encode change on 543 of 750 frames for the motion trial. Keep V10A available for a controlled retest. Leave V10B and V10C off in the initial trials.

## Build and isolate the changes

Create a separate V11 runner from the generated V9 motion inputs using the [V10 build pattern](../london_e5_v10/build.py). Branch before focus, edge refinement and camera response so each test can bypass a single operation. Keep V9E unchanged in the same render pass. Record the effective profile, gain maps, raw and refined matte, pre-grain RGB and decoded frames. Verify the control against the four existing lossless V9E stills at 120, 200, 320 and 560 before judging variants. Run from frame zero to preserve smoothing and grain state.

All parameter values below are proposed starting points. Render A through D independently against V9E. Within each trial, evaluate its first change before adding the next. Use the same exposure curve and random draws. Do not stack preliminary winners until their individual effects are visible.

### V11A — Recover the terrace's depth and texture

1. In [look.focus](../london_e5_v9/look.py), test wall blur sigma 1.07 → 0.65 px, near rail and paving 0.78 → 0.50 px, bridge 2.16 → 1.65 px. Retain the depth transitions. Inspect the tower edges, railing supports and wall junction for seams. Keep the bridge softer than the near brick.
2. Compare the result with a second pass that reduces the final 0.84 px blur blend from 32% to 16% on the whole image. Avoid introducing a sharpness discontinuity at Parth's outline. Check the pigeons at takeoff because their focus currently follows the underlying plate region.
3. Aim to recover at least half the source-to-V9E brick contrast loss, about 8.3 in the frame-120 sample. Reject visible ringing or a bridge that competes with the speaker. If paving remains weak, inspect the original static London plate before the V8 encode. Reuse higher-quality registered background detail only if the clean plate aligns and moving layers can be preserved.

### V11B — Restore the sweater, collar, lanyard and mic

1. Trace the knit through the translated input, linear relight, [camera response](../london_e5_v9/look.py) and encoder. Test reducing the extra knit lift from 0.014 to 0.007, then zero. Keep the global black floor fixed. Compare the two sleeves independently against the ungraded input. Reject crushed folds or a blue outline.
2. Test reducing the local contrast subtraction from 0.085 to 0.04 on fabric. If still necessary, restore 25% and 50% of the aligned **missing** source luma detail at 1–4 px scales on opaque fabric only. Limit the correction to ±3 code values initially. Exclude skin, text, the silhouette and low-confidence areas. Check weave during arm movement for moiré.
3. Preserve the actual strap and microphone edges and their adjacent dark fabric from the same source frame. Compare the contact-shadow contrast on both sides of the straps and under the mic before and after relighting. If lost, recover the original local contrast on the cloth side only. Track with motion confidence and suppress the correction when hands occlude the badge. Do not draw or offset artificial shadows.

### V11C — Remove edge processing that exposes the matte

1. Inspect the original matte, upstream feathering, generated passes.py refinement, variants.py hair adjustment and look.edges separately. Compare V9E with the second opacity projection disabled, then with one consolidated source-based recovery. Preserve genuine fractional hair coverage and the collar corners.
2. Estimate spill against the adjacent interior color and original blue backing within the uncertain 1–3 px edge. Retain navy fabric and the cyan straps. Composite premultiplied color and coverage together in linear light. Test half the existing light wrap on the wall side. Fall back to V9E on unreliable motion or low foreground/background color separation.
3. View the same hair, collar and both shoulders over black, mid-gray and near-white backgrounds with fixed lighting, plus the original terrace. Check the dark right shoulder at 200% against a bright diagnostic backing. Reject any persistent rim, holes, stair steps, shaved hair or edge chatter. A pass that depends on the dark window fails.

### V11D — Match the direction and softness of the daylight

1. Trace the effective V9 lighting inputs. The runner reads a Kawaguchi profile and a V7b control plate, while the display uses V8B. Verify the actual profile values and sample locations before attributing a mismatch to them. Use a London-specific copy with masked sky, wall and pavement samples from the clean display plate, excluding moving birds, windows and leaves. Smooth samples in time and apply the existing weather curve once.
2. Compare a plate-only V10A retest against a second version with the same fill and a single broad sky-side gain on the clothes. Consolidate the existing directional gains in passes.py, variants.py and look.directional. Keep the existing exposure on the lit side as an anchor. Start with up to 0.10 EV less fill on the wall side. Preserve soft occlusion below the chin and along the collar.
3. Keep face and hand pixels locked to V9E in the first round, including eyes, lips and teeth. Inspect smooth transitions at neck and wrists. If facial exposure remains the limiting cue, report it separately. Any subsequent facial-light trial should change only a broad luminance field over original footage, with explicit review against the original identity before adoption.

## Decide in motion

| Stage | Deliverable | Acceptance |
| --- | --- | --- |
| Still review | V9E and A–D at 4.8, 8, 12.8 and 22.4 s plus diagnostic edges and matched crops | Judge the full scene first. Discard changes visible only in difference maps. Check that protected face and hand interiors are identical before encoding. |
| Motion checks | Sequential previews around 9–11 s, 12.44 s, 16 s, 18.72 s and 26.72 s | Inspect flight, sleeve edges, strap motion, fingers, speech and hair. Review the five adjacent frames at each peak and the clip at normal speed. |
| V11E | Combine only passing treatments. Export independent finalists, combined version and V9E on one synchronized 30-second timeline. | Remove each component in turn if the combined result regresses. Verify 750 continuous frames, 1920 × 1080, 25 fps and identical AAC payload. |
| Blind comparison | Randomize full-screen V9E and finalist order, with labels hidden. Show the photographic still only after initial ratings. | Ask where the speaker appears to be, what first gave it away and when. Record spontaneous cutout reports before asking preference. |

Reuse [V10 verification](../london_e5_v10/verify.py) and [temporal review](../london_e5_v10/review.py) with V11 filenames. Compare tracked edge and fabric regions after motion compensation, excluding occlusions. Flag a rise over 10% in the 95th percentile frame-to-frame residual versus V9E for visual review. For regions near zero, inspect absolute deltas. Reject new flicker, pulsing shadows, halos, motion trails, hand changes or loss of resemblance regardless of scores.

**Proposed promotion rule** — With at least five independent viewers, require at least 80% to prefer the finalist for realism and at least a 50% relative drop in spontaneous cutout reports versus V9E in the same panel. Report raw counts and ties. A small panel guides a demo choice and offers limited statistical certainty. If V9E receives zero reports, repeat with fresh viewers before claiming a reduction. Keep V9E unless the technical and viewer checks both pass.

## Reproduce the V11 motion exports

The first test round uses one 30-second setting per treatment. V9E is unchanged. These settings represent a subset of the parameter sweeps above. E was selected from matched early frames and evaluated in motion alongside A–D.

- A uses the proposed 0.65, 0.50 and 1.65 px wall, rail and bridge sigmas, with a 16% lens blend.
- B removes the additional knit lift, reduces contrast compression and restores up to half the missing source luma band on opaque dark clothing. Bright lettering, the central badge region and protected skin are excluded.
- C keeps the first source-color opacity estimate, disables the second, halves motion feathering and reduces wall-side wrap. See the separate diagnostic mattes. It does not replace the upstream keyer.
- D retains V9E for skin. It estimates color from median sky, brick and paving samples on V8B with temporal smoothing, replaces stacked clothing gains, and includes the V10A terrace fill. The upstream control still uses the shared profile and V7b. The profile contains no direct sun or external environment probe. The extra London treatment runs downstream.
- E combines A with wall sigma 0.50 px, B, the terrace fill and 25% of D's linear clothing adjustment. It leaves C off. The monitored reference fields use the same placement and daylight timing. All outputs restore a feathered V9E mask at the face and hands before encoding. The renderer asserts exact equality at mask interiors after quantization. This only tests the pixels classified by those masks.

Start with the approved generated V9 assets and V8 inputs described in [the baseline recipe](../london_e5_v9/README.md). From the repository root, with NumPy, OpenCV and FFmpeg installed, run the following.

```sh
scene=artifacts/review/scene-dec10/london-wan-stills/london-e5-05
mkdir -p "$scene/v11/check" "$scene/v11/motion"
cp experiments/scene_backgrounds/london_e5_v11/*.{py,html} "$scene/v11/"
cd "$scene"
python3 v11/build.py
```

Copy v11/{render.py,passes.py,look.py,revised.py,variants.py,trials.py,weather.csv,run.sh} and the generated combo directory to /data/scene-dec10/scenes/london-e5-v11 on the XE7740. From there run the following on available GPUs, changing device numbers if necessary.

```sh
bash run.sh 1 V11A,V11B
bash run.sh 2 V11C,V11D
bash combo/run.sh 4 V11E ABD
```

Merge both remote motion directories into local v11/motion and both check directories into v11/check. Preserve the log files. Run the following from the local London scene folder.

```sh
python3 v11/compare.py
python3 v11/edges.py
python3 v11/review.py
```

The review verifies stream timing, AAC data, logs and the 12 regenerated control frames. It replaces the initial PNG comparison sheets and contrast.csv with decoded video measurements. The residual analysis estimates bidirectional DIS flow on V9E and applies it to every aligned variant. It excludes pixels with round-trip error above 1.5 px. A residual includes graded texture, blur and codec noise along with flicker. Inspect the event sheets in addition to the aggregate numbers. Region coordinates and kernels are in review.py and compare.py.

Open v11/index.html for the full-resolution comparison. Photo pauses the players at 4.8 s. Use the preassembled Comparison.mp4 for exact synchronization. The separate blind.html presents V9E and V11E in random order with local playback and no data collection.

### Follow-up on softness

Run `python3 v11/detail.py` from the local scene directory for native 1080p diagnostics at 4.8 seconds. The input is the staged 85% clip, so losses earlier in capture, translation and scaling are outside this comparison. The fine band is luma minus a 1 px Gaussian blur. The pre-grain diagnostic precedes the final protection blend and approximates the weather gain after quantization. Use it for opaque fabric, hardware and brick. For face and hand regions compare the approved control to the final output. Spatial variance alone can rise with grain. Source correlation and matched crops help distinguish retained structure from added texture. The generated image has no verified sensor data, and its markings can differ from the actual accessories.

The wall-side knit drops from 3.52 to 2.52 in the fine band before grain. Adding grain raises it to 3.86 but correlation with the input falls from 0.99 to 0.65. The exported value is 3.67. For the watch region the same sequence is 9.32, 6.32, 6.46 and 6.30. The main loss in these crops precedes H.264. Prioritize reducing source attenuation on opaque fabric and hardware and testing lower synthetic grain before changing codec settings. Maintain the V9E face lock. Evaluate real source texture before any proposed facial-light change.
