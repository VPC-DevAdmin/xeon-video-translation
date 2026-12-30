# Seine F • Human-reviewed realism benchmark

**Use [Seine F English](../../../artifacts/review/scene-benchmarks/seine-f/SeineF-English.mp4) as the visual reference for every new presenter scene.** The project owner reported the first human realism pass and selected F as the best Seine version. The approval covers this 15-second English clip with generated scenery. Translation, other presenters, longer cuts, different viewing conditions and deployment still need their own reviews.

Start a [scene brief](scene-brief.md) before making assets. Watch F once with sound at the intended display size. Then inspect the [opening at native resolution](../../../artifacts/review/scene-benchmarks/seine-f/first.png) and the six checkpoints below. Save the first impression before discussing technical changes.

![Seine F, left to right at 0, 4.83, 5.75, 9.67, 12.50 and 14.96 seconds](../../../artifacts/review/scene-benchmarks/seine-f/samples.png)

## What makes the shot work

**The scene explains the recording.** Parth can plausibly have a broad, slightly elevated light near camera left and cooler fill from open sky. The warm lights behind him belong to a distant bank. They can glow brightly without casting a local orange key across his face. Open space behind him removes the need for a close wall to catch a moving shadow. His sweater, badge and handheld gestures belong in a cool evening interview. The location remains recognizable as a type of place without relying on exact landmark geometry.

These are visual judgments supported by the comparisons. The human decision establishes the quality of the combined shot. Several changes were bundled, so their individual contributions remain estimates.

| Watch F at | Evidence in the shot | Transfer to a different scene |
|---|---|---|
| 0 s | Roughly 100 px of headroom, eyes near y 260, face just left of center. The shoulder line falls against the brighter river. The coping runs behind the torso near y 560. The central stone support is hidden. | Test real people at several scales with a common camera and credible horizon. Keep the eyes, arms, badge and widest gesture in view. Lay out near, middle and distant planes before animation. |
| 0–4.83 s | A boat already partway out of frame travels left and slightly toward the camera. Its hull stays rigid, cabin returns break up below it and the wake lingers behind earlier stern positions. The moored boat on the opposite bank barely moves. | Pick a short, observed path and one contact event. Couple scale, waterline, velocity, occlusion, reflection and sound. A partial crossing is credible and keeps the speaker dominant. |
| 5.75 s | The hull is gone. Water continues through the gaps between the balusters. Gold highlights sit behind the stone. The hands reveal the badge. | Look for a second silhouette, a fading patch boundary or a texture moving on solid geometry. Inspect the transition after the event, with and without final blur. |
| 9.67 s | The shot still has activity. Small tail and head lights pass behind poles at road level. The river and moored launch remain active while buildings stay rigid. | Design a quiet interval before adding more actions. One sustained environmental process and a second distant cue often suffice. Avoid repeating the main event or moving the whole world to fill time. |
| 12.50 s | The presenter tilts his head, opens his hands and exposes the watch, lanyard and badge. The river stays brighter than his sleeves. | Check detail during the widest gesture, where the matte crosses different backgrounds. Inspect catchlights, moving fingers, hardware, text and contact shadows. Preserve actual motion blur. |
| 14.96 s | The camera, sound and lighting have a continuous history. This is an excerpt of ongoing speech. | Check the final cut and every join. Maintain absolute scene time through pauses and translations. Give a standalone delivery a deliberate speech endpoint. |

**Residual risks.** A bank light comes very close to the image-left temple. Repeated balusters and soft pairs of traffic lights remain recognizable patterns under magnification. Keep more clearance around the full head track next time. The boat is a projected element with approximated heave and pitch. A closer path, large turn or camera translation would require new views or real geometry. The plate is Paris-inspired. Verify site accuracy independently for a named landmark.

## Choose locations where movement belongs

**Prefer a view that would stay visibly active for the whole speech if nobody arranged an event for the camera.** Seine F has substantial movement. The river ripples, reflections break up and traffic continues even when the cruise boat is gone. The scene supplies the reason for all that motion. The implementation still animates it from registered stills.

Screen candidate views at the intended speaker scale. Hide the optional action, place the presenter and hold the camera still. What would a viewer still see moving on either side for a minute? Would people expect something else to be moving? A river hidden behind the speaker or an empty commuter platform at rush hour fails this test. A quiet room may need very little motion.

| Prefer when visible at delivery size | Why it works | What can still give it away |
|---|---|---|
| Water and broken reflections | Many small changes share one surface. No individual ripple needs a persistent identity. | Reflections detach from their sources, waves stop at a mask boundary or the pattern repeats. |
| Distant traffic, moving headlights, trains or ferries | Rigid shapes can follow constrained paths. Distance and partial occlusion leave little fine geometry to invent. | Constant spacing, toy scale, implausible acceleration or motion through a support. Fixed streetlamps should remain steady. |
| Nearby people or animals only when the scene needs them | Viewers track bodies, species, joints, gait and contact even during a short action. A single bad landing can dominate the review. | If anatomy is essential, prefer a suitable continuous recorded take or validate the complete action at final size before committing to the location. |

When two views suit the recorded lighting and perspective equally well, choose the one that stays alive with the least dependence on staged events and articulated bodies. For example, point a station view across distant tracks toward a passing train instead of down a platform that needs close pedestrians.

## Which iterations earned their place

| Comparison | What changed and what to carry forward |
|---|---|
| [A to B](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/Seine-AB.mp4) | Same plate, 85% to 100%. B better matched the supplied example and reduced unused sky. Treat 100% as the first trial for this take. Let geometry and gestures decide the placement for another shot. |
| [B to C](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/Seine-BC.mp4) | Restored bright lamp cores before defocus, gave stone fixed wear, changed departure speed from roughly 64 to 47 output pixels in the first second and coupled the wake. The earlier local C was derived from B. Use the fresh source C for the next comparison. |
| [C to D](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/source-cd/Seine-CD.mp4) | Open-water median rose from 117 to 175 while the example measured 191. Vary fixture intensity, size and hue once per lamp. Animate what those lights illuminate. Keep moving traffic distinct from fixed streetlamps. |
| [D rail repair](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/source-cd/Rail-repair.png) | Brighter water revealed blue wedges. The repeated symmetric mask missed the visible sides of the bases. Trace each gap from the ungraded plate. Use one coverage map for light, motion and wear, filter only valid water samples and apply the near lens across the rail once. Test every bright grade this way. |
| [D repaired to E and E Flare](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/source-cd/Presenter.mp4) | Lower exposure, gentler knit, corrected matte and light wrap reduced separation. The tinted curve lifted a dark sleeve sample from 1.1 to 11.4 and flattened the face. The flare alternative reached 4.4 while retaining more facial contrast. Use the scene's own colors and keep the darker anchor where it belongs. |
| [E Flare to F](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/source-cd/Skin-motion.mp4) | A small addition to forehead and cheek texture survived compression. The eye highlights, speech and silhouette stay outside this correction. Stop when detail holds in motion. A higher skin score can amplify compression noise or exaggerate age. |

## Recipe for a new location

1. **Start with the actual camera take.** Save its hash, timing, scale, alpha and speaker motion envelope. Inspect key direction, skin, black point, collar, hands and hard shadows. Decide which sources and surfaces could produce them. If the location demands a different shadow direction or a strong unrecorded rim, change the location or lighting plan first.
2. **Plan depth before generating.** Use the [two plate briefs](../seine_bridge/prompts.md) as examples. Request a level, locked empty view with sufficient border for the camera move. Give it one nearby recognizable surface, an open middle distance and a softer far plane. Place scattered highlights away from the head path. Generate an occupied edit for a moving object using that exact view and light. Isolate only the object. Preserve the clean plate and all registrations.
3. **Test the actual speaker in stills.** Review an opening, a head turn and open hands. Check scale against two physical cues, horizon, rail or sill corners, focus and negative space. A human should be able to describe where the camera is standing. Reject a poor fit here. Keep the lighting, lens and masks adjustable independently.
4. **Animate only the parts that need it.** Use measured paths for rigid objects, fields for water or wind, per-object occluders and fixed texture on solids. Use short Wan2.2 crops for complex organic action when required. F used registered stills and programmed motion. A full-frame generative pass would risk changing fixed geometry. Keep a clean control with each moving layer disabled.
5. **Integrate the presenter from the master.** Reuse tracking and source-supported restoration only for the matching recording. Protect translated lip and jaw edits. Match large-scale exposure, shadow color and the light source first. Check edge color separately from coverage, then local wrap, focus and fabric. Make facial texture the last isolated trial. Keep a control without it.
6. **Use a shared camera and delivery.** Composite premultiplied layers in linear light. Apply a common camera response and any final movement before adding exposure-dependent grain. Encode once. Keep the continuous location bed separate from speech and time every discrete sound to its visible cause. Listen during pauses and after exits.
7. **Review the actual export.** Watch unprompted at normal size with sound. Inspect enlarged crops afterward. Separate tests for plate motion, speaker treatment and audio. Check 5 seconds, 15 seconds, 30 seconds and the complete intended duration as relevant. Record reviewer, timestamp, artifact, decision and fallback. Keep rejected takes with the failure reason.

### Adapt the logic to the setting

| New setting | Keep | Rebuild |
|---|---|---|
| Windowed interior | Warm practicals, cool fill, small distant action | Solve glass reflections and sightlines, sill perspective, local lamp spill, a wall shadow driven by the live alpha, indoor room tone and attenuated exterior sound. |
| Daylight overlook | Clear subject, receding depth, observed local motion | Use shade or overcast light for this recording unless the source supports hard sun. Match haze, shadow direction, ground scale, moving foliage and wind. Remove dusk flare assumptions. |
| Busy street or square | Stable architecture and independently timed actions | Plan lanes and occluders. Use real or continuously rendered movement for prominent pedestrians. Test identity, limbs, scale and entrances before accepting a long shot. |

## Technical reference and limits

The [render record](SeineF.scene.json) preserves the exact profile, source and cache identifiers. The profile alone omits several finishing operations. [The experiment instructions](../seine_bridge/README.md) describe the worker dependencies. Revalidate masks, distances, clocks, color, optics and audio per take. Pixel values below are observations or trial settings at 1920 × 1080.

| Stage | Actual F settings |
|---|---|
| Source | Parth at scale 1.0, translation offset (0, 0), original English, native 60 Hz track. Analysis at 25 Hz on [437, 812), 375 source ticks. No speech edit tiles. Final H.264, limited-range BT.709, 24 fps, 360 frames, 15 s, stereo AAC 48 kHz. |
| Scene | [Original plate and wave field](../seine_bridge/river.py), [C boat and wear](../seine_bridge/seine_c.py), [D skylight and traffic](../seine_bridge/seine_d.py), [rail repair](../seine_bridge/seine_rail.py). Native coordinates 1672 × 941. The nearby rail is behind the presenter. No artificial object passes in front of him. |
| Speaker | [Source-first presenter](../seine_bridge/presenter.py), including London V25 face and badge corrections. The inherited exposure setting is −0.115. [E Flare](../seine_bridge/seine_finish.py) applies an additional −⅓ stop in linear light. The 5% screen uses a broad σ150 px plate field in display space. Keep the separate tinted lift disabled. |
| Matte and materials | Upsample the existing alpha 2× for a 1 px erosion, downsample and feather σ0.8. Average sleeve transition grew from about 2.3 to 3.6 px. Use a σ20 plate field with a σ2.5 inner edge response, gated by background brightness, at up to 30%. Filter cloth at σ0.65, protect skin, and cool light neutral fabrics selectively. |
| Skin | F retains earlier cached SeedVR2 restoration. [The extra correction](../seine_bridge/seine_skin.py) uses only original luma evidence at native offsets −4, −2, 0, +2, +4. Align neighbors, require same-sign evidence on both sides and cap at five code values before finishing. Forehead and cheeks only. Rebuild tracks and masks for a new performance. |
| Camera | [One transform](../london_lounge/integration.py) after composition, zoom 1.005 to 1.011 with small horizontal and vertical movement. One grain field, base strength 1.48, 25% shadow increase below level 25 tapering off by 50, highlight fade from 205 to 230. |
| Audio | [River mix](../seine_bridge/review_seine.py) uses isolated English dialogue, air, distant traffic, water and a low left-biased motor fading with the departure. No terrace wing cues. −39 dBFS RMS is the separate bed setting. The delivered mix contains speech. |

### How to read the numbers

[Measurements on the accepted delivery](measurements.json) use full-range decoded BT.709 luma. The opening forehead, cheek and sky medians were **131, 119 and 179**. Knit residual standard deviation was **4.29**, down from 8.48 on repaired D. Sample comparable materials, light direction and edge contrast in the next scene. A dim room may legitimately reverse the sky-to-face relationship.

After undoing the common camera move over seconds 7–15, mean pixel temporal standard deviation measured **1.27 on stone, 1.33 in sky, 2.76 through rail openings, 3.69 on the moored boat, 6.26 on open water and 27.90 on traffic**. This distinguishes active surfaces from rigid ones even after the departure. Grain, resampling, crop size and occlusion affect these readings. Inspect motion by eye for slipping edges and obvious repetitions.

[Tracked detail measurements](../../../artifacts/review/scene-dec10/london-wan-stills/seine-bridge-01/source-cd/Skin.json) use a different time window and statistic. From E Flare to F, median forehead detail rose 2.17 → 2.56 and cheek detail 2.10 → 2.43 and 3.15 → 3.76. Motion-compensated changes in those areas rose roughly 3–4%. Eye, mouth and hair detail stayed nearly constant. These are diagnostic comparisons. None is a pass threshold.

## Verify and compare

The [acceptance record](seine-f.json) pins the approved delivery and the original render record separately. Its human decision remains distinct from the renderer's unchanged automated certification flag. The reference lives outside the experiment output directory. Preserve it when rerunning F. If review media are stored elsewhere, use `--reference` with a byte-identical copy. New renders need a separate review even when their settings match.

Run from the project root with Python, FFmpeg and ffprobe. The first command verifies both hashes. The second produces a silent side-by-side, six paired frames, a JSON report and a blank scene brief in a **new** directory. Replace the candidate paths for each trial.

```bash
B=experiments/scene_backgrounds/benchmark
python3 "$B/compare.py"
python3 "$B/compare.py" --candidate path/to/candidate.mp4 \
  --record path/to/candidate.scene.json --out artifacts/review/new-scene-v1
```

The comparison puts F on the left. It checks for a common 15-second, 1080p, 24 fps timeline and reports whether the optional render record declares matching source and edit timing. A matching clock cannot prove matching gestures. For other durations or rates use the [manual review](scene-brief.md) and preserve native timing. Play each original separately with sound.

To reproduce the F-specific measurements with NumPy and OpenCV, run `python3 experiments/scene_backgrounds/benchmark/measure_seine.py artifacts/review/scene-benchmarks/seine-f/SeineF-English.mp4`. Define new regions and invert the new camera move for other locations. Use the [presenter guide](../presenter-scenes.md) for the wider production checklist, including platform validation, permission and disclosure.
