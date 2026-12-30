# Designing a location around recorded speech

**[Seine F](benchmark/README.md) is the cross-scene realism benchmark.** Watch the approved English file first, then fill in a [new scene brief](benchmark/scene-brief.md). Use the [comparison tool](benchmark/compare.py) for matching test windows. Human review determines acceptance.

Use this guide for a new location or a new presenter. Start with the actual recording. The goal is for a viewer to believe a single camera recorded the speaker in the room. A generated portrait can help identify the intended contrast, lens response and color. Keep its face, text and hands out of the production image.

## Choose a control and keep its provenance

| Question | Control | What it establishes |
|---|---|---|
| What is the human-reviewed quality reference? | [Seine F](benchmark/README.md) | 15 s of original English, Parth at 100%, repaired railing, E Flare and targeted source texture. Keep this reference separate from the new scene. |
| Can this framing work with a distant landmark? | [Fuji V4C](kawaguchi_v4/README.md) | The selected Fuji treatment. Preserve original framing and use depth to guide focus. |
| Does motion stay coherent for 30 seconds? | [London E5 V9E](london_e5_v9/README.md) | Earlier translated control. It predates the source-first render path. |
| What does the actual English take support? | [Source-first studies](london_e5_source/) and [V20–21](london_e5_v20/V21.md) | Keep one source, one geometry track and one final lens and sensor pass. |
| Which details still give away the composite? | [V22](london_e5_v22/README.md), [V23](london_e5_v23/README.md), [V24](london_e5_v24/README.md) | Compare the same blink, syllable, gesture and crop. Separate corrections to the speaker, the plate and the soundtrack. |
| What is the latest terrace control? | [V25 without falling leaves](london_e5_v25/README.md) | Original English, 15 seconds, 85%. Preserve the approved absence of falling leaves. This is a short test. |
| Does a simpler setting help? | [River lounge](london_lounge/README.md) | New location test with the V25 speaker and different scene lighting. |

### 1. Inspect before generating

- Pull a neutral expression, open mouth, blink, hand gesture and fast turn. Track head and hand envelopes across the full take. Inspect hair color, nose sheen, cheek contrast, wrist hardware, the cast shadow on the badge and the direction of the source key.
- Record the subject framing, lens and camera height if known. Use a common horizon and vanishing directions. Check scale with at least two independent references in the same depth plane. Brick courses, railings, stairs, windows and reflections expose inconsistent perspective. Record estimates separately from measured dimensions.
- Parth carries a high camera-left key, cool edge contamination and directional shadows. Favor a location with a soft high-left source, a plausible cooler fill and a quiet area behind the head. A distant background can leave room for light to fall away. A nearby wall requires a plausible moving shadow. Allow space between speaker and wall so a sharp wall shadow is unnecessary. A low table lamp or a sconce behind him cannot explain the key on his forehead.
- Keep bright openings, mullions, lamps and strong horizontal lines clear of the animated silhouette. A navy sleeve should separate from the wall without a halo. Judge the face first at normal playback size. A darker background alone did not resolve the E5 cutout.
- Record a neutral, high-resolution master on future shoots. Use a broad key, controllable fill, modest shutter blur and clean dialogue. Avoid colored stage rims. Save camera and lighting measurements, a room tone take, clean background and a reference chart if available.

**Select for everyday movement before generating a plate.** Compare [what keeps each location alive](benchmark/README.md#choose-locations-where-movement-belongs) with the presenter in frame and the most conspicuous event removed. Prefer visible water, reflections or distant transport when they fit the setting. A scene that depends on close pedestrians or birds needs a convincing source for the entire action.

### Check the place and the silhouette before animation

- **Preserve a known location.** Start from a cleared photograph or footage of the actual viewpoint. Save the source, creator, license, crop and an uncropped view. Trace both curbs, the road exit, pedestrian access and rail ends. Reject invented crossings or landscaping even when the image looks photographic. On Lombard the exit onto Leavenworth stays open. On California Street no barrier can run across the tracks.
- **Show where both people stand.** Mark the operator and the presenter's standing area on the same side of the street. Trace the rail and paving below the waist crop. A clear head position does not establish foot placement. On stairs, check the landing, pitch, eye line and which side of the handrail each person occupies. Record uncertainty where the photograph ends. Move to another real vantage point if more space is needed.
- **Judge the entire outline.** At normal size and 100%, compare the crown, temples, ears, jaw and shoulders with Seine F during sway and gestures. The Golden Gate sky traced an uninterrupted silhouette even after correcting the reflections. Favor naturally varied midtones already behind part of the head. Keep enough contrast to separate hair from shadow. Added branches and a darker sky require the same review.
- **Verify motion against the same viewpoint.** Allow headlights to appear only on visible road segments. Keep occlusion by hedges, steps and cars. A viewpoint from the stairs may hide the road completely. If so, source a different angle or choose another motion cue.

### 2. Design a still that can survive motion

1. Generate an empty, locked plate with spare resolution. Include physical furniture or architecture at a second depth. Respect the skyline and leave foreground space where a camera operator would actually stand.
2. Place the original speaker before spending GPU time on animation. Compare registered full frames and crops. Reject bad bridge geometry, repeated windows, unsupported brackets, broken reflections, overly saturated paving or grass and implausible camera height now.
3. Measure the finished plate. Record actual tower size, key-to-background difference, lamp positions and negative space. A prompt is a brief, never proof of those values. Preserve the original asset, prompt and any approved repairs.
4. Use the fewest credible motion sources. Assign each a clock, depth, projected size, occluders, path, contact or reflection and sound cue. A quiet shot can remain still between events. Do not add a stick or falling leaf solely to cross the presenter. Independent review rejected the E5 leaves despite the successful sleeve overlap.
5. Keep a mask for static geometry. Repair seams before focus, sensor grain and shared camera motion. Use real material samples at the existing scale and illumination. Keep varied bonds, mortar, weathering and shadowed courses. Check joins at 100% around the speaker and along drains, arches and sills.

### 3. Render the speaker once

- Use the highest-quality English master and its native timestamps. Cache segmentation, normals, source detail and face track by source hash. Keep the original track running across speech boundaries and pauses. For translation, provide timed speech edits only where needed. Avoid grading an already rendered delivery again.
- Recover detail before the final lighting pass. Average only motion-aligned fine luminance with confidence weighting. Exclude eyes, eyelids, mouth, hair, ears and silhouette from cheek restoration. Protect teeth and expression. Inspect logos, watch holes, mic, finger interlocks and fabric for shimmer. Never introduce invented identity detail to match an AI reference.
- Treat outer alpha coverage separately from color within opaque hair. Preserve real shutter blur at moving fingers. Correct unwanted blue or teal locally while protecting the lanyard and navy knit. Neutralize violet in dark iris samples only. Keep catchlights, whites and eyelids intact.
- Match light in linear RGB with a bounded contribution from the actual surroundings. Adjust large-scale key, fill and highlights before local contrast. Correct the badge shadow in tracked paper coordinates. Preserve lettering, QR marks and contact shading. Blur the illumination field rather than the badge. Inspect the opening gesture for moving rings or disappearing text.
- Apply optical softness by distance. Inspect at native resolution before adding more blur. A single premultiplied composite, shared exposure, optional shared camera movement, exposure-dependent grain and one delivery encode should cover both layers. Avoid shifting the background alone. A fixed camera is acceptable.
- The shot-specific profile, masks, pixel coordinates, cached faces and sound bed are not portable defaults. Keep scene changes separate from the shared renderer and use ordinary array operations or PyTorch where practical. The current XE7740 worker uses CUDA. AMD and Intel Crescent Island execution require separate validation.

### 4. Keep motion local and timed

| Element | Preferred approach | Reject when |
|---|---|---|
| Sky, wind and water | One continuous field per physical region. Keep buildings and occluders fixed. Break up reflections with several wave speeds. Drive related foliage from the same gust. | Hard patch boundaries, repeated four-second loops, an isolated moving leaf in a still canopy, or a warped skyline. |
| Roadway | Project speed at deck depth. Use tiny partially hidden roofs or lights, multiple staggered starts and both directions. Pass behind stone piers and parapets and continue through openings. | Toy cars, a single conspicuous vehicle, lights over masonry, a disappearing lane or travel on the high walkways. |
| Boat | Approve a plausible waterline, wake, reflection, transit distance and speed. Prefer a partial transit or no boat when the span is too large for the duration. | Bright dots that slide without a hull, reflections that drift independently, or a conspicuously fast crossing. |
| Ducks and pigeons | Approve local species, resting pose and size against a same-light clean/occupied pair. For Wan, generate short high-resolution action crops on the existing XE7740 pipeline. Judge at delivery size and in slow motion. | Neck stretch, missing heads, changing species, abrupt size changes, sliding feet, repeated pecks, frozen wings or wall intersections. |
| Takeoff and landing | Use a continuous generated action through contact, weight shift and wing folding. Reject takes that need a snapped standing pose. If landing fails, start grounded and use one staggered departure with a clear path. | Crossfading unrelated poses, ghost silhouettes, an unsupported glide, or motion that competes with the speaker. |

For a minute, retain a fixed world and author independent events on an elapsed-time timeline. Use short Wan2.2 takes for motion that needs them. Recheck at 8–10 seconds, each join, 30 seconds and the end. Avoid stretching 16 fps motion to 24 fps by relabeling the frames. Choose cyclic endpoints only for cyclic motion. Check both position and velocity and remove duplicate boundary frames.

### 5. Sound is part of the scene

Keep the English or translated dialogue separate from the environment. Use a continuous setting-specific bed through pauses. Outside, match wind, river and traffic to the picture. Inside, attenuate distant exterior sound and prioritize quiet interior reflections. Remove obsolete cues whenever a visual event changes. Generate onset times from the same action schedule. Verify event offsets and listen to the actual AAC delivery. Report stem RMS, mix pause floor and dialogue separately. Test the intended booth loudspeakers before setting final loudness.

### 6. Release checks

- Start with stills, then 5 seconds for motion feasibility, 15 seconds for gestures and sound, 30 seconds for stability, then the full speech. Record source hashes, software settings, media dimensions, effective frame rate, edits and any assumed geometry. Use the same timestamps for each comparison.
- Review at normal speed without prompting viewers, then inspect crops. Ask what looked artificial and when. Log independent observations even if a local metric improved. Compare both a quiet and a busy gesture. Inspect first and last frames plus any brief excursion a sparse contact sheet can miss.
- Track the forehead-to-cheek lightness gap, chroma, moving high-frequency detail, shadow boundaries, static-region luma drift, motion coverage, audio sync and loop timing. Recheck motion-aligned and unaligned signal changes. Grain and resampling influence both. A low difference can also mean lost detail.
- Keep the master delivery and a separate frame-locked comparison. Label generated backgrounds and reference stills in the review. Record what is still uncertain, obtain display permission for final assets, and retain a rollback point.

### Parth calibration by location

**Seine F.** For this take, start at scale 1.0 with placement (0, 0). F used the same native 60 Hz track and 25 Hz analysis interval as the terrace. The environment, depth, exposure, flare, final sleeve edge and high-frequency skin pass differ. Consult the [accepted render record](benchmark/SeineF.scene.json) and [finish settings](benchmark/README.md). Recheck every placement against the new geometry.

**Terrace V25.** This earlier control uses 60 Hz native face samples, 25 Hz analysis frames 437–811 and 360 output frames at 24 fps. Scale is 0.85 with placement (550, 162) at 1920 × 1080. Verify the source before reusing any coordinates. V25 uses five aligned samples at offsets −5, −2, 0, 2 and 5, 80% cheek residual and up to 30% attenuation on small bright peaks. Eye and mouth restoration are excluded. The tracked lightness gap is about 11 L* in this overcast exterior. It is a control measurement, not a target for every room.

The single terrace bird departs at frame 185. Wing audio starts at 7.725 s. The outdoor bed is −38.42 dBFS RMS. The branch range is approximately 5 × 6.5 px including camera movement. No airborne leaves remain. Keep these event and sound choices local to that shot.
