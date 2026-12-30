# Tower Bridge river lounge, first location proof

See the [presenter scene guide](../presenter-scenes.md) for the calibration record. Local outputs are in `artifacts/review/scene-dec10/london-wan-stills/london-lounge-01`. The selected technical control is V25 without falling leaves. Neither lounge test replaces it.

## Direction and findings

**B is the preferred first look.** A keeps the key more neutral. B adds warm room bounce to the same footage with protection for strongly blue materials. The change is easiest to see on the moving hands and image-right cheek. The clean shoulder outline and a trace of cool color on the temple remain visible in close inspection. The dim room makes original stage lighting and the moving badge shadow more plausible. The quiet backdrop also exposes any matte errors.

- Stage an interview just inside the window. Assume a soft source above and to camera left, a small amount of cool window fill and warm return from the room. Treat 2700 K as the appearance of the lamps. Neither lamp is intended to key the face. The flat wall sits behind the whole presenter so no bright frame or sconce runs into his head.
- The [generated plate](lounge.png) and [brief](plate-prompt.txt) are preserved. Native size is 1672 × 941. Scale once to 1920 × 1080 for the camera pass. The window occupies about 45% of the width. Deck to roof is roughly 18% of height, water to roof roughly 23%. This is larger than the suggested 15%. Keep it legible at booth viewing distance for this first test. A subtle reflection lives in the glass.
- The delivered sky sample measures 1.37 stops below a tracked forehead patch in A and 1.40 in B. This is a display-relative proxy for the lit subject. It does not establish the physical room exposure or time of day. The wall is intentionally darker than the presenter.
- Preserve E5's source, 85% framing, motion-protected detail, matte, grain and badge corrections. Disable the outdoor sky model, cloud dimming, branch, drifts, pigeons, falling leaves, masonry patches, exposure events and wind/wing audio. Use a lounge-specific depth map, a locked camera, the same English stem, short early reflections and quiet synthetic room tone at −48 dBFS RMS.
- Two quiet motion sources suffice for the first proof. Break up existing river reflections without moving the shoreline. Let small pairs of lights traverse the lower deck with the two stone piers masking the paths. Movement is deliberately hard to see at thumbnail size. No full-frame generative video pass.
- A 10-second traverse of the clear window would require approximately 69 native pixels per second, about six times the apparent speed of the deck lights. The boat would need a credible nearer route, different scale, moving reflection and wake. Defer until a blind review shows that the scene feels frozen. Prefer a partial, slower pass behind the chair. Rain would add another depth plane, refraction and potentially audible weather. Leave it out.
- Check the matched 4.21 s face and 5.67 s badge, then watch the 15-second files at normal size. The terrace comparison carries lounge audio. Longer clips need a new traffic schedule with staggered entrances, longer water review and a source-specific track. The current proof covers the original English test only.

## Reproduction

Run the local commands with the V25 Python review environment. The XE7740 job reads the existing V19 analysis, V21 cache, V24 badge track and V25 aligned cheek signals. The older terrace modules initialize the coverage array but it is not applied to this plate. Use an available worker GPU.

```bash
EXP=$PWD/experiments/scene_backgrounds/london_lounge
JOB=$PWD/artifacts/review/scene-dec10/london-wan-stills/london-lounge-01
REMOTE=/data/scene-dec10/scenes/london-lounge-01
mkdir -p "$JOB"
rsync -a --exclude __pycache__ "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window && bash run.sh 1 lounge && bash run.sh 1 lounge --warm"
rsync -a "xe7740:$REMOTE/Lounge*.mp4" "xe7740:$REMOTE/Lounge*.scene.json" "xe7740:$REMOTE/window.png" "$JOB/"
(cd "$JOB" && python "$EXP/deliver_lounge.py" && PYTHONPATH="$EXP" python -c "import window; window.preview('Lounge-plate.mp4')")
PYTHONPATH=$EXP python -m pytest -q "$EXP/test_window.py"
```

## Lounge C follow-up

Use `LoungeC-English.mp4` for review, `BC.mp4` for synchronized motion, `BC.png` for the face and wall at 4.21 s and `water-BC.png` for a motion map of where the river changes before camera movement. C uses B's exact audio packets, source, placement, restoration and scene profile. The clean plate and A/B renderer remain available.

- Project the refined presenter matte onto the walnut with a small expansion, a 42 px left and 36 px down offset, approximately 36 px of softening and up to 0.62 stop attenuation. Use current-frame coverage and fade before the window and fixture. These are artistic screen-space settings. The plate does not establish the real wall distance or light positions.
- Compute the visible area toward the right-hand practical at three distances. Add a restrained amber response to the hair, ear, cheek and upper sleeve. Leave the central face and eyes alone. The key remains dominant.
- Resample once after compositing, before shared grain. Allow 0.5% overscan and ease into a further 0.6% push over 15 seconds. Camera travel spans 3.49 px horizontally and 2.56 px vertically. The presenter remains at 85% in the room. The full frame moves with him.
- Follow the bank, glass, lampshade, furniture and vase contours. Use the same continuous reflection field on both sides of the window bar. Discard samples from solid objects. Cover the narrow static flags and poles with locally interpolated sky in the video renderer. Preserve the original deck lights and the walkway.
- C's median wall sample left of the head drops from 65.2 to 55.9 luma levels. Hair on the sconce side rises from 38.3 to 50.4, the right cheek from 105.0 to 111.0. The forehead stays at 149.8. Values use the same tracked patches after approximately undoing the camera transform. They depend on patch choice. Review for overly bright rims and shadow outlines at normal size.
- Motion under the shade rises from 0 to 2.65 levels of temporal standard deviation over 48 plate samples. At the far bank it rises from 0.17 to 2.94. The main river remains similar at 3.75 versus 3.87. These measurements exclude camera motion and grain.

After preparing B, reuse the shell variables above.

```bash
rsync -a --exclude __pycache__ "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window --full-river && bash run.sh 2 lounge --integrated"
rsync -a "xe7740:$REMOTE/LoungeC.mp4" "xe7740:$REMOTE/LoungeC.scene.json" "xe7740:$REMOTE/window-c.png" "$JOB/"
(cd "$JOB" && python "$EXP/review_c.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

## Lounge D

D keeps C's original English take, 85% scale, room bounce, sconce return, wall shadow, focus treatment, shared camera movement and exact audio stream. Use the [new plate](lounge_d.png) generated with the built-in image tool from the [edit brief](plate-d-prompt.txt) and the original empty lounge. The two room images are separate assets. Both use 1672 × 941 source coordinates. Keep C for comparison.

- The new walnut has panel joints, changing grain and low scuffs. A creased chair and cushion flank a glass, coaster and closed book. The sky has thin clouds. The upper ghost light is gone.
- The partial table-lamp reflection is added during rendering. Project the real shade about the image center at 0.944 scale and return 4.2% of the sampled linear light through the visible glass mask. The displacement and return are estimates for a near-parallel pane. The virtual image is partly hidden by the lamp and sits just above and to its right. It moves with the camera, independently of the waves.
- The foreground mask protects the new glass, book, table and chair and also sets the focus boundary. Three wave components deform the fine river texture in two directions. The deck paths and pier occlusion stay fixed. Light intensity prior to focus and encoding is multiplied by 1.32 for warm headlights and 1.55 for red taillights.
- Review the synchronized videos and the full-size window crop. The review script verifies source, restoration, settings, frame count, audio and timing. It measures temporal luma variation after undoing camera movement and tracks one light pair in each direction relative to a temporal median. Metrics are in C, D order and include compression and sensor noise.

Reuse the variables from the first test. Run after preparing C and the local room audio.

```bash
rsync -a --exclude __pycache__ "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window --lived-in && bash run.sh 1 lounge --lived-in"
rsync -a "xe7740:$REMOTE/LoungeD.mp4" "xe7740:$REMOTE/LoungeD.scene.json" "xe7740:$REMOTE/window-d.png" "$JOB/"
(cd "$JOB" && python "$EXP/review_d.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

The 15-second reference run measured river variation of 2.23 → 2.62 luma levels, with the wall at 1.15 → 1.19 and tabletop at 1.19 → 1.12. Tracked headlight contrast was 26.5 → 34.7 levels and taillight contrast was 7.1 → 11.9. River texture changed as well as animation, so compare the actual video before deciding how visible the movement feels.

To review just the window at native scale with C on the left and D on the right, run from the job directory.

```bash
ffmpeg -v error -y -i CD.mp4 -i LoungeC-English.mp4 -i LoungeD-English.mp4 \
  -filter_complex '[0:v]crop=1920:42:0:0[title];[1:v]crop=960:640:0:388[c];[2:v]crop=960:640:0:388[d];[c][d]hstack=2[p];[title][p]vstack=2[out]' \
  -map '[out]' -map 2:a -c:a copy -colorspace bt709 -pix_fmt yuv420p -c:v libx264 -crf 13 -preset veryfast -movflags +faststart CD-window.mp4
```

## Lounge E

E tests three interacting cues using D's existing plate and source. It keeps the 85% placement, facial treatment, interview key, original English audio, river motion, traffic and final camera path. D remains available for comparison.

- Project the current matte 98 px left and 63 px down onto wood only. Three 11-tap box filters at 1/8 resolution spread the penumbra. Maximum attenuation is 1.15 stops. These estimates put more of the shadow outside the presenter than the 42 px left, 36 px down projection on D. The real light position and wall depth are unknown.
- Independent continuous curves bound the variation of each practical to ±3% of linear intensity. Couple the table lamp to nearby furniture and its glass return. Couple the sconce to its wall pool and the corresponding light on the presenter. Leave the main key steady. This is an artistic test of subtle drift, with no simulated mains strobe or automatic exposure.
- Approximate depth with two planes. Cancel 82% of the camera translation and incremental push for the distant scene, fading toward occlusions. The virtual lamp recedes slightly behind the pane. Composite the reflected table and lamp, soft warm spill and a low-level room return after water and traffic. The glass effect uses the real plate as a texture source. The panel return approximates the surrounding room. All values are screen-space estimates.
- The comparison compensates for the shared camera and measures tower displacement, shade variability and wood luma. Lamp readings average small patches in encoded 8-bit luma. Compare the full video at normal speed before judging any change by the numbers alone.

Use the same shell variables, environment, D control and room audio.

```bash
rsync -a --exclude __pycache__ "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window --optics && bash run.sh 1 lounge --optics"
rsync -a "xe7740:$REMOTE/LoungeE.mp4" "xe7740:$REMOTE/LoungeE.scene.json" "xe7740:$REMOTE/window-e.png" "$JOB/"
(cd "$JOB" && python "$EXP/review_e.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

For the 15-second E render the tower travels 4.65 × 2.07 px relative to the room, compared with 0.10 × 0.09 in D. Median wall luma left of the face falls from 56 to 40, with the upper control patch staying near 55. Each shade varies by about 4.2 luma levels across the shot and under half a level between adjacent frames. These are aesthetic checks measured on the decoded delivery. The floor-to-ceiling glass still has limited visible depth near the frame. An angled window reveal would be a useful structural comparison.

## Lounge F

Run F after E. F reads the exact rendered E plate, focus map and camera profile. Its audit names LoungeE as the scene because the background is reused. F writes its own video and audit. It does not rebuild the window or change the 85% English presenter treatment.

- Use a high frontal key biased toward camera-left as the lighting assumption. The bright forehead toward the left and warm cheek on the other side give mixed cues. The offset is an estimate rather than a measured reconstruction.
- Project the current matte 78 px right and 82 px down around the chest anchor with the existing 1.035 expansion. Use three 5-tap box passes at one-eighth resolution for approximately 20 px standard deviation. Cap attenuation at 1.6 stops in linear light. Keep the wall around the sconce illuminated and allow the arm shadow to extend below it.
- Review EF.mp4 at interview size and EF-shadow.mp4 at native crop size. Watch the sway between frames 255 and 300. The review compensates for the shared camera transform and measures the hairline and wall separately. E provides the reference wood to the right of the head. EF-shadow.png shows the same moment at 4.21 seconds.
- Reuse the environment and variables above. The original D and E controls remain available.

```bash
rsync -a "$EXP/integration.py" "$EXP/lounge.py" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 lounge --right-shadow"
rsync -a "xe7740:$REMOTE/LoungeF.mp4" "xe7740:$REMOTE/LoungeF.scene.json" "$JOB/"
(cd "$JOB" && python "$EXP/review_f.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

The F comparison measured 22 px of horizontal range at the hairline and 20.6 px at the right shadow edge after camera alignment. Between 10.63 and 12.50 seconds the hairline moves 17 px left and the shadow follows by 15.2 px. The estimates use the right hair boundary in E and the half-depth point of the wood darkening in F relative to E. They check motion coupling and do not establish the actual lighting geometry. The wood sample to image-right drops from 65.3 to 29.5 luma levels while the upper wall holds at 52.3.

## Lounge G and H

G tests the proposed lower, lighter, softer shadow. H separates the uncertain height estimate from the changes in light loss and edge softness. All three variants use E's cached moving plate and the same 85% source, audio and presenter treatment.

| Test | Right, down at chest (px) | Peak linear light loss | Approximate edge width (px) |
| --- | --- | --- | --- |
| F | 78, 82 | 67% | 52 |
| G | 78, 152 | 33% | 100 |
| H | 78, 82 | 33% | 100 |

Edge width is measured from 10% to 90% coverage on a straight matte boundary before the shared lens pass. The broad transition uses three centered box passes of widths 9, 9 and 11 at 1/8 size. G and H remove one third of the incident light at full coverage, with proportional attenuation on partially lit pixels. F used an exponential curve, with a 1.6 stop maximum. Display luma changes depend on the tone curve and wood level.

F already projected down. A 1.035 enlargement around y=510 shifts a crown at y=245 upward by about 9 px relative to the nominal offset. A mostly sideways head sway still moves the shadow sideways regardless of the constant downward offset. The direction and size of the visible crescent depend on the coverage hidden behind the presenter. The inferred angles and light ratios are hypotheses.

Run after F with the same environment and assets. Compare FG.mp4 and GH.mp4 at interview size and FGH-shadow.mp4 for the three native crops. Use the same E footage as the right-wall reference for every test.

```bash
rsync -a "$EXP/integration.py" "$EXP/lounge.py" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 lounge --soft-shadow && bash run.sh 1 lounge --soft-original-height"
rsync -a "xe7740:$REMOTE/LoungeG.mp4" "xe7740:$REMOTE/LoungeG.scene.json" "xe7740:$REMOTE/LoungeH.mp4" "xe7740:$REMOTE/LoungeH.scene.json" "$JOB/"
(cd "$JOB" && python "$EXP/review_g.py" && python "$EXP/review_h.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

Median 8-bit luma on the wood beside the temple was 69.3 without the right shadow, 40.7 in F, 67.8 in G and 60.6 in H. Beside the jaw the same order gave 62.9, 27.5, 51.5 and 50.2. H retains a little more evidence of head movement while both softer treatments avoid the dark patch beside the jaw. The tracked hairline moves 17 px left from 10.63 to 12.50 s. Estimated shadow travel is 15.2 px in F, 13.8 in G and 14.3 in H. The edge estimates sample different heights and are less precise where the transition is broad and faint.

## Lounge I

Start from F and halve the projection displacement at every point. The offset becomes 39 px right and 41 px down with 1.0175 magnification around the original chest anchor. Preserve F's 5-tap filter and stop curve. Use a 0.8-stop maximum, half F's attenuation in stops. The linear light loss and displayed luma change are different quantities.

The 15-second FI comparison uses the same E plate and the original English presenter at 85%. The measurements track the ear on E and sample the exposed walnut 7 to 16 px beyond it, using E's image-right wood as the reference. On this strip, median visible darkening in I was 48% of F. Median distance to the half-depth point was 37.5 px in I and 73.1 px in F. This localized measurement does not describe every point on the shadow. See FI-shadow.mp4 for the moving silhouette.

Use the variables above with the existing E and F controls and room audio.

```bash
rsync -a "$EXP/integration.py" "$EXP/lounge.py" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 lounge --half-f-shadow"
rsync -a "xe7740:$REMOTE/LoungeI.mp4" "xe7740:$REMOTE/LoungeI.scene.json" "$JOB/"
(cd "$JOB" && python "$EXP/review_i.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

## Lounge J

J keeps I's 85% original English presenter, projected shadow, shared camera and sound. The new plate uses the registered frame and sill from `joinery_j.png`. See `joinery-j-prompt.txt` for the two image edits. Keep the original bridge, river and furniture outside the joinery and contact blends.

Assume a nearly front-facing wall and a principal point near (836, 470) in the 1672 × 941 plate. The right edge of the opening falls left of that point. The casing hides most of the side recess, so the visible depth comes from the sill, the contact shadow and the stepped trim. The new glass ends at (719, 780), which sacrifices some visible river. Check the table edge and the sill for water motion leaking onto solid materials.

In linear light, combine a dim projection of the room with a scaled view of the actual lamp. Use a 0.853 virtual shade scale and 8.4–9.6% reflectance, with 22% of the lamp return assigned to the secondary surface. Let the lamp and reflected light vary together. Use nearby exterior colors and interior lights for the trim and sill. These are visual estimates. Lens calibration, glazing and room dimensions are unknown.

Run after I with the environment above. IJ.mp4 compares the full frames. IJ-detail.mp4 preserves native window pixels. The review verifies presenter settings and audio, then records the registered frame edge, tower motion and local luma in lounge-j.json. Across 360 frames the measured vertical edge had zero whole-pixel travel after camera alignment. This check cannot rule out subpixel changes.

```bash
rsync -a --exclude __pycache__ --exclude .ruff_cache "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window --recessed && bash run.sh 1 lounge --recessed"
rsync -a "xe7740:$REMOTE/LoungeJ.mp4" "xe7740:$REMOTE/LoungeJ.scene.json" "xe7740:$REMOTE/window-j.png" "$JOB/"
(cd "$JOB" && python "$EXP/review_j.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

## Lounge K and L

K is a generated architecture concept. L uses only its narrow empty window joint and some neighboring wood. It retains J's moving exterior, sill, projected shadow, actual 85% English source, motion, restoration and sound. The K concept comes from a frame after camera motion. Offset the strip by 11 and 2 source pixels to align it to the glazing and sill before compositing. The registered source is `joinery_k.png` with its edit instructions in `joinery-k-prompt.txt`.

L tests the combined lighting feedback. Compare with J for a matched video control. K can guide the architecture but cannot serve as a matching frame for presenter identity or camera noise.

- Raise the shades with a soft highlight roll-off. Warm the wall below the sconce and the upholstery near the table lamp. The animation uses the same time-dependent intensity for each fixture and its local bounce.
- Increase the brightness of the virtual shade behind the glass, accounting for its warmer color before highlight roll-off. Reuse J's glazing mask, reflectance, parallax and secondary return. The projecting bronze trim and its highlights are removed. Add a 7-pixel box filter only in the distant view using the existing depth map.
- Adjust relatively neutral materials below the face and the right wool sleeve in linear light. Protect cyan lanyard dye, avoid extra face synthesis and gently attenuate the brightest forehead region using the existing face track.
- Use a single signal-dependent noise field after the shared camera transform. Remove the separate presenter and background noise multipliers for L. The test uses a grain control of 1.61. This parameter is upstream of the encoder.
- Sample the decoded frame at 4.21 seconds in `review_l.py`. Values are mean Rec.709 luma codes, ratios of mean encoded red to blue, and the standard deviation of a luma residual after subtracting a 1 px Gaussian. The latter includes texture and codec effects. It does not isolate sensor noise. The K still is resized for the same regions. Compare stationary lighting regions over all 360 frames after camera compensation. See `lounge-l.json` in the review folder. Individual small fabric samples are sensitive to placement.

Run after J using the environment and paths above. The two render commands build a separate LoungeL scene. Keep the generated K reference out of the presenter path.

```bash
rsync -a --exclude __pycache__ --exclude .ruff_cache "$EXP/" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 window --practicals && bash run.sh 1 lounge --practicals"
rsync -a "xe7740:$REMOTE/LoungeL.mp4" "xe7740:$REMOTE/LoungeL.scene.json" "xe7740:$REMOTE/window-l.png" "$JOB/"
cp -n "$EXP/joinery_k.png" "$JOB/LoungeK-window-concept.png"
(cd "$JOB" && python "$EXP/review_l.py")
PYTHONPATH=$EXP python -m pytest -q "$EXP"
```

## Lounge M

Selected as the current Tower Bridge lounge baseline. Keep this version and its published English clip available while testing other scenes.

Reuse L's exact plate, camera and presenter. Keep the shadow offset at 39 px right and 41 px down with the existing blur and expansion. If L transmits a fraction T of the wall light, M transmits 1 − 1.25 × (1 − T). This increases the amount of light blocked at every coverage by 25%. The peak loss increases from 42.6% to 53.2%. Displayed luma depends on the wood, lens response and encoding.

Run after L with the same variables. The review verifies all other settings and the audio against L and measures the exposed wood 7 to 16 pixels past the tracked ear. See LM-shadow.mp4 for native crops.

```bash
rsync -a "$EXP/integration.py" "$EXP/lounge.py" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh 1 lounge --stronger-shadow"
rsync -a "xe7740:$REMOTE/LoungeM.mp4" "xe7740:$REMOTE/LoungeM.scene.json" "$JOB/"
(cd "$JOB" && python "$EXP/review_m.py")
```
