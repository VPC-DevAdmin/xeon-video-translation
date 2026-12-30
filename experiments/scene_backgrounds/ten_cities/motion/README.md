# Three motion tests with Seine F as the control

## Current Budapest baseline

Chris selected [Budapest Wan 18Mix](WAN18.md) for subsequent comparisons. Use the [18Mix English master](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-18/Budapest-18Mix-English.mp4) with Parth at 100%. Seine F remains the cross-location benchmark. Earlier selections below describe the experiments at the time.

The [Wan 20 motion study](WAN20.md) compares window light, traffic and atmospheric changes with the 19A focus selected in blind review.

Use the review folder at `artifacts/review/ten-cities-01/motion`. Open index.html and play the comparison. Press 1–4 to switch to a full-resolution location at the same moment, G to restore the grid, and the arrow keys to step frames. The full-size MP4s are the proper edge and detail references. The grid has been scaled and re-encoded.

## Protocol

- The project’s XE7740 worker ran the V18 Wan2.2 I2V A14B runner on three local crops, two 81-frame takes each, 40 steps, CFG 3.5 and shift 5. Each take is played forward at 24 samples per second. Only fluid luminance changes enter the composite. Blocks are overlapped with staggered timing. This reuses some water texture during 15 seconds. The model does not regenerate the presenter, landmark or whole frame.
- The plate renderer uses rigid paths for the original boats and bus, additional headlight motion, rail coverage, ripples and reflections. The boats use shallow wakes. The camera and sensor run after the restored speaker is placed. The lens for the city backgrounds uses the selected still study’s distance bands. The intermediate plate follows the 25 Hz project clock with exactly one selected Wan sample per 24 Hz output frame.
- The XE7740 presenter pass uses Seine F's original English master, start 437, 375 analysis frames, skin residual, camera, full scale and sensor settings. Only horizontal placement changes in the profile. The new plate drives local light interaction. The English track including the Seine atmosphere is copied unchanged for visual comparison. The sound is not specific to each location.
- Review measurements use camera-compensated grayscale crops after slight smoothing, sampled across all 360 frames. Each review JSON records the half-resolution rectangles and the mean temporal standard deviation, median adjacent-frame RMS, maximum RMS and frame at the maximum. Region order is water or spray, vessel or bus path, deck or street, then rail. In Prague the third region is the fixed pedestrian bridge. Motion intensity depends on what crosses each rectangle. None of these values certify realism.

## Reproduction

Use the original project environment with the reference video, analysis caches, and the existing XE7740 scene root. Keep the original worker directory intact for reproducing the reviewed frames. The local wan folder contains inputs, generated actions, runner, logs and the renderer snapshots.

1. Run `python3 prepare.py <wan-folder>` from this directory. Stage its six specifications and three inputs with C02.png, C03b.png, C07b.png, study.py, benchmark/compare.py, london_e5_v18/runner.py and the local worker scripts in the directory named in launch.sh. That script skips existing action files. Use a fresh directory and update all paths for new seeds.
2. Verify GPU availability. Run `bash launch.sh` on the worker. Run `bash finish.sh GPU CITY` for Budapest, Prague or Trafalgar once both inputs exist. Use the presenter option to reuse an already rendered plate. The three jobs may also run via queue.sh. The worker references the pinned Seine F source assets by relative path. It writes a silent movie and a scene record per city.
3. Copy each movie and record into the review folder. Copy the approved English control there as SeineF-English.mp4 for the viewer. From that folder run `python3 <source>/review.py SeineF Budapest Prague Trafalgar grid` on the Mac and copy viewer.html to index.html. Run verify.py from the same location. It checks clock, input hashes, effective scale, edit window, restoration data and shared audio. The original Budapest and Trafalgar hashes refer to wan/cities_initial.py. The subsequent change to cities.py affects the Prague water sampling only.

## Revision 2

The revised exports live in the v2 subdirectory. In its viewer use B to alternate V1 and V2 at the same time, 5 for the matched motion crop grid and G for the four-way control. Rails.png is a native-resolution comparison. Inspect the waterline at 2–8 s, the tower portals, the upper edge of the fountain plume and the receding facade to image right.

For the three revised 15 s tests, revision.py reuses the six registered XE7740 Wan takes. The near pass restores the original rail texture while preserving blur and motion in the openings. The building at right in London receives a perspective gradient. Distant foot traffic is rendered as small articulated silhouettes. Charles Bridge [closed to cars in 1965](https://www.visitczechia.com/en-us/news/2026/07/n-charles-bridge-660-years). In London the [north terrace is pedestrianised](https://www.london.gov.uk/who-we-are/city-halls-buildings-and-squares/trafalgar-square). The generated architecture and people are illustrative. The rail geometry in Trafalgar Square is unchanged.

Rebuild with the cities-motion-01 actions in place. Stage cities.py, revision.py, film.py, second.sh and render_v2.sh in cities-motion-02 under the same remote scene root. Run render_v2.sh after checking GPUs 5–7. To render a single plate and presenter use second.sh GPU CITY after linking the inputs. Copy the three silent clips and matching scene records into the local v2 folder. Place the worker scripts, reference assets and motion files used by the scene records under v2/wan. Run review.py Budapest Prague Trafalgar grid from v2 with the project virtual environment and FFmpeg build with drawtext. Use the original control video as SeineF-English.mp4 and viewer_v2.html as index.html. Run comparisons.py, plume.py and verify.py in v2.

The rail metric is a high-frequency residual on a 420 × 100 patch averaged across three poses. It compares local texture within each pair. Plume measurements track the luminance threshold at the top of the jet in the inverse camera transform across 360 frames. The 5th–95th percentile spread dropped from 4.87 to 0.80 pixels. The result describes silhouette steadiness and does not measure water pressure. No human approval is implied.

## Revision 3

Use the same six Wan takes and the same 100% presenter. Stage cities.py, revision.py, third.py, film.py, ../study.py, TrafalgarStone.png, third.sh and render_v3.sh together in cities-motion-03. Confirm GPUs 5–7 are available, then run bash render_v3.sh. Copy the three MP4 files and scene records into motion/v3 with the control and preserve the inputs and scripts in v3/wan. From v3 run review.py Budapest Prague Trafalgar grid, review_v3.py and verify.py with the same environment as V2. Use viewer_v3.html as index.html with v2 as a sibling directory. B switches versions at the same timestamp.

- London uses the generated terrace insert below row 583 on the 1672 × 941 source with a 10 px blend above it. Two broad piers flank six turned balusters, based on the [visitor view](https://sightseeing-sisters.blogspot.com/2013/01/sunday-roast-trafalgar-square.html). This approximates the arrangement and does not certify dimensions or the surrounding architecture. Across the facade the linear-light Gaussian sigma varies from 4.90 to 3.92 delivery pixels before light bloom and the common highlight limiter.
- Budapest uses a bridge mask on the fixed plate. Sigma falls from 4.55 to 3.02 delivery pixels along the deck between the far and near towers. The far shore remains visible through the portals. Stationary focus is applied before the shared camera transform.
- Prague V2 has no physical boat length parameter. The masked silhouette spans about 195 native pixels at the opening. The output crop gives 195 × 1920 / 1652 ≈ 227 px. The local deck is about 130 native pixels over the water. At [13 m above normal water](https://www.visitpraha.cz/guide/unesco/en/Prague_UNESCO_23_EN.pdf#page=13), that gives roughly 10 px/m at the bridge. A broadside launch with 20–40% larger projected scale per metre in front of the bridge would be about 14–16 m long. This is a sensitivity estimate. Camera height, distance and heading are not calibrated. V3 increases both boat dimensions 20% around the waterline with the bow and stern effects tracking the hull. Treat this as an alternate framing of a small launch. Neither version depicts a specific operator's vessel.

## Revision 4

V4 uses the V3 terrace, the same 120% Prague launch, bridge optics, speech and camera path. The three changes are in fourth.py.

- Trafalgar. The lens uses a linear standard deviation from 4.90 px at the far end to 0.76 px at screen right, interpolating between 12 linear-light renders. The later bright-point filter skips the facade. The fountain registers the tip of each Wan take to the nozzle before extracting motion. The spill advances downwards on a gravity-based travel-time curve, with separate agitation at the impact line and across the visible pool. The form of the wet bowl comes from the plate.
- Budapest. Use a single iron profile for both coverage and background reconstruction. Normalize the water sampling around posts before applying the wave displacement. Filter the moving layer before compositing the iron. Measure visible motion immediately beside each upright and across the open water. The measured profile and the foot of the tower belong to C03b.
- Prague. Use one downstream coordinate across the visible weir, indexed by travel time. Advect ripple texture over the water and reserve Wan motion for the cascade. Limit the launch wake by its age, relative current and upstream clearance. Speed is an image-space estimate from the plate. It does not describe a surveyed physical flow rate.

Use cities-motion-04 on the XE7740 with the V3 staging list, replacing the shell scripts with fourth.sh and render_v4.sh and adding fourth.py. The current study.py, cities.py, revision.py and third.py are required. Run render_v4.sh on available GPUs 5 to 7. Archive the scripts, assets and WAN files in v4/wan. Run check_v4.py there with the local project modules on PYTHONPATH. From v4 run review.py Budapest Prague Trafalgar grid, review_v4.py and verify.py. Use viewer_v4.html as index.html. Keep v3 alongside it for matched comparisons.

The check script measures the line-spread function at 16 points across the facade and verifies terrace preservation and water visibility outside the rail transition. The review script reports camera-registered temporal variation, median interframe change and local contrast in water.json. It compares the same fixed regions in both versions, which is useful for spotting shimmer or frozen water. A lower value by itself does not establish more realistic motion.

## Revision 5

This revision covers Prague and Trafalgar only. Use the existing V4 Budapest delivery.

For Trafalgar, prepare_v5.py makes a native 224 × 196 crop of C07b.png, spanning x 0 to 224 and y 396 to 592. Stage runner.py, generate_v5.sh, bowl.png and all four bowl JSON files in cities-motion-05 on the XE7740. When GPUs 1, 2, 4 and 5 are available, run bash generate_v5.sh. This uses Wan2.2-I2V-A14B at 512 × 448, 101 frames at 24 fps per take. Keep the saved inputs and outputs together. No artificial final pose is provided.

Run check_fountain.py in the staging directory with the same imports as check_v4.py. Inspect takes.png and insert.json. Each take is checked against the fixed plinth. Each jet receives one median height correction around the nozzle. Two high-variation takes use a three-sample exposure average. After a two-frame lead-in, the four 99-frame takes overlap by 12 frames each, yielding 360 unique output timestamps. The overlaps start at 3.625, 7.25 and 10.875 seconds. Motion in the plume, lip spray, curtains and impact zone comes from the generated RGB images. Composite in premultiplied form. Keep the lower stone rim, rear plinth and surrounding architecture from the locked base. This treatment is specific to C07b and these four generated takes.

For Prague, use the original vltava0 and vltava1 JSON and MP4 files. The weir coordinates must follow the same reflection when sampling both axes of the Wan patch. V4 reflected the source coordinates differently and let a threshold classify part of the dark spill as iron. Reconstruct the water below the rail and between the diamonds before rendering motion, suppress static high-frequency detail in the open water, and apply the iron and masonry coverage once after filtering. Preserve the V4 launch, wake timing, portrait and exposure.

Stage the current study.py, cities.py, revision.py, third.py, fourth.py, fifth.py, fountain.py, fifth.sh and film.py with runner.py, compare.py, C02.png, C07b.png and TrafalgarStone.png. Run bash fifth.sh 6 Prague and bash fifth.sh 7 Trafalgar on available devices. Place the scene records and silent renders in motion/v5 and the matching worker files and takes in v5/wan. From v5 run review.py Prague Trafalgar and then review_v5.py. Copy viewer_v5.html to index.html, keeping v4 alongside v5. Use B to switch versions at the same presentation time.

The review uses frames 220–359 for the right-side Prague checks after the launch clears those patches. Brightness variation and eight-frame changes are measured after compensating for the shared camera transform. The false-colour maps use the same scale. Inspect the gaps adjacent to the bars and the right-hand spill separately. Irregular water motion should reach the rail without changing the opaque post.

## V6 motion corrections

Open `artifacts/review/ten-cities-01/motion/v6/index.html`. The opening crop grid compares Trafalgar and Prague against V5. Press 1 for both Budapest trials against V4 and Seine F. The numbered full frames are synchronized when switching. Review at native scale for lens decisions.

All four renders use the same English benchmark, Parth at 100%, 360 output frames and the existing Wan samples. No fresh diffusion or audio generation. Stage the worker modules, prior samples and stills as in V5, then run `bash sixth.sh GPU TRIAL` on the XE7740. Use T, P, A or B for the trial. Copy each movie, scene manifest and trial.txt into the corresponding review subfolder, run review.py for the city there, then run `review_v6.py motion water` from the v6 review directory with the staged assets in wan/. The review checks source digests, speaker settings, clock and audio before making comparisons.

- **Trafalgar.** V5 restored narrow vertical strips after lens blur, leaving an in-focus slice through the bus. In V6 the actual post and lion occlude premultiplied bus pixels before blur. Retain a single forward 24 Hz Wan take per water region. Take 3 supplies the plume and take 0 supplies the falling sheet. Independent 89 and 91 frame cycles overlap at different times. The finite repeats are a limitation. In a one-second window on the right curtain, relative variation in RMS adjacent-frame change across the shot falls from 32.5% to 4.6%. This measures visible activity. The blurred texture is too ambiguous for a reliable absolute velocity from lag correlation.
- **Prague.** Hold the diagonal lip in plate space. Remove broad changes along each rectified row of foam, retaining the local Wan detail and continuing the underlying current. On the image-right spill, the standard deviation of row-average luma drops from 6.54 to 1.07 levels. The estimated crest position varies by 0.03 px versus 0.27 px previously. These are aggregate measurements after camera compensation.
- **Budapest.** Keep the existing low iron barrier. Filter its premultiplied colour and coverage together, including the kerb and paving. Both trials use the same far-bank softening and two speeds of rightward surface motion. Mean temporal luma SD over a clear water patch in seconds 7–15 rises from 4.26 to 7.47, versus 6.23 on Seine F. Median adjacent-frame absolute change rises from 1.78 to about 2.33. On one post's left edge the measured 10–90 widths are 2.6 px in V4, 6.2 in A, 18.0 in B and 4.7 on the sampled Seine baluster. The apparent width depends on the chosen edge. These numbers do not calibrate physical distance. A is the closer match to the measured benchmark. B tests the reviewer's proposed softness and loses much of the scale cue from the thin bars.

### Budapest V6C

Keep V6A's rail geometry, defocus, camera and presenter. V6A sampled the Danube through a sinusoidal vertical coordinate with a 22 px range. That mapped distant water rows back onto one another and stretched highlights at the turning points. V6C uses overlapping, forward-oriented open-water crops sampled from the same Wan takes, then applies the original soft railing coverage once. Broad reflection displacement is one quarter of A's. The moving surface continues through both openings.

Run `bash sixth.sh 5 C` on an available worker GPU (replace 5 as appropriate). Preserve the original A inputs in `wan/` and store the revised C inputs in `C/wan/`. After the usual review.py pass run `review_v6.py danube`. In the viewer, D selects the left and right rail crops and C selects the full new movie. Press B to toggle C and A.

Check the camera-compensated water at a separation of 134 delivery pixels, the old mapping period. Over seconds 7–15 the four paired patches have temporal correlation 0.31–0.46 in A and 0.001–0.049 in C. The post's measured 10–90 edge is 6.2 px in A and 6.4 px in C. Temporal SD in the left open water is 7.47 in A and 6.99 in C. This test detects the specific vertical repetition, not every potential artefact of reusing finite footage.

### Budapest V6D and V6D2

Use trial D2 in sixth.sh for the refined current. Keep the old C, D and D2 manifests, take files and worker code in the individual trial folders with the inputs under wan/. Run review.py Budapest within each trial, then review_current.py C D D2 final in the V6 folder. Press R in the V6 viewer for the synchronized C/D2 rail comparison, N for D2 and B to toggle the full-size shots.

The iron and kerb share a 12.7 px target edge. They receive a single defocused coverage mask over the moving river. A positive source offset translates the ripple field left. The speed varies along the view with no commanded vertical travel. Offset each field relative to its own time origin to limit shear. Overlap neighbouring fields for 3.2 seconds with equal-power weights. Use soft wavelets from the same two Wan takes and retain only brief glints from their temporal signal. D2 also balances exaggerated bursts in the source, blends a second staggered glint sample and shifts the speed transition nearer the camera. Preserve the original wake, boat and window reflections on their own track.

Measurements use decoded luma with the shared camera transform removed. Track six patches at one-second lags, stepping through all 336 valid start frames. Subtract the stationary reflection field before matching. Use the median across time of the six areas' mean absolute frame differences for water activity. Fine detail here means mean absolute difference from a 1.25 px Gaussian, sampled every sixth frame. The rail width is one post's 10–90% transition. Different crops and filters give different numbers. Bearing and speed are artistic targets in screen coordinates.

For a future replacement plate only, look for an existing barrier about 3 m behind Parth, crossing his chest at 52% height with approximately 100 px posts or balusters at 6% frame-width intervals. Target a 10–15 px edge transition. Retain the present barrier geometry for this version.

### Budapest V6D3

V6D2 met the requested frame-change target partly through bright pulses in the short-exposure component. The effect is easiest to spot beside the fixed bars. V6D3 removes that component across the whole Danube. It keeps the six travelling ripple fields with their Wan-derived texture, overlap, speed profile and the original D2 barrier. The river continues through the openings in one layer. Avoid adding a stationary damping strip around the rail, which would bring back a visible mask.

Use trial D3 in sixth.sh. Save the exact inputs under D3/wan. Run review.py Budapest inside D3, then run review_current.py D3 and review_glimmer.py D2 D3 grid from the V6 directory. In the comparison viewer use W for the D2/D3 crops, M for the new full render and B to switch between D2 and D3 at the same time.

Judge drift and glimmer independently. Measure the speed and persistence of moving water across one second, and monitor rapid luma fluctuations at 4 Hz and above separately from the 0.2–2 Hz wave signal. The static kerb estimates the noise floor. These bands are diagnostics for this shot. Increasing adjacent-frame change alone can reward glimmer.

### Budapest V6D4, evolving ripples

Keep V6D2 as the selection. V6D4 is a separate trial using D2's original speed profile, optical kernel, graded base and rail coverage. It reuses the two source Wan takes as texture. The short highlight signal is excluded. Every 0.6 seconds a new layer of wavelets begins a 1.8-second rise and fall. Three raised cosines overlap at constant summed squared weight. Each layer advects through the unoccluded river and bends as it ages. The current underneath retains its D2 structure. Soft compression limits excursions, and the coverage-weighted mean ripple contribution is subtracted before rendering the boat and its wake. This holds the underlying exposure, while individual pixels necessarily change as a crest passes.

Stage trial D4 with sixth.sh and copy its inputs into D4/wan. Run review.py Budapest in D4, then review_current.py D4 and review_glimmer.py D2 D4 ripple from the V6 folder. Press F for the synchronized D2 and D4 water crops and E for full-frame D4. B toggles the full renders. Look for crest shape change by following the flow, using the along_current correlations at 0.25, 1 and 2 seconds. Check exposure on the same six stabilized patches used for speed. No grade or motion is applied to the rest of the scene by this pass.

### Budapest V6D5, depth and source placement

The illuminated castle occupies roughly the left third of the plate. Estimate a horizontal light profile from the warm, bright parts of the actual unobstructed façade. Spread the profile a little more toward the camera, and modulate it with passing crests before the lens and iron coverage. Retain the bright quay lamps and tower base, reduce the diffuse middle cast, preserve the right tower reflection, and darken the near river by up to 14 levels. This is a screen-space approximation. The unknown camera height, bank geometry and material response preclude a calibrated reflection.

Keep D4's projected speeds, moving boat, wake, camera, optics and foreground. Use three bands of spatial frequency weighted continuously by depth. Each ripple layer lasts 1.44 s, down from 1.8 s. Keep optical blur separate from wave size. Measure width on the delivered movie at the horizontal lag where normalized correlation of the moving component falls to 0.5. Track texture for eight frames to assess shape change. The earlier one-second match can track unrelated crests when a ripple is already fading. Inspect shorter lags as well. For colour, count pixels with red more than five 8-bit levels above blue, reporting the crop used.

Use trial D5 and its own staged inputs. Run review.py Budapest in D5 and review_reflections.py D4 D5 grid in the V6 folder. H selects D5, B switches D4 and D5, J shows the comparison. See danube-plates.png to review source alignment before compositing.

### Budapest V6D6 — shallow-angle water and boat contact

Run `bash sixth.sh 5 D6` on the worker with a free GPU index in place of 5.
Use the two existing Danube Wan clips and stage the worker files under
`D6/wan` for verification. Run `review.py Budapest` inside the local D6
delivery folder and `review_boat.py` in its parent, beside D5 and D6.
The viewer uses K for D6, B to switch D5/D6 and L for the comparison.

D6 keeps D5's projected current, packet timing and foreground. Filter each
wave layer horizontally before advection and the common lens. Allow the
contrast to fall with distance. Keep the pier correction on the uncovered
background, then apply the rail once. Project detected warm shore peaks
at their image columns. Sample the cabin from the isolated boat, block
the shore reflections behind the hull and drive the shadow, reflection
and cut at the waterline from the same heave and pitch. The wake uses
time since stern passage relative to the current. These are plate-specific
screen-space effects, without reconstructed 3D geometry.

Compare the actual deliveries at normal speed and then inspect the crops.
Watch the window band at 2–6 s, the lamp near x=294 emerging at 8–9 s
and the right pier at y=607. Measure both axes of the moving texture
after removing camera motion and the time mean. A half-correlation length
includes the optical blur and reflections. It cannot recover the projected
aspect ratio of individual waves. Compare wake shape visually as well as
its activity. Reducing the entire far band's contrast can lower the frame
difference even when a wake is more visible.

### Budapest V7 still review

The seven views share English source frames 437, 581 and 750 at full scale.
These correspond to 0, 5.75 and 12.50 seconds on the 24 fps delivery grid.
V6D6 and Seine F are pre-encode controls rendered from their original plates.
The source, restoration cache, matte, detail map, placement, presentation
time and deterministic grain are checked or inherited from those sessions.
The still renderer uses up to three preceding samples for temporal history.
It does not test stability during playback.

- A replaces only the foreground. Korzo.png is a generated approximation
  of the [upper promenade](https://commons.wikimedia.org/wiki/File:Little-Princess-Budapest.jpg)
  with empty tracks and a far railing. Korzo.txt records the prompt.
  The mask is hand-registered to this asset. The original water, boat and
  lamps are rendered behind the new coverage, without the old iron layer.
- B starts from A. Estimate full-frame 32 mm at f/2.2, eye distance 1.30 m,
  foreground 3.05 m, track bed 4.5–10 m and hand plane 1.10 m. Approximate
  the defocus disc by a Gaussian with matched second moment. Use skin and
  wrist support below the chest. These are test settings, not surveyed
  distances. Leave the V6D6 river optics alone.
- C starts from A. Use the upper-left sky to tint upward-facing crown and
  shoulder edges. Lift dark knit by up to 4.8 display levels before finish.
- D starts from A. Reduce sleeve wrap from 0.30 to 0.13 and steepen partial
  coverage at the outer sleeves. Preserve the hair and face matte.
- Mix applies B, C and D on A.

To reproduce, stage the V6D6 worker Python files, C03b.png, both cached
Danube source takes and their JSON, Korzo.png, korzo.py, budapest_v7.py,
seventh.sh and the updated seine_bridge/seine_finish.py in a separate
worker directory. Run korzo.py there with the same imports as D6.
Copy the Python files, seventh.sh and plate-*.png to
/data/scene-dec10/scenes/cities-motion-07 on XE7740. Run bash seventh.sh 5
with an available device. The script mounts the existing city and Seine
inputs read-only. Copy stills/ to the local motion/v7 review folder.
Run review_v7.py in that folder with ffmpeg and the same Python environment
as review_v6.py. It verifies all hashes, checks the two controls against
the matching and adjacent delivery frames, and builds index.html plus
comparison sheets. Use B or S in single view to blink between treatments
and the two controls. Retain the 10 px horizontal difference in wide shots.

### Budapest V7Mix70 motion test

Keep the V7Mix treatment and interpolate 70% of the original linear-light
hand/watch blur contribution before the shared lens finish. The mask and
blur kernel are unchanged. The 100% still controls retain their default.
Use the V6D6 Wan clips and the V7 optical promenade layer. No new generation
or voice conversion is needed.

Use a dedicated worker folder at /data/scene-dec10/scenes/cities-motion-07-mix70.
Stage the V6D6 worker Python dependencies, current film.py, budapest_v7.py,
korzo.py, Korzo.png, motion_v7.py, motion_v7.sh and the updated seine_finish.py.
Run bash motion_v7.sh 5 there, substituting a free device as appropriate.
Never run the plate builder in the V7 still directory, where Budapest is a
link to the V6D6 plate. Bring Budapest.mp4, Budapest.scene.json and trial.txt
back to motion/v7/mix70 with a copy of the staged scripts under worker/.

In that review directory run review.py Budapest for the matched English
delivery, review_mix70.py for input and cadence checks, then review_mix70.py
compare for the three-way full frame, hand and post view. Copy viewer_mix70.html
to index.html alongside the MP4 files. The rail measurements include some
adjacent water. High-frequency RMS includes grain. Correlation of inter-frame
changes checks timing, and does not independently establish photorealism.

## Budapest V14 from V13Mix

Stage danube_v14.py, motion_v14.py and motion_v14.sh in a fresh
cities-motion-14 directory alongside cities-motion-13Mix and cities-motion-11C.
Run `bash motion_v14.sh V14 5` there with an available device index. The
presenter still uses V11C for light sampling. The V13Mix river and city
settings are unchanged. The collar correction removes source river pixels
from the iron coverage before defocus. One grain field uses extra gain
on the plate, tapering toward bright areas and the moving presenter.

Copy Budapest.mp4, Budapest.scene.json and interaction.csv to v14-motion
next to v13-motion, then run review_motion_v14.py from v14-motion.
Budapest-English.mp4 omits the comment for blind review. Keep the scene JSON
with it for provenance. V14-compare.mp4 shows matched frames and 3x crops.
The review JSON lists V13Mix then V14 in each pair. The notch measurement
tracks the brightest pixel within a 7 by 7 window over the camera move.
The grain check measures fine frame differences on decoded luma in the order
listed under areas. Motion and texture still contribute in the presenter
patches. Treat these values as comparisons within this test.

## Budapest V15 ferry

Stage danube_v15.py, motion_v15.py and motion_v15.sh in a fresh
cities-motion-15 directory next to the V14 and V11C worker directories.
Run `bash motion_v15.sh V15 5` with a free device index. This uses the
existing V14 sources, V11C lighting control and original English take.
The bow ridge, stern wash, mirrored cabin and waterline use the same
river wave field and pass through the existing optics and railing occlusion.
The ferry clock advances at 25.7 native pixels per second. For subsequent
segments supply elapsed scene time in BudapestV15(start_seconds=...).
The 15 s test starts at zero and does not loop seamlessly.

Copy Budapest.mp4, Budapest.scene.json and interaction.csv into v15-motion
beside v14-motion. Run review_motion_v15.py from v15-motion. It checks the
control settings, lighting trace, audio and frame timestamps and creates
Budapest-English.mp4, V14-vs-V15.mp4 and Ferry-closeup.mp4. The comparison
videos preserve the camera move. Only tracking removes the shared pan and
zoom. tracking.json records motion in 1080p pixels relative to the cabin at
4 s, using separate visible intervals for each patch. The vertical range
excludes linear drift. Confirm the post is stationary, the boat continues
right and the cabin travel stays below 0.85 px. Inspect wake continuity
around the left post and where it crosses the quay reflection at 9–10 s.

## Budapest V16 waterline

Use a new cities-motion-16 worker directory alongside V15 and V11C. Stage
motion_v16.sh, motion_v16.py and danube_v16.py and run
`bash motion_v16.sh V16 5` with an available device. V15 owns the hull,
course, cabin lighting and body motion. V16 uses the historical stern
position and the local current to disperse each emission for 5.1 seconds.
The reflection samples a blurred cabin and its emissive area in two
dimensions with directions driven by the river and advected surface slopes.
Only the area interacting with the ferry changes. Open water keeps V15's flow.

Copy the silent Budapest.mp4, interaction.csv and Budapest.scene.json into
v16-motion next to v15-motion. Run review_motion_v16.py there. The review
checks presenter, audio, cadence and trajectory and creates the matched
comparison videos. aligned.png averages 144 frames from 3 to 9 s after
registration to the cabin. waterline.json reports fine red-minus-blue RMS
after a horizontal high-pass at sigma 10 px, both before and after averaging.
Some broad color should survive registration. Check that the cabin window
pattern is less distinct below the waterline while highlights still change.
The fixed-patch test compares brightness at each second after stern passage
to the local average 5.5 to 8 s later. It also sees ambient river lighting.

## Budapest V17 ferry and river test

Stage motion_v17.sh, motion_v17.py and danube_v17.py in a new cities-motion-17
next to V16 and V11C. Run `bash motion_v17.sh V17 5` with a free GPU.
Copy Budapest.mp4, Budapest.scene.json and interaction.csv into v17-motion
alongside v16-motion and run review_motion_v17.py. The silent Ferry-4-9s.mp4
shows the critical interval in real time. The other videos keep the original
English track. V15 and V16 review scripts retain their 0.85 px limit. V17
permits up to 2.4 pixels of detrended vertical travel at a cabin template
and requires the post to remain stable. The measured intervals end before
the presenter occludes the tracked part of the vessel.

Earlier treatment blocks in the manifest describe the parent configuration.
BudapestV17 overrides the old heave and pitch with a phase-modulated vertical
path and two pitch components of 0.091 and 0.038 degrees. Reflection decay
is 26 native pixels. The final ferry blur and contrast are in
ferry_optics_and_flow. The same projected pressure field displaces the
river and shore reflections before compositing the hull and railing. This
is a screen-space approximation with the source ferry and V16 foam history.

Run check_ferry_v17.py in a scratch plate directory with the same inputs
to compare paired renders with and without ferry effects. It samples every
sixth frame from 4 to 9 s. The bow metric uses the 90th minus 10th percentile
of the luma difference. The wake metric uses standard deviation. These
measure visibility of the interaction and cannot establish physical accuracy.

## Budapest V18 joint ferry and river test

Start in a fresh staging directory containing the V17 C03b.png. With the
motion directory on PYTHONPATH run `prepare_v18.py`. Stage pass0 through
pass3 (JSON, start and end PNGs), generate_v18.sh and the existing
london_e5_v18/runner.py in cities-motion-18-river on the XE7740. Check GPUs
1, 2, 4 and 5 are available before running `bash generate_v18.sh`.
Each action can also run separately with `bash generate_v18.sh 5 pass0`
on a free device. The runner skips completed takes. Use fresh paths
when changing the conditioning images, seed or prompt.

Wan2.2 I2V A14B sees the boat, its waterline and the adjacent river
in a single 960 × 288 crop. The four 101-frame actions start at frames
0, 87, 174 and 261 at 24 fps. Both ends are conditioned using the
V17 route. Run wan_ferry.py beside the takes to check the contact sheet
and cabin traces. Watch for changes in window spacing, wash and brightness
around the overlaps at 3.63, 7.25 and 10.88 seconds.

Stage motion_v18.sh, motion_v18.py, danube_v18.py, wan_ferry.py and
prepare_v18.py in that same worker directory. Run `bash motion_v18.sh V18 5`
after generation completes. V17 supplies the locked source assets, river
outside the generated area, promenade, camera and grade. V11C supplies
the unchanged lighting input used by V17. Cabin tracking compensates for
subpixel speed jitter across the entire contact region. The soft join
between takes happens before the common lens blur and railing occlusion.
V17's procedural ferry, bow, reflection and wake are disabled.

Copy Budapest.mp4, Budapest.scene.json and interaction.csv into v18-motion
alongside v17-motion. Run review_motion_v18.py there. It checks the presenter
configuration, illumination trace, frames, timing and English audio packets.
Read tracking-alerts.json for violations of the earlier rigid-hull thresholds.
Treat a weak match as an unreliable displacement estimate. The close-up is
fixed in screen space. Ferry-tracked-4-9s.mp4 removes camera motion and the
same nominal speed from both shots so changes in wake and window shape remain
visible. The overlap check in waterline.json compares successive frames in the
aft cabin and in a narrow strip below it. It cannot establish physical realism.

## Budapest V19 ferry and river tests

Use the completed `cities-motion-18-river` directory as the immutable parent.
V19 reuses its four Wan takes and their subpixel registration. No new model
sampling is needed. Stage `motion_v19.sh`, `motion_v19.py` and `danube_v19.py`
in a new sibling directory for each test. For example, in `cities-motion-19A`
run `bash motion_v19.sh V19A 1` on a free GPU. Use the corresponding name
and directory suffix for B, C, D and Mix. The worker validates the V18
assets and the V11C presenter light trace.

| Test | Change relative to V18 | Inspect |
| --- | --- | --- |
| V19A | Replace 70% of the bow region at full mask strength with refracted river, a crest and trough, and irregular foam. | Diagonal white streak at 1.5–5 s. |
| V19B | Use V16's timestamped foam emissions and advected residual waves lasting up to 8 s. | Stern, receding wake and shore light at 8–14 s. |
| V19C | Refract the river and shore reflections using the current and two moving spatial scales. Reveal more river under the Wan crop. | Warm reflections in gaps in the railing, both sides. |
| V19D | Use a changing contact mask and distort a vertically compressed reflection of the live cabin. | Hull bottom and window color at 4–9 s. |
| V19Mix | Apply all four with the same vessel track and lens. | Inspect interaction of the masks as the ferry passes bright lights. |

For each test copy Budapest.mp4, Budapest.scene.json and interaction.csv
to `v19-motion/V19A` etc. Keep `v18-motion` next to `v19-motion`. Run
`review_motion_v19.py` from `v19-motion` for all deliveries, or pass one
test name at a time then run with `grid`. Review the per-test tracking alerts,
waterline measurements and fixed-camera videos. The grid compares neutral
highlights using the minimum RGB channel in moving patches in 1080p frames.
The 90th percentile measures brightness, and median absolute change over six
frames measures variation. Neither establishes physical accuracy. The
aligned-average color detail can fall through either breakup or simple
desaturation. Check instantaneous color detail and the footage too.

## Budapest V20 opposite-bank tram candidate

Keep V19Mix unchanged. Use a separate directory for each new render. Stage
`motion_v20.sh`, `motion_v20.py` and `buda_v20.py` in `cities-motion-20Empty`
and `cities-motion-20Tram` alongside the finished V19Mix tree. Run
`bash motion_v20.sh V20Empty 1` and `bash motion_v20.sh V20Tram 1` in their
respective directories on a free GPU. The worker checks parent assets and
holds the presenter light trace to V11C. Both tests use the V19C full river
without compositing any ferry imagery or boat interactions. Keep the Pest
tracks empty. Only V20Tram draws a vehicle on the far bank before the shared
foreground, presenter and camera passes.

[BKK line 19](https://bkk.hu/apps/menetrendek/storage/menetrendek/9681/1789985.pdf)
connects Várkert Bazár and Clark Ádám tér. The
[Buda quay photos](https://www.hampage.hu/trams/thg2bp/Budaembankment.html)
show the upper-bank alignment and underpass. Use only the stretch below
the castle to the left of Parth. The plate cannot resolve the actual tracks
across the river. The path, wall heights, poles and trunks are fitted by eye
to C03b. Recheck them if the plate changes. The
[Ganz dimensions](https://villamosok.hu/tipus/ganz_a.html) give the nominal
26 by 3.1 m envelope. The 4.85 vertical and 4.61 along-track native px/m
estimates use the far quay lamps as scale cues. Project a constant 10.7 m/s
along the quay with perspective recession. The retaining wall hides the
lower body. Never increase apparent size to force recognition.

Copy Budapest.mp4, Budapest.scene.json and interaction.csv from each job to
`v20-motion/V20Empty` and `v20-motion/V20Tram`. Keep V19Mix in
`../v19-motion/V19Mix` relative to v20-motion. From v20-motion run
`review_motion_v20.py` with the review environment. It checks 360-frame
synchronization and audio, exports comparisons and writes visibility.csv.
The signal centroid shifts with occlusion and cannot measure ground speed.
Video compression also affects differences between separately encoded tests.

Look below the castle at 2.25, 7.42, 12.17 and 14 s. At 1080p the windows
merge into a segmented warm streak. The clearest passage is around 7–12 s.
The post obscures much of the entry and the tail is still slightly visible
at the end. The tram is unobtrusive but hard to identify at normal size.
Do not loop the shot or promote it without human review.

## Budapest near-bank Line 2 study

The study is independent of V20Tram. All seven jobs read the same V20Empty
lossless plate, source frames and V11C lighting reference. The worker adds
the wires and tram in plate space before the existing camera and grain pass.
The scene audit records the hash of the shared input plate. Inspect the
treatment and extra asset hashes for the differences between exports.

* [Line 2 on Pest](https://www.budapestinfo.hu/en/discover-budapest-with-tram-line-2)
  and [BKP’s embankment photo](https://commons.wikimedia.org/wiki/File:Budapest_tram_in_2011.JPG)
  informed the layout. No photograph was inserted. The original generated
  texture atlas supplies the three elevations on a rigid projected vehicle.
  [Ganz dimensions](https://villamosok.hu/tipus/ganz_a.html) set the 26 m
  body, 2.3 m width, 3.1 m height, wheel diameter and pivot spacing.
* The camera inherits V11C's 7 degree yaw and 32 mm equivalent lens. The
  near pair at centre y 909 and 848 plus
  [BKV’s nominal gauge and contact height, table 10.3](https://www.bkv.hu/ftp/vir/1_tervezesi_iranyelvek.pdf)
  give 8.77 m to the running track and an eye height of 1.89 m above it.
  The farther pair is inconsistent with that solve. Fit its midpoint only.
  These are estimates based on the synthetic plate. Keep both contact
  lines at nominal 5.8 m with a shallow sag. The nearer contact and
  collector shoe are above the picture. The transverse hanger and opposite
  track's line enter the top of the frame. Support spacing is estimated.
* At 4.65 m/s the envelope for A is 3–11.02 s. B is a departure ending
  around 3.35 s. C enters at 10.5 s and continues through the cut. No
  stop position was established in the visible segment. All timings use
  the same direction and speed. Body and window spacing stay constant
  in world coordinates. Roof gear, cab ends and wheels project separately.
  The inherited curb and foreground iron remain in front.
* Sample illuminated cabin strips in the atlas. Integrate their moving
  positions with broader falloff at the presenter than the rail. Compute
  directional exposure from the live matte and material masks. Apply
  warm light and the reduction in cool fill in linear light. Off variants
  omit both contributions. The identity, restoration, base lighting trace
  and original English audio remain fixed. No tram sound was added.

Run `check_near.py` with the city dependencies. In separate sibling folders
named `cities-motion-NearTram-A-wire` etc., stage `motion_near.sh`,
`motion_near.py`, `pest_tram.py` and `line2_atlas.png`. Run
`bash motion_near.sh NearTram-A-wire 1` with a free GPU. Other suffixes
are B-wire, C-wire, A-wire-off, B-wire-off, C-wire-off and Empty-wire.
Keep all parent folders read-only in the container. Copy Budapest.mp4,
Budapest.scene.json, interaction.csv and window.csv into matching suffix
directories under `near-tram`, alongside the original `v20-motion` tree.
Run `review_near.py` from near-tram. The light comparisons show actual
pixel values. The gain PNGs amplify differences twelvefold around grey.
Report decoded residuals separately from true lighting changes. C uses an
open frame before entry for comparison since it never clears in this shot.

## Approved Budapest baseline — Wan 03

Chris selected `NearTram-B-wan03` as the Budapest baseline. The full 360-frame
English reference lives in
`artifacts/review/ten-cities-01/motion/near-tram/wan-b-03/Budapest-Wan03-English-15s.mp4`.
Its SHA-256 is `781f56dc34cd96123c0e5e83872bae68177ed03fd312d5122c43b4773f819b77`.
Use this 15-second file for comparisons. Keep the approved directory unchanged.
The original English presenter stays at 100%. The near departure uses passC
and exitD, the 03 retiming manifest and wheel correction, with V20Empty as
the river plate. Keep the camera, bridge traffic, grain and sound fixed.

### Far building studies

04A and 04B are earlier quay lighting tests. 04B also uses the V20Tram plate.
The clarified question concerns the distant buildings themselves. 04C and
04D both use V20Empty. They share the same spatial masks and event timing in
`buda_facades.py`, with strengths 0.62 and 1.0. Grade the castle and ridge
before the near tram and presenter pass. The partial window occlusions,
room changes and soft variation of atmospheric contrast are artistic
estimates tied to this plate. No lens rack or global exposure animation.
Never reuse the masks on a different framing without registration.

Stage the 03 worker files and unchanged line2.json in separate
`cities-motion-NearTram-B-wan04C` and `cities-motion-NearTram-B-wan04D`
folders. Include the updated motion_near and render_line2 scripts and
buda_facades.py. Run `bash render_line2.sh GPU_INDEX` from each folder.
Copy Budapest.mp4, Budapest.scene.json, window.csv, axles.csv and interaction.csv
to `near-tram/wan-b-04/{C,D}`. From their parent run
`review_buda_evening.py --facades` in the review environment. Verify the
real-time exports as well as the synchronized building crops before selection.

### Wan 05 proposal — tram interaction and Buda depth

This is a test plan. Wan 03 remains approved. Retain 04D as a diagnostic for
overactive lighting. Use the same 360 frames at 1080p24, original English
Parth at 100%, facial treatment, camera path, traffic, river, track geometry,
wires and matched 03 tram takes. Preserve the existing reveal by 3.125 s.
Keep all outputs separate from the approved sources.

| Candidate | Change relative to Wan 03 unless specified |
| --- | --- |
| 05A | Audio only. Start mid-pass, peak in the first second, follow the rear cab right, decay through 4–5 s. Start the rolling, traction, irregular rail impacts and air sound about 18 dB below active speech. Protect 1–4 kHz and omit the bell. |
| 05B | Project moving window light onto the iron in linear light. Start with 2–5% ambient loss and 3–8% localized warm highlights. Check the net response on collars, posts and top rail. Keep the existing subtle presenter response and lock facial exposure. |
| 05C | Reduce ambient light on exposed stone by 2–4% during coverage. Move a soft contact shadow with the running gear on the track bed. Restore each area as the tram clears it. |
| 05D | Add faint Pest-side reflections inside the moving glass masks. Let each pane travel through the reflected view. Protect passengers, frames, motion blur and door edges. |
| 05E | Steady architecture control. Disable both sources of building animation described below. Preserve traffic, moving water and fragmented reflections. |
| 05F | 05E with static, depth-dependent atmospheric grading. Keep the existing shared grain identical for this comparison. |
| 05G | 05F with one small moving vehicle light on a verified distant road behind real occluders. Omit if the route cannot be established. Test a single isolated residential window change separately, away from the castle and head. |
| 05Mix | Combine passing tram treatments with 05F by default. Include 05G only if it improves normal-speed review. Exclude 04D modulation. |

#### Distant lighting and depth

The four windows above and left of Parth are a useful control. In the
1920×1080 exports, take the mean of the 200 brightest grayscale pixels per
frame within x=610–669, y=104–163 (the left pair). Average over [6.75,7.25)
and [8,8.5) seconds. Wan 03 reads 226 then 221, while 04D reads 229 then
164. This measures the bright cores within a fixed crop, including camera
motion and compression. In `buda_facades.py` the 7.35 s event dims this pair.

1. Bypass `buda_facades.facade` completely. Also build a separate V20Empty
   derivative with `revision.Practical.apply` disabled for this study only.
   `Danube.river` runs that older light modulation after the deck pass.
   Preserve the deck and water calls. Avoid freezing a rectangular image
   patch over traffic, cables or gaps. Keep permanent lighting and bloom steady.
2. Replace the broad V13A airlight contribution in `danube_v13.grade` with
   registered depth masks in the new plate only. Match the existing overall
   midtone balance first. Treat the following values as starting **incremental**
   changes relative to 05E. In linear RGB mix local color toward the sampled
   blue-gray horizon by the listed fraction. Measure net contrast after the
   blend before applying any extra corrections. Protect warm light cores.

   | Region | Airlight | Target contrast change | Target saturation change | Optional extra sigma at 1080p |
   | --- | ---: | ---: | ---: | ---: |
   | Chain Bridge | 0% | 0% | 0% | 0 px |
   | Far quay | 1–2% | −2% | −2% | 0–0.2 px |
   | Lower hill | 2–3% | −4% | −4% | 0.2–0.4 px |
   | Castle | 3–5% | −6% | −5% | 0.3–0.6 px |
   | Upper ridge | 4–6% | −8% | −7% | 0.5–0.8 px |

   Follow visible overlaps, separating trees, masonry and roofs. Avoid
   horizontal bands. Preserve the view through the portals and around cables.
   Start without added blur. Introduce it only if the depth grade needs it.
3. Keep haze static for the main test. An optional separate test can vary
   transmission coherently over 400–1200 px at 0.5–2 px/s, evolving over
   30–90 s. Cap the luminance change at ±0.3% initially. Reject visible
   breathing, focus changes, geometry drift or independent light flicker.
4. Check the existing `GrainMatch` finish on registered, flat decoded
   patches before changing it. If needed, tune the single shared noise pass
   and repeat both controls with identical seeds. Avoid layering more grain.

#### Review

Compare the release against Wan 03 at normal speed, with and without audio.
Inspect 0.5, 1.5, 2.5 and 3.5 s for wheel contact, reflection slip, traveling
highlights and recovery. The model places the near contact shoe above frame.
Keep the opposite track wire independent. Retain the projected scale unless
wheel and roof positions contradict the camera solve.

Compare 05E/F/G at 3.5, 7, 8.25, 11 and 14 s and continuously after departure.
Check that the hill recedes in paused frames, that masonry remains distinct
from trees and that the bridge reads forward of the city. Watch for halos
at the skyline and cables, and keep the mottled head surround within the
Seine F target of 60–110. Compare registered light-core traces against 03.
Reject rhythmic changes, distracting movement near the head and any new
change to Parth. Leave promotion to human review.

### Wan 05 implementation and review

Wan 03 remains the reference. The seven picture variants use the original
passC and exitD clips and the original 03 manifest. 05A copies the approved
picture stream and changes the audio only. The candidate 05Mix includes
A, B, C, D and F. F includes E. Keep G separate for review.

* Stage the 03 Line 2 worker scripts, atlas, manifest, updated motion_near
  scripts, render_line2.sh, wan05_city.py and wan05_tram.py in fresh sibling
  job directories named `cities-motion-NearTram-B-wan05B` through G and Mix.
  Run `bash render_line2.sh GPU_INDEX` per job. The script selects the 03
  departure. Keep the approved source directories read-only.
* B, C and D read the original 20Empty plate. E, F, G and Mix rebuild
  a separate 20Empty derivative in their own job, with the Practical point
  list cleared. Retain the existing V13 base grade as the common reference
  and redistribute the atmospheric veil by relative depth. This approach
  preserves the already trimmed highlights and avoids regrading the bridge.
  The tree, roof and riverfront silhouettes are hand registered estimates.
  Keep the common sensor finish and optics. No time-varying haze or window
  switching was used.
* G adds one southbound light on the Buda quayside alignment. The exact
  trajectory and visibility are estimates on this synthetic plate. Apply
  the city lens to the occluded contribution. The initial test clipped
  light at the poles after blur, making its edge too hard. The review
  directory retains that first take under G-initial and the earlier city
  module for matching E, F and Mix provenance.
* For each picture variant copy Budapest.mp4, Budapest.scene.json,
  interaction.csv, window.csv, axles.csv and render.log into its suffix
  directory under near-tram/wan-b-05. Use that parent as the local working
  directory. Use the retained 5.5-second Sound effect WAV, NumPy, SciPy,
  OpenCV with FFmpeg, and command-line FFmpeg with libx264. Run these
  scripts by absolute path from the motion code directory in order.
  1. `wan05_audio.py` edits the rolling effect, mixes it with Wan 03 speech
     and ambience and exports the A control. The first second of the tram
     sits 18 dB below active speech. Keep the existing English voice.
  2. `review_wan05.py` checks source hashes and traces, muxes masters and
     writes the grid, details, Mix comparison and summary. A and Mix share
     the new soundtrack. B through G copy the original AAC packets.
  3. `wan05_pairs.py A B C D E F G` writes synchronized comparisons with
     candidate sound. `wan05_checks.py` tracks both posts and the bridge
     tower after clearance and exports the signed 8× change diagnostic.
  4. Copy wan05_review.html to Review.html next to the outputs and open
     locally. Keep the sibling wan-b-03 directory in place.

The window readings in summary.json use OpenCV grayscale from decoded BGR,
a fixed crop and the brightest 200 pixels, starting at frame 84. Compare
within this run. The earlier FFmpeg gray conversion above uses a different
range. The motion check includes shared camera drift. It measures displacement
of static details and cannot establish that every moving object is natural.

### Approved Budapest baseline — Wan 05Mix

Chris selected the 15-second English `wan-b-05/Budapest-05Mix-English.mp4`
as the reference for subsequent Budapest work. The master SHA-256 is
`57426f1d6338115e708e3147e08e322a904aab533ff0475f83fd0b8512572063`.
Keep its original English presenter at scale 1.0, the 03 departure with the
05Mix iron, contact and glass response, the steady architecture, and the
05Mix pass-by mix. The isolated 05G quay light remains excluded.

### Wan 06 architecture tests

Each trial in `wan06_city.py` starts with the 05Mix Buda scene. Apply the
architecture changes once in plate space, before moving traffic, near tram,
foreground occlusion, presenter and the shared finish.

| Trial | Scope | Inspection area |
| --- | --- | --- |
| 06A | Derive blurred tree and stone coverage from the native C03b hillside. Darken tree crowns and lift exposed masonry while protecting warm lights. | The stepped terraces and the trees below the dome after 3.5 s |
| 06B | Mix source lens responses at sigma 3.06 and 1.75 px by facade depth, protecting luminous cores, the bridge and upper ridge. | The palace cornice, repeated windows and lower roofs |
| 06C | Reduce emitted radiance of the four rooms individually, plus the hottest palace details. Preserve existing light positions, static exposure, shared bloom and the river reflection model. | Above and to the left of Parth at the start and after clearance |
| 06Mix | All three effects | Evaluate the full view and compare with each isolated trial |

The masks follow this particular synthetic viewpoint. They estimate relative
depth from rooflines and material values. They do not measure site distances.
The reflection pass derives energy from the lit facade. An exposure change
there can change reflected light while leaving the water motion intact.

Use fresh `cities-motion-NearTram-B-wan06{A,B,C,Mix}` directories alongside
the approved worker. Stage the 05Mix files with the updated motion_near
scripts, render_line2.sh and wan06_city.py. Use the original line2.json.
Run `bash render_line2.sh GPU_INDEX` in each directory. Keep 05Mix read-only.
Collect the usual Budapest.mp4, Budapest.scene.json, window.csv, axles.csv,
interaction.csv and render.log in `near-tram/wan-b-06/{A,B,C,Mix}`.
From wan-b-06 run `review_wan06.py` by absolute path. Copy wan06_review.html
there as Review.html. Each comparison uses the approved AAC stream.

The CSVs record fixed 1080p samples in decoded OpenCV grayscale. The
stability summary starts at frame 84, after the tram. Facade detail is the
standard deviation of a difference of two Gaussian blurs, not a resolution
measurement. Motion checks track the dome, window cluster and bridge tower
by normalized cross-correlation. Always review the footage with the metrics.

### Budapest Line 2 · Wan 07 optics

All five optical studies use the 06Mix recipe with the same original English
speaker at 1.0 scale and the Wan 03 departure. The reference is a separate
1663 × 946 still used for comparison only. Keep the sources, tram timing,
foreground iron, light interaction, camera and audio fixed.

| Key | Treatment in wan07_city.py |
| --- | --- |
| 07A | Use the source before optical blur. Vary bridge sigma from 2.83 to 2.10 delivery pixels and resolve the brightest cable cores at a smaller radius. |
| 07B | Remove 48% of the broad additive glow in the architecture and 46% of the extra warm emission on the bridge before defocus. |
| 07C | Reduce the old veil over terraces, reduce the 06B focus boost behind the cables and resolve the high ridge at sigma 2.42. Retain 06A canopy separation. |
| 07D | Reproject the rear fence with its alpha at sigma 1.39 native pixels. Narrow reflected highlights and use 81% of the moving water filter width. Preserve the current field. |
| 07Mix | Combine these passes on the same source exposure. |

Stage the 06Mix files with updated motion_near.py, motion_near.sh,
render_line2.sh and wan07_city.py in separate new worker directories named
cities-motion-NearTram-B-wan07{A,B,C,D,Mix}. Run bash render_line2.sh with
a free GPU index in each directory. Keep the 06Mix worker read-only.
Collect the same six outputs listed above into wan-b-07/{A,B,C,D,Mix}.
Copy the reference still to wan-b-07/reference.png and wan07_review.html
to wan-b-07/Review.html. Run review_wan07.py by absolute path from wan-b-07
with the prior review directories in place.

The triple views put the reference on the left, 06Mix in the middle and the
selected trial on the right. The crop rows show bridge, castle and water.
Compare after frame 84 when the tram has cleared. The static reference has
slightly different framing and expression. Its edges are sampled at native
size and delivery frames at 1664 × 936 for comparison. Width estimates are
local 10–90% transitions at 8 seconds. In stability.json the motion fields
track the dome, tower, suspension cable and secondary fence in 1080p pixels.
Light steps measure the largest changes in mean tower crown brightness and
the brightest 160 cable pixels after translation compensation. These are
diagnostics for this scene, not lens specifications.

### Budapest Line 2 · Wan 08 illuminated architecture

07Mix is the approved baseline. Each trial reuses the 07Mix optics, original
English Parth at 1.0, generated Wan 03 tram sources, camera, lighting interaction
and audio. The still is a visual target only. Keep earlier workers intact.

| Test | Method | Inspect after the tram clears |
| --- | --- | --- |
| 08A | Separate lanterns from lit masonry, subtract the broad emitter boost on the lower tower, and distribute warm reflected light using source surface brightness and the ledge boundary. | Tower legs below the chain, dark portal, lantern edges and cross ledge |
| 08B | Derive luminous cores from existing warm vertical openings before lens blur. Keep separate exposures for the four upper rooms. | Spacing, shape and steadiness of the lights flanking the dome |
| 08C | Attenuate low-contrast variations in luma and chroma on the still hillside. Protect high-contrast boundaries, the bridge and hot lights. | The shadowed terraces and unlit windows |
| 08Mix | Combine these three changes on 07Mix. | Full shot and close crops against the supplied still |

Stage the 07Mix recipe with the updated motion_near scripts, render_line2.sh,
and wan08_city.py. The final remote worker suffixes are wan08A2, wan08B,
wan08C and wan08Mix2. The extra 2 identifies the second masonry trial. The
initial A and Mix workers used subtraction only and came out too dark. The
additional wash affects A and Mix only. Run bash render_line2.sh GPU_INDEX
in each new worker. Download the six normal files into wan-b-08/{A2,B,C,Mix2}.
Put the same reference.png as Wan 07 in wan-b-08, run review_wan08.py from
that directory and copy wan08_review.html beside the outputs as Review.html.

The review uses the same decoded-frame checks as Wan 07. The still is
normalized to 1080p for the six-view montage and brightness sampling.
For the 10–90% edge-width check, use the Wan 07 comparison width of 1664.
After frame 84 the analysis follows the dome, tower and terraces independently.
The four measurements in the CSVs and stability summary are mean lower stone
luma, standard deviation of window-row column means, mean luma of the 150
brightest upper-room pixels and foliage band-pass contrast. All are 8-bit
grayscale values. The reference has different masonry and room spacing, so
these samples approximate the target. Inspect the images for light shapes
and structure in addition to the statistics.

### Budapest Line 2 · Wan 09 reconstruction

Use 08Mix (worker wan08Mix2) as the immutable parent. 09A replaces the
palace, 09B the Chain Bridge and 09C the hillside. 09Mix combines the three.
Keep the original English 1.0 presenter, Wan 03 tram, lighting interaction,
bridge traffic, river, rail, camera, grain and audio. No new Wan inference.

The built-in image generator reconstructed three overlapping crops of the
clean C03b plate. See wan09_prompts.json and CROPS in wan09_city.py. Each
saved source exceeds twice the native crop width and height. These are
plausible interpretations of obscured details. Do not treat the number of
windows or stone joints as a survey of Budapest. Preserve the PNGs for
repeatable tests. The reference still does not enter the render.

Registration is computed once per plate with bounded, smoothed flow. The
optics run at 2× in linear light. The bridge has a focus gradient along the
span. Low-frequency color comes from 08Mix. Each mask excludes the moving
traffic lanes and the lower river layers. Check for harsh changes at the
bright cornice, false openings in the shadow of the arch, and overly
uniform or bright palace lights when the tram uncovers the hillside.

Stage the Wan 08 recipe with wan09_city.py, wan09_palace.png, wan09_hill.png,
wan09_bridge.png and the updated motion_near.py, motion_near.sh and
render_line2.sh. Use separate cities-motion-NearTram-B-wan09{A,B,C,Mix}
directories. Run bash render_line2.sh GPU_INDEX in each one. Copy Budapest.mp4,
Budapest.scene.json, axles.csv, interaction.csv, window.csv and render.log to
wan-b-09/{A,B,C,Mix}. Copy wan-b-08/reference.png to wan-b-09. Run
review_wan09.py by absolute path from wan-b-09 with wan-b-08 beside it.
The review verifies the parent digest, source assets, presenter scale, motion,
light timing, video and audio. Review.html switches between synchronized
comparisons and masters. Metrics follow the Wan 08 definitions above.

### Budapest Line 2 · Wan 10 focus consistency

The parent is the lossless 08Mix2 plate, before the tram, wires, presenter,
shared camera and sensor finish. SingleCamera reads it once in time order.
The 25 Hz source clock has 375 samples for the 360 distinct 24 Hz output
frames. Both clocks use the existing center-of-frame sampling convention.

| Trial | Replaced area |
| --- | --- |
| 10A | Bridge tower, chains, deck, underside and pier to the water |
| 10B | Waterfront houses, trees and retaining wall, excluding bridge |
| 10C | Common far focus on the native city, with the original ferry removed |
| 10D | Atmospheric contrast on the existing 08Mix architecture, zero new lens passes |
| 10Mix | Complete city at 2×, including the Wan 09 upper crops, with atmospheric contrast and one far focus pass |

wan10_08base.png is a static calibration image. To reproduce it, run
korzo_v11.register() in the 08Mix source workspace and export
Illumination08("Mix").base[:574,:,::-1].clip(0,255).round().astype("uint8")
with cv2.imwrite before drawing traffic, river and rail. Use the stored image
during normal rendering. C03b is the original registration target. Crop
coordinates are in TILES. Preserve the six raw architecture tiles and the
two prompt JSON files. The generated facades are interpretations.

Start with a single registered source mosaic. Match broad illumination on
a 56 × 19 grid. Model airlight and lamp emission before focusing. For Mix
the city from the skyline to the water uses a single Gaussian in linear
light at 2× sampling, sigma 1.88 native pixels, followed by area reduction.
The transition at the water follows the two masonry bases. Airlight uses
approximate scene geometry. The static replacement is a difference in plate
space, projected through the original E2 map and multiplied by the original
foreground transmission. Adding it to the lossless plate cancels the old
city in fully replaced areas and preserves moving light and river residuals.
Quantization, source softness, the shared sensor response and bloom affect
measured edge width. Motion and foreground keep their original optics.

Stage wan10_city.py, wan10_*.png and wan09_*.png with the Wan 08 recipe.
Use cities-motion-NearTram-B-wan10{A,B,C,D,Mix} and bash render_line2.sh
GPU_INDEX in each. Copy the usual six output files plus pipeline.json into
wan-b-10/{A,B,C,D,Mix} and the reference still into wan-b-10/reference.png.
Run review_wan10.py from wan-b-10. The shared review verifies inputs,
motion traces, scale, audio and frame counts. The runtime audit counts
the city focus function and asserts the per-input order of the lighting,
background, shared exposure and noise hooks. The background hook handles
the existing rail shadow and moving light. CityFinish returns the supplied
background without another defocus. The common exposure moves the finished
scene once. An extra transform on the presenter coverage mask aligns grain.

Focus.png shows the complete pier and the houses at eight seconds.
focus.json uses 1080p-normalized local 10–90% transitions. Low sample
counts, nearby lamps, masonry texture and different reference geometry
make these estimates approximate. The mid_detail column measures the
standard deviation between 1.25 and 3.25 px Gaussian scales, in luma levels.

Run wan10_pair.py from the same directory after review_wan10.py for the
10C vs 10Mix link. It keeps both full shots synchronized above 1:1 crops.

### Budapest Line 2 · Wan 11 dusk and Chain Bridge traffic

Use 10C as the comparison. Verify its plate, city code, optics and source
hashes before rebuilding from the same lossless 08Mix2 input. This keeps
the Wan 03 tram, original English presenter at scale 1, water motion and
shared camera finish. No new diffusion inference is needed.

| Trial | Changes relative to 11T |
| --- | --- |
| 11T | Traffic replacement alone against 10C |
| 11A | Up to 0.35 stop less ambient light on the city, with protection for the sky, lamps and warm stone. Slightly darker cool water. |
| 11B | Cooler shaded facades and sky fill with a smaller change on the water |
| 11C | Lift lit stone and warm water reflections, restrain the palace lamps |
| 11D | Reduce the light on the premultiplied near ironwork and paving |
| 11Mix | A through D together in the same pass |

Use [BKK's Chain Bridge access guidance](https://bkk.hu/fejlesztesek/kiemelt-fejlesztesek/archivum/a-lanchid-felujitasa/miert-szemelyauto-mentes-a-lanchid/)
for traffic selection. This study samples two directions of taxi travel.
Vehicle counts and projected sizes are illustrative. The road profile and
occluders are fitted to C03b and would need recalibration for a new plate.
Remove the old additive lights using a temporal minimum only in the fixed
deck region of the locked pre-camera source. This depends on stationary
surroundings and each lamp position becoming clear during the sample.
Never apply it to moving water, a moving camera or the final composite.

Project roofs, glazing, side panels and light pairs at 2× sampling.
Occlude against the bridge before applying the same 1.88 px native sigma
to the signed change in linear radiance. Add that to the focused static
road, apply the shoulder, and return the display difference. This leaves
the static image filtered once. Paths are in plate coordinates before the
shared camera. The traffic.csv files describe positions before occlusion.
At the far end the lens can merge pairs. Check tower openings and fixed
lamps at full speed and half speed in Traffic.mp4.

Stage wan11_city.py with the Wan 10 files and run bash render_line2.sh
GPU_INDEX in cities-motion-NearTram-B-wan11{T,A,B,C,D,Mix} separately.
Collect traffic.csv along with the standard Wan 10 outputs in the matching
subfolders of wan-b-11. Copy the same reference.png there. Run
review_wan11.py from wan-b-11 alongside wan-b-10 and open Review.html.
The review compares motion logs across all variants, verifies English
audio and frame counts, and samples 8-bit luma in fixed boxes at 8 s.
Use the reference as a visual target only. Its pose and framing differ.

### Budapest Line 2 · Wan 12 river comparison

Run the six isolated jobs in cities-motion-NearTram-B-wan12{A,B,C,D,E,Mix}
using the Wan 11 inputs plus wan12_water.py. Call bash render_line2.sh
GPU_INDEX from each staged directory. Preserve 11Mix and 11T on the
worker. The input is the locked 11Mix plate before tram, presenter,
camera and noise. There is no new Wan inference. Only 12A needs the 11T
plate to recover the 11C water gain. Subtract that term from 11Mix, never
copy the 11T foreground into partially transparent boundaries.

| Version | Water operation |
| --- | --- |
| 12A | Remove the added warm gain and damp changes in reflected light |
| 12B | Suppress long lateral variations in the moving residual |
| 12C | Six crossing wave phases with depth-dependent downstream transport |
| 12D | Modulate the lamp paths with a wave slope proxy while retaining the open river |
| 12E | Adapt the four Seine wave phases to Budapest with opposite horizontal orientation, local lighting and a reduced specular gain |
| 12Mix | Shorter crossing waves, cool diffuse current, lower warm peaks and separate reflected light from the same phases |

Build one visibility map using the registered quay, pier and foreground
coverage. Only the 544–743 row strip is writable. Keep the mean image and
replace the changing component for C, E and Mix. Sample 75 exposures to
estimate this mean. Recover the lamp footprint in open water only, with
normalized filtering across the foreground holes. A single blur is applied
to new waves before visibility. No additional city lens pass is applied.
These are screen-space approximations. A time average can retain an overly
smooth lamp core and posture of waves can differ from measured current.

Collect the normal review files plus pipeline.json and river.csv under
wan-b-12/{A,B,C,D,E,Mix}, beside wan-b-11. Place the approved benchmark
at wan-b-12/SeineF-English.mp4. Run review_wan12.py inside wan-b-12.
The first render changed only 12A's implementation on retake. For those
archived B–Mix inputs the review verifies the initial code digest in
proof/initial.py and compares all code outside the A branch. Fresh runs
of all six variants with the current implementation need no archive.

Review.html keeps the same playhead when switching controls. River.mp4
shows both water openings in every test. Finalists.mp4 compares the left
side at 2×. Each three-way movie includes both openings and the full shot.
All comparison soundtracks use 11Mix English. Water.json covers frames
96–359. After a small spatial filter and removal of each pixel's temporal
mean, length is the first horizontal lag below 0.5 correlation, match is
the correlation at eight frames, and dx8 is the best horizontal lag within
±12 px. Negative values indicate apparent leftward travel. Do not interpret
a clipped lag as a measured flow velocity. lit_rms is luma variation in
the fixed left lamp region or the median of three lit reference regions.
Camera movement, different viewpoints and the length of the water opening
limit precision. Use these as diagnostics alongside normal-speed review.

### Budapest Wan 13 • unobstructed Danube study

Use the Wan 12Mix job layout and the same renderer in separate
`cities-motion-NearTram-B-wan13{A,B,C,D,E,Mix}` directories. Include
`wan13_water.py` and run `bash render_line2.sh <gpu>` for each.
Keep both 12Mix and 11Mix next to the jobs. The first is the comparison
control, the second supplies the original pre-Wan-12 architecture and
registered camera coordinates. This prevents accumulating two ripple
fields. The existing Wan 03 tram takes and 100% English source stay fixed.

The trials are cumulative. A uses three seeded, horizontally stretched
bands of moving noise. B reduces the horizontal filter width toward the
quay and changes current speed from 4 to 8 px/s downstream with depth.
C shortens evolution intervals to 550, 255 and 145 ms and adds bright
facets on the local light paths. D replaces the inherited highlights
with separate quay and bridge projections. E derives the diffuse return
from those structures. Mix brings back some cool sky fill and increases
facet contrast. Lamp positions come from the clean first frame. These
are screen-space projections with approximate shoreline heights. Traffic
lights are not tracked individually. Lens filtering softens the scale
difference, particularly at the far edge.

Copy the Wan 12 review inputs from each new job, including pipeline.json,
river.csv and the additional Open.mp4, into wan-b-13/{A,B,C,D,E,Mix}.
Place the approved SeineF-English.mp4 in wan-b-13 and run review_wan13.py
from there. Review.html switches at the same time. Open.mp4 contains
the 1920 × 200 surface before shore and foreground coverage, camera
and grain. The full strip includes water normally hidden by the pier,
ironwork, tram and presenter. A–C interpolate the older light field
through those gaps. Open-river.mp4 shows both sides of every test,
Open-detail.mp4 enlarges C, E and Mix 2×, and River.mp4 shows all eight
finished clips. Three-way comparisons use the same source audio as 12Mix.

Water.json measures finished, fixed water openings from frame 78 onward.
The temporal spectrum removes each pixel's mean and applies a Hann window
after spatial smoothing. Percentages are medians over six Budapest or
five Seine openings. The two open-pass regions report half-correlation
distances of the moving field. They measure visible texture after lens
filtering, not physical wave dimensions. Camera motion, different framing
and codec noise affect these measurements. Check the finished shots too.

Clear-gaps.mp4 starts with full shots. At 3.25 s each view changes to
three separate 62 × 44 pixel crops enlarged 5× from the finished clips.
The strips are separated by gutters. The first row shows both controls.
The larger Open passes above are better for evaluating shape and motion.
The finished gaps are useful for checking how much survives compression.

`old_wave_band_pct` measures the fraction of moving spatial power within
0.014 cycles/pixel of the two spatial frequencies reported for 12Mix
(±19° crests, 24 px period), among wavelengths from 5 to 42 px. Each
patch has its static image and per-frame mean removed before a spatial
Hann window and a zero-padded FFT. The metric is a local comparison
against 12Mix. Nearby horizontal waves also contribute energy, so it
cannot by itself diagnose a repeating pattern or rank different rivers.

### Budapest Wan 14 • presenter integration

Run `bash render_wan14.sh <device>` from a fresh sibling
`cities-motion-NearTram-B-wan14{A,B,Mix,C,D}` job with render_wan14.sh,
motion_near.py and wan14_presenter.py. All five reuse the SHA-verified
13Mix plate, source analysis, depth map, original English at scale 1.0,
Line 2 movement and window timing. Keep the 13Mix job intact. No new
generative inference is needed. The container mounts that job read-only.

* 14A adds cooler shadow fill and directional hair and shoulder light.
* 14B adds adaptive 1 px body and 2 px hair feathering, preserving more
  of the original transition on moving edges. The live, blurred plate
  supplies a narrow inner wrap in place of the older screen blend.
* 14Mix adds weak-residual smoothing, knit toe calibration, more local
  rail occlusion and a broad, image-left shadow projected onto the ledge.
  One post-composite camera transform carries the existing pan and zoom
  plus slight radial distortion. Highlight spread, vignette and a common
  grain response replace the previous finish for this test.
* 14C tests a stronger sky return across the jaw and shoulders and more
  bridge-side light. Treat it as a sensitivity test alongside 14Mix.
* 14D keeps C’s shoulder light, halves the additional amber edge and
  reduces the extra blue fill in lower facial shadows.

Copy Budapest.mp4, Budapest.scene.json, window.csv, axles.csv,
interaction.csv, integration.csv and pipeline.json from each job to the
corresponding wan-b-14/{A,B,Mix,C,D} folder. Run review_wan14.py there.
For the original A/B/Mix run the pre-C source files are in proof/first. The 14C sources are in proof/strong.
Each source hash must match its own manifest. A new run of all five
with current sources uses the live files. Keep the original 13Mix
motion_near.py in wan-b-14/proof/original.py for historical verification.

Progression shows the baseline, A, B and Mix. Edges compares 13Mix and
14D with the same crop for each detail. Lighting compares 14Mix, 14D and
14C. Reference compares 13Mix and 14D with Seine F on the right. All use 13Mix English.
Audit.json reports medians for fixed patches over frames 78–359. The
fifth percentile is a shadow proxy. Fine detail is the standard deviation
of the residual after a one-pixel Gaussian and includes genuine texture.
The patches do not track Parth or separate pigment and illuminant. Sleeve
width measures mean partial alpha coverage along horizontal scan lines.

## Budapest Wan 15 facial lighting

Keep the original 14D job intact. Create four fresh sibling directories
named cities-motion-NearTram-B-wan15{A,B,C,Mix}. Copy motion_near.py,
wan15_face.py and render_wan15.sh into each and run
`bash render_wan15.sh <device>` there. The renderer checks the parent
manifest and reuses the 14D plate, tram, original English recording and
100% placement. It stabilizes the illumination in stops before applying
the gain. The eye and mouth cores are excluded after stabilization.

* A reduces the frontal light most strongly on the forehead and nose.
* B adds diffuse cheek fill and weak ground bounce below the jaw.
* C uses the tram's window and occlusion traces and a bridge-side return.
* Mix combines 92% of A, 78% of B and 82% of C in exposure space.

For each job copy Budapest.mp4, Budapest.scene.json, window.csv, axles.csv,
interaction.csv, integration.csv, face.csv and pipeline.json into the
matching wan-b-15/{A,B,C,Mix} review folder. Run review_wan15.py from
wan-b-15 with the original wan-b-13 and wan-b-14 reviews alongside it.
Keep the original 14D motion_near.py under wan-b-15/proof for auditing
the older runs. All comparisons share 14D audio.

Audit.json reports tracked patch medians from frame 78 onward. The tram
comparison uses the first 60 frames. delta_step_p99 measures the 99th
percentile absolute frame-to-frame change in each patch's mean luma
difference from 14D across the full clip. It tests for abrupt lighting
changes. It cannot detect every moving edge or establish identity.
The protected-region check applies before the common lens and encoding.

## Budapest Wan 16 surrounding light

The baseline is the original 15Mix English master at 100%. Keep the
original 14D and 15Mix worker directories intact. In fresh sibling
directories cities-motion-NearTram-B-wan16{A,B,C,Mix}, put motion_near.py,
wan14_presenter.py, wan16_scene.py and render_wan16.sh. Run
`bash render_wan16.sh <device>` in each directory. The launcher links
the frozen 15Mix assets. The original wan15_face.py runs in Mix mode.

* A warms and darkens the midtones of a broad, fixed section of the Buda
  hillside before the tram and wires. Bright windows and sky are protected.
* B cools upward-facing hair and dark sweater shoulders with tracked
  material masks, attenuated while the tram passes.
* C replaces the inherited optical wrap at its existing point in the
  pipeline. Blend exterior samples from the current plate with a broader
  local average. Limit the contribution from bright windows.
* Mix runs all three once. The 15Mix camera, matte, sensor and audio remain.

Collect the same files as Wan 15 into wan-b-16/{A,B,C,Mix}. Preserve the
original 15Mix motion_near.py and wan14_presenter.py under wan-b-16/proof
for earlier audits. Run review_wan16.py from wan-b-16. The control hash
is pinned. Review full-size masters for contours. The Faces montage uses
native-scale crops and comparisons have an enlarged lower row. Bank
patches follow the head to sample its surroundings. Different objects
appear in the Seine patches, so treat the ratios as context. Encoded
pixel differences include lens filtering, grain and compression.

Open wan-b-16/index.html to compare identical decoded frames at 1.5,
4, 8 and 13.125 seconds. Drag the divider or hold Space for the 15Mix
control and release for the selected candidate. The comparison uses
the original decoded output pixels at the supplied frame dimensions.

## Budapest 16 visual targets

The technical guide is at [photo-study/targets/index.html](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-16/photo-study/targets/index.html). See the [measurement notes](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-16/photo-study/targets/README.md) for the analysis scripts, target register and exact inputs. Compare new changes against 16Mix and use 16A to isolate the hillside. Keep image-left and image-right shoulder controls separate. Check the actual camera output for sleeve width and the source matte for partial coverage. The AI stills are visual guides only.
