# Layered motion for realistic presenter backgrounds

16 December 2026 · Implementation plan for `feature/scene-relighting` · Fixed-camera locations up to one minute

**First decision** — Can the current Lake Kawaguchi view keep its photographic character while water and reeds move visibly behind the presenter for 20 seconds? Build that comparison first. Spend time on the sailboat, birds and weather once the basic scene passes.

The deliverable is a reusable background master with timing, depth, lighting, provenance and a completed review. Generate it offline on the XE7740. A translation selects an approved version by ID and frame time. Reuse it across speakers and languages after checking placement. Keep the current scene and indoor defaults available throughout.

## What the experiments tell us

| Observation | Design consequence |
|---|---|
| In [the river study](README.md), bridge traffic broke down around 9.7 s while the boat remained plausible. Slowing the shot also slowed the boat. | Give each physically connected group its own timing. Never extend the scene by repeatedly feeding the last generated frame into the next take. |
| The earlier Fuji water experiment raised local activity from 0.02% to 24.94% while the peak stayed stable. The image still looked painted. | Approve the photograph with a presenter first. Additional motion cannot repair implausible perspective, light or texture. |
| R1, the uploaded Fuji clip, and R2 used the same text prompt. Their moving cell scores were 14% and 5%. I3 and I4 used one still and differed only by seed. Their scores were 8% and 9%, yet sky contrast rose about 164% versus 4% in the first half-second. The boat hull moved about 10.5 pixels right versus nearly zero at 720p. | Use paired seeds, inspect the first half-second and measure landmarks, contrast and object paths separately. Retain good portions from a take that fails elsewhere. |
| The old Fuji profile points to a different image from the new Kawaguchi composition. The new still already contains birds, ducks and a boat. | Create a new versioned profile and a clean base. Remove moving subjects and their residual reflections from that base before adding events. Keep the original intact for comparison. |

The water figure measures brightness changes in a selected region. The moving cell score measures optical flow across textured cells. They are different diagnostics. Neither measures perceived realism.

### Inputs to preserve

The following paths are relative to the local review collection `artifacts/review/scene-dec10/` in the main project checkout. Media and experiment runners are outside the branch. Copy verified inputs into a versioned trial directory on the generation host before use. Export their manifests with results so a future checkout can reproduce the trial.

| Path | Use |
|---|---|
| `bg-dec15/approved-fuji.json` and `bg-dec15/kawaguchi-approved-still-candidate.png` | Owner's scene choices and latest composition. Original still SHA-256 is `cb64b6cb87a850f1ad7fa4b9d86ccf630bfd8e6aac195c01022bc62da53976ae`. |
| `fuji-process-review/` | I3/I4 comparison, diagnostics, eight paired prompt configs, original job files and archived I2V runner. |
| `relight/environments/demo-locations/experiments-789/wan-motion/` | Earlier comparison, method, generated regional sources and render checks. Study `method/layouts.py`, `wind_focus.py`, `i2v-region.py` and `method/scripts/scene/matched/__init__.py`. Do not reuse the old masks on the new view. |
| [River scripts](../../scripts/scene/layers/build.py) and [review procedure](../../scripts/scene/realism-review.md) | Retain the river demo as a regression case. Generalize independently timed regions, transition checks and event tracking. Replace hard-coded coordinates with scene data. |

## Build the location once

### 1. Approve the photograph, camera and light

- Record origin, rights to demo the assets, restrictions and source hashes for the still, lighting references, footage, control inputs and generated results. Keep unverified media out of the demo catalog.
- Use an owned or cleared, locked-camera real clip in similar light as a control where available. Composite the same speaker over it. If both real and synthetic controls look pasted together, inspect perspective, edge spill, source light, focus and compression before generating further takes.
- Preserve the selected field of view and horizon. Preview the full speaker silhouette across the shot, including moving hands. Test the right-side placement on Fuji without clipping the presenter or hiding the summit, reeds or boat. Record the chosen position once. Leave all comparisons at that position.
- Starting from the approved composition, repair only the surfaces behind the moving subjects. Inspect the empty lake, shoreline, gravel, reeds, pine, lawn color, atmospheric haze and reflection at delivery scale. Compare to the unedited still. Approve a new hash, depth map and masks together. No accidental changes outside the repair area.
- Keep the sharp base, depth map, lighting HDR, prepared reference image and camera annotations separate. Rebuild the Fuji profile for this geometry. Use G10, the selected scene refinement, original framing and depth-aware focus only. Retain the existing full-strength #6 indoor choice.

**Exit test** — the still with the presenter looks plausible at normal size, all intended motion areas are visible, and no high-severity issue remains in the [review form](../../scripts/scene/realism-review.md). If this fails, stop before video generation.

### 2. Describe what may change

One versioned scene manifest drives prompting, assembly and evaluation. Keep manifests and tests in Git, with large inputs and outputs in the review store. Start with reviewed masks. Automate segmentation later and retain a manual correction path for reed tips, reflections and fine branches.

| Manifest group | Required data |
|---|---|
| Scene | ID and revision, display permissions, source hashes, reference size, color metadata, horizon, presenter position and visibility masks, camera, depth and lighting references |
| Region | Layer ID, stationary or repeating or one-pass behavior, source crop with context, mask and depth order, transitions, feathering, allowed speed and direction, dependencies such as reflected water |
| Weather and events | Shared wind direction and gust timing, cloud travel, optional illumination curve, event IDs, entry and exit times, trajectory, occluders and contact surfaces |
| Generation | Model and encoder revisions, effective positive and negative text, seed, image and control hashes, size, frame count, fps, steps, guidance, shift, expert switch, scheduler, precision, device, runner and container revisions |
| Assembly and review | Selected take IDs, time mapping, joins, masks, output frame count, focus state, exposure reference, audio policy, checks, reviewer decision, rejected alternatives and cost |

**Preflight** rejects missing or mismatched inputs, undocumented overlaps, a base that still contains an event to be added, events banned by a negative prompt, contradictory directions and silently ignored settings. Flag motion that lands entirely behind the presenter. Allow a traveller in the event track while excluding it from a repeating texture. The actual R1, I3 and I4 jobs already overrode the fallback bans on birds and boats.

### 3. Generate short, coherent sources

Use the established Wan2.2-A14B pipeline on the XE7740. Retain text-to-video for scouting. Use the approved image for the whole-frame control and regional work. Start with one good full-frame take. Extract usable motion before paying to regenerate an entire region. A regional job gets the sharp crop plus enough neighboring context to preserve perspective, scale, lighting and wind. Keep only its approved pixels after alignment.

For a new region, describe one action, direction, relative speed and what stays fixed. For example, “Locked tripod, real time. Fine wind ripples travel right across the lake, gently breaking the reflected light. The far shoreline stays fixed and the exposure stays steady.” Keep the actual negative list explicit and scoped to that job.

- **Whole-frame reference** — 1280 × 720, 81 frames at 16 fps, 40 steps, guidance 3.5, shift 5, expert boundary 0.9. Pin the DiffSynth runtime. Treat [Wan's I2V configuration](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_i2v_A14B.py) as a starting point. Benchmark the different [text-to-video recipe](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_t2v_A14B.py) separately if needed.
- **Regional screening** — prior 768 × 432, 34-step, 81-frame jobs took roughly five GPU-minutes each. Fit crop and resolution to the detail needed at delivery size. Verify selected results at target scale. Changes in resolution can change motion and seed ranking.
- **Cache and queue** — hash resolved settings, code, weights and inputs. Reuse a verified result only on an exact match. The archived wrappers skip by filename, so give each trial a unique ID until replaced. Write to a temporary file, fully decode and verify before publishing. Record failed attempts. Run independent jobs on available GPUs without interfering with translation work.

## Assemble motion by physical relationship

Start with the clean base and register each source to at least two static landmarks. Correct small consistent camera shifts before measuring local movement. If anchors disagree or terrain warps, reject the affected source. Use depth-aware occlusion, motion-following masks where edges move, and premultiplied alpha in linear light. Preserve underlying clean pixels in revealed areas. Apply focus once and add final camera texture only once.

| Fuji element | Treatment | What invalidates the result |
|---|---|---|
| Mountain, far shore, town, gravel and lawn | Keep original geometry and texture. Permit only an approved broad lighting change. | Boiling edges, texture crawling, brightening lawn, moving skyline |
| Sky | Preserve the approved sky initially. Introduce restrained one-way drift over the whole take for the final weather version. | Contrast jump, time lapse, clouds passing over foreground branches or a visible reset |
| Lake | Use multiple compatible water sequences. Preserve the bank and approximate reflection geometry. Carry ripples and changing reflections together. | Surf, foam, sliding horizon, artificial sparkles or moving lake edge |
| Reeds and pine | Separate near and far vegetation. Preserve rooted bases and trunks. Include waterline response, reflected stems and gaps between leaves. | Rubbery trunk, cut edges, detached reflections or repeated synchronized swaying |
| Distant sailboat | Give one source a continuous path. Keep hull, sail, contact ripple, reflection and any wake together. Respect shoreline, reeds and presenter occlusion. | Sliding cutout, changing sail topology, reversal, disappearing hull or wake without a boat |
| Birds | Use a small, natural distant crossing with plausible speed. Evaluate close ducks separately if retained. Keep pedestrians and picnic groups out of this trial. | Extra anatomy, duplicated flock, implausible entry or repeated flyby |
| Presenter | Composite last from the translated footage, tracked matte and geometry. Keep original audio and timing. Never include the person in a generation pass. | Identity, lip, expression, hair, hand, timing or matte regression |

### One weather system, several responses

Record a direction and a slow, irregular gust schedule. Select compatible footage with different response times for ripples, reed tips and pine branches. Preserve natural variation. Avoid making every element pulse together or driving objects with a common speed multiplier. Keep light constant through A–D. In E, use a consistent low-frequency lighting cue only if cloud cover justifies it. Couple sky, water reflections and land first. Test any change to the presenter separately with skin protections, and retain fixed G10 if it causes pumping or drift. Never derive facial light directly from individual bright waves.

### A minute without obvious repetition

1. For water and foliage, find several transition candidates with similar appearance **and** motion velocity on both sides of the join. Use short overlaps and avoid duplicate endpoints. Group connected motion. Stagger independent joins and reject an obvious repeated ripple or gust. Keep additional source takes when the pattern is still recognizable.
2. For a boat or bird, plan the full visible journey at real speed. Use a continuous source or an explicitly controlled event with a plausible entrance and exit. A slow boat may stay in frame for the whole shot. Avoid fading a boat in open water, reversing it or stretching five seconds to a minute. If uninterrupted motion cannot be sourced, change staging or report the missing event and keep the simpler version.
3. Use one timeline at 25 fps. Evaluate source footage at its actual presentation times, including the 16 fps cadence. Review interpolation near thin stems, sail edges and occlusions for double images. A five-second source does not automatically make a seamless loop.
4. Export 1,500 distinct timeline positions at 1920 × 1080, frames 0–1499. A single-pass minute and a looping minute have different requirements. For continuous replay, test the final-to-first join, including cloud positions and an event-free boundary. Label any master that cannot wrap cleanly as single-pass.

## Trial sequence and decisions

### Prompt experiment on the original still

Use the prepared `fuji-process-review/pilot/` jobs. Keep the A/B prompt comparison separate from the A–E layering series. Prompt A requests wind, water, walking ducks, boat, birds and clouds. Prompt B simplifies the requested actions. Each seed pair changes only the positive text. This measures whether a recipe increases usable yield. It cannot identify the effect of an individual word.

1. Check the input and runtime hashes for seeds 22 and 7. If they match I3 and I4, generate only the two B jobs. Otherwise rerun both sides. Compare the first half-second, midpoint and ending, then watch at 1× with the speaker.
2. Check both recipes on seeds 31 and 44. Log rejected seeds and reasons. A tie retains the existing recipe. Confirm a provisional winner on fresh seeds and a second location.
3. Report accepted takes out of attempted takes and total GPU-minutes per accepted take, including failures. If none pass, report zero accepted and the time spent. Repeated failure in the same area sends that area to local repair or control, with no open-ended prompt sweep.

This work can run alongside clean base preparation. It is optional for the first water prototype. The existing five-second I3/I4 pair remains useful evidence even if the runtime has changed.

### Layering experiment on the clean view

Use a 20-second window of the same performance using source frames 150–649 inclusive at 25 fps. Prepare matching tracks and normals for all 500 frames. The old frames 150–349 cover only eight seconds. Show background frames 150–649 for that excerpt unless the trial specifies and records a shared offset. Schedule any test crossing inside the comparison window.

| Version | What to build | Decision |
|---|---|---|
| A · Whole frame | Best available whole-frame Wan recipe. Retain its native five-second clip. For 20 seconds use compatible full-frame joins from the same base, with no regional repairs or recursive extension. | Record the first failure. If no believable join exists, mark the duration failure and compare the shared native interval. |
| B · Water | Protect the clean view. Only the lake and its reflections move. Use A's water if viable. | Advance if water looks real, remains visible behind the speaker and leaves shore and sky stable. |
| C · Vegetation | Keep B and add reed and pine motion, including contact areas. | Advance if there is a second visible depth cue with natural variation and no matte seams. |
| D · Events | Keep C and add the distant boat and birds. Save boat-only and bird-only toggles to diagnose failures. | Require a credible path, natural scale, stable anatomy, water contact and correct occlusion. |
| E · Weather | Keep D's event paths. Coordinate wind responses and introduce slow cloud motion and supported changes in reflected light. | Adopt only if realism improves without distracting motion or presenter changes. Retain D on a tie. |

Use a clean whole-frame control without travelling subjects for A–C. Also keep the best full-frame shot with the requested events as a content-matched control for D/E. A versus B changes the amount of content and the assembly method. Compare adjacent versions and isolate disputed changes with a single layer toggled. No version wins by having more effects.

**First build** — compare A, B and C with identical camera, speaker, light, depth focus, encode and audio. If the still fails, fix the view. If C looks flat, inspect motion before and after the final blur and presenter occlusion. If seams dominate, group connected regions or retain more of the whole take. Only build D and E after resolving these issues. Keep the best simple version as a rollback candidate and label missing requested elements.

**Estimated GPU budget** based on prior wall times per device. Two new whole-frame jobs take about 55 GPU-minutes. The full paired prompt trial takes about 166 with verified reuse, or 221 without. For a first regional screen, two candidates each for lake, reeds and pine cost about 30 additional GPU-minutes at the earlier settings. A fresh whole-frame control costs about 28 GPU-minutes per take. These are planning numbers. They exclude queueing, source preparation, extra takes for joins, control-model trials, final render and review. Track elapsed time and operator effort separately. Reuse unchanged layers on every revision.

## Engineering work in order

| Order | Change and owner in the codebase | Evidence for completion |
|---|---|---|
| 1 | Add versioned scene data, validation and run records under `scripts/scene/`. Consolidate the archived I2V and regional runners behind explicit parameters. | A changed prompt, image, mask, seed or runtime invalidates the correct cache. A repeated verified job reuses its output. A conflicting negative or changed input fails before GPU work. |
| 2 | Generalize [the region builder](../../scripts/scene/layers/build.py) into mask loading, registration, take selection, transition scheduling and layer composition. Keep old river fixtures. | A test plate preserves protected pixels before focus and encoding. Diagnostic renders show each mask, contact edge, transition and event trajectory. Rebuilding the same schedule selects the same sources. |
| 3 | Add an opt-in master input to [the matched renderer](../../scripts/scene/matched/__init__.py). Use the archived `--wan-plate` prototype as a reference. Keep daylight PNG and HDR validation, G10 and original framing. | Verify the master hash, dimensions, frame rate, frame range and color. Reject double focus and simultaneous procedural motion. Frames from a middle excerpt match the same timeline in the full export. |
| 4 | Add regional checks to the existing [layer diagnostics](../../scripts/scene/layers/check.py) and archived `bgcheck.py` approach. Add tests under `tests/media/`. | Known defects trigger warnings at the correct time. Test texture flicker, static drift, a duplicate bird, a reversing boat, missing frames, an allowed crossing, an empty mask, a seam and a clean stationary scene. |
| 5 | Add separate event and weather schedules. Package the approved master, lighting reference, review, source manifest and fallback. | Toggle any event without regenerating other layers. A second speaker and language can reuse the same master at the same time positions. Previous scene and indoor tests still pass. |

**Renderer integration detail.** The current daylight path expects a prepared PNG and lighting reference. The archived prototype decodes a moving plate from frame zero for each invocation. Retain the static reference for G10 and use the master for visible pixels. Compute the master position from the absolute source frame and explicit offset through speech, gaps and chunk boundaries. Reject out-of-range access to a single-pass master. Support wrapping only on verified loops. Prefer a high-quality intermediate and an explicit focus flag. Confirm BT.709 range, transfer and matrix using test patches and keep the original translation audio.

## Acceptance and self-assessment

Apply the [project review](../../scripts/scene/realism-review.md) to **every** still and clip, including the control. Review anonymously at delivery size and normal speed before examining native crops. Save the standalone verdict, score, first visible giveaway and timestamp, severity, what to preserve, what remains unknown and the next action. Assess background alone and the finished presenter separately. Use the existing rubric for scoring and the [independent release test](../../scripts/scene/realism-plan.md#5-validate-independently-and-decide-whether-to-ship) before claiming production realism.

| Check | Method and decision |
|---|---|
| Camera and appearance | Track summit and far shore independently. Start with the existing 3 px drift warning at 1080p. Compare exposure, contrast and texture from frame zero through 0.5 s, then over the full shot. Inspect sudden changes and disagreement between anchors. |
| Motion visibility | Keep 20–30% of textured cells as the preferred activity reference. Report target-region motion before and after compositing, excluding speaker pixels. Compare speed and contrast to cleared real footage when available. Do not force a quiet canyon to match London. |
| Temporal continuity | Check every join, first second, 8–10 s, worst measured frames, event entrances and exits, end and any replay seam. Inspect velocity, repeated patterns, double edges and changes in count or object shape. A five-second check cannot clear a minute. |
| Presenter | Compare against the same G10 control and the translated source. Verify protected eyes and lips before encoding, and exact opaque face pixels in locked mode. Check hair, teeth, hands, badge, expression, matte motion, perspective, light and focus. |
| Delivery | Decode the entire output. Verify frame count, monotonic 40 ms frame spacing, duration, color tags, audio start and end and speech sync. Preserve original audio packets where remuxing permits. |

A high-severity visual issue, identity or anatomy defect, unexplained discontinuity or timing error blocks promotion. Unknown evidence stays open. On a tie retain the simpler approved version. Record which versions pass independently of their ranking.

**Review package for each round**

- Silent background and same-timeline presenter composite for each version, synchronized comparison and full-size representative frames.
- Close-ups of the worst defect, masks and join times, motion maps with the speaker excluded, object tracks, run manifest, GPU time, rejection reasons and completed review.
- For finalists, a 1,500-frame background, the existing 1,218-frame translated take (48.72 s), then a genuine uninterrupted minute with a presenter. Do not pad or repeat the short take to claim a full end-to-end test.

## When to escalate beyond standard Wan

| Persistent failure | Next controlled test |
|---|---|
| Water or leaves barely move with a sharp reference | Check visibility, scale and crop first. If genuinely frozen, compare [adaptive low-pass guidance](https://github.com/choi403/ALG) on matched seeds. Its Diffusers implementation needs integration with DiffSynth. Reject extra camera motion or lost detail. |
| A boat ignores direction or deforms | Test [Wan2.2-Fun-A14B-Control](https://github.com/aigc-apps/VideoX-Fun) on one crossing with the [DiffSynth reference and control-video example](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/wanvideo/model_inference/Wan2.2-Fun-A14B-Control.py). Verify weights, license, memory and actual control support first. Use a cleared continuous source if needed. |
| Repetition remains obvious | Add compatible source variation or test spatially controlled loops using the ideas in [Video Textures](https://www.microsoft.com/en-us/research/publication/video-textures/) and [DreamLoop](https://arxiv.org/abs/2601.02646). Recheck the complete minute. |
| More movement scores better but looks worse | Separate camera stability, motion, smoothness and reference consistency as in [VBench-I2V](https://github.com/Vchitect/VBench/blob/master/vbench2_beta_i2v/README.md). Retain human review as the acceptance decision. |

## Rollout and hardware

1. **Fuji** proves the workflow. Promote only the version that survives both background and presenter review. Retain the original control and previous approved asset for rollback.
2. **London** tests depth ordering and multiple moving objects. Protect the bridge, constrain cars to the deck, couple vessels to wakes, and check pier occlusion, speed and non-repeating traffic. Reuse the river diagnostics.
3. **Grand Canyon** tests subtle motion. Favor visible foreground grasses and juniper tips. Protect the rock texture. Match any moving cloud shadow to the lighting and reject time-lapse weather. Repeat on a new seed and a held-out speaker before expanding the catalog.
4. **Deployment** follows the [GPU software plan](../../docs/gpu/software-plan.md). Keep heavy Wan generation offline on XE7740. Use portable files, masks, tracks, PyTorch operations and FFmpeg reference codecs. Avoid new NVIDIA-only dependencies. Qualify playback and compositing on AMD Instinct first, then on actual Intel Crescent Island hardware. Qualify generation separately on each target. Record supported operations, visual parity, throughput, memory and fallback behavior before enabling a backend.

**Definition of done** — a reviewed minute can play behind different translations with no visible restart, geometry drift, implausible motion, presenter alteration or timing regression. A failed region can be replaced and rechecked independently. The team can reproduce the selected timeline, explain the GPU cost and restore the previous approved master.
