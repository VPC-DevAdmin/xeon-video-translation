# Mouth-area defects in the lip-synced output: causes and fix options

11 December 2026. Diagnosis only: nothing in the running renderer, the repo on the box, or any commit was changed.

Clip examined: `artifacts/review/two-gpu-dec8/parth-gu-room-jaw.mp4` (48.7 s, 1218 frames at 25 fps) against the source `Parth-speaking.mp4`.
Stills, comparison clips and the analysis scripts are in `artifacts/review/mouth-defects-dec11/` (not committed).

## Summary

| Reviewer finding | Reproduced? | Cause | Best fix found |
|---|---|---|---|
| 1. Teeth merge, isolated lower teeth, dark empty mouth interior | Yes, on stills at both time ranges | The generator itself (the 2-step Student model). Already present in its raw 512 px output, before restore, tone match, paste-back or encode. | Teacher model (8 steps), plus letting the restorer's teeth through |
| 2. Skin around lips and chin looks different from the upper face; chin highlight changes with speech | Partly. Texture is different but not softer by the numbers; chin brightness does fluctuate about 2.4 times as much as the source | Texture: the restorer's synthetic fine detail replaces the real skin (15–30% more fine-band energy than the source). Chin: the generator, because its mouth and chin move much more than the original | Keep the source's own fine texture over the render's shape and shading; Teacher reduces the chin flicker |
| 3. Mouth opens wide without matching cheek, nostril and jaw movement | Yes, by measurement | The model, not the paste mask. Even in the raw generator output the cheeks, nostrils and side jaw keep the original speech's movement, while the Student's mouth moves about twice as much as the original | Teacher model (smaller, more natural openings). Widening the mask would not help |

Recommended order for approval is at the end.

## How this was checked

1. Whole-clip comparison of the reviewed file against the source resampled to 25 fps (frame-aligned; checked by offset search).
2. The renderer's intermediate images are not saved anywhere, so I re-rendered two windows (24.0–30.4 s and 12.0–18.0 s) in a **separate copy** of the renderer: my own container on GPU 4, same image, same weights, a copy of the box's `services/lipsync-tbdub/app`, with intermediates kept. No downloads. This gave the raw generator output, the restorer output and the final composite for every frame.
3. Variants rendered the same way: Teacher at 16 and 8 steps, and tighter face crops (4.0 and 3.2 eye distances instead of 5.0).
4. Paste-back variants computed offline from those saved intermediates using the box's own `tensors.py` functions.

The re-render used the running face tracker once (18 s) and the running `polyglot-face-restore-3` seven times (about 15 s each), as any job would. Both diagnostic containers and the scratch files on the jobs volume were removed afterwards. About 6.5 GB of intermediates remain in `~/mouthdiag-dec11` on the box for follow-up.

## Facts about this clip that matter

- The face is small in frame: 101.6 px between the eyes (median). The crop is 512 px, so the model works at exactly frame scale (no enlargement).
- The mouth is about 60 px wide and a single tooth about 5–6 px. The generator has very few pixels to draw teeth with.
- Settings in force: Student model, 2 steps; restorer FlashVSR+ at 1024 px, strength 1.0, mouth interior protected (kept as the generator drew it); mouth-and-jaw disc paste with source fine texture above the nose tip; per-frame tone match.

Line references below are to the box's working tree (`gpu/track`, uncommitted), which differs from this checkout.

## Defect 1: teeth and mouth interior

### Evidence

- Stills at 26.72–27.44 s (`mouth_t2676.png`) and 14.6–15.6 s (`mouth_t1470.png`): the source shows a row of separate teeth and a dark red interior; the render shows one or two white blocks for lower teeth and a flat black opening.
- Stage by stage (`stages_t2676.png`, `stages_t1470.png`): the black opening and merged teeth are already in the **raw generator output**. Darkest 1% of the mouth area: source 9–36 (of 255), raw generator 0.0 on five of the eight frames checked.
- Near-black share of the mouth area (luma under 12):

| | 24.0–30.4 s mean | worst frame | 12.0–18.0 s mean | worst frame |
|---|---|---|---|---|
| Source | 1.45% | 3.3% | 1.68% | 4.5% |
| Deployed render | 2.78% | 8.7% | 3.53% | 11.0% |

- The restorer's own image separates the teeth, but `FACE_RESTORE_PROTECT_MOUTH=1` (engine.py:338, `mouth_interior_mask` in tensors.py:212) discards the restorer inside the mouth, so the final teeth are the generator's 512 px teeth.
- The tone match (`match_face_color`, tensors.py:36) darkens the mouth a further 5–7 levels at the median on the frames checked, because its offset and contrast gain apply to the whole crop. A minor contributor.
- Encode ruled out: the defects are identical in my composites before any encoding.

### Cause

The Student model at 2 steps. It draws a large black opening with few, merged teeth, and opens the mouth wider and more often than this speaker does (frames with the mouth open more than 0.15 eye distances: 93 in the source, 214 in the render).

### Options, ranked

| # | Option | Effect seen | Risk | Cost |
|---|---|---|---|---|
| 1 | **Teacher model** (`TBDUB_VARIANT=teacher`; weights already on the box) | Full rows of separate upper and lower teeth, smaller opening, less black (`variants_*.png`). 8 steps looks the same as 16 on stills (`teacher_steps_t2676.png`) | Speed (see cost). Joins between render windows not tested with the Teacher. Two windows, one speaker | Model time for a 6.4 s window: Student 14 s, Teacher 8 steps 49 s, Teacher 16 steps 88 s. For a 30 s clip roughly 65 s becomes about 230 s (8 steps) on one GPU |
| 2 | **Let the restorer's teeth through** (`FACE_RESTORE_PROTECT_MOUTH=0`, existing setting) | Teeth edges separate on the flagged frames, with either model | The code comment records why it was turned off: the restorer redrew a thin strip of small teeth as a few large ones. Teeth could also flicker between frames | None |
| 3 | Stop the tone match darkening the interior (exclude the mouth from the shift, or smooth the shift over time) | Small: 5–7 levels | Low | A few lines in `match_face_color` |
| 4 | Tint the black interior with the source's interior colour | Removes pure black, but the flat fill looks painted on stills (`before_after_f676.png`, third panel) | Looks artificial | **Not recommended in this form** |
| 5 | Tighter face crop (more pixels on the mouth) | No visible gain at 4.0 or 3.2 eye distances | Framing moves away from what the model was trained on | **Not recommended** |

Nothing found offline restores real detail inside the mouth; the Teacher only makes the black area smaller.

## Defect 2: skin texture and the chin highlight

### Evidence

Fine texture energy relative to the source (1.00 = same as source), 24.0–30.4 s, at frame scale:

| Region | Raw generator | Restorer output | Deployed result |
|---|---|---|---|
| Chin | 0.89 | 1.20 | 1.21 |
| Beside mouth, left | 0.92 | 1.31 | 1.32 |
| Beside mouth, right | 0.86 | 1.30 | 1.15 |
| Forehead, upper cheeks (not pasted) | – | – | 1.00 |

Across the whole clip the pasted regions carry 16–30% more fine texture and 8–25% more mid-scale shading contrast than the source; the unpasted upper face is identical to the source.

So the pasted skin is **not softer by measurement**. The generator's skin is slightly soft (0.86–0.92), then the restorer adds its own synthetic detail on top, overshooting the source. What the reviewer saw as "waxy" is, on the stills, real stubble and pores replaced by a different, more uniform texture with stronger shading. That reading of "waxy" is mine from stills; a viewer should confirm it.

Chin brightness (mean of a chin box that follows the head):

| | Frame-to-frame change (levels) |
|---|---|
| Source | 1.48 |
| Student raw generator | 3.58 |
| Deployed result | 3.53 |
| Teacher | 2.87 |

Whole clip: 2.87 in the render against 1.60 in the source, and the highlight is about 15% stronger (peak over median 53 against 46 levels). The per-frame tone match adds a brightness shift that wanders between −9 and +3 levels over the window (standard deviation 2.5), a smaller second contributor.

### Cause

- Texture: the restore step (`add_restored_detail`, tensors.py:245, strength 1.0) replaces everything finer than 1/8 of the crop with the restorer's detail, below the nose tip.
- Chin highlight: the generator. The chin is fully inside the pasted disc, so it is the generator's chin, and it moves and re-shades with a mouth that moves much more than the original. The tone match adds a little pumping.

### Options, ranked

| # | Option | Effect seen | Risk | Cost |
|---|---|---|---|---|
| 1 | **Source fine texture over the render** (paste-back change): below about 2 px the source's own skin is kept wherever the render's local picture agrees with the source and away from the lips | Fine texture returns to 0.88–1.00 of the source in chin and beside-mouth regions (from 1.15–1.40) | Texture may appear to stay still while the chin moves under it, or switch between source and restorer texture frame to frame. Only watching can tell | About 15 lines in `composite`; negligible time |
| 2 | Lower restore strength (`FACE_RESTORE_STRENGTH`, e.g. 0.5) | Not tested. Would move texture from 1.2–1.3 towards the generator's 0.9 | Softer skin, the look the restorer was added to fix | None |
| 3 | Teacher model | Chin flicker 2.87 against 3.53 | As above | As above |
| 4 | Smooth the tone match over time (same gain and offset across roughly half a second) | Removes the −9 to +3 level wander | Low; slower response to real lighting change | Small code change |

## Defect 3: mouth moves without the rest of the lower face

### Evidence

Optical flow with head motion removed, whole clip:

- The centre chin and the edge under the chin follow the new lower lip as closely as in the source (chin: slope 1.48, r 0.96 in the render; 1.56, r 0.92 in the source). The centre jaw is not the problem.
- Cheeks, nostrils and the left side of the jaw still move with the **original** speech: correlation with the source's own movement 0.92–0.96 (left cheek, both nostrils, left jaw side). Their correlation with the new mouth is 0.2–0.3.
- The new lower lip moves 56% more than the original (1.95 against 1.25, percent of eye distance per frame).
- Left and right differ: the right jaw side and right cheek partly follow the new mouth (0.47 and 0.76 correlation with the source), the left does not. The head is slightly turned, so the disc covers more of the right side.

The same measurement on the **raw generator output, before any paste-back** (24.0–30.4 s): left cheek 0.97, left jaw side 0.97, nostrils 0.76–0.82 correlated with the source's movement. The model itself leaves those regions as they are in the reference video. In that window the Student's lower lip moves 2.2 times as much as the source's; the Teacher's 1.6 times.

Paste extent, for reference: disc centred 1.3 eye distances below the eyes, radius 1.1, fully opaque to 0.83 (geometry.py:99, tensors.py:71). It covers the chin and under-chin; the outer cheeks and jaw angles of this face fall in the fade or outside. Above the nose tip only the render's coarse image is used.

### Cause

The model's behaviour: it re-draws lips, mouth and chin, and keeps cheeks, nostrils and side jaw from the reference. The mismatch is made obvious by the Student opening the mouth far wider than the original. The 10 December mouth-and-jaw paste is not the limiter.

### Options, ranked

| # | Option | Expected effect | Risk | Cost |
|---|---|---|---|---|
| 1 | **Teacher model** | Smaller, more natural openings (1.6 times the source's lip movement instead of 2.2), so less mismatch with the unchanged cheeks | As above | As above |
| 2 | Lower the audio guidance for the Teacher (`audio_cfg_scale=6.0`, hard-coded at engine.py:221) | Should reduce over-opening further. Not tested | Weaker lip sync | A parameter; needs a test render |
| 3 | Widen the paste to the whole lower face | None expected: the generator does not move those regions. The offline whole-crop paste changed nothing in the measured regions | Brings back the visible box edge that the 10 December change removed | **Not recommended** |
| 4 | A different lip-sync model that animates the whole lower face | Unknown | Licence, download, integration | Not proposed now; would need a separate, licence-checked search and approval before any download |

## Recommended order of fixes

1. **Teacher at 8 steps**, if the extra render time is acceptable (about 3.5 times the model time). It is the only change that improves all three findings, and needs no download. Decide first, because it changes what the other fixes are applied to.
2. **Source fine texture over the render** in the paste-back. Fixes the texture mismatch; independent of the model choice.
3. **Restorer teeth let through** (`FACE_RESTORE_PROTECT_MOUTH=0`), judged by watching, on top of 1. Previously rejected with the Student; the Teacher gives it better teeth to work from.
4. **Tone match**: keep it from darkening the mouth and smooth it over time. Small, low risk.
5. Not recommended: interior tint as built, tighter crop, wider mask.

Clips to watch before approving (each shows source, deployed, A = Student with fixes 2–3 and tint, B = Teacher 16 steps with the same): `compare_24s.mp4`, `compare_12s.mp4`; full frames in `full_deployed_*`, `full_A_*`, `full_B_*`. Both A and B include the flat interior tint, which I do not recommend; judge teeth, skin and movement from them, not the interior colour.

## What was not verified

- **I did not watch any clip.** Every statement about movement, flicker, or texture "swimming" comes from stills and numbers. Whether the Teacher looks more natural in motion, whether source texture swims on the chin, and whether restorer teeth flicker can only be judged by a person watching.
- My re-renders are not pixel-identical to the reviewed file: window boundaries differ and the driving audio was taken from the final video's soundtrack. The flagged frames at 26.76–27.44 s match the reviewed file closely; at 15.2 s (frame 380) my re-render has a different mouth shape.
- One speaker, one clip, a small face. On a close-up the balance between generator and restorer changes.
- Teacher: joins between render windows, speed with compilation on, and a full-length render were not tested. The 8-step comparison is four stills in one window.
- Lower restore strength and lower audio guidance are untested suggestions.
- The reviewer's 14.7–15.6 s range was reproduced on stills from the reviewed file; the stage-by-stage breakdown there is from my re-render.
- Label error: in `teacher_steps_t2676.png` the first column is the plain source, although its caption says "+ restorer teeth".

## Addendum, same day: full-length builds of fixes 1 and 2

The owner asked for fix 1 (Teacher, 8 steps) and then fix 2 (source fine texture) to be built for watching. Both were built in the private renderer copy only; the running renderer and the box's repo are unchanged. Fix 2 is an opt-in addition to `composite` (`TBDUB_SOURCE_TEXTURE=1`, default off); the patch is `artifacts/review/mouth-defects-dec11/scripts/source_texture.diff`.

Clips, all 48.7 s with the translated audio, in `artifacts/review/mouth-defects-dec11/full/`:

- `student_full.mp4`: as deployed (Student, 2 steps), re-rendered the same way as the others so the comparison is like for like.
- `teacher8_full.mp4`: fix 1.
- `teacher8_srctex_full.mp4`: fix 1 plus fix 2.
- `side_by_side_lower_face.mp4`: source, Student, Teacher 8, Teacher 8 with source texture, lower face enlarged 2 times.

The clip was rendered as three overlapping windows joined in pauses (frames 397 and 795, 15.9 s and 31.8 s) by a 12-frame cross-fade. **These are my simplified joins, not the production join logic**, so they say nothing about how production joins behave with the Teacher. On stills (`join_397.png`, `join_795.png`) and by frame-to-frame change they show no ghosting or jump.

Whole-clip numbers (source for reference):

| | Source | Student | Teacher 8 | Teacher 8 + source texture |
|---|---|---|---|---|
| Lower-lip movement (% of eye distance per frame) | 1.19 | 1.92 | 1.62 | 1.62 |
| Chin brightness, frame-to-frame change | 1.81 | 3.40 | 2.67 | 2.66 |
| Mouth picture change, worst 1% of frames | 13.2 | 22.8 | 16.0 | 16.0 |
| Near-black share of mouth area, mean | 1.61% | 3.70% | 3.11% | 3.11% |
| Near-black share, worst frame | 5.9% | 20.2% | 18.1% | 18.2% |
| Fine texture vs source: chin | 1.00 | 1.15 | 1.17 | 0.91 |
| Fine texture vs source: beside mouth, left / right | 1.00 | 1.21 / 1.26 | 1.30 / 1.31 | 0.98 / 1.03 |
| Chin fine-texture change frame to frame | 1.95 | 2.45 | 2.48 | 1.94 |

Reading:

- The Teacher moves the mouth less wildly and steadies the chin, as the short windows suggested. It is still above the source on both.
- **The Teacher does not fix the black interior over the whole clip.** The mean falls only from 3.7% to 3.1% and the worst frames are almost as black. The short windows flattered it.
- The Teacher's teeth are better on the flagged frames but not everywhere: around 15.7–15.9 s it also shows a single tooth block where the source has a row.
- Source texture brings the pasted skin to within about 10% of the source, and its frame-to-frame texture change matches the source's (1.94 against 1.95), so the measurement shows no added shimmer. Whether it swims on the moving chin still needs watching.
- Model time for the whole clip: Student 83 s, Teacher 8 steps 308–333 s (about 4 times).

Not done: restorer teeth (fix 3) and the tone-match change (fix 4) are not in these clips. Nobody has watched them yet.
