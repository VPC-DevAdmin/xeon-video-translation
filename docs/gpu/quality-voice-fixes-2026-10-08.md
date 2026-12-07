# Introduction and head-turn review — 8 October 2026

## Findings

The previous Spanish introduction was `Chris Branch, VectorPath`, while the source says “And I’m Chris Branch with VectorPath.” The translation had lost the self introduction and affiliation. MOSS was then asked to occupy the complete 1.78-second English interval with just the retained names. Its published speech lasted 1.84 seconds. A fixed-seed natural-pace name-only take lasted 1.393 seconds and passed the exact-content ASR check. Another natural take lasted 2.167 seconds and remained ASR ambiguous; removing duration control alone does not guarantee good pacing.

The corrected introduction is `Y soy Chris Branch, de VectorPath.` The revised pipeline’s selected speech lasts 1.811 seconds at its native sample rate, with no audio time stretching. Its ASR result remains ambiguous, so listening acceptance is still needed.

The preceding render ends at 103.52 seconds; its crop is 674 pixels square. The old 1.68-second tail restarts TBDub with a 378-pixel crop. Around 104.24 seconds the source itself turns quickly. The old final video has regular 40 ms frame timestamps and no FFmpeg decoder errors across all 3,001 frames. The reported visual jump is not evidence of missing encoded frames. Rendering at 25 FPS also samples fewer positions than the native 59.94 FPS source.

## Changes

- Short retained phrases and short unchanged phrases can use MOSS’s natural pace, without a duration penalty that encourages elongation to fill a longer source sentence. Other sentences retain native duration control. Original speech onset and safe timeline placement remain unchanged.
- The translation prompt explicitly preserves complete self introductions and company affiliation. The revised clip restores the missing wording through the immutable revision API.
- The audit records the requested native duration separately from postprocessing speed.
- TBDub final windows shorter than its 72-frame motion stride join the preceding window when the complete input, including context, fits the 450-frame limit. This removes the unnecessary 103.52-second crop reset and the short tail at 118.84 seconds. Speaker boundaries remain separate.
- Cache policy changes only for speech that receives the new natural-phrase treatment; a wording edit independently invalidates its span. Unchanged valid cache entries remain eligible for reuse.

## GPU trials and inspection

Compared the old tail, one continuous 95.52–105.20-second core with preceding context, and three shorter warm-up trials using seeds 42–44. The continuous trial retains the 674-pixel crop and upstream latent motion carry. Its measured mouth motion mean changes from 5.723 to 5.662 RGB levels; this small pixel metric is not perceptual proof of improvement. The source-relative fast head movement remains. No pixel crossfades, duplicated generated frames, or frozen-face substitutions were introduced.

OpenCV random seeking near the ends of these short clips returned incorrect frames during initial inspection. Those contact sheets are discarded as evidence. Final comparisons use sequential FFmpeg-decoded frames; the reliable contact sheets are `decoded-target.jpg` and `decoded-jump.jpg` in the local review folder.

115 targeted local regression tests pass, covering duration control, speaker references, timing, safe fit, window frame limits, source onsets, cache reuse, translation, and revision handling. `git diff --check` passes. No neural model, CPU fallback, or GPU assignment changed. Only the idle backend was restarted for deployment; the other services stayed running.

## Acceptance and remaining work

The revised two-minute GPU render is job `2d748c2e3e1e4e2aa443e18e11568b84`, based on `01d6e461041648ebbd14bd0dc39b1d42`. Final delivery metrics will be saved with the review artifacts. The crop reset is removed; this is not a claim that every model-generated mouth movement or fast source turn is now artifact-free. Inspect the introduction and 103.2–105.3-second interval with audio. Longer-term improvements remain GPU motion alignment, source-pose preservation, context owned by each job across ordinary windows, and evaluated motion interpolation for native-frame-rate output.

## Final delivery validation

The full GPU revision completed: TTS 83.75 s, streaming lipsync stage 363.269 s, mux 6.740 s. The local copy matches the remote SHA-256 `2965edddec88784cf1263522a94651137702894574f0c9ca570750fa8f955da2`. It contains 3,001 video frames at 25 FPS, 120.040 s of video and 120.003 s of audio. All consecutive frame intervals are 40 ms, with no FFmpeg decoder warnings. There are no full-scale clipped samples. All 19 speech lines use 1.0 postprocessing speed; no unintended finish exceeds 0.5 s. Nine lines remain ASR-ambiguous, including the introduction. The final plan has 17 render windows instead of 19. The window covering 95.52–105.20 seconds has one consistent 674-pixel crop. Final sequential-frame comparisons are `final-target.jpg` and `final-turn.jpg`.

The local review folder is `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/quality-voice-fixes-oct8/`; its primary file is `revised-two-minute.mp4`. The original review still uses `outputs/quality-voice-oct8/moss-two-minute.mp4`.

## Follow-up: systemic frame-order correction

The earlier source-motion explanation was incomplete. A sequential FFmpeg comparison of the exported body regions found future-image substitutions that retained normal encoded timestamps. Frame 2762 at 110.48 seconds uses image 137 instead of 132 inside its 139-frame input window: five frames ahead, followed by a return to normal order. The source cut itself has the correct images. The substitution is reproduced in PyNvVideoCodec 2.2.3 SimpleDecoder four-frame reads, including with explicit stream synchronization. One-frame reads and ThreadedDecoder agree pixel-for-pixel on this input.

Both TBDub passes now use bounded sequential ThreadedDecoder reads and copy into owned CUDA batches before releasing decoder surfaces. A stream synchronization protects the copy, including context-only batches. Presentation timestamps are checked across batch boundaries. The bad SimpleDecoder image retained a plausible timestamp, so timestamp checks alone are insufficient; `scripts/check_tbdub_decode.py` also checks CUDA image parity against one-frame reads. It passes for all pixels in the 139-frame hand window and 49-frame introduction. Decode and compositing remain GPU based.

Renderer policy and backend cache revision are `tbdub-student-gpu-v3`. All 17 windows in the full clip were regenerated. A source-relative scan of all 3,001 exported frames, masking generated face crops, finds four suspicious body substitutions in the previous output at 39.20, 105.04, 110.48 and 119.80 seconds; the corrected output has none under the same check. This verifies picture order in untouched areas, not generated-face realism or every perceptual motion artifact.

A lipsync-only revision now schedules the shared streaming runner and retains the parent's completed speech when its TTS checkpoint is valid and upstream speech inputs are unchanged. Reused span checksums, text and source timing are verified; missing or changed reviewed speech fails rather than silently generating another voice. Explicit changes to TTS, wording or upstream inputs disable this reuse. This avoids changing a reviewed voice while testing a video fix.

Corrected job: `9ca3fc427d414748be12ccebd497d9bf`, parent `2d748c2e3e1e4e2aa443e18e11568b84`. All ten span WAVs and the full assembled PCM audio are byte-identical to the parent. Streaming stage: 344.123 seconds; reused speech processing: 0.010 seconds; mux: 6.818 seconds. Export: 3,001 frames, 25 FPS, 120.040 seconds video, 120.003 seconds audio, no decoder warnings. SHA-256: `a3b2141d9df87824ab6d204becd5439c2e790c0f13f83ea292eba4f9a156bb6e`. The local regression suite passes 126 tests, including revision dependency handling, reviewed-audio preservation, and frame-order guards.

The introduction remains an open perceptual issue. The central SyncNet scan peaks at zero offset; individual mouth shapes and opening articulation can still look unnatural. The first window scores weakly, although the real source also has an ambiguous opening window, so this metric does not establish an exact initial delay. A 30-step Teacher render, alternate seeds, longer context, silent lead-ins and conditioning-offset trials did not establish a consistent improvement. Those experiments remain outside the main rendering path. Next validation should compare specific phonetic closures and name pronunciation with human listening and frame inspection before adopting another opening strategy.

Review and evidence: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/intro-motion-review-oct8/review.html`; delivered video: `corrected-two-minute.mp4`. Existing reviews remain available for comparison.


## Introduction: mouth reopening after the company name

Frame review identified a speaker handoff at 3.76 seconds. Chris's generated
mouth had closed, but the outgoing face reverted to the original English
articulation while Seamus's face began rendering. The source mouth reopened at
3.76–3.80 seconds even though Chris's translated speech had already finished.

TBDub streaming now renders a separate 0.36-second settling tail for each
outgoing face. It layers that face into the following speaker's frames or a
passthrough gap with CUDA tensors, sequential NVDEC and NVENC. The existing
speech core remains unchanged. The patch copies an already composited face;
it does not crossfade two mouth shapes. The incoming presenter, head/body
frame order and audio timeline remain intact. Overlapping face crops fail
explicitly. A later turn by the same face limits the tail, as does the
450-frame render limit. The configurable default is `TBDUB_SETTLE_SECONDS=.36`;
zero disables it. Audio fitting and spoken timing are unchanged.

Tail artifacts have content hashes and independent caches. Incoming render
fingerprints include the tail's hash and global interval. Render-only revisions
continue to reuse reviewed speech. Tail generation adds another inference pass
for the last window of each speech span; layering currently adds an NVENC pass
to each affected incoming core. This costs time and an additional encode.
Moving the same patch into the main renderer's final encode is the next speed
and compression-quality improvement. Do not describe this change as free.

A GPU nine-frame patch test preserved the source timeline and closed the
outgoing mouth at all frames from 3.76 through 4.08 seconds. Backend regression
coverage includes global-time offsets, protecting the incoming face,
core/tail separation, valid cache reuse and corrupt-cache invalidation. Tensor
parity coverage checks exact preservation outside the outgoing face and avoids
blending at the patch edge. The relevant local suite passed 128 tests plus 19
renderer/tensor tests.

The company name was supplied as `VectorPath`. Two exploratory MOSS retakes
using `Vector Path` changed the pronunciation and lip shapes, but ASR results
alone do not establish perceptual improvement. They are research candidates,
not a promoted voice replacement. A separate experiment retains the actual
source recording and source mouth frames for the untranslated company name,
with the Spanish prefix synthesized normally. That approach removes the
need to regenerate the name's pronunciation or phonetic mouth shapes. It
requires review of the prefix-to-source handoff before generalizing it into
an automatic phrase-preservation feature.


Completed settling render: `349ce50ea48f4b86bb1a505cf5a8b97d`, parent
`9ca3fc427d414748be12ccebd497d9bf`. Its full decoded PCM is unchanged from the
parent. All 3,001 output frames passed sequential torso comparison against
the previous corrected render without a substituted body frame; encoded PTS
remain uniformly 40 ms apart. Final SHA-256:
`088acd2b3285e11ce22f57196b0c6747199caae71155559e30f93fe99a2c6ad2`.
The six deployed runtime files match their local SHA-256 hashes.

Focused company-name review: `outputs/vector-path-review-oct8/revised-introduction.mp4`
in the Codex output workspace. This seven-second clip retains the Spanish
prefix, uses the original company-name audio at 3.20–3.80 seconds and original
mouth frames at 3.20–4.12 seconds, with eight-millisecond audio boundary fades
and matched gain. Seamus's translated audio from 3.84 seconds onward remains
intact. Frame inspection found a closed-mouth handoff into the source name at
3.20 seconds, and the original closing motion afterward. This source-name
trial is separate from the full production render's unchanged TTS audio.


### Source-name trial withdrawn after playback review

The user heard the spliced introduction as “Chris de, with Vector Path.”
The source-word trial above is rejected. Short Whisper word timestamps were
not precise enough for the prefix/source-name audio cuts, and recognition
of the resulting clip did not establish that the splice sounded correct.
Do not promote that trial or automate source-name preservation from those
boundaries. The earlier passage describes an experiment, not an accepted
result. The speaker-settling engine correction remains independent of it.

The replacement uses one continuous MOSS utterance: “Soy Chris Branch de
Vector Path.” It uses the same single-speaker reference, Spanish language,
neutral style, 1.78-second native duration target and seed 19. No original
English words or word-level audio fragments are inserted. Its entire waveform
is placed at 1.92 seconds without stretching or internal cuts. The following
speaker's PCM from 3.84 seconds onward is preserved exactly. Both the short
preview and full export use a new lip render driven by this waveform. The
spoken core is rendered on its original 49-frame window; the outgoing face
settles on the separately rendered continuation. Raw-take and mixed-preview
transcription are diagnostic evidence only; they are not a substitute for
playback review.
