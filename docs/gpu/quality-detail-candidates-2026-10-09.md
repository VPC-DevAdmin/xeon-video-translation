# Next quality branch: detail and candidate trials

Branch: `quality/oct9-detail-candidates`, based on `quality/oct9-enhancements`.
The accepted two-minute video and serving defaults remain the comparison floor.
Implementation is opt-in. GPU 2 stays reserved. No services were restarted and
no new model was substituted into production during local implementation.

## Implementation checklist

- [x] CUDA diagnostic endpoint separating resize and VAE reconstruction loss,
  with labeled source/resize/reconstruction previews and missing-data handling.
- [x] Same-time source texture preservation outside protected mouth/lower-face
  regions, guarded alignment, bounded residuals and a frozen baseline color fit.
- [x] Isolated pinned IndexTTS2.5 service, GPU reference frontend, emotion and
  native duration controls, offline asset validation and no CPU neural fallback.
- [x] Pinned LTX Dub-It trial launcher, single-speaker/frame-grid guards,
  exact output checks, explicit GPU assignment and separate joint-AV reporting.
- [x] Parallel bounded candidate runner; fixed visual audio, immutable input
  hashes, per-GPU serialization, explicit UUID inventory and reserved-GPU guard.
- [x] Blinded video/audio review, separate private label key, matched human
  ratings, recognition evidence, failure visibility and no automatic promotion.
- [x] Update model catalog to reflect the completed LipForcing trial and actual
  availability of IndexTTS, LTX Dub-It and ComplexSync.
- [x] Local algorithm, API, media mux/review, and affected backend regression tests.

## GPU acceptance remaining

- [ ] Build IndexTTS trial image on XE7740; record image ID and runtime freeze.
- [ ] Download/seal Index model assets, load every neural component on CUDA,
  and verify reference frontend parity on CUDA against the stored fixtures.
- [ ] Compare Spanish content, speaker identity, prosody, duration and clarity
  against MOSS using the same speaker references and exact scripts.
- [ ] Run resize/VAE ablations and fixed-audio visual trials on the difficult
  passages, then fresh decoded-video and full benchmark comparisons.
- [x] Obtain LTX provider access, verify adapter/base asset provenance and execute
  the bounded joint-AV trial.
- [ ] Audit/port upstream LTX media I/O before considering production.
- [ ] Blinded paired review on several unseen clips; promote only after quality
  is at least the accepted floor. Keep timings/VRAM measured, not inferred.

ComplexSync integration is blocked on its unreleased inference code and weights.
LTX gated assets were provisioned and verified on October 10; its inference and
visual acceptance remain separate from that access check. ComplexSync is not
marked working.
No new quality gain is claimed from local unit tests.

## Local evidence

189 targeted checks passed: 49 tensor/diagnostic checks, 11 candidate-suite checks,
8 renderer API checks, 13 Index service checks, 21 MOSS checks and 87 affected backend
checks. The synthetic media integration test exercises real FFmpeg muxing and
frame-count checks with mocked GPU responses. Python compilation, Compose
configuration and Git whitespace checks also pass.

The Index reference frontend uses fixtures generated from Transformers 4.52.1.
Noise features differ by at most 0.000013 normalized units, silence by less than
0.000001. A stationary pure tone amplifies reduction-order differences during
variance normalization; its maximum difference is 0.004956. These are CPU tensor
comparisons; CUDA parity and audible quality are still acceptance work.

The upstream CUDA source patch was applied successfully to exact Index revision
`d9e41aac89fd00b3d71497fddb287b7f24613712`; original file SHA256 is
`b69330053ed603530458bb181029b3abb4c83dc57c811e70837c04141293b56a`.
The adaptation removes reference CPU resampling/FFT and intermediate CPU waveform
assembly. Text normalization/tokenization and file delivery remain CPU operations.

The media integration test uses synthetic frames and mocked GPU responses to
exercise frame-count verification, audio muxing, hashes and blinded review.
It does not test model inference. Compose configuration and Python syntax validate.

See [trial commands and protocol](../../experiments/detail_candidates/README.md).
The existing [full-video benchmark](video-benchmark-2026-10-09.md) remains the
reference for measured quality, with its stated limitations.

## October 10: LTX provisioning and isolation

After the user accepted Dub-It and Gemma access, the XE7740 credential successfully
retrieved 24 pinned files totaling 74.03 GB. Every LFS file matched the provider's
SHA256 and every ordinary file matched its Git blob digest. Assets, immutable
reference excerpts, source checkout and runtime evidence are isolated under
`/data3/xeon-video-detail-trials-20261010`; production model defaults remain unchanged.

The standalone runtime build and CLI/import checks pass with CUDA GPUs hidden.
Its first launcher startup revealed a missing Git provenance utility; that was
added to the isolated image and the failure log retained. A separate GPU check
found physical GPU 7 appears as runtime GPU 0 when only its UUID is exposed.
The launcher now requires a fresh host inventory, verifies the physical UUID
assignment including reserved GPU 2, then resolves the container-visible UUID.
All 17 candidate-suite checks pass, including remapping, stale/future inventory,
duplicate/missing devices and attempts to disguise the reserved GPU's UUID.

The first inference comparison uses 121 real frames (4.84 seconds) of Seamus's
opening explanation, one visible speaker, original English audio, and the accepted
Spanish sentence. It completed on GPU 7 with 121 frames at 25 fps and 640 × 640.
Independent CUDA recognition exactly matches the requested Spanish; clipping and
click threshold fractions are zero. This does not certify absence of audible
artifacts or correct phonetic lip sync. The cold container took 133.326 seconds
including checksum checks and model loading. Two denoising stages took roughly
6 and 8 seconds according to progress logs. These are not production throughput.

Seven sampled frames suggest promising facial-hair and mouth detail, with changed
blinks and eye expression visible. Human motion/voice/lip review and unseen clips
remain acceptance gates. Upstream media I/O still needs its CUDA port/audit.
The accepted quality floor is unassessed for this model; no defaults were promoted.
The trial containers exited and were removed after evidence capture. GPU 7 returned
to its pre-existing QC load, and reserved GPU 2 was excluded throughout.

Trial output SHA256:
`55a1849cedf9b11c7bb5f3e7dc711feb5137035e41f72bdbb42eba942090a773`.
Local review files: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/ltx-provision-oct10/`.

## October 10: fixed-audio LTX experiment

The user rejected joint Dub-It's voice change. Preserve Seamus/Chris voice
identity over a native Spanish accent. The new opt-in adapter clamps the accepted
audio latent in both denoising stages while retaining the Dub-It video reference.
The upstream checkout and serving defaults stay unchanged. This is an experimental
conditioning combination rather than an official fixed-audio Dub-It feature.

Two 121-frame, 25 fps, 640px trials completed on GPU 7: original English audio
reference (Trial A) and accepted Spanish audio reference (Trial B). Each stage's
audio latent matched a pre-stage clone exactly; final decoded PCM and sample count
matched the accepted 24-bit ALAC reference exactly. The audio decoder was bypassed.
Mono was duplicated on CUDA only for model conditioning and upstream intermediate
export. Delivery copied the original mono audio stream. These fixes resolved the
encoder and exporter stereo requirements encountered in the first two attempts.

Fresh matched-excerpt benchmark, source timeline 3.84–8.68 seconds:

| Measure | Accepted V8 | Joint Dub-It | A: original reference | B: Spanish reference |
| --- | ---: | ---: | ---: | ---: |
| Mouth quality mean ↑ | 19.0552 | 22.4984 | 21.8677 | 21.7980 |
| Mouth quality p05 ↑ | 16.6122 | 16.2215 | 16.7273 | 16.2795 |
| Mouth quality minimum ↑ | 16.1939 | 15.3925 | 15.7376 | 15.7845 |
| Face quality mean ↑ | 0.3349 | 0.3291 | 0.3286 | 0.3307 |
| SyncNet offset estimate | 0 ms | -80 ms | -120 ms | -120 ms |
| SyncNet confidence | 7.2006 | 3.0900 | 3.0785 | 3.0439 |

All image metrics assessed 121/121 frames. Original/V7/V8/joint measurements
reproduced the earlier matched benchmark exactly; weights and formulas stayed
frozen. Scores predict image quality, not realism percentages. SyncNet thresholds
remain provisional. The two-minute aggregate and short crop results are separate.
The accepted ALAC reference had already been prepared from V8; this experiment
preserves that reference exactly, including its earlier 24-bit preparation.

The voice-preservation objective passed, but the visual/alignment quality floor
has not passed. A has a stronger mouth fifth percentile than B; both retain weaker
minimum mouth frames and lower average face quality than V8. Keep V8 accepted.
Next investigate a bounded conditioning-time sweep, with unchanged delivery audio
and source timeline, complete-sentence boundary checks and new difficult passages.
Do not apply a global audio shift based solely on the estimated SyncNet offset.

Successful cold containers took 132.65 seconds (A) and 131.82 seconds (B), including
74 GB model checksum verification and loading. The six-way benchmark took 76.83
seconds. These are not warm production throughput measurements. 19 targeted
checks passed, including real FFmpeg ALAC stream-copy/PCM verification, frozen
input guards and reserved-GPU mapping regressions. Actual GPU runs verified both
audio freeze stages. Review copies retain the identical H.264 video bitstream and
compress only audio to AAC for browser playback.

The temporary containers were removed after evidence capture. GPU 7 returned to
its existing QC workload. GPU 2 was excluded from every trial allocation and remains
reserved for the user's other workload. No model was promoted or branch merged.

GPU-tested adapter SHA256:
`a74ca5c61a3d0dbd8e6bb547011e65a27d18838a97c610b8b1edbd3caddd3b65`.
PCM SHA256 in both lossless-audio exports:
`4b60c7d127938396a06635a4160f8682359b30a973006772debdd7760d59fe12`.
Local review and raw evidence:
`/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/ltx-fixed-audio-oct10/`.


## October 10: fixed-audio alignment and consistency

Five opt-in renders used a 137-frame real source/context window, exporting the
same 121-frame core with identical accepted Spanish audio. Delaying only the
conditioning waveform by three frames reduced the provisional SyncNet offset
from -120 ms to zero. Both halves estimate -40/+40 ms, reproduced with seeds 42
and 1051 and with either source or target audio reference. The opposite shift
worsens the offset to -240 ms. Real context avoids truncating core phonemes;
CUDA slicing preserves the contiguous source timeline before the first encode.

Seed 1051 is the balanced candidate for human review: mouth mean 21.9649 vs
21.8677 previously, mouth minimum 15.8623 vs 15.7376, and face minimum 0.2614 vs
0.2514. Mouth fifth percentile declines slightly (16.6292 vs 16.7273), and face
fifth percentile declines (0.2711 vs 0.2822). Consistency is mixed. The original
seed has stronger mouth scores but a worse minimum face score. A Spanish audio
reference gives no timing benefit and worsens the minimum mouth frame.

All three corrected candidates still have weaker audiovisual evidence than V8:
confidence approximately 3.5 vs 7.2, and residual half-window offsets where V8
measures zero. This is a promising timing correction, not production acceptance.
Do not use three frames as a universal setting. Check longer unseen passages,
turns, consonants, pauses and speaker handoffs before merging or changing defaults.

Both denoising stages preserve each conditioning latent exactly. All five masters
copy the same delivery PCM and sample count, and all review copies preserve video
bitstreams. No final audio shift, motion retiming, repeated frames or TTS rerender.
The final frozen eight-version benchmark assessed all 121 image frames, completed
in 106.86 seconds, and reproduced the prior six variant results exactly. Twenty-two
local tests pass. Seven completed experiment containers were removed after logs
and inspect records were saved. GPU 7 returned to its prior QC allocation; GPU 2
remains reserved. Serving defaults and the accepted export are unchanged.

[Measured branch evidence](../../experiments/detail_candidates/evidence/ltx-alignment-oct10.json).
Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/ltx-alignment-oct10/review.html`.
