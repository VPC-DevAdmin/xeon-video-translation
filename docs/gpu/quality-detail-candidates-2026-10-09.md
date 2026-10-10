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
- [ ] Obtain LTX provider access, verify adapter/base asset provenance, execute
  joint-AV trials and audit/port upstream media I/O before considering production.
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
