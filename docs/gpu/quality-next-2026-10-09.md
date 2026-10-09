# Quality implementation and trials

Branch: quality/oct9-enhancements. Production remains unchanged. Baseline is the
last user-approved output; visual trials keep its driving audio fixed.

## Todo

- [x] CUDA decoded-window and final-export diagnostics, including boundary frames.
- [x] Guard retakes with decoded sync, motion, texture and background evidence.
- [x] Opt-in exterior matte stabilization without mixing video images.
- [x] Opt-in generated motion context across same-speaker windows, with shot resets
      and content-addressed dependency caches.
- [x] Recheck stored bilingual clause anchors after final audio encoding.
- [x] Pinned LipForcing 14B adapter: full Wan VAE, CUDA preprocessing/compositing,
      exact exported frame counts and no source looping.
- [x] Six-case comparison runner and viewable outputs with calibration labels.
- [x] Local tests and negative controls; isolated GPU trials when VPN is reachable.
- [ ] User viewing approval and unseen-video validation before default promotion.

Metrics are advisory, with provisional thresholds. They do not certify lip
anatomy, identity or human realism. A faster or numerically better candidate does
not authorize visual regression. More inference steps did not establish a
consistent improvement in the previous TBDub Teacher comparison.

## Controls and cost

All new controls remain off by default. Example for an isolated Quality job:

```json
{"translation_profile":"quality","quality_enhancements":{
  "boundary_planning":true,"encoded_video_checks":true,
  "final_video_checks":true,"stabilize_matte":true,
  "motion_continuity":true,"retake_trials":1}}
```

Continuity carries five real previously rendered frames through the normal
motion conditioning path. It serializes a speaker's dependent windows; other
jobs can still use other GPU replicas. Shot changes, unknown identities and
insufficient history reset the carry. Caches include preceding output bytes,
source bytes, identity and quality controls. Complete-window retakes are bounded
to 0–3; missing or unreliable decoded metrics cannot select a replacement.
Nothing blends two video images to hide a transition.

Final review reconstructs source cores with the renderer's exact source seek,
25 FPS conversion and context trim. Native 59.94 FPS inputs cannot be compared
by raw frame index. The established final CFR endpoint can clone the terminal
source frame. LipForcing pads conditioning to its latent block grid but exports
only real source frames, with no looping and no exported padding.

Decoded SyncNet/RAFT, source-relative motion, source-segmented peri-oral skin/hair detail and distant-background
color checks are cues. Thresholds are provisional; they cannot certify beard
identity, lip anatomy or naturalness. Final audio is also rechecked against
persisted bilingual clause anchors. Existing accepted audio caches without
anchors remain unassessed rather than acquiring invented timing evidence.

## LipForcing trial

Source `fc864771eb347ca3ccaaef9c0b583ff6ccc9f184`; 14B Student checksum
`ea9f111f374a208a80b6604e2c698639f03ad666bb7cda72c727a93cd43e4307`.
Model repositories and every asset checksum are pinned by the downloader.
The adapter refuses partial checkpoint loads (pilot: 1137 tensors, zero missing
or unexpected). It uses the full Wan VAE, GPU three-landmark training alignment,
binary latent conditioning mask, inverse warp and broad head compositing.
Positive T5 prompt embeddings have a prompt/encoder/source/checksum sidecar.
Neural inference, resampling, image transforms, decoding and encoding stay on
CUDA. Host PCM file reads and startup checkpoint loading are explicit I/O.
The upstream CPU face preprocessing, tiny VAE and ping-pong padding are unused.

Build and run in the isolated trial namespace:

```sh
docker build -f services/lipsync-lipforcing/Dockerfile.gpu -t polyglot-quality/lipforcing:oct9 .
docker exec polyglot-quality-oct9-runner python /trial/experiments/translation_quality/comparison_suite.py prepare
# Run lipforcing_cuda.py with --cases /jobs/quality-next-oct9/suite/cases.json,
# --weights /models/lipforcing-oct9 and the checked-in conditioning mask.
docker exec polyglot-quality-oct9-runner python /trial/experiments/translation_quality/comparison_suite.py finalize
```

The six cases are excerpts from one two-person video. They are a regression
comparison, not proof of unseen-video performance. Production/default model and
accepted audio remain unchanged. Merge and model promotion await viewing approval
and additional-video validation.

## Verification and current limits

- Backend suite: 388 passed, one skipped, seven failures. All seven failures were
  reproduced on unchanged commit `229344d`: absent local Torch/scikit-learn,
  missing FFmpeg drawtext, and stale renderer/default/WAV test assumptions.
- Tensor and geometry suite: 28 passed. Includes native 59.94 FPS source/core
  reconstruction, cache byte invalidation, ordered motion dependencies, crop/matte
  protection, translated clause failures after encoding, diagnostic negative
  controls, exact latent grids and aligned inverse warps.
- CUDA separable dilation matched square pooling exactly for kernels 17/33/65/101.
  This optimization affects diagnostic masks only.
- A real bounded GPU retake ran seeds 42 and 1051; the alternative was rejected.
- Two-minute deliveries contain 3001 frames at 25 FPS. V4/V5/V6 have identical
  decoded 24 kHz mono PCM (`2bbc5f0edcabd076816eda9e48cb166da286263040ce77c602025d6f6b2fab65`).
- V5 continuity increased motion flags from 32 to 39. The newer segmented texture
  proxy produces additional advisory flags and has incomplete coverage in four
  full-video windows; these do not establish perceptual improvement.
- V6 fixed seed 42 differs from two previously selected V4 seeds. It is not a
  strict isolated matte ablation. `--freeze-seeds-from` replays the previous
  per-window selected seeds, with resolved seeds included in cache identities.
- CUDA encoded negative controls detected all six tinted frames and the release
  of a held face. The natural-image blur control did not trip the texture flag;
  source texture strength and threshold coverage need further calibration.
  Complete-window selection also compares continuous texture ratios, but neither
  screening nor ratios certify facial hair preservation.

Six LipForcing excerpts took 82–89 seconds each for 15–16 seconds of video
(excluding model initialization; shared demo load, no matched speed claim).
Intro sync was reliable at zero frames. Five other fixed-wide-crop sync estimates
were unreliable for the existing model as well, so they cannot establish either
model's turn quality. LipForcing had extra advisory flags in some excerpts and
has not cleared the visual floor. Keep it experimental. The 127-frame GPU pilot
used 43.3 GB peak Torch reserved memory and completed in 32.36 seconds.

All five encoded variants per excerpt have matching decoded audio. Existing
masters are played directly in the local review page; lossless excerpt files
remain diagnostic evidence (their High 4:4:4 profile has limited player support).
No additional lip generation is used for review playback. Browser automation
could not load the local HTML because its URL policy blocks file URLs; JavaScript
syntax, media streams, file paths and comparison manifests were checked locally.

Local review artifacts are under `outputs/quality-next-oct9` in the Codex task
workspace. The last unchecked todo is a promotion gate: viewing approval and
unseen-video validation are required before changing production defaults.

### Frozen-seed result

`visual-v7-frozen-matte` completed in 320.93 seconds, including delivery checks
under shared demo load. All 18 core raw-generation hashes match V4; lip alpha
remains 1.0 in every core. The 3001-frame final encode has zero speech content,
timing or audio screening failures, the unchanged decoded PCM hash above, and
182 advisory timestamps versus V4's 186 with the same newer diagnostics.
That small proxy difference does not establish a perceptual improvement.
Final SHA: `aa89a4be5afd98552b1fa9d13de5bd5eed2a198bb6da28d7eeb0a785096301c2`.
The native full-resolution file is `outputs/quality-next-oct9/frozen-matte.mp4`.
The comparison page links it separately from the unfrozen seed-42 experiment.
Production remains untouched and the branch remains unmerged.

Local FFmpeg also confirms exact decoded PCM parity between the user-approved
master, V4 and the frozen-seed result:
`05a070cf86c395a91164582ddd0af205fcf951458197bfb589a7839078a47428`.
The local and GPU-host FFmpeg decoders produce different PCM hashes; comparisons
above use the same decoder on each host.
