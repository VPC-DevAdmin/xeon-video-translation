# TAVR reference-video comparison

Isolated experiment on `feature/tavr-reference-comparison-oct12`. No production
renderer, voice model or assistant setting is changed.

Use the checksum-verified original two-minute recording as a separate reference
for each presenter. Seamus uses 3.84–21.24 s; Chris uses 39.76–54.40 s. Crop each
person individually, preserving the original appearance; no face restoration,
beautification, generated reference images or identity training is applied.

Driving speech reuses the previous LongCat experiment's 24 kHz, 24-bit PCM MOSS
voice takes. Seamus's two questions are separated by 0.60 s in a 10 s clip;
Chris's explanation is placed in a 12 s clip. Speech bytes are copied exactly,
with only zero padding. There is no stretching, truncation or resynthesis.

## Runtime

Upstream TAVR revision: `df49fa22ee4bb476f65bd193b31155466842e5ab`.
Model revisions and upstream file digests: `model-download-lock.json`.
Companion Wan VAE and umT5 weights reuse the existing local Wan model assets.
The model remains BF16, with the upstream 24-step UniPC schedule, reference
routing and guidance. Keep diffusers at 0.33.1: later schedulers can change output.

`blackwell.py` supplies the narrowly scoped FA3 interface used by TAVR through
PyTorch 2.7.1/CUDA 12.8 flash SDPA. It forces the flash backend and CUDA tensors,
and rejects unsupported options. Its probe compares the actual upstream
video-reference routing and batched attention against CUDA mathematical SDPA.
This verifies numerical behavior, not bit-identical renders or visual quality.

Model inference (DiT, VAE, text, audio, person detector and pose) runs on GPU.
Upstream media preparation, tokenization, loudness preprocessing and MP4 output
use host utilities for this fidelity experiment. Runtime validates the pose CUDA
provider. This is not yet an optimized production engine.

Use `prepare.py` with source MP4, existing voice directory and clean source
still. Mount the upstream checkout and run `run.py` for each sample on one GPU.
Retain raw output, logs, model hashes and dependency versions. Human review of
identity, teeth, lip color, facial detail and restrained motion is the approval
bar; synchronization metrics alone cannot approve the result.

TAVR code/model license is Apache-2.0. Its YOLO detector has separate AGPL-3.0
terms, which must be addressed before production distribution.

## Lab replay layout

The scripts use `/home/user/tavr-reference-oct12` on the host, mounted at
`/evaluation`, and a separate `xeon-video-translation_tavr-oct12-models` volume at
`/tavr-models`. Existing shared models are mounted read-only at `/models`.
Clone the pinned source at `/evaluation/source`; copy this experiment to
`/evaluation/experiment`. Download the exact wheel versions in `runtime-lock.json`
into `wheelhouse` and verify their hashes before building the Dockerfile.

`download.py` downloads and verifies every pinned new model file. An optional
`/evaluation/network-hosts.json` supplies DNS address overrides for this lab's
network; it preserves HTTPS hostnames and certificate checks. `link_models.py`
links the shared Wan components and copies the sealed YOLO detector.
`preflight.py` verifies CUDA pose detection and exact speech-byte preservation.
`start_render.sh` starts the two isolated jobs on the user-released GPUs 0 and 7,
waiting for the checksum manifest before loading the model. Check GPU occupancy
before replay; those GPU assignments are not a standing reservation.

## Upstream short-audio correction

The released loudness preprocessor measures chunks as short as 100 ms with a
400 ms loudness-meter block. A 10-second driving file plus its conditioning tail
reproduces a `ValueError`. `short_audio.py` retains the upstream processing and
uses a shorter measurement block only for the final sub-400 ms window. Regular
windows produce byte-identical arrays; silence remains exactly zero; speech
length is unchanged. This affects conditioning only, never playback audio.
`test_short_audio.py` covers the crash and both preservation cases. Chris's
12-second clip uses only valid windows and does not need this correction.

## Completed comparison, October 12

Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/tavr-reference-oct12/review.html`.
Seamus: 10 s / 250 frames. Chris: 12 s / 300 frames. Both are native 480×896,
25 fps. The per-GPU runtime including initialization/preprocessing was about
52 minutes, with approximately 61.9 GiB peak PyTorch allocation. Jobs ran in
parallel and released GPUs 0 and 7 when they exited successfully.

Full decode, exact frame count and 25 fps timestamp cadence passed for both
files. Publication copies the generated H.264 packets unchanged and muxes the
existing speech into AAC at 192 kbit/s. Measured decoded AAC SNR is 47.48 dB for
Seamus and 46.65 dB for Chris relative to the driving PCM, without clipping.
Three short-audio regression tests and the CUDA attention/pose probes passed.
Details and file checksums are in `results-2026-10-12.json`.

Initial frame inspection is mixed: Chris's expressions look more restrained,
but Seamus retains conspicuous skin softness and synthetic-looking teeth.
Framing becomes tighter and clothing/accessory details change. This remains an
unapproved comparison experiment; a completed render is not a quality pass.
