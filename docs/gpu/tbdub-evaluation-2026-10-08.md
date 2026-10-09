# Replacing the unstable translation mouth renderer

The current LatentSync output is not qualified for production. More sampling steps and narrower masks have not established consistent, natural lips. On 8 October we installed both released TBDub variants and completed four CUDA trials on the actual two-presenter Spanish dubbing fixture. The new models remain isolated from application serving.

## Why the current output changes appearance

- The pose/occlusion gate copies the original frame at alpha zero and uses generated lips at alpha one. The binary switch avoids dissolving two mouths, but changes their appearance abruptly. The right-presenter challenge uses the original mouth on 137 of 200 frames.
- The mouth composite depends on separate source and generated lip segmentations. Missing or changing support can clip the generated articulation. Temporal mask support is computed in restore batches, so it cannot guarantee continuity across every batch boundary.
- LatentSync generates short chunks. Our preservation masks and closed-mouth reference policy do not turn those chunks into one coherent performance. Tighter masks preserve beard pixels but can limit the visible jaw motion that accompanies speech.

These mechanisms are identified in the code. We have not assigned every observed bad frame to a single mechanism. A model comparison must judge continuous motion and the Spanish articulation, not just mask counts or still-frame sharpness.

## Current released alternatives

| Candidate | What changes | Decision |
|---|---|---|
| [TBDub, September 2026](https://github.com/TaoLiveAIGC/TBDub) | Mask-free temporal video editing; released 30-step Teacher and two-step Student. Authors show turns/occlusions. | First candidate installed and tested on our hardware and footage. |
| [LipForcing, July 2026 release](https://github.com/cvlab-kaist/LipForcing) | Causal two-step diffusion with motion continuity. Released 14B student. | Next independent comparison if TBDub fails motion review. The advertised 31 FPS belongs to a 1.3B model whose weights are still listed as coming soon. |
| [LTX Dub-It beta](https://docs.ltx.io/open-source-model/feature-guides/audio/dub-it-beta) | Joint video and replacement speech generation from dialogue and source voice. Spanish is a validated language. | Useful separate experiment for conversational speech; it changes the audio, so it cannot be substituted into an exact-WAV renderer comparison. Beta currently targets LTX-2.3, not 2.5. |
| [X-Dub](https://github.com/KlingAIResearch/X-Dub) | Mask-free video editing on a single-person input. | Parent architecture of TBDub; retain as control if needed. |
| [EfficientSync, August 2026](https://alunaticat.github.io/EfficientSync/index.html) | Transfers genuine reference textures instead of recreating the mouth. | Promising research for this failure, but no downloadable checkpoint was linked on the official demo page we checked. |
| [OmniSync](https://ziqiaopeng.github.io/OmniSync/) | Direct temporal editing without mouth masks. | Official page links research, benchmark and hosted Kling functionality; no public inference checkpoint linked there. |

There is no defensible universal winner across different published datasets and protocols. TBDub is the strongest first candidate here because it is released, directly accepts our fitted speech, targets the observed pose problem, and now executes on SM120. Its [model card](https://huggingface.co/TaoLiveAIGC/TBDub) warns that its numerical evaluation is mainly self-driven reconstruction; cross-language dubbing still requires direct review.

## What was implemented

- Pinned downloader, including the shared Wan VAE and HuBERT. Both complete BF16 DiT files match the checksums in the published manifest.
- CUDA-only comparison adapter with explicit single-speaker square ROIs, strict 25 FPS/duration checks, bounded windows, source/model/adapter hashes, exact frame-count validation and before/after device audits.
- NVDEC through PyNvVideoCodec 2.2.3, CUDA crop/resize, GPU-resident DiT/VAE/HuBERT, PyTorch CUDA SDPA, NVENC output. Optional CPU offload and MediaPipe neural preprocessing are disabled.
- A CUDA full-scene preview compositor with a fixed 24-pixel outer border. It does not segment lips, close the mouth from another frame, or switch to source-mouth frames by pose. Other regions retain source tensors before encoding.
- Tests for timestamps, rotation, out-of-bounds crops, oversized windows, source looping, CPU model fallback, preservation of the other presenter and absence of temporal pixel mixing.

This is not a zero-copy pipeline. Upstream PIL frames require host transfers, and upstream Lab color correction still runs on CPU. The full-scene preview re-encodes an already encoded crop; a serving adapter should paste the decoded model frames before their first encode.

## Measured results

One RTX PRO 6000 Blackwell Server Edition, 96 GB, physical GPU 3; other project models remained resident but idle. PyTorch 2.7.1+cu128, Python 3.11, diffusers 0.36.0, transformers 5.1.0. CUDA SDPA used the original BF16 model precision; there was no quantization or tiny VAE replacement.

| Variant | Bearded presenter, 8s | Turned presenter, 8s | Frames per clip | Peak PyTorch reserved |
|---|---:|---:|---:|---:|
| Student, 2 steps | 26.51s | 25.70s | 200 | 19.05 GiB |
| Teacher, 30 steps | 190.48s | 190.35s | 200 | 21.59 GiB |

Model load took 6.27s / 6.33s. Times in the table cover model inference, VAE decode, color correction and crop output; they exclude load, initial ROI preparation and full-scene preview compositing. Peaks exclude external NVDEC/NVENC allocations and other processes. They are short engineering measurements, not concurrent throughput or p95 qualification.

The previous right-presenter LatentSync Quality trial took 41.05s and retained source-mouth frames on 68.5% of the clip. TBDub generates that entire face-crop timeline without our pose gate. That does not establish that every generated viseme is correct. Both new variants produced complete 200-frame video and eight-second audio tracks.

Frame-sequence inspection looks more consistent around beard and turned-mouth texture. The new result still softens some skin/facial detail. The 30-step output has not demonstrated a perceptual advantage worth its roughly sevenfold runtime. Prefer the Student as the next evaluation baseline; do not automatically make the Teacher the Quality setting.

Validation: 46 relevant local tests passed (25 experiment-lab, 16 trial contract, 5 compositor tensor tests). All four GPU generations and four full-scene preview composites completed. The first trial failed because the new research container lacked NVIDIA video driver capabilities; its failure report was preserved, the container was recreated with `compute,utility,video`, and both variants were rerun successfully. Application containers were not restarted or modified for these trials.

## Review and promotion gates

Local comparison page: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/translation-new-model-oct8/review.html`. It has synchronized face close-ups and full-scene previews. Reference columns carry the same Spanish WAV with unchanged source lips; those columns are appearance references, not lip-sync controls.

- [x] Download and checksum both new model variants.
- [x] Confirm SM120 execution and GPU placement of all neural components.
- [x] Run both speakers with the same fitted Spanish speech and inspect frame sequences.
- [x] Preserve full frame/audio tails and produce full-scene review videos.
- [ ] Review complete motion, teeth/lip consistency, phoneme timing and chunk boundaries at 2.88s and 5.76s with the user/native-language reviewer.
- [ ] Compare more seeds, utterances, hard profiles, hands, silence and moving cameras. Reject facial identity or beard drift even if synchronization scores improve.
- [ ] Replace manual ROIs with the existing GPU speaker tracks and scene boundaries. Preserve identity selection and enforce a single speaker per crop.
- [ ] Add a warmed service adapter, cancellation, long-video limits, retry fingerprints and actual quality reporting. Expose the model as an explicit experimental choice until qualified.
- [ ] Batch independent speaker utterances on separate cards; preserve motion state within each utterance instead of arbitrarily splitting it across eight workers. Measure concurrent load before assigning GPU workers.
- [ ] Move host color processing onto CUDA with pixel-parity checks and integrate paste-back before the first encode.
- [ ] Change serving defaults only after those results support the switch. The existing Fast/Quality UI continues to use LatentSync in this turn.

## Reproduction

Source revision: `19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3` from `TaoLiveAIGC/TBDub`.
Model revision: `b1ac43698859d35bca475301834be9d6133472e2`.
Auxiliary revisions and hashes are captured in `download-manifest.json`. Exact dependencies are in the review folder's `environment.lock.txt`; GPU UUIDs/driver are in `hardware.csv`.

Use an isolated CUDA runtime; install the upstream pinned requirements except MediaPipe/JAX for this cropped path, plus `PyNvVideoCodec==2.2.3`. Keep the serving environments unchanged. The trial container inherits its CUDA torch runtime, so pip reports unrelated base-package version conflicts; TBDub imports and GPU executions pass in its private venv. A dedicated image is a serving-integration prerequisite.

```bash
python experiments/translation_quality/download_tbdub.py --output /models/tbdub-oct8
python experiments/translation_quality/tbdub_trial.py \
  --repo /research/TBDub \
  --source-revision 19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3 \
  --checkpoints /models/tbdub-oct8 --cases cases.json \
  --mode student --output /jobs/translation-models-oct8/student
# Use --mode teacher with a separate output directory for the quality control.
```

`cases.json` is an array of `{id, source, audio, roi: [x, y, square_size]}`. The complete source and fitted WAV must share the same prepared frame grid. Trial ROIs: beard `[220,40,512]`, turn `[1380,100,512]`. Student uses published latent-motion continuation and first-clip padding; Teacher uses published pixel-motion continuation. Both retain the full Wan VAE and seed 42 (Student increments its clip seed).

The container is launched with `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` and the selected GPU. Remote research files: `/home/user/translation-models-oct8`; model weights: `/models/tbdub-oct8`; media: `/jobs/translation-models-oct8`. Reports remain `production_approved: false` until the motion and integration gates pass.

## Main application integration

TBDub Student is now the default for Fast, Quality, and streaming translation.
Quality adds verified voice takes and timing refinement; the video model remains
the tested two-step Student configuration. LatentSync remains an explicit legacy
option. Studio can create a TBDub revision of an existing translation. The UI
labels TBDub experimental and explains possible loss of skin and beard detail.

The dedicated CUDA image pins the upstream source and model revisions. Startup
checks the downloaded weights, including the approved Student SHA-256. DiT,
Wan VAE, and HuBERT remain GPU resident; the service rejects CPU inference.
NVDEC supplies CUDA frames. The serving adapter batches crop, resize, and model
normalization on CUDA; Lab matching and full-scene compositing also use CUDA.
The final RGB export still crosses to host memory for the FFmpeg NVENC input.
There is no intermediate encoded face video.

Each model chunk carries the previous motion latents. Input padding repeats the
last real frame for conditioning; exports contain only the real source timeline.
Windows have bounded memory, overlap context, and exact core frame counts. The
renderer uses GPU identity tracks from the existing face service. Multiple people
require an explicit speaker identity. Missing tracks, overlapping presenters,
and landmarks inside the actual blend border produce a visible failure.

The first long run exposed an overly conservative crop margin when the presenter
moved toward the camera edge. The corrected margin is the fixed 24-pixel blend
border plus eight pixels, with tests for near-edge motion and unsafe crops.
Testing also found that energy cleanup could erase a quiet recognized word.
Checksum-bound word intervals now protect those words during edge trimming and
pause compression. Speech cache version 4 prevents reuse of older cleaned audio.
Revision jobs copy streaming caches, whose render keys use input content rather
than the job's file path. Changed audio, models, identities, controls, or corrupt
files still invalidate the relevant windows.

### Running the service

Use the normal GPU Compose stack; `scripts/mode.sh translate` starts and waits for
TBDub as well as the tracking service. `TBDUB_GPU` defaults to physical GPU 3;
`TBDUB_PORT` defaults to 8097 to avoid the assistant renderer's port. The current
layout keeps speech on GPU 0 and the LLM on GPU 1. TBDub serializes model inference
on its GPU. It does not yet distribute independent utterances across the eight
GPUs. Assistant and avatar mode switches stop the translation renderer.

The current measured eight-second serving probe took 20.74 seconds, including
full-scene compositing and encoding, with all neural parameters on CUDA. The
previous research crop-only run took 26.51 seconds. Different crop geometry and
adapter paths mean this is an operational comparison, not an isolated ablation.

Local checks cover request validation, GPU color parity with upstream
scikit-image, identical BF16 normalization, speaker crop safety, speech-word
preservation, cache corruption, revision reuse, timeline fitting, and API routing.
The Mac's FFmpeg lacks drawtext; final watermark encoding is verified on XE7740.

Remaining production validation: varied cameras, overlapping speakers, shot cuts,
large rotations, small faces, facial-hair detail, audio/video synchronization and
sustained concurrent load. A successful two-minute demonstration does not settle
these quality questions.

The final GPU-native adapter measured 19.31 seconds for the same eight-second
probe (versus 20.74 for the first serving adapter). FP32 and BF16 normalization
were also checked directly on CUDA and matched the upstream per-frame values
exactly. GPU model outputs may still vary numerically across kernel layouts.
The long clip exposed a one-frame CFR/tracker endpoint mismatch; only one last
visible track may be repeated for that endpoint. Larger gaps remain errors.

Final delivery: main-app job `6d7ca6f2eea144df8743a8f50ff1a54a`, two-presenter
Spanish translation, 3,001 frames at 25 fps (120.04 seconds), with all 20 render
windows using adapter v2. Their measured render time totals 321.87 seconds on
one GPU, excluding speech synthesis and publishing. The export fully decodes;
audio/video duration difference is 37 ms, below one video frame. Mixed speech
has no full-scale samples. One of 19 lines uses 1.185x time compression and no
line uses last-resort fitting. 143 targeted checks pass; two Mac-only environment
checks are skipped. The local review is at
`outputs/tbdub-main-app-oct8/review.html` in the Codex working directory.
