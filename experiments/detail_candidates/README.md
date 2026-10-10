# Detail and voice candidate trials

These tools implement the next quality experiments without changing the accepted
renderer or voice defaults. Run them in a separate branch trial environment.
They never start/stop production services or average independently generated faces.
GPU 2 remains reserved for the user's other test.

## 1. Locate detail loss

The warm TBDub service exposes `POST /detail-audit`. Supply a normalized 25 fps
source, a valid even-sized tracked head ROI, a fresh output directory and a real
5–33 frame range with `frames = 4k+1`:

```json
{
  "video_path": "/jobs/example/source.mp4",
  "output_dir": "/jobs/detail-trial/ablation-001",
  "roi": [120, 80, 640],
  "start_frame": 0,
  "frames": 17
}
```

This decodes/crops on CUDA, measures native → 512 → native resize loss, then
512px VAE reconstruction loss. The VAE's single encode/decode kernels avoid
the upstream convenience methods' host staging. Metrics describe unencoded
tensors; the three NVENC previews are separately labeled. Missing or flat regions
remain unassessed. The parser has no dedicated beard class. Denoising and
composition require the candidate/decoded-video comparison below; they are not
measured by the source reconstruction experiment.

## 2. Source detail preservation and seed alternatives

`POST /lipsync` now accepts `source_detail_strength`, default **0**, maximum 0.5.
The opt-in CUDA RAFT path transfers a bounded texture residual into aligned eyes,
brows, ears and hair where both semantic maps agree. Low-frequency geometry and
expression stay generated. Mouth neighborhoods and the lower face are protected;
missing mouth segmentation, occlusion, inconsistent flow, large displacement or
lighting disagreement results in no transfer. No temporal RGB blending occurs.
Color fitting is frozen before restoration so changing upper-head texture cannot
change the protected mouth through newly fitted color statistics. This restores
some source detail at 512px; it cannot recover detail discarded by the first resize
or guarantee beard restoration. Thresholds remain experimental.

Prepare a JSON list of exact renderer inputs from the existing pipeline. Keep its
source/tracking offset, speaker identity, context/core range, crop mode, color mode
and matte settings. Source/audio clips must already be prepared to the pipeline's
frame grid. Do not point an 18-second renderer request at the entire two-minute clip.

```json
[
  {
    "id": "head-turn",
    "payload": {
      "video_path": "/jobs/example/prepared-window.mp4",
      "audio_path": "/jobs/example/accepted-window.wav",
      "face_track_source": "/jobs/example/input.mp4",
      "face_track_identity": 0,
      "face_track_offset_frames": 490,
      "output_start_frame": 6,
      "output_end_frame": 206,
      "crop_mode": "tracked",
      "color_mode": "stable_skin",
      "stabilize_matte": true
    }
  }
]
```

The coordinates above are examples, not reviewed clip coordinates.

```sh
python experiments/detail_candidates/prepare.py requests.json \
  --jobs-root /jobs --output-dir /jobs/detail-trial/results --plan visual-plan.json
python experiments/detail_candidates/run.py visual-plan.json --validate-only
```

The plan seals every input hash and creates baseline seed 42, detail seed 42 and
alternate seed 1051. Only seed and detail strength vary; scripts, identities and
waveforms remain fixed. Budgets are 2–4 variants, 1–32 cases and 1–8 workers.
Copies of an accepted window can be added to the review separately, but a fresh
baseline render is needed to isolate this intervention from other processing.

On the host with all eight physical GPUs visible, capture fresh inventory:

```sh
python experiments/detail_candidates/gpu_inventory.py --output /tmp/detail-gpus.json
```

Copy the inventory into the shared runner environment if it uses container paths.
Run within five minutes of capture. `workers.json` specifies already-running,
isolated branch workers, for example:

```json
[
  {"url":"http://trial-tbdub:8000", "gpu_index":7,
   "gpu_uuid":"GPU-replace-with-actual-uuid", "lease_confirmed":true}
]
```

Do not confirm a lease until its existing owner has released the GPU. UUID/index
mapping, readiness and pinned model versions are checked before dispatch. A UUID
belonging to reserved GPU 2 cannot be disguised with a different configured index.
Workers serialize their own requests; different GPUs run independent complete
candidates in parallel. Inputs are hash-checked before and after every inference.

```sh
python experiments/detail_candidates/run.py visual-plan.json \
  --workers workers.json --inventory /tmp/detail-gpus.json
```

The runner verifies decoded-video report hashes and exact frame counts, then copies
the video stream while muxing the accepted audio core for review. It does not
rerender lips while making the playable file. Failed candidates remain failed.

### Accepted V8 replay gate

`v8_replay.py` runs the October 10 texture experiment at strengths **0, 0.35,
0.5**, all with seed 42. The checked-in
[`V8 manifest`](evidence/v8-detail-oct10-manifest.json) preserves three actual
context/core windows: Seamus at 3.76–11.76s, Chris at 62.52–70.88s, and Seamus
at 105.20–110.76s. Their tracked crops are 476, 388 and 414 pixels across:
they are enlarged to 512, so a generic large union box would misrepresent
their resize loss. The source SHA matches the locally preserved original.

Run inside an isolated runner with the preserved `/jobs` volume and branch code.
Use preserved source/audio windows when available. The streaming pipeline cleans
up these scratch files after publication. In that case, reconstruct them in a
new trial directory from the SHA-verified original input and accepted span WAVs,
using the preserved boundary plans and the same `_cut_frames(..., lossless=True)`
and `_cut_audio(...)` GPU preparation path. Update the trial manifest paths and
retain reconstruction metadata; never slice the compressed final delivery.
The replay gate still requires accepted generated pixels to match exactly.
Input hashes are sealed on that host immediately before dispatch.

```sh
python -m experiments.detail_candidates.v8_replay \
  experiments/detail_candidates/evidence/v8-detail-oct10-manifest.json \
  --output-dir /jobs/detail-trial-oct10/results --validate-only
python -m experiments.detail_candidates.v8_replay \
  experiments/detail_candidates/evidence/v8-detail-oct10-manifest.json \
  --output-dir /jobs/detail-trial-oct10/results \
  --worker /jobs/detail-trial-oct10/worker.json \
  --inventory /jobs/detail-trial-oct10/gpu-inventory.json
```

Unlike the general suite, `--worker` is one JSON object. Capture fresh inventory
and confirm its explicit GPU lease before running. All baseline windows must
match the accepted generated-pixel hashes, full tracked crop paths, model,
seed, context/core ranges, speaker, color and matte controls before **any**
texture candidate is dispatched. A parity failure is recorded and stops the
trial; numerical drift on a different runtime/GPU needs investigation before
proceeding. It is not automatically treated as a quality regression.

Each case then runs a 17-frame CUDA source resize/VAE ablation and two texture
candidates. The ablation uses one fixed real tracked ROI; it does not measure
tracked crop motion, denoising or compositing. Candidate paths and protected
pixels are verified by the existing runner. The blinded review retains accepted
window audio; its AAC review mux is a delivery encoding, not a lossless waveform
comparison. Readiness and local tests do not establish GPU execution or a visible
quality gain. No full two-minute rendering or production promotion is automatic.

October 10 execution is recorded in
[`v8-detail-oct10-results.json`](evidence/v8-detail-oct10-results.json).
All three baseline pixel/crop replays passed; nine CUDA renders and three CUDA
source ablations completed on physical GPU 7. The frozen benchmark assessed
548 matched frames per variant, 1,644 total. Every encoded clip measured a
zero-frame SyncNet offset. Mean face/mouth/crop-aesthetic score changes were
mixed and below 0.5%; worst-frame changes were larger and mixed, and visual spot
checks showed very small differences. The decision is **do not promote**. These
scores do not measure percentages of human realism. GPU 2 was untouched and all
trial containers were removed after outputs/logs were preserved.

## 3. Compare IndexTTS2.5 against MOSS

Provision weights separately using `experiments/translation_quality/download_index.py
--output /models/index-tts2.5-oct9`. It downloads exact main/auxiliary revisions,
seals their hashes and publishes a fresh directory only after completion. The
downloader needs `huggingface_hub` in a separate provisioning environment.

Build `services/tts-index/Dockerfile.gpu` on XE7740. Use the optional
`docker-compose.detail-trials.yml` profile with an explicitly leased GPU UUID:

```sh
DETAIL_TRIAL_GPU=GPU-actual-leased-uuid docker compose \
  -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.detail-trials.yml \
  --profile detail-trials up -d --no-deps tts-index
```

Choose from the host inventory and exclude GPU 2. The service runs FP32 baseline
inference, separate emotion/reference control, a bounded duration factor and seed.
Neural models, resampling, mel/FFT features and intermediate waveform assembly
stay on CUDA. CPU operations are text/tokenization, file I/O and final PCM delivery.
No Qwen emotion model, CPU neural fallback, automatic truncation or DeepSpeed
fallback is enabled. References must contain .5–15 seconds of clean speech.
Upstream source is checksum-verified before the small CUDA adaptation is applied.

Use a `kind: "voice"` plan to compare both engines on the same exact script and
speaker reference. Variants name `engine: "moss"` or `engine: "index"`; each worker
names its matching engine. Start with three variants:

```json
[
  {"id":"baseline","engine":"moss","controls":{"seed":42,"style":"conversational"}},
  {"id":"index-neutral","engine":"index","controls":{"seed":42,"duration_factor":1}},
  {"id":"index-friendly","engine":"index","controls":{
    "seed":42,"duration_factor":1,"emotion_strength":0.6,
    "emotion_vector":[0.15,0,0,0,0,0,0,0.3]}}
]
```

Each case has common `text`, `language` (`en`/`es`), `reference_path`, and its hash.
To create this plan and seal references automatically, supply a list of cases with
`id` and `payload` containing those three common fields:

```sh
python experiments/detail_candidates/prepare.py voice-requests.json \
  --kind voice --speech-qc-url http://speech-qc:8000 \
  --jobs-root /jobs --output-dir /jobs/detail-trial/voice-results --plan voice-plan.json
```

Set `speech_qc_url` to the already deployed CUDA speech verifier for independent
recognition. Recognized text, word times and content mismatch remain visible.
Without verified matching recognition, speech candidates cannot earn an automatic
recommendation for further testing. Duration factors are controls, not promises
of exact synthesized duration. Existing production duration/prosody gates must
also pass before any future TTS default replacement.

## 4. LTX Dub-It joint audio/video trial

`ltx_trial.py` implements a separate pinned LTX-2.3 trial launcher. Provider access
to Dub-It and Gemma was verified on October 10 after the user accepted their terms.
The required 24 files (74.03 GB) were downloaded and checked against their pinned
Hugging Face LFS SHA256 or Git blob digests on the XE7740. This establishes asset
availability; inference and perceptual quality require separate trial evidence.
Use an untouched source checkout at
`9ec55f9f22798a3198d9c923856824821bc3317e`, its isolated upstream dependency
environment, and locally sealed compatible base checkpoint, Gemma, spatial
upsampler and adapter files. Capture the installed runtime and image ID.
Provisioned assets live under `/data3/xeon-video-detail-trials-20261010/models`.
Base/upsampler revision is `3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc`;
Gemma revision is `96b6f1eccf38110c56df3a15bffe176da04bfd80`. The isolated
runtime retains Torch 2.8.0+cu128 and uses torchvision 0.23.0+cu128 and
Transformers 5.14.1. Its dependency freeze and asset manifest are recorded in
the sibling `provision` directory. The active services keep their own runtime.
`Dockerfile.ltx-trial` records the isolated build recipe. Use the pinned LTX
checkout as its build context and pass a verified local CUDA base image tag with
`--build-arg BASE_IMAGE=...`; record its full image ID before building. The launcher
also needs Git, FFmpeg/ffprobe and nvidia-smi. Expose the leased GPU by UUID and
set `CUDA_VISIBLE_DEVICES` to that UUID when running the image; its build-time
default deliberately exposes no CUDA devices.

Config includes `model_family: "LTX-2.3"`, `dubit_revision:
"1456334c3d69924de5083e553733b108ed1147f2"`, absolute `models` paths under keys
`checkpoint`, `gemma_root`, `spatial_upsampler`, `dubit_lora`, and `model_files`
mapping **every** model file path to its SHA256. Also specify `jobs_root`,
`source_video`, `source_sha256`, `output_video`, `dialogue`, `language`, `frames`,
`width`, `height`, `seed`, `single_speaker_confirmed: true`, `gpu_index`, `gpu_uuid`
and `lease_confirmed: true`.

```sh
python experiments/detail_candidates/ltx_trial.py ltx-config.json --plan-only
# Capture on the host, with all eight physical GPUs visible, immediately before running.
python experiments/detail_candidates/gpu_inventory.py --output ltx-gpu-inventory.json
python experiments/detail_candidates/ltx_trial.py ltx-config.json --source-root /opt/LTX-2 --inventory ltx-gpu-inventory.json
```

The source must have its original voice audio and exactly `8k+1` real frames,
at 25 fps, at most 449 frames. The adapter refuses upstream's otherwise silent
frame truncation. Output dimensions are multiples of 64. It explicitly uses no
weight offload and no prompt enhancement. The output must retain the exact frame
count/fps and contain audio. This is joint AV generation, so fixed-waveform scores
are not directly comparable. Upstream media I/O is still experimental and requires
a CUDA I/O port/audit before production use. No trial output is promoted.
The host inventory must be at most five minutes old and identify all eight GPUs.
The launcher verifies the physical assignment against that inventory and resolves
the UUID inside the container; physical GPU 7 may appear as runtime GPU 0. GPU 2
cannot be assigned under a different index. Restrict the trial container to the
assigned UUID rather than exposing every GPU.
The October 10 smoke trial completed on physical GPU 7 (runtime GPU 0): 121
frames at 25 fps, 640 × 640, exact requested Spanish independently recognized.
Cold container time was 133.326 seconds including all model checksum checks and
loading; denoising progress logs show approximately 6 and 8 seconds for the two
stages. These are cold single-case timings, not production throughput. Seven
sampled frames look promising for facial-hair/mouth detail but show altered
blinks/eye expression. Voice naturalness, phonetic lip sync, motion and unseen
cases remain review work. The model has not replaced accepted production defaults.

## 5. Experimental LTX with fixed accepted audio

The user rejected the joint Dub-It trial's changed speaker voice. The separate
`ltx_fixed_audio.py` adapter combines the pinned Dub-It video reference with the
upstream audio-to-video pipeline's clean audio latent and `freeze_audio=True` in
both stages. This conditioning combination is experimental, not an official
Dub-It feature. It supports one bounded ordinary chunk, without keyframes.

Use `ltx_trial.py` so the existing source/model hashes, frame grid and GPU UUID
guards remain enforced. Extend the joint trial config with:

```json
{
  "mode": "fixed-audio",
  "target_audio": "/jobs/trial/accepted-reference.mp4",
  "target_audio_sha256": "SHA256_OF_THE_EXACT_ACCEPTED_REFERENCE",
  "audio_reference_mode": "target",
  "output_video": "/jobs/trial/fixed-target-640.mp4"
}
```

The target must contain exactly the clip's audio duration. Choose `target` or
`source` for the appended audio reference, while the accepted target latent stays
frozen in both modes. Mono audio is duplicated on CUDA only for conditioning and
the upstream intermediate exporter. The delivery audio is copied directly from
the original target file. Use a copy-compatible AAC/ALAC input for MP4 delivery.
No target TTS, audio VAE decoding, loudness normalization or duration stretching
is applied. Each stage checks against a pre-stage clone for in-place mutations.
The final decoded float PCM digest and sample count must match the target exactly.

`*.fixed-audio.json` records both stage checks, audio PCM hashes and adapter hash.
`*.trial.json` records immutable inputs, GPU assignment and model provenance.
Any mismatch fails the trial. Browser AAC review copies may compress the audio;
they must copy the video stream and never regenerate lips. Keep the lossless
audio master for QuickTime and objective evaluation.

## 6. Review and qualify

`review.html` presents blinded candidates via neutral hard-linked filenames;
`review-key.json` stays separate. `ratings-template.json` contains no model names.
Visual dimensions are naturalness, identity, lip sync and detail. Voice dimensions
are naturalness, identity, complete content and prosody; the expected script is
shown. Use two independent reviewers and all cases for each candidate.

```sh
python experiments/detail_candidates/review.py /jobs/detail-trial/results --ratings ratings.json
```

Incomplete ratings, byte mismatches, missing cases and any individual dimensional
regression cannot recommend a candidate. Speech also requires exact independent
recognition and complete-content ratings. Recommendation only means further
testing; it never modifies defaults or certifies a production quality floor.
Use the existing `experiments/video_benchmark` for fresh neural scores on full
deliveries, and validate several previously unseen videos before promotion.

Start with the reviewed difficult passages around 20–28, 36–40 and 105–111 seconds,
using the pipeline's actual speaker windows rather than arbitrary crossing cuts.
ComplexSync remains a watchlist entry because inference code/weights are absent.


### Conditioning alignment experiments (October 10)

The fixed-audio adapter now accepts a sealed `conditioning_audio` distinct from
`target_audio`, a signed `conditioning_offset_frames` (at most six frames at
25 fps), and an `output_start_frame` / `output_frames` core window. Positive
offsets delay only the waveform encoded for video conditioning. Delivery copies
the accepted audio stream unchanged. Both denoising stages still freeze its
conditioning latent, and the audio VAE decoder stays disabled.

A shifted trial must include real source footage and accepted audio context on
both sides, at least as long as the requested shift. A CUDA slice exports the
contiguous core before its first video encode. It never retimes source motion,
wraps waveform samples, duplicates video frames, or shifts the delivered audio.
The adapter checks source and core frame counts, conditioning and delivery file
checksums, exact core audio duration, stage latent equality, and delivery PCM.

Test zero and both shift signs with the same seed. Then test another seed at the
best measured alignment. Compare global and subwindow SyncNet estimates plus
mouth/face averages, fifth percentiles and minimum frames. An average image score
cannot establish consistent lip sync. These estimates need human review and
additional passages; no offset is a universal setting and no result automatically
promotes a candidate to production.
