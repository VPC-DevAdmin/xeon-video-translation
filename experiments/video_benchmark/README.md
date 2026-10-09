# Translated-video benchmark

Offline THEval-derived adapter for multi-speaker deliveries. All eight raw metrics
are measured per active-speaker render window. Reports include detection coverage,
image-quality minima/p05, worst windows, hashes, inherited delivery checks and
SyncNet uncertainty. This tool does not regenerate or modify the video.

## Protocol and interpretation

- Pin THEval `cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5`, FaceXFormer
  `10fe8291f8a64e2ca1daf938e3e0007bd860303b`, and its HF weights
  `fd12148d0b1949bb98602544d4b257f42eef774d`. Record every downloaded weight hash;
  changed/missing cached weights fail the next run. Keep the weight manifest and
  Docker image with results to reproduce a run; direct Python dependencies are
  pinned, transitive dependencies are captured in the image/runtime freeze.
- Sequential NVDEC uses the project's checked decoder, with uniform PTS checks.
  The exact delivered frame grid and renderer crop audits select the active face.
  Face crops are resized to 512px identically for source, baseline and candidate.
  Scene aesthetics uses the original full scene, including export watermarks.
- PyIQA TOPIQ IAA, MUSIQ and TOPIQ NR-Face run on CUDA. FaceXFormer, PyTorch
  RetinaFace, Silero VAD and RMS run on CUDA. Fail if CUDA is unavailable.
- MediaPipe's CPU FaceMesh is an **offline reference dependency**. It is never
  imported by the renderer, backend or another production service.
- This is an adapted benchmark, not a verbatim THEval leaderboard submission:
  shared refined tracking, CUDA RetinaFace, correct RGB input, single native-sized
  mouth scoring, and no bridging missed detections differ from upstream scripts.
  Preserve these settings for comparisons. Exact adaptation list is in each report.
- Missing observations remain `null`/unassessed. Coverage is separate. Silence with
  fewer than two valid frames has no score, never a perfect score. File reports
  must hash-match the evaluated candidate and aligned reference.
- Raw lip-sync is THEval's normalized mouth-opening/audio-amplitude difference;
  it does **not** measure phoneme correctness or milliseconds of delay. Keep
  SyncNet offset/confidence alongside it. Dynamics are not monotonic quality scores.
- English source speech is not Spanish ground truth. No official normalized
  aggregate or universal quality threshold is claimed. Source is an appearance and
  motion reference; the previous Spanish export is a matched language comparison.
- The two silent gap frames outside active render windows do not have an active
  speaker score. Outgoing handoffs are separately covered by the verified CUDA
  delivery report. Several unseen clips and blinded human ratings are required
  before promoting thresholds to production gates. Current English-only Distill-MOS
  scores remain advisory for Spanish and are excluded from the eight metrics.

## Run on XE7740

Build separately; never install these requirements into production containers:

```sh
docker build -t polyglot-quality/video-benchmark:oct9 experiments/video_benchmark
```

Choose an available GPU explicitly. GPU 2 remains reserved for the user's test.
Mount jobs read-only and create a separate writable cache/results directory.
The base image must be the validated project image with Torch 2.7.1 CUDA 12.8,
PyNvVideoCodec 2.2.3 and the sequential decoder; use `--build-arg BASE_IMAGE=...`
if its local tag differs.

```sh
docker run --rm --gpus device=7 --shm-size 2g \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
  -v xeon-video-translation_jobs:/jobs:ro \
  -v "$PWD/experiments/video_benchmark":/benchmark:ro \
  -v /home/user/video-benchmark-oct9/cache:/cache \
  -v /home/user/video-benchmark-oct9/results:/results \
  polyglot-quality/video-benchmark:oct9 \
  python /benchmark/run.py \
  --video /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/final.mp4 \
  --source /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/delivery_source.mp4 \
  --source-audio /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/input.mp4 \
  --baseline /jobs/quality-enhancements-oct9/visual-v7-frozen-matte/final.mp4 \
  --quality-report /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/quality_report.json \
  --visual-review /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/delivery_visual.json \
  --delivery-review /jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/delivery_review.json \
  --output /results
```

Use `--max-windows 1 --output /results/smoke` for an explicitly partial smoke test.
Download resulting JSON/HTML; rebuild the HTML locally with a local video path:

```sh
python experiments/video_benchmark/report.py /absolute/results/benchmark.json \
  --video /absolute/path/to/final.mp4
```

Checkpoint files, local environments and run artifacts stay outside the repository.
No service restarts, default changes or branch merge are part of this benchmark.

After the full run, add the previous export's exact handoff review. This comparison
uses only fully assessed, matched neural windows and separately reports outgoing
face-detail transitions:

```sh
python experiments/video_benchmark/compare.py /absolute/results/benchmark.json \
  --baseline-review /absolute/path/to/handoff_boundary_review.json \
  --video /absolute/path/to/final.mp4
```

The command keeps `benchmark.json` intact, writes `comparison.json`, and updates
`review.html`. A missing/mismatched handoff report fails rather than yielding a pass.
Keep the original benchmark source snapshot alongside run artifacts. No quality
floor is automatically certified before thresholds are calibrated.

References: [THEval](https://github.com/Newbyl/THEval),
[PyIQA](https://github.com/chaofengc/IQA-PyTorch),
[FaceXFormer](https://github.com/Kartik-3004/facexformer),
[Silero VAD](https://github.com/snakers4/silero-vad).
