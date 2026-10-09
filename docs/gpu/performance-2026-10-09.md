# Translation performance with an accepted quality floor

## Scope and quality contract

The accepted two-minute master is frozen in `quality-floor-2026-10-09.json`.
Keep TBDub Student weights, BF16, two denoising steps, 512-pixel crops, 77-frame
conditioning, sequential latent carry inside each request, eight-second window
planning, 0.4-second context, seeds and retake selection unchanged. Keep speech
content, duration, prosody and decoded AAC checks. No resolution, frame-rate,
precision or retry-budget reduction is part of this change.

## Implemented

- [x] Freeze the accepted master checksum and previous local/remote source.
- [x] Lease identical warm renderers on GPUs 3, 4 and 5. A process-wide client
  queue bounds each GPU to one request. Retakes retain worker affinity.
- [x] Render independent existing windows concurrently with a bounded queue.
  Publish cores, commit caches and layer outgoing face tails in timeline order.
  A failed window cannot publish later windows or commit their output caches.
- [x] Cache exact source crops, deterministic reference VAE latents, initial
  source-motion conditioning and HuBERT features. Never cache generated motion,
  random noise or denoising. Content hashes, model revision, dtype, ROI and frame
  count identify entries. The cache is limited to 512 MiB per GPU by default.
- [x] Feed owned CUDA surfaces directly to NVENC for rendering and face-tail
  layering. Only compressed packets reach the host. Keep CQ16 and P7/HQ.
- [x] Match actual output color metadata. The pinned PyNvVideoCodec 2.2.3 ABGR
  path with explicit BT.709 produces full-range samples without matching VUI.
  A stream-copy bitstream filter labels full-range BT.709; no re-encoding occurs.
- [x] Overlap window preparation, inference and ordered assembly/publication
  across workers, alongside the existing next-span speech prefetch.
- [x] Report preparation, queue, inference, encode, cache and assembly timings.
  Distinguish summed renderer work from elapsed rendering wall time.

## Deployment

Apply `docker-compose.performance.yml` after the GPU and quality-voice overlays.
It adds two replicas without restarting or removing unrelated project services.
The XE7740 deployment uses `TBDUB_ENCODER=cuda`; the overlay defaults to the
legacy encoder for other installations until their encoding parity is validated.
The GPU path requires the validated image and PyNvVideoCodec 2.2.3. On XE7740,
`TBDUB_PERFORMANCE_ENABLED=true` enables the overlay during `scripts/mode.sh
translate`; avatar/assistant mode switches stop the two extra renderers.
The translation switch waits for all three frozen model contracts to be ready.

```
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
  -f docker-compose.tts-quality.yml -f docker-compose.performance.yml \
  up -d --no-build --no-deps lipsync-tbdub lipsync-tbdub-4 lipsync-tbdub-5 backend
```

The existing CosyVoice and LatentSync allocations remain present on GPUs 4/5;
measured resident memory leaves space for these replicas. Concurrent capacity
must be rechecked if other GPU workloads change. LLM, MOSS and speech QC stay on
their existing GPUs. Never use `--remove-orphans` on the shared host.

For rollback, remove the performance overlay, select `TBDUB_ENCODER=legacy`, and
restore the backed-up application files if reverting client/health contracts.
Performance-only rollback can retain the new code with one configured renderer.

## Validation

Local concurrency and conditioning tests cover out-of-order completion, frozen
worker rejection, retry affinity, failure/cancellation barriers, bounded cache
memory, immutable cached tensors and exclusion of generated motion.

Controlled GPU replays use the accepted speech unchanged, with fresh render
outputs for both serial and parallel runs. They compare generated face hashes,
window boundaries, selected seeds, retake decisions, decoded audio samples,
3001-frame presentation timestamps and final delivery checks. This measures the
rendering workload; it does not benchmark uncached translation and TTS.

Encoding fidelity is measured against identical pre-encode RGB samples, rather
than treating a lossy video as ground truth. Sampling metrics support the
encoding change; they do not certify human naturalness for arbitrary videos.

A fresh 30-minute end-to-end benchmark remains necessary before publishing a
long-video turnaround guarantee.

## Measured results on XE7740

The final replay started with empty conditioning caches on all three renderers.
Both variants used fresh rendered outputs and the same accepted speech.

| Two-minute workload | Previous serial pipeline | Optimized pipeline | Improvement |
| --- | ---: | ---: | ---: |
| Rendering and ordered assembly | 491.60 s (8:12) | 234.41 s (3:54) | 2.10×; 52.3% less time |
| Including final mux and delivery review | 517.58 s (8:38) | 260.79 s (4:21) | 1.98×; 49.6% less time |

A warm-cache repeat took 234.97 s for rendering. This workload's cold-cache
result was essentially the same; the measured gain does not depend on having
previously processed this video. Exact caches can additionally save preparation
on retakes/repeated requests. No separate cache-only speedup is claimed.

### Quality acceptance

- All 17 core windows and five outgoing face tails produced identical
  uncompressed generated face tensor hashes to the frozen serial implementation.
- Window bounds, selected seeds and retake decisions matched.
- Decoded final AAC samples match both the serial replay and the user-accepted
  master: `2bbc5f0edcabd076816eda9e48cb166da286263040ce77c602025d6f6b2fab65`.
- All 3001 frames retain their 25 fps presentation timestamps. Sequential CUDA
  decoding of the complete final video passes.
- All 19 checked speech lines pass timing and automatic speech quality checks.
  The same two existing boundary transcription review flags remain.
- Each of eight paired encoder samples meets/exceeds the old encoder against
  the same uncompressed RGB. Mean face SSIM improves from 0.99115 to 0.99266;
  mean full-frame pixel MSE decreases from 0.93830 to 0.58327. These are sampled
  codec-fidelity measurements, not a full human perceptual certification.
- A separate 101-frame CUDA barcode test verifies every decoded frame identity
  and presentation timestamp, including encoder drain and surface lifetimes.
- Local validation: 156 backend and 29 renderer tests pass (185 total), plus
  Python compilation, shell syntax and whitespace checks.

The warm and cold optimized replays produce the same final file checksum:
`05b9b75f29e636c25152d5cb80586e508c81df8af969e7631beb7181478d4c9e`.
Six side-by-side samples, including the earlier trouble spots, preserve the
accepted mouth shape, facial hair and poses. Full video remains available for
human review. Lossy encoding makes the final video bytes differ from the
previously accepted master; generated face pixels and audio are unchanged.

The deployment used eight RTX PRO 6000 Blackwell Server Edition GPUs (96 GB),
driver 580.178.04, and renderer image
`sha256:8733cac26d6cd8275a9146cb38d8fe0010dd0bf9d795758614faf6f94c4f50a8`.
The image keeps torch 2.7.1+cu128 and PyNvVideoCodec 2.2.3.

Machine-readable results: [performance-2026-10-09-results.json](performance-2026-10-09-results.json).
Detailed replay, encoder, frame-identity and test evidence is saved in the local
review workspace under `outputs/performance-oct9/`.

These times exclude fresh ASR, translation and voice synthesis. They establish
the rendering improvement, not a new full-pipeline minutes-per-source-minute
guarantee. A new long-video end-to-end benchmark must include speech retries,
speaker changes, resource contention and delivery review.
