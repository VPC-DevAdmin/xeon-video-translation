# Assistant browser benchmark

A repeatable, numeric answer to "did this change make the assistant smoother, better
synchronized or faster *for the viewer*?" Everything is measured in a real Chromium
receiving the assistant over the same browser → TURN → XE7740 path users take, plus
the server telemetry needed to explain a regression.

## Run it

Prerequisites: the frontend's pinned dependencies and Playwright Chromium installed,
an SSH alias for the box (`xe7740` by default), no other demo tunnel on port 3479, and
the assistant idle (one session at a time). On the deployment under test set
`ASSISTANT_SYNC_PROBE=1` for ingest (test-only marker endpoint; leave it 0 otherwise).

```bash
bash scripts/bench-assistant.sh
```

That runs the `voice` turn case and the `sync-probe` case three times each (recording
the received media), and prints the results directory. To compare against an earlier
run:

```bash
ASSISTANT_BENCH_BASELINE=artifacts/review/bench-<label>-<time> bash scripts/bench-assistant.sh
```

or compare any two result directories later:

```bash
python3 frontend/tests/live/scorecard.py --baseline A/results --candidate B/results --out B/scorecard --labels before,after
```

Pass `--baseline` more than once (repeat runs of the same build, e.g. before and after
the candidate) and the scorecard pools them and measures each metric's baseline drift;
a change smaller than max(noise floor, drift) is "same". `bench-assistant.sh` takes the
second one as `ASSISTANT_BENCH_BASELINE_2`. With a demo tunnel already forwarding
3031→frontend and 3479→TURN, set `ASSISTANT_TEST_EXISTING_TUNNEL_PORT=3031` to reuse it.

`scorecard.md` / `scorecard.html` list each metric's median per case, the change,
the measured drift, and better / worse / same against the larger of the two. Overrides:
`ASSISTANT_TEST_REPEATS`, `ASSISTANT_TEST_CASES` (add `noise,noisy-voice,quiet`),
`ASSISTANT_BENCH_LABEL`, `ASSISTANT_TEST_TRANSPORT=udp` with `ASSISTANT_TEST_TURN_URL`.

### A/B protocol

1. Baseline: deploy the reference build with `ASSISTANT_SYNC_PROBE=1`, run the
   benchmark, keep the directory.
2. Candidate: deploy the change with the same persona, portrait, voice, network route
   and GPU placement; run again with `ASSISTANT_BENCH_BASELINE` set.
3. Repeat both if the verdicts sit near the noise floors; network conditions vary
   between runs, so interleave (A, B, A, B) when a decision depends on one metric.
4. Watch the recorded `received.webm` files. Numbers screen; viewing decides.

## What is measured

| Metric | Better | Source | Meaning |
|---|---|---|---|
| `avOffsetMs` / `avOffsetAbsMs` | → 0 | sync probe | Tone onset minus flash presentation in the browser. Positive: audio late. Includes the server timeline, encoder, network, both jitter buffers and playout. |
| `avOffsetSpreadMs` | lower | sync probe | p90 − p10 of the marker offsets: how stable sync is during the run. |
| `playoutSkewMs` | → 0 | `getStats` | Chrome's own `estimatedPlayoutTimestamp` audio − video. |
| `jitterBufferGapMs` | → 0 | `getStats` | Video minus audio jitter-buffer delay. |
| `videoJitterBufferMs` | lower | `getStats` | Latency the viewer pays for smoothing. |
| `presentationGapP99Ms`, `presentationGapMaxMs` | lower (40 ideal) | `requestVideoFrameCallback` | Intervals between frames actually presented. |
| `stutterPerMin` | lower | rVFC | Presented gaps over 60 ms per minute: visible hitches. |
| `frameIntervalStdMs` | lower | rVFC | Cadence regularity. |
| `presentedFrameSkips` | lower | rVFC | Frames decoded but never shown. |
| `freezes`, `freezeSeconds`, `dropped`, `fps` | lower / higher | `getStats` | WebRTC's own freeze/drop accounting. |
| `qpMean` | lower | `getStats` | Mean H.264 quantizer: picture detail at the received bitrate. |
| `receivedKbps` | higher | `getStats` | Video bitrate actually received. |
| `audioConcealedPct`, `audioRateAdjustPct` | lower | `getStats` | Audio repaired by loss concealment / time-stretched by NetEq. |
| `ackAudioMs`, `replyEventMs`, `replyAudioOnsetProxyMs` | lower | page clock | Microphone speech end → acknowledgement / reply. |
| `stalls`, `serverFramesSkipped` | lower | ingest status | Renderer underruns; video ticks the server skipped. |
| `loopLagP99Ms`, `loopLagMaxMs` | lower | ingest status | Event-loop lateness that paces every audio packet and frame. |
| `renderRatio`, `rendererOverheadMs` | higher / lower | ingest status | Renderer real-time ratio and per-chunk HTTP overhead. |
| `joinDeltaMax`, `replyEndingCutMax` | lower | ingest status | Sampled pixel change at clip/idle joins (screening only). |

### The sync probe

`POST /ingest/assistant/sessions/{id}/sync-probe {"count":12,"interval":1.2}` schedules
markers on the assistant timeline. Each is three frames with a black top-left corner,
then three with a white corner. A 60 ms 1 kHz tone starts on the audio sample aligned
with the first white frame. In the page, a `requestVideoFrameCallback` reads the
corner of each presented frame and records `expectedDisplayTime` at the black→white
edge. An AudioWorklet on the received audio track records tone onsets in 2.7 ms
blocks, mapped to the same clock through `AudioContext.getOutputTimestamp()`. Each
flash is paired with the nearest onset within ±600 ms.

The figure includes a constant measurement bias: the analysis context's output
latency versus the compositor's display estimate. **Compare offsets between runs, not
against zero.** The probe measures delivery sync (everything after the renderer). Lip
lag inside the rendered video needs the offline tools below. The probe replaces the
face with the rest pose for 360 ms per marker, so run it only in the silent
`sync-probe` case.

## Offline renderer tools

Run inside a FlashHead container against an isolated service (never the live one):

- `experiments/assistant_quality/renderer_rate.py --url … --image … --audio … [--lookahead] [--video out.mp4]`
  gives the service render time, the client round trip and the real-time ratio, and
  optionally writes the clip with audio.
- `experiments/assistant_quality/mouth_sync.py clip.mp4` gives inner-lip aperture
  (MediaPipe) versus audio envelope correlation, the best lag, and the mouth jump
  at 28-frame chunk edges versus inside chunks.
- For learned lip-sync and identity scores, use `experiments/assistant_quality/run.py`
  (StableSyncNet/ArcFace) on recordings from this benchmark.

### Setting `ASSISTANT_AV_OFFSET_MS`

Leave it at 0 unless both of these hold:
- SyncNet on rendered replies shows a consistent lag across content, measured
  against a real-footage control that reads ≈0 in the same setup.
- The benchmark's `avOffsetMs` moves by the intended amount when it is set.

Values are clamped to ±300 ms.

## Interpreting results

- Medians over three repeats are small samples. The scorecard reports every value and
  a noise floor per metric; it makes no significance claim.
- A latency win that worsens `stutterPerMin`, `avOffsetSpreadMs` or `qpMean` is not a
  win for this product: quality is weighted above latency.
- Server-side zeros (stalls, skipped ticks) with browser-side stutter point at the
  network or the browser; the reverse points at the renderer or the event loop.

## First results (October 18)

`artifacts/review/bench-oct18/final-scorecard/scorecard.md`. A/B/A against 82147a8:
QP −41%, received bitrate ×5, keyframes −70%, longest frame hold −42%, probe-case
stutter to zero, for +90 ms video jitter buffer. With the 180 ms floor removed,
stutter returned (worse than baseline). The marker A/V offset drifted 23 ms between
identical baselines, so resolving sync changes needs more repeats than three.
