# Match translated speech to the source segment

## Why the old check missed dead space

File duration is not spoken duration. MOSS native duration control can produce a correctly sized file containing a short utterance or longer internal pauses. The previous early-finish calculation treated every sample as speech. It reported no early finish for the model question, although CUDA speech detection found that the Spanish speech ended about 0.8 seconds before the English.

## Quality acceptance bar

Enabled by `TTS_ACTIVITY_TIMING_ENABLED=true` in the quality overlay. It applies to MOSS Quality synthesis with `match_timing=true`; automatic English/Spanish Quality uploads select this path. Explicit legacy engines, Fast/Preview and render-only reuse of previously reviewed speech retain their existing behavior. Fast's UI description now warns about early finishes and longer pauses.

1. Measure source and translated speech with the same pinned TorchScript Silero VAD running on GPU 7. Resampling and neural inference use CUDA; file I/O and interval metadata remain on CPU. No neural CPU fallback. Preserve the source's absolute clock through streamed spans.
2. Compare actual speech endings, added internal pause time and longest pauses. Default ending tolerance is **±0.5 seconds**. Added pause time is limited to **0.6 seconds** above the source. The longest pause cannot exceed the greater of **0.8 seconds** and the source's longest pause plus **0.6 seconds**. Onset tolerance includes the existing 150 ms leading-padding allowance. These are diagnostic thresholds, not phoneme synchrony or naturalness certification.
3. Rank complete, ASR-verified candidate takes using these measurements. A better existing take can fix a mismatch without a rewrite or new rendering of unchanged spans.
4. If needed, try natural delivery without a forced duration. Then use actual active speech length, ending error and pause excess as feedback for fuller or shorter Spanish wording. Rewrites undergo the existing separate meaning check, followed by full-sentence TTS/content verification. Never pad the result with silence, invent facts, splice words or trim according to VAD boundaries.
5. Retain the closest verified take and all bounded retry evidence. There are up to three activity-repair attempts, alongside the existing content-candidate and overrun-fit budgets.
6. Give the timeline planner hard per-line deadlines. Later free space cannot excuse a late ending. Reserve up to 64 ms (two VAD frames) inside the deadline for resampling/codec variability. Recheck activity after placement/time fitting. A line still outside the bar fails with its error and an actionable timing-review report.
7. Recheck each encoded utterance after mux. Content and timing are separate gates: recognizing every word does not excuse a timing failure.

Natural English pauses remain part of the source budget. This does not promise to remove every quiet moment or align every translated word with the corresponding gesture. If source timestamps or speech detection are uncertain, the job needs review rather than fabricated filler.

## GPU detector pin and bootstrap

Silero v6.2.3 source revision: `5cd7945676eb32225748052e2e6a0580e4686a08`.
Model SHA-256: `e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720`.
Model path: `/models/silero-vad-v6.2.3.jit`.

`services/speech-qc/download_models.py` fetches this exact model and checks its checksum before publishing it. The QC service verifies it again before loading on CUDA. Use the one-off writable model-volume bootstrap in `continuous-dubbing-2026-10-08.md`; serving keeps model storage read-only. Primary upstream source: https://github.com/snakers4/silero-vad/tree/5cd7945676eb32225748052e2e6a0580e4686a08.

Speech activity is cached by waveform SHA, exact source interval, detector policy and model checksum. Changed audio or detector evidence cannot silently reuse an old result. Speech/span cache fingerprints include the activity policy and absolute source offset. Failed candidate files cannot replace a verified retained take.

## Validation

- 184 backend regressions passed; one skipped. Five existing framework deprecation warnings remain.
- 10 actual browser tests passed, including the measured-timing and encoded-audio result display. Production frontend build passed.
- Synthetic tests cover an eight-second file containing five seconds of speech, added internal dead space, real source thinking pauses, source clocks across spans, failed/overshot retakes, silent sources, names/questions shorter than two seconds, hard per-line planner deadlines and a final encode that passes content but fails timing.
- GPU detection scanned all 19 lines in the prior two-minute export. It identified five timing failures missed by file-length checks.
- All five failed cases passed complete speech and timing checks through the real GPU synthesis function: three by better candidate selection, one by natural delivery and one by fuller wording. The model question's ending error improved from **−0.802 s to +0.080 s**. The costs/production line's extra internal pause time improved from **1.544 s to 0.420 s** in the isolated smoke test.
- A full run additionally caught an overrun allowed by the older planner. Hard deadlines fix the cause across segments; no frame-specific or timestamp-specific patch was added.

## Completed full-run evidence

Job **9232b2be5475457b8419702a204e4515** completed through the actual TTS, TBDub, mux and final verification pipeline. Valid previously checked spans/candidate caches were reused; mismatched speech was selected/generated through the updated engine. The failed first run **7c2035006a7e479bae4d5eb734909f73** and its per-line timing evidence remain for diagnosis.

- **19/19 encoded speech lines passed content and timing; zero timing failures.**
- Largest measured absolute ending difference: **0.3294 seconds**; no line ends more than half a second early.
- Eight activity/wording repair attempts across the run. Two lines accepted new delivery/wording; existing candidate selection fixed other cases.
- The model question now ends **0.080 seconds late**, versus **0.802 seconds early** previously. The costs/production line's extra pauses decreased from **1.544 to 0.420 seconds**, and its final speech ending is **0.3294 seconds late**.
- **3,001 frames at 25 fps, 1920×1080, 120.04 seconds**. Uniform presentation timing and sequential NVDEC verification passed. AAC audio length is 120.021 seconds.
- One listening flag remains at 102.90 seconds: the exact-cut recognizer was inconsistent, while the bounded context retry matched both recognizers. Eleven lower-face motion proxy points remain; no chin-texture/upper-face proxy flags. Timing success does not establish perfect lip synchrony or human realism.
- Output SHA-256: `cda9a451737bd8f31ca88112040a9c9efb7a6b1e8f1179112b1f6575a7104a8a`. The locally downloaded file matches.

Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/duration-gate-oct8/review.html`.
Full movie: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/duration-gate-oct8/time-matched-two-minute.mp4`.
The review provides jump buttons to all five repaired sections and links to the prior video and final reports. The model-question clip isolates 33–41 seconds. Sampled sequential frames retain face detail and show coherent body motion; continuous playback still needs human review. Original English pauses remain, including the longer pause around 92–94.5 seconds.
