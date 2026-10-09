# Continuous dubbing: automatic generation, checks and retakes

## Implementation checklist

- [x] Separate pronunciation profiles from the display transcript. Unicode term boundaries, simultaneous replacements, bounded input validation, browser profile reuse and revision invalidation.
- [x] Save one content-addressed aligned voice reference per source speaker across utterances and spans.
- [x] Compare three continuous MOSS utterances in Quality mode; start with one in Fast mode. Grant three additional attempts only after content failures. Never splice original name audio into translated sentences.
- [x] Independent Qwen3-ASR recognition and Qwen3 forced alignment on GPU 7; resident Whisper on GPU 0. Recognition receives no expected-text prompt. CUDA resampling, log-mel extraction, BF16 recognition/alignment and SDPA; no neural CPU fallback.
- [x] Gate on complete recognized words before ranking timing, waveform artifacts and speaker similarity. Retain seeds, selected waves, model revisions, reference hashes, rejected candidates and recognizer disagreements.
- [x] Remove digital edge silence only, preserving quiet final phonemes and internal pauses. Recheck speech after timing adjustments.
- [x] Bound faithful wording adaptation and render retakes. Keep unchanged source frame timing, tracked face identity and ROI. Do not use interpolation or frame substitution to repair hands.
- [x] CUDA source-relative chin texture and upper-face checks. Temporal flags can trigger one complete-window rerender; accept only fewer discontinuity flags without additional appearance flags.
- [x] Check final exported presentation timestamps, sequential decode and every encoded audio utterance; increase AAC export to 256 kbit/s.
- [x] Complete local regressions, service smoke tests and a full two-minute pipeline job using newly selected and fitted continuous speech.
- [x] Inspect sampled introduction and flagged motion frames; deliver the full video, introduction and review page locally with unresolved listening/motion flags exposed.

## Deployment and GPU allocation

Apply `docker-compose.yml`, `docker-compose.gpu.yml` and `docker-compose.tts-quality.yml`. The quality overlay enables the strict MOSS bank; without the independent verifier the existing deployment retains its legacy behavior. On this opted-in host, automatic English/Spanish Quality requests select MOSS unless bundled voice choices or an explicit engine override apply. Automatic Fast routing stays unchanged. The quality overlay requires the new verifier and fails explicitly when it is unavailable. It does not silently offload models or accept unverified MOSS utterances.

GPU 0: resident Whisper and speaker encoder. GPU 1: existing translation LLM. GPU 2: existing face tracking. GPU 3: TBDub. GPU 4: existing CosyVoice. GPU 6: MOSS. GPU 7: Qwen3 recognition and alignment. Existing assistant services are left running. Quality candidate generation is serialized by the MOSS service; rendering overlaps the next span's speech work after the current speech gate passes. A failed span does not prefetch more speech. Models remain warm.

Speech QC uses an independent image with qwen-asr 0.0.6, Transformers 4.57.6, Torch 2.9.1/CUDA 12.8. MOSS keeps its Transformers 5 environment. Both HF snapshots are pinned and checksum-verified before loading:

- Qwen/Qwen3-ASR-1.7B: `7278e1e70fe206f11671096ffdd38061171dd6e5`
- Qwen/Qwen3-ForcedAligner-0.6B: `c7cbfc2048c462b0d63a45797104fc9db3ad62b7`

CPU work remains for tokenization, file/audio codec I/O, metadata, orchestration and JSON reports. All new neural recognition/alignment, resampling, log-mel extraction and video texture calculations use CUDA. FFmpeg sequential verification uses NVDEC on the GPU host. The local CPU test environment uses mocks and synthetic waves/tensors; it is not evidence of GPU media quality.

## What the checks establish

The speech gate requires a complete Qwen transcript match, with no confident contradictory Whisper transcript. If Whisper is uncertain, an exact Qwen match may pass but exposes that disagreement for listening review. Alignment describes recognized words and never determines a word splice or aggressive trim boundary. ASR can still be wrong; names, numerals and mixed-language terms remain important listening review cases.

Temporal, chin texture and upper-face measurements are diagnostic proxies. They are not learned identity, beard segmentation, mouth phoneme accuracy or human realism ratings. Render selection records this limitation. Low motion alone receives no reward. Silence settling is still handled by the existing speech core plus separate settling tail. A learned audio/visual synchrony gate and perceptual texture evaluation remain research work; these proxies must not be marketed as production certification.

## Acceptance evidence

Completed on the XE7740. The speech/render run is `6250ac8a18ca491c9d3f7b2dc620ea38`; the completed export revision is `c804027bf559451fbd54e271b85e7edb`. TTS generated and selected complete sentences through the real candidate bank, followed by TBDub and export. Reviewed source transcript/translation checkpoints and matching caches were reused. No experimental introduction wave was inserted.

- Local backend regressions: **168 passed, 1 skipped**. Five framework deprecation warnings remain.
- CUDA-compatible tensor/renderer tests: **22 passed** locally with synthetic CPU tensors; GPU service smoke and actual rendering separately passed on the XE7740.
- Browser functionality: **8 passed**; frontend TypeScript/production build passed. The final automatic engine label was rebuilt and deployed.
- Output: **1920×1080, 25 fps, 3,001 frames, 120.04 seconds**, H.264/AAC. Sequential NVDEC verification passed; no duplicate/missing presentation timestamps.
- All **19** fitted continuous speech lines passed. **58** initial/retry takes were checked. Only Chris's introduction needed audio speed fitting, at **1.265×**; its 120 ms onset advance uses existing leading space. Another line advances by the bounded 150 ms maximum. These are reported timing trade-offs.
- Final encoded audio: **0 failed content checks, 2 listening-review flags**. At **54.72 s** Qwen omitted “al” on the exact cut but both recognizers matched with the fixed 100 ms edge-context retry. At **102.90 s** Qwen recognized the final “Vale”; Whisper omitted it. The failed/original hypotheses remain in `delivery_review.json`.
- Final verification first checks exact utterance boundaries. A failed check receives at most one retry with real surrounding audio, bounded by neighboring speech and the file. Both recognizers must match to accept that retry, and the line remains flagged for listening. This does not edit or substitute delivered audio.
- No chin-texture or upper-face proxy flags. **11 temporal review points** remain. Whole-window retakes at 87.52 s and 105.20 s reduced discontinuity flags from four to three each; these are proxy improvements, not proven perceptual improvements.
- Sequential sampled frames retain visible facial hair and show no obvious whole-body jumps in the inspected pairs. Sampled frames cannot establish continuous playback realism or phoneme-level synchrony.
- Export SHA-256: `3ec8e11744bb743a14220499d77b8ca02becdec94d0d04746ce03c722c70864a`. The downloaded file matches.

Local delivery directory: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/continuous-pipeline-oct8/`. Watch `translated-two-minute.mp4`; `introduction.mp4` isolates the first seven seconds. `review.html` includes seek buttons, transcript, reports and frame samples. Preserve the previously accepted video in `outputs/vector-path-review-oct8/` for comparison.

The recorded stage times include cache reuse and targeted retries; they are not a fresh-upload throughput benchmark. Passing automated checks does not certify human realism or production readiness.

## Further work

- A small listening/visual test set with unseen speakers, company names, numbers, head turns, facial hair and multiple speaker switches. Tune score weights against human judgments rather than this demo alone.
- A validated CUDA audio/visual synchrony model, learned face identity comparison and beard segmentation. Automatically retry only metrics whose failure modes have been measured on that test set.
- Persist several named pronunciation profiles per account when shared storage/auth is added; current reusable profiles are stored in this browser and copied into each job's options.
- Benchmark batched Qwen recognition and pipelined candidate verification against single-request latency before increasing concurrency. Preserve serialized per-model random state and explicit GPU memory headroom.


## Candidate and cache policy

`continuous-speech-bank-v3` uses stable derived initial seeds and generic retry seeds 19, 123 and 42. A retry may insert punctuation before a capitalized organization/name phrase and release the duration target; words stay unchanged. This is applied to all utterances and contains no Chris-specific name, audio or timestamp rule. Time fitting uses bounded existing leading space before stronger compression, then rechecks the full waveform. Recognizer word timestamps never cut or splice the generated sentence.

`complete-content-orthography-v2` accepts punctuation/spacing and explicitly equivalent “OK/okay/okey” spelling while retaining words, names, numbers and negation. A comparison-policy upgrade rechecks matching cached waves rather than regenerating them. Profiles are saved in browser storage and copied into subsequent uploads and Studio revisions; webcam ingest does not yet reuse browser pronunciation profiles.

## Fresh speech-QC bootstrap

Build the pinned MOSS runtime first because the independent QC image inherits its CUDA/PyTorch image. Build the QC image next, then fetch pinned snapshots in a one-off container with writable models storage. Serving containers use read-only model mounts.

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.tts-quality.yml build tts-moss
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.tts-quality.yml build speech-qc
docker run --rm -i -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
  -v xeon-video-translation_models:/models polyglot-demo/speech-qc:gpu \
  python - < services/speech-qc/download_models.py
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.tts-quality.yml up -d --no-deps speech-qc
curl -fsS -X POST http://127.0.0.1:8101/warm
```

The downloader records per-file checksums and validates required configuration/weights before atomically publishing the manifest. The service rechecks manifests before loading models. Use the deployment's actual models volume name if its Compose project name differs. Existing models were downloaded and warmed successfully on the XE7740; the checked-in helper preserves that pinned procedure.


## Follow-up: spoken duration, not waveform length

The October 8 follow-up adds a CUDA speech-activity acceptance gate and translation feedback loop. See `spoken-duration-gate-2026-10-08.md` for thresholds, source clock handling, hard per-line planner deadlines, tests and the newer completed review video. The file-length acceptance numbers above describe the earlier export; the new export independently checks spoken activity after encoding.
