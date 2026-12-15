# Project review: the existing video speech translation pipeline (code and documents)

Scope and sourcing. All code references are to the remote-tracking branch `origin/translation/speed-dec` at commit `f3686a2` (10 Dec 2026, 354 commits, 574 tracked files), read with `git show` / `git archive` into a scratch directory; nothing in the repository was changed. Paths are relative to the repository root `/Users/chrisbranch/Projects/xeon-video-translation`. "Doc:" means a claim made by a project document, not verified in code. Documents under `docs/gpu/` on that branch are all dated October 2026; three newer ones exist only in the working tree (`docs/gpu/webrtc-translation-review-2026-12-07.md`, `quality-next-2026-10-09.md`, `singing-and-trailer-booth-review-2026-12-08.md`). December behaviour is otherwise documented only in code comments and commit messages. No web access and no ssh were used; nothing was run on the GPU host.

## Recent measurements (8-10 December 2026, supplied by the coordinator, recorded verbatim, not re-verified)

### Takeaway
One 8-GPU server runs a cascade of six model families; a 24.7 s clip takes roughly 2.5 to 7 minutes end to end, dominated by lip-sync and by speech retries, and quality rests on automatic checks only.

### Cited Findings
- Hardware is one server with 8 NVIDIA RTX PRO 6000 Blackwell GPUs (about 98 GB each). — coordinator brief
- Models: faster-whisper large-v3 for transcription; a Qwen3 30B-class LLM on vLLM for translation plus a review pass; MOSS-TTS v1.5 for 31 languages (about 24 GB per copy); maya2 for Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada (about 10 GB); Qwen3-ASR plus Whisper as the speech checker; TBDub lip-sync with LatentSync available; a face-restore service. 37 target languages in total. — coordinator brief
- Each model takes about 36-42 s to start. The whole pipeline fits on two GPUs (peaks about 86 and 93 GB). — coordinator brief (the two-GPU layout is also described in `scripts/two_gpu_stack.py` docstring: "peaks 86 GB and 93 GB")
- For one 24.7-second, two-sentence test clip, end-to-end time was 206-322 s for Spanish, 146-186 s for Tamil, 227-262 s for Bengali and 246-422 s for Kannada; lip-sync alone took 130-230 s of that, speech synthesis 10-200 s depending on retries, translation 5-12 s, transcription 1-11 s, mux 6-9 s. — coordinator brief
- Jobs run one at a time per GPU set. — coordinator brief (matches `backend/app/gpu_sets.py` and `orchestrator.run_pipeline`, see below)
- Indic lines dense with English product names passed the speech check in only about 1 take in 12 until a checker fix on 9 December raised that to roughly 1 in 2; the Indic voice has no pace control; the translator rendered "power efficient" as "powerful" in Bengali until a meaning check was added; one job failed once with a video decode-order error in the lip-sync renderer. — coordinator brief (code comments agree: `speech_candidates.py` lines 109-114 "14 of 77 Kannada takes"; `tts_maya.py` lines 23-26; `translate._spelled_out` docstring)
- CI on the translation branch was failing at test collection (numpy missing), so recent unit tests have not run in CI. — coordinator brief (consistent with `backend/requirements-test.txt`, which lists no numpy, while 11 files in `backend/tests/` import numpy or soundfile)
- Nobody has done a structured human listening/viewing evaluation of the latest outputs; quality judgements rest on automatic checks. — coordinator brief

### Inferences
- At 146-422 s for 24.7 s of source, the pipeline runs at about 6x to 17x slower than real time on a short clip; lip-sync alone is 5x to 9x real time. The October document measured 1.95 wall seconds per source second for rendering on a 2-minute clip with three renderers (Doc: `docs/gpu/performance-2026-10-09.md`), so the short-clip December figure is much worse per source second; fixed costs (window set-up, face restore, compile warm-up, retries) are the likely cause but this is not measured anywhere I found.

### Gaps
- No December performance document exists on the branch; the December numbers above cannot be traced to a committed results file.

## Stage by stage: what is implemented, with which models and settings

### Takeaway
It is a classic cascade (ASR, LLM translation, cloned TTS, lip-sync, mux) wrapped in an unusually heavy layer of per-line verification, caching and provenance checks. On the deployed line every mode (`fast`, `quality`, `stream`) uses the TBDub renderer and runs TTS and lip-sync together per speech span, publishing HLS pieces as they finish.

### Cited Findings

Orchestration and modes
- Eight named stages: audio, stabilize (optional), transcribe, translate, tts, lipsync, poststabilize (optional), mux. — `backend/app/pipeline/orchestrator.py` `STAGE_NAMES` (lines 130-139)
- Modes `fast`, `quality`, `stream` all map to `lipsync_backend: tbdub`, `tts_backend: auto`; `dub` maps to no lip-sync. — `backend/app/modes.py`
- Default mode is `quality`; `quality` and `stream` both set `translation_profile=quality`. — `backend/app/api/jobs.py` `create_job` (lines 107-110)
- When the backend is TBDub (or mode is stream, or several faces are tied to speakers) the tts and lipsync stages run together per speech span via `_run_stage_stream`. — `orchestrator.run_pipeline` (lines 412-420), `_run_stage_stream` (lines 1134-1204)
- Each stage runs in a worker thread via `blocking_call`; job state is persisted to `meta.json` plus an SQLite state store with a claim/heartbeat lease; stage checkpoints allow reuse. — `orchestrator.blocking_call`, `run_pipeline.execute` (lines 375-395), `backend/app/state_store.py`, `backend/app/checkpoints.py`

Ingest / record
- Upload is a multipart POST with `target_language`, optional `source_language`, `mode`, `options_json`; limits default to 60 s and 100 MB. — `backend/app/api/jobs.py` `create_job`; `backend/app/config.py` `max_video_duration_seconds=60`, `max_video_size_mb=100`
- A webcam page records and then submits the finished MP4 (record-then-submit). — `frontend/app/live/page.tsx`, `services/ingest-webrtc/` (present on the branch); Doc: `webrtc-translation-review-2026-12-07.md` "Stop closes the recording and peer, then posts the completed MP4 to the jobs API"
- Target language is validated against `NLLB_LANG_CODES` (41 codes), not against the voice list. — `jobs.py` lines 120-123; `translate.py` `NLLB_LANG_CODES`

Audio extraction
- ffmpeg extracts a 16 kHz recognition copy and a separate 24 kHz full-band voice reference. — `orchestrator._run_stage_audio` (lines 615-672); the comment records PESQ 3.11 vs 3.95 for cloning from the 16 kHz copy (8 Oct 2026)
- Background/vocal separation is optional and off by default (`enable_background_audio=False`); when on, a separate `audio-quality` service runs Demucs and the mux stage remixes the bed at gain 0.35 with side-chain ducking. — `config.py` line 104-105; `orchestrator.run_pipeline` lines 398-405; `backend/app/pipeline/enhancements.py` `separate`, `remix`; `services/audio-quality/app/main.py`

Transcription
- faster-whisper, beam 5, word timestamps, VAD filter with 500 ms minimum silence, batched pipeline on CUDA (batch 16); deployed as `large-v3` float16. — `backend/app/pipeline/transcribe.py` `transcribe`, `_get_pipeline`; `docker-compose.gpu.yml` lines 110-111
- Source language is auto-detected unless supplied. — `orchestrator._run_stage_transcribe` (lines 836-837)
- Optional WhisperX alignment and pyannote-style diarization live in the separate `audio-quality` service and are off by default. — `config.py` `enable_alignment=False`, `enable_diarization=False`; `services/audio-quality/app/main.py` `analyze`

Speaker handling
- A built-in speaker analysis (on by default for LatentSync/TBDub jobs) embeds 1.5 s windows with the XTTS speaker encoder, k-means clusters voices (accepts a second voice only at silhouette >= 0.25, max 4 speakers), ties each voice to the on-screen face whose mouth moves most, and re-segments the transcript so no segment crosses a speaker change (max 15 s). — `backend/app/pipeline/speakers.py` module docstring and constants (lines 1-52)
- Face identities come from the LatentSync service (`POST /faces/identities`), which uses InsightFace `buffalo_l`; for TBDub jobs a failure of this call fails the job ("GPU speaker tracking is unavailable"). — `orchestrator._analyze_speakers` (lines 778-796); `backend/app/pipeline/_lipsync/latentsync_client.py` `identities`; `services/lipsync-latentsync/app/latentsync_driver/identities.py`, `.../latentsync/utils/face_detector.py`
- One content-addressed voice reference per source speaker is selected and cached; MOSS/CosyVoice need at least 3 s of aligned clean reference or the job fails. — `backend/app/pipeline/tts.py` `_synthesize_per_segment` (lines 1304-1343)

Translation and review
- Deployed backend is the LLM (`Qwen/Qwen3-30B-A3B-Instruct-2507` via an OpenAI-compatible vLLM endpoint); NLLB-200 distilled 600M remains as the CPU fallback. — `config.py` lines 37-42; `docker-compose.gpu.yml` lines 99-102; `translate.py` `_translate_segment_llm`, `_translate_segment_nllb`
- Translation is per segment, temperature 0.2, with the previous two segments as context (none for lines of three words or fewer), a seconds budget, and for 16 languages a character budget from a per-language characters-per-second table. — `translate._translate_segments` (lines 620-645), `char_budget`, `SPEECH_CHARS_PER_SECOND` (lines 307-315)
- Guards inside translation: retry up to twice when CJK or a neighbouring Indic script leaks in (`quality.stray_script`); retry when a non-Latin-script target comes back mostly in Latin letters (`_left_untranslated`); budget enforcement with up to two re-asks (`_enforce_budget`); a one-off LLM call lists brand/product names to keep in Latin letters (`_source_names`, `_keep_names`). — `translate.py` lines 228-289, 321-356, 488-505
- For the six maya2 languages only (`_CHECKED_ADAPTATIONS = ta, te, mr, gu, bn, kn`) a budgeted line gets a separate LLM meaning check, a rewrite with the faults named, a re-translation from a plain-words paraphrase of the source, and finally an unbudgeted translation. — `translate._keep_meaning` (lines 384-439), `_spelled_out`; `quality.meaning_issues`
- In quality mode a second LLM pass reviews each segment (JSON with translation, changes, unresolved_issues) using two segments either side as context; a revision more than 1.5x longer than source and draft is rejected; the audit is written to `translation.review.json` with the label "same-model contextual revision; not independent validation". — `translate._review_translation` (lines 563-612), `_translate_segments` (lines 650-683), `translate.translate.write_review_audit`
- Deterministic checks: digit sequences must match between source and translation, and every glossary term present in the source must appear in the translation. — `backend/app/pipeline/quality.py` `issues`, `digits`
- A per-job glossary (`options.glossary`, max 100 entries) is passed to translation as "Required terminology". — `backend/app/options.py` `JobOptions`; `orchestrator._run_stage_translate` line 953

Speech synthesis and voice cloning
- `tts_backend=auto` resolves to MOSS when speech QC is enabled, the language is in the MOSS-or-maya list and the profile is quality. — `backend/app/options.py` `quality_voice`
- MOSS-TTS v1.5 runs as a CUDA-only service (BF16 language model, FP32 codec), pinned to model revision `cdd3b911...` and codec revision `3cd226ba...` with per-file checksums; voice cloning from a 1-30 s reference; native duration control by requesting a token count; a `conversational` style adds one instruction string; `max_new_tokens=512`. — `services/tts-moss/app/engine.py` `Engine.__init__`, `render_many`
- 31 MOSS languages are listed in `tts_moss.MOSS_LANGUAGES`; lines in a maya2 language are routed to `tts_maya.synthesize`. — `backend/app/pipeline/tts_moss.py` lines 16-20, `synthesize`
- maya2-native (`maya-research/maya2-native`) is deployed for `bn,ta,te,mr,gu,kn`; it clones from a 3-9.5 s clip plus that clip's Whisper transcript; it has no pace control, so each take is tempo-shifted with ffmpeg `atempo` within 0.87-1.25. — `backend/app/pipeline/tts_maya.py` `CLIP_SECONDS`, `TEMPO`, `reference`, `_paced`; `docker-compose.speed.yml` line 476; `services/tts-maya/app/engine.py`
- On a two-GPU layout a `voice-swap` service unloads the second MOSS replica to load maya2 for a job and restores it 20 s after the last maya2 job. — `backend/app/pipeline/voice_swap.py` `voice_for`, `_restore`; `services/voice-swap/app.py`
- Take selection ("speech bank"): quality mode makes 3 initial takes per line, fast mode 1; up to 3 extra attempts for MOSS and 9 for maya2; fixed reproducible seeds (19, 123, 42 then hashed); takes are generated in parallel across replicas; every take, seed, hash and verification is cached as evidence. — `backend/app/pipeline/speech_candidates.py` `_select` (lines 396-402, 411-419), `_takes`, `_decide`; `config.py` `tts_quality_candidates=3`, `tts_candidate_retry_budget=3`, `tts_maya_retry_budget=9`
- Ranking score (lower is better) = timing pressure + clipping + clicks + deviation from native speed, plus 1.5 x (1 - speaker cosine similarity) using the XTTS speaker encoder, plus 20 x the spoken-timing penalty. — `tts.take_score` (lines 2040-2069), `_speaker_embedding`, `score_take` (lines 1372-1382)
- A per-job pronunciation dictionary (`options.pronunciations`) rewrites the spoken text only; product codes such as XE7740 are spelled as letters plus digit pairs and numbers are spelled out via num2words. — `speech_candidates.spoken_text`, `spell_codes`, `english_numbers`; `tts._synthesize_per_segment` line 1392
- Legacy engines still in the code path: XTTS-v2, F5-TTS, IndicF5, CosyVoice3. — `tts.synthesize` (lines 259-306), `config.py` `tts_backend` literal

Timing fit
- Each line's slot runs to the next segment's start, capped at 1 s past its own end. — `translate._translate_segments` lines 624-629
- Measures, in order: pick a better-timed existing take; `duration_gate.fit` retries (natural delivery, then up to two LLM rewrites fed with measured active-speech seconds); a timeline planner that lets a line start late (max drift 1.5 s, or 0.5 s with the activity gate) and speeds lines up to ceilings of 1.15x preferred, 1.3x hard, 1.5x for slots under 3 s, 1.7x "last resort"; native re-speak at the faster pace before waveform stretch. — `backend/app/pipeline/duration_gate.py` `fit`; `tts._plan_timeline`, `_respeak_faster`, lines 1776-1836; `config.py` lines 116-142
- Spoken-timing gate compares Silero VAD activity of source and translated line: finish within +/-0.5 s, added pauses <= 0.6 s, longest pause <= max(0.8 s, source longest + 0.6 s). — `duration_gate.assess`; `config.py` `tts_spoken_finish_tolerance_seconds`, `tts_pause_tolerance_seconds`
- If a time-compressed line no longer reads back as its script, the fit is eased to half the compression and then none; the line then ends late and is flagged for timing review. — `tts._ease_fit` (lines 1898-1927)

Speech verification
- Two independent recognizers: Qwen3-ASR 1.7B (revision `7278e1e7...`) with the Qwen3 forced aligner (revision `c7cbfc20...`) in the `speech-qc` service, and the backend's resident Whisper. Neither is given the expected text; Whisper gets only a script-convention prompt. — `speech_candidates.verify` (lines 291-333), `recognize`, `SCRIPT_PROMPTS`; `services/speech-qc/app/main.py`
- Pass rule: Qwen transcript equals the script exactly after normalisation (NFKC, numbers and product codes spelled, punctuation and spacing removed) and Whisper does not confidently contradict it (all word probabilities >= 0.8 with a mismatch). — `speech_candidates.verify`, `normalized`
- Qwen covers 29 languages; for the others (Hebrew, Swahili and the ten Indic languages) Whisper is the only listener and every take is marked for review. — `speech_candidates.QWEN_LANGUAGES`, `verify` lines 303-306
- Near-match acceptance: if no take matches exactly, the closest take is accepted and flagged when character similarity is >= 0.90 (>= 0.85 for Whisper-only Indic languages); Indic languages also compare romanised text and a hand-built phonetic matcher for English names heard in Indic script. — `speech_candidates.accept_near`, `closeness`, `_names_ratio`, `_names_as_written`, `_said`; `config.py` `tts_near_match_ratio`, `tts_near_match_ratio_single`
- Automatic delivery screening per line (quality profile): Distill-MOS 0.9.1 (advisory only), TorchFCPE pitch, waveform repetition, clipping and click rates, each compared with the source utterance; flags are `unexpected_sustained_pitch`, `unexpected_phrase_interruption`, `repeated_waveform_blocks`, `clipping`, `clicks`. — `backend/app/pipeline/speech_quality.py` `assess`; `services/speech-qc/app/quality.py`; `services/speech-qc/quality-requirements.txt`
- The fitted waveform is verified again, and after mux every utterance is cut from the decoded AAC of `final.mp4` and verified a third time, with one retry using up to 100 ms of real edge context. — `tts._synthesize_per_segment` lines 1849-1862; `backend/app/pipeline/delivery_review.py` `review`, `recognition_window`

Lip-sync
- Deployed renderer: TBDub Student (2 denoising steps, 512 px crops, BF16), pinned by source revision and checkpoint SHA-256; a Teacher variant (16 steps default, "~8x the time" per code comment) is selectable. — `services/lipsync-tbdub/app/engine.py` lines 15-28; `config.py` `tbdub_variant`, `tbdub_teacher_steps`; `backend/app/pipeline/_lipsync/tbdub_client.py` `expected_model`
- Rendering is per speech span, in windows (8 s default, 3 s floor) cut from the source as lossless files; windows render in parallel across replicas (`TBDUB_MAX_PARALLEL_WINDOWS` 7 in the speed overlay); joins are moved into pauses of the new speech and cross-faded; frames outside speech pass through untouched; output is forced to 25 fps. — `backend/app/pipeline/streaming.py` module docstring, `render_windows`, `_pause_windows`, `_render_span`, `_parallel_tbdub_windows`, `FPS = 25`; `docker-compose.speed.yml` lines 479-485
- The speed overlay compiles the model (`TBDUB_COMPILE=1`) and sets `TBDUB_AUTOMATIC_RETAKES=0`, so the render-retake logic is off on that line. — `docker-compose.speed.yml` lines 24, 481
- Render retake logic (when enabled): a window with 3 or more temporal discontinuity flags is rendered once more with another seed and kept only if it has fewer flags and no extra texture flags; "selection_is_perceptual: False". — `backend/app/pipeline/render_review.py` `render`, `severity`, `compatible`
- LatentSync 1.6, MuseTalk 1.5 and Wav2Lip remain as selectable backends. — `backend/app/pipeline/lipsync.py` `run`

Face restoration
- A FlashVSR+ service enlarges the face crop and restores detail; the TBDub engine calls it when `FACE_RESTORE_URL` is set, at strength 1.0 by default, keeping the mouth interior as rendered (`FACE_RESTORE_PROTECT_MOUTH=1`). One restorer is paired with each renderer in the speed overlay. — `services/face-restore/app/main.py` docstring; `services/lipsync-tbdub/app/engine.py` lines 246, 297-341; `docker-compose.speed.yml` lines 26-28, 112-318

Mux, watermark, delivery
- ffmpeg mux with a visible corner text watermark ("AI-translated", on by default) and a metadata comment; NVENC `h264_nvenc` preset p6, CQ 16; the mux fails rather than fall back to software encoding on CUDA hosts. — `backend/app/pipeline/watermark.py` `_drawtext_filter`, lines 72-76, 174-175; `config.py` `watermark_text`, `enable_watermark`
- `enable_c2pa` exists as a setting but appears nowhere else in backend, services, frontend or scripts. — `config.py` line 330; grep for `c2pa` returned only that file
- Streaming delivery: an HLS EVENT playlist (`stream.m3u8`) grows as each rendered window and passthrough gap is published; events carry head-start numbers so the player can decide when playback can start without stalling. — `streaming.Playlist`, `head_start_ready`, `StreamJob._publish`; `frontend/app/components/StreamPlayer.tsx`
- Progress is delivered by server-sent events per job. — `backend/app/api/stream.py`; `backend/app/events.py`

UI and API
- Next.js frontend with an upload page (mode, language, voice engine pickers), a pipeline view, a result player, a finished-jobs list, a webcam page and a "Translation studio". — `frontend/app/page.tsx`, `frontend/app/components/*`, `frontend/app/live/page.tsx`, `frontend/app/studio/page.tsx`
- Studio: edit transcript or translation text, change glossary/pronunciations/engine, and create an immutable revision job that reuses upstream checkpoints (`POST /jobs/{id}/revise`); "Retry from checkpoint"; delete; SRT/VTT export; zip bundle. — `backend/app/api/studio.py` `revise`, `subtitles`, `export_subtitles`, `bundle`; `frontend/app/studio/page.tsx` lines 42-93
- Optional bearer-token accounts with per-owner job and storage quotas. — `backend/app/security.py` `authenticate`; `backend/app/operations.py` `check_capacity`

GPU layout
- The speed overlay defines six TBDub renderers, six face restorers, seven MOSS replicas and one maya2 service across the eight GPUs, grouped into sets of two renderers plus two voices; one job holds one set, and the "fast" lane semaphore allows as many concurrent jobs as there are sets. — `docker-compose.speed.yml` (container list, `STREAM_GPU_SET_SIZE` default 2, lines 469-485); `backend/app/gpu_sets.py` `sets`, `lease`; `orchestrator.run_pipeline` lines 344-347
- Whisper, the XTTS speaker encoder and translation calls are serialised by a process-wide "speech lock". — `orchestrator.speech_lock`, `run_pipeline` lines 410-427; `backend/app/scheduler.py`

### Inferences
- The count "37 target languages" equals 31 MOSS plus 6 maya2 (`tts_moss.LANGUAGES`). The API accepts four more codes (ml, pa, or, as) because validation uses `NLLB_LANG_CODES`; for those `quality_voice` does not select MOSS and `auto` would fall to the legacy IndicF5 path. I did not find a guard that rejects them up front, so a job in those languages probably fails late or uses an unlicensed-for-commercial legacy voice.
- Because all three video modes now map to the same renderer and the span pipeline, "fast" vs "quality" differ mainly in the number of speech takes, the review pass and the screening gates, not in the renderer.
- The pipeline depends on XTTS (speaker encoder) and the LatentSync service (face identities) even when MOSS and TBDub produce the output; both are extra resident models and extra licences on the critical path.

### Gaps
- I did not read `services/lipsync-tbdub/app/engine.py` beyond its header and the restore call, `backend/app/pipeline/windowed.py`, `stabilize.py`, or most of `streaming.py`'s seam code; details of compositing, colour handling and seam blending are not reviewed here.
- The actual environment on the host (which overlays and env overrides are applied) was not inspected; settings quoted are compose defaults.

## Quality gates and how they fail (hard failure vs flag for review)

### Takeaway
Most gates are fail-closed: translation review, glossary terms, speech content, automatic speech screening, final-encode content, and any infrastructure mismatch raise an exception that fails the whole job. Only timing and a near-match on speech content are soft (flagged) by default. One bad line can therefore fail a whole job at at least six points.

### Cited Findings

Hard failures (job status becomes `failed`; any exception in a stage propagates through `run_pipeline`'s `except Exception`, lines 448-454)
- Translation: any segment with a non-empty `unresolved_issues` list from the LLM reviewer, or a digit mismatch, or a missing glossary term raises `TranslationError` after writing the translation ("edit the saved translation and review its audit before regenerating"). — `translate.translate` lines 791-802; `_translate_segments` lines 673-674
- Translation: a review reply that cannot be parsed as JSON raises `TranslationError("translation quality review failed")`. — `translate._review_translation` lines 611-612, `_parse_review`
- Translation: stray-script characters after two retries; empty translation. — `translate._translate_segment_llm` line 496; `_translate_segments` line 649
- LLM unavailable or queue timeout (10 s admission wait, 120 s request timeout) raises through as a translation failure; I found no retry/backoff in the client. — `backend/app/llm.py` `chat`, `_admission`; `config.py` `llm_queue_timeout_seconds`, `llm_timeout_seconds`
- Speech: no take of a line passes content verification (or the near-match threshold) within the budget: "No complete verified utterance within the bounded candidate budget". — `speech_candidates.choose`, `_decide` lines 585-593; wrapped as `TTSError` in `tts.py` line 1431
- Speech: a line fails automatic screening after fitting: "fitted speech fails automatic screening; see quality-review.json". — `tts._synthesize_per_segment` lines 1871-1873
- Speech: no timeline plan fits even at 1.7x: "segment N needs X s in a Y s slot ... No speech was discarded". — `tts._synthesize_per_segment` lines 1810-1816
- Speech: final fitted waveform fails content verification even uncompressed. — `tts._ease_fit` line 1927
- Speech: fewer than 3 s of clean reference for a speaker. — `tts.py` line 1342
- Verifier/voice/renderer returns evidence with the wrong policy, revision, checksum, device or `cpu_offload` flag: "Speech verifier returned incompatible or unverified evidence", "Unverified MOSS output or incompatible GPU service". — `speech_candidates.recognize` lines 253-257; `tts_moss.synthesize` lines 126-133; `tts_maya._verified`; `speech_quality.valid`; `duration_gate.activity.valid`
- Face tracking unavailable on a TBDub job. — `orchestrator._analyze_speakers` line 794
- Delivery review after mux: any utterance in the encoded file that fails content verification, duplicate or missing presentation timestamps, or audio/video durations differing by more than 0.15 s. — `delivery_review.review` lines 113-114, `video_packets` line 36, line 59
- Mux on a CUDA host without NVENC. — `watermark.py` line 175
- In the span pipeline the next span's speech is only started after the current span passes, and a failed span stops the job even though earlier HLS pieces were already published. — `streaming.StreamJob.run` (comment "a failed utterance cannot drain minutes of queued speech before the error is reported")

Soft outcomes (job completes; line flagged)
- Spoken-timing gate failure: writes `segment-N.timing-review.json` and sets `timing_review_required`; fails the job only when `DELIVERY_GATE_STRICT=true` (default false). — `tts.py` lines 1838-1848; `delivery_review.review` lines 115-122; `config.py` `delivery_gate_strict`
- Delivered-file timing and screening failures are counted in `delivery_review.json` and fail the job only in strict mode. — `delivery_review.review` lines 118-122
- Near-match speech (similarity >= 0.90 / 0.85), Whisper-only languages, and Qwen-match-with-Whisper-disagreement pass with `review_required: True`. — `speech_candidates.accept_near`, `verify` line 332
- Speed above ceilings is logged and marked `last_resort` in the timing file. — `tts.py` lines 1875-1877
- Pre/post stabilisation failures are soft ("shaky video is better than no video"). — `orchestrator._run_stage_stabilize`, `_run_stage_poststabilize`
- Loudness normalisation failure is logged and ignored. — `tts.synthesize` lines 377-380
- Lip-sync discontinuity and texture flags are diagnostics recorded in `quality_report.json`; they never fail a job. — `render_review.render`; `streaming.StreamJob.run` report block

Where flags surface
- `quality_report.json` (counts of sped-up, last-resort, early-finish, content-uncertain, timing-failed, screening-failed lines and source-mouth fallback frames), `delivery_review.json`, `translation.review.json`, per-line `selection.json` and `*.evidence.json`. — `streaming.StreamJob.run` report; `delivery_review.review`; `translate.write_review_audit`; `speech_candidates._decide`
- The UI links the quality report and shows counts. — `frontend/app/components/TranslationQuality.tsx`

### Inferences
- The fail-closed design explains the coordinator's observation that retries dominate TTS time (10-200 s) and that Indic lines dense with product names failed about 11 times in 12 before the 9 December checker change: an exact-string ASR match is the acceptance test, and for the six Indic languages only Whisper listens.
- For a short demo clip a single hard failure means no output; there is no "deliver with the best available take and flag it" path for content, screening or reviewer-uncertainty failures. `_ease_fit`, `accept_near` and the soft timing gate show the project has been moving individual gates from hard to soft one at a time in December.
- The LLM reviewer's `unresolved_issues` list is free text produced by the same model that translated; making any non-empty list a hard failure ties job success to model verbosity. The Tamil truncation fix in `_parse_review` (a cut-off reply becomes an "unresolved issue" and therefore a failed job) is an example.
- Recovery exists: the saved translation can be edited in the studio and a revision resumes from checkpoints (`studio.revise`), so a hard failure is not a total loss, but it requires a human at the keyboard.

### Gaps
- No failure-rate statistics are stored in the repository; I could not determine what fraction of jobs fail at each gate. The SQLite `metrics` table only stores stage durations and queue time (`state_store.metric`).

## What it does not do that dubbing systems commonly do (each checked in code)

### Takeaway
Several items I expected to be missing exist (source separation, multi-speaker voices, editable transcript and re-dub, glossary, pronunciation dictionary, subtitle export, resumable jobs). Truly absent are emotion/prosody transfer, objective translation-quality scoring, an in-pipeline lip-sync quality score, live/simultaneous translation, clause-level alignment, and standard observability.

### Cited Findings

Present (sometimes off by default)
- Background music/noise preservation via source separation: implemented, optional, off by default; Demucs in a separate service, remix with ducking. — `enhancements.separate`, `remix`; `config.py` `enable_background_audio=False`; `services/audio-quality/app/main.py`
- Multi-speaker voices and faces: implemented and on by default (up to 4 speakers). — `speakers.py`; `tts.py` lines 1304-1343
- Editable transcript and translation with re-dub from checkpoints: implemented as whole-job revisions. — `studio.revise`
- Per-line re-take with listener feedback: implemented (`speech_reviews` with rejected/preferred waveform hashes and style; unaffected lines keep their audio byte-for-byte). — `options.SpeechReview`; `streaming.span_speech_options`, `protect_unreviewed_lines`; `studio.listening_only_revision`
- Glossary and pronunciation dictionary: implemented per job, entered as raw JSON in the studio; pronunciation profiles are kept in browser localStorage. — `options.JobOptions`; `frontend/app/studio/page.tsx` lines 84-89
- Subtitle export (SRT and WebVTT, using spoken start/end times) and a zip bundle. — `studio.subtitles`, `bundle`
- Resumable jobs: stage checkpoints, queued-job recovery after restart, per-span and per-window content-addressed caches. — `orchestrator.recover_jobs`, `execute`; `streaming._cached_output`, `_record_output`
- Progressive delivery of a recorded clip (HLS while rendering). — `streaming.py`
- Visible watermark and metadata disclosure. — `watermark.py`

Absent or only nominal
- Emotion or prosody transfer: no occurrence of "emotion" or "prosody" in `backend/app`, `services`, `frontend/app` or `scripts`. The only style control is a `neutral`/`conversational` switch that adds one instruction sentence to MOSS; maya2 has no style control. — grep result; `services/tts-moss/app/engine.py` `render_many` (`instruction`); `tts_moss.py` comment line 19
- Objective translation-quality scoring: no COMET, xCOMET, MetricX, BLEU or chrF anywhere in backend, services, frontend or scripts. Translation quality rests on the same-model review and digit/glossary string checks. — grep result; `translate._review_translation`; `quality.issues`
- Lip-sync quality scoring in the pipeline: none. SyncNet-style scoring exists only in offline A/B scripts for LatentSync. The pipeline's video checks are temporal-discontinuity and texture proxies. — grep result (`scripts/ab/score_quality.py`, `scripts/ab/analyze.py` only); `render_review.py`
- Live or simultaneous translation: none; the webcam path records, stops, then submits a file. — `frontend/app/live/page.tsx`; Doc: `webrtc-translation-review-2026-12-07.md` ("The project does not yet have a measured capture-to-playout service level")
- Human review workflow: there is no reviewer queue, assignment, approval state or sign-off; review is a single user editing JSON/text in the studio and reading report files. — `studio.py` routes; `frontend/app/studio/page.tsx`
- Standard observability: no Prometheus, OpenTelemetry or statsd. `/metrics` returns JSON aggregates of stage seconds from SQLite plus an `nvidia-smi` sample; logging is `logging.basicConfig` text. — grep result; `backend/app/api/diagnostics.py` `metrics`; `backend/app/operations.py` `resource_sample`; `backend/app/main.py` line 19
- C2PA provenance: flag only, no implementation. — `config.py` `enable_c2pa`
- Clause- or word-level alignment between source and translated speech (so gestures match words): not implemented in the branch pipeline; listed as open work. — Doc: `docs/gpu/translation-timing-2026-10-08.md` "Next work" item 2; `quality-voice-upgrade-2026-10-08.md` unchecked item "Add clause-level timing"
- Source frame rate preservation: output is fixed at 25 fps. — `streaming.FPS`; Doc: `webrtc-translation-review-2026-12-07.md` (59.94 fps and ~30 fps HDR sources exported at 25 fps 8-bit)
- Long-form input: default cap is 60 s per clip. — `config.py` `max_video_duration_seconds`
- Speaker-count robustness beyond four speakers, overlapping speech handling: `MAX_SPEAKERS = 4`; clustering is k-means on embedding windows, not an overlap-aware diarizer. — `speakers.py` constants and docstring
- Translation memory, document-level terminology consistency across jobs, formality/register controls: no code found (only the per-job glossary).

### Inferences
- The studio features are engineering-complete but operator-grade: glossary and pronunciations are JSON text areas, and re-takes are addressed by waveform SHA-256, so a non-technical reviewer could not use them as they stand.
- Because background separation is off by default and the cloned voice is generated dry, the default output replaces all original audio during speech; music or ambience under speech is lost unless the option is turned on.
- The absence of any learned audio-visual sync score means lip-sync quality is currently unmeasured in production runs; the project documents say the same ("A learned audio/visual synchrony gate ... remain research work", Doc: `continuous-dubbing-2026-10-08.md`).

### Gaps
- I did not verify whether the December working-tree documents describe an emotion or singing feature on another branch (`singing-and-trailer-booth-review-2026-12-08.md` was not read).

## Engineering health

### Takeaway
Strong on reproducibility and evidence-keeping (pinned revisions, checksums, cached evidence, provenance), weak on maintainability and operational maturity: very large functions, about 150 settings across seven compose overlays, tests that are not running in CI, no service tests in CI at all, no retry on the LLM client, and licence problems on two models that are still on the critical path.

### Cited Findings

Size and complexity
- `backend/app/pipeline/tts.py` is 2,795 lines; `_synthesize_per_segment` alone is 706 lines (1192-1897) with nested closures (`speak_line`, `generate_take`, `candidate`, `score_take`, `duration_take`, `retake`). `_get_indicf5` is 239 lines. — line counts from the branch
- `orchestrator.py` 1,442 lines, `streaming.py` 1,164 lines (`_render_span` 143 lines, `_parallel_tbdub_windows` 136 lines), `translate.py` 803, `speech_candidates.py` 606 (with `_select` defining ten nested functions). — line counts
- Dead or legacy paths remain in the live module: XTTS, F5-TTS, IndicF5, CosyVoice3, Wav2Lip, MuseTalk, LatentSync, NLLB; module docstrings are stale (`tts.py` header calls MOSS "experimental"; `lipsync.py` says "Four backends"; `transcribe.py` says "CPU int8"; `JobState.tts_backend` comment says "xtts | f5tts"). — `tts.py` lines 1-7; `lipsync.py` lines 1-27; `transcribe.py` line 1; `orchestrator.py` lines 67-69
- Style is inconsistent: the December modules use dense one-line statements and semicolons (`speech_quality.py`, `duration_gate.py`, `services/tts-moss/app/engine.py`), which makes review hard. — those files

Configuration sprawl
- `backend/app/config.py` `Settings` is 356 lines with roughly 150 fields, about 45 of them `tts_*` and 20 `tbdub_*`/`stream_*`; many interact (three speed ceilings plus last-resort, four retry budgets, two near-match ratios). — `config.py`
- Eleven compose files (`docker-compose.yml`, `.gpu`, `.tts-quality`, `.performance`, `.speed`, `.quality`, `.restore`, `.lipsync-quality`, `.assistant`, `.avatar`, `.llm`) are layered; the renderer has further env-only switches (`FACE_RESTORE_*`, `TBDUB_COMPILE`, `TBDUB_ENCODER`) outside the settings class. — repository top level; `services/lipsync-tbdub/app/engine.py`
- Cache keys include a dump of all `tts_*` settings, so any settings change invalidates speech caches. — `streaming.synthesize_span` (`speech_settings`)

Tests and CI
- Test functions on the branch: 304 in `backend/tests` (39 files), 55 under `tests/`, 22 in `services/lipsync-tbdub/tests`, 10 in `shared/tests`, 4 in `services/tts-moss/tests`, 3 in `services/speech-qc/tests`. — `git grep` count of `def test_`
- CI (`.github/workflows/checks.yml`, "CPU checks") runs `shared/tests backend/tests services/lipsync-latentsync/tests tests/research`, the WebRTC service tests, a frontend build plus Playwright e2e and `npm audit`, and `tests/media services/musetalk/tests`. — `.github/workflows/checks.yml`
- The backend job installs only `backend/requirements-test.txt` (pytest, pydantic-settings, fastapi, httpx, sse-starlette, python-multipart); numpy is declared in `backend/pyproject.toml` (`numpy<2`) but not in the test requirements, while 11 backend test files import numpy or soundfile. — `backend/requirements-test.txt`; `backend/pyproject.toml` line 33
- The tests for the three services that define the deployed line (`services/lipsync-tbdub/tests`, `services/tts-moss/tests`, `services/speech-qc/tests`) are not in any CI job; there are no tests for `tts-maya`, `face-restore` or `voice-swap`. — `checks.yml` pytest paths; branch file list
- All CI is CPU-only with mocks; no GPU job, no end-to-end pipeline test with real models. Doc: "The local CPU test environment uses mocks and synthetic waves/tensors; it is not evidence of GPU media quality." — `checks.yml`; `docs/gpu/continuous-dubbing-2026-10-08.md`
- `/ready` reports `"gpu_validation": "pending"` as a constant. — `backend/app/api/diagnostics.py` `ready`

Error handling
- Stage functions follow one pattern: mark FAILED, persist, re-raise; the job-level handler records `"{ExceptionType}: {message}"` as the job error. Error messages are specific and actionable. — `orchestrator._run_stage_*`, `run_pipeline` lines 448-454
- Cancellation waits for native inference to finish before releasing GPU leases. — `orchestrator.blocking_call`
- No retry or backoff on LLM, voice, verifier or renderer HTTP calls (plain `urllib.request.urlopen`); a transient service error is a job failure. The exception is the first TTS take loop (`tts_segment_retries`, set to 3 in the GPU compose) which is bypassed when the speech bank is on (`initial_attempts = 1 if bank_enabled`). — `tts_moss.synthesize`; `speech_candidates.recognize`; `llm.chat`; `tts.py` line 1452
- A service restart during inference marks running jobs failed ("submit again to retry"); only queued jobs resume. — `orchestrator.recover_jobs`
- Known incident classes recorded in docs: backend container losing CUDA/NVML and an NVDEC "CUDA error 100" needing container restarts. — Doc: `docs/gpu/speech-listening-review-2026-10-09.md` "Test recovery and limits"

Logging and metrics
- Plain-text logging; per-stage seconds and queue seconds in SQLite with 30-day retention; `/metrics` JSON; rich per-job JSON evidence files. No per-gate counters, no failure taxonomy, no dashboards. — `state_store.metric`, `metrics`; `diagnostics.py`
- Stage ETA is a static realtime-factor table (`tbdub_realtime_factor=4.0`). — `lipsync.realtime_factor`; `config.py`

Reproducibility
- Pinned by revision and checksum, verified at load and again on every response: MOSS model and codec, Qwen3-ASR and aligner, Silero VAD v6.2.3, Distill-MOS and FCPE weights, TBDub source revision and checkpoint SHA-256, CosyVoice revision. — `services/tts-moss/app/engine.py` `validate`; `services/speech-qc/app/main.py` `verify_snapshot`; `duration_gate.py` constants; `speech_quality.py` constants; `tbdub_client.py` `CHECKPOINTS`
- Weaker pins: maya2 is loaded by repo name and the service reports whichever single snapshot is in the cache (the backend then compares it with `tts_maya_revision`); Whisper is loaded by name (`large-v3`) with no revision; the LLM is identified by model name only; the FlashVSR+ pin was not checked. — `services/tts-maya/app/engine.py` `_revision`; `transcribe._get_model`; `config.py` `llm_model`
- Seeds are fixed and recorded per take; MOSS batched takes are designed to reproduce single-take audio. — `speech_candidates._select.slot`; `services/tts-moss/app/engine.py` `render_many` docstring
- Job provenance records only a short allow-list of settings; `RELEASE_ID` defaults to "local-unreleased" and the model manifest hash to "unverified". — `operations.provenance`
- Deployment mounts service source read-only from the repo checkout (`./services/face-restore/app:/app/app:ro`), so the running code is whatever is checked out on the host. — `docker-compose.speed.yml` lines 128, 154

Licence hygiene
- Repository licence is Apache 2.0. — `README.md` lines 175-177
- Documented as non-commercial: XTTS-v2 weights (CPML), F5-TTS weights (CC-BY-NC 4.0), Wav2Lip checkpoint (CC-BY-NC 4.0). — Doc: `docs/models.md` lines 46-49, 93-96, 158; `config.py` line 160; Doc: `docs/gpu/README.md` line 108
- XTTS is still on the MOSS/TBDub path: its speaker encoder scores takes (`tts._speaker_embedding` calls `_get_xtts()`) and drives speaker clustering (`speakers.embed_windows`). — `tts.py` lines 2018-2031; `speakers.py` lines 54-60
- InsightFace `buffalo_l` is still on the path for face identities and tracking via the LatentSync service. Doc: "Its public pretrained-model terms restrict use to non-commercial research." — `services/lipsync-latentsync/app/latentsync/utils/face_detector.py`; `.../latentsync_driver/identities.py`; Doc: `webrtc-translation-review-2026-12-07.md` "Model permissions for public demonstration"
- Claimed Apache-2.0 in the repository: TBDub code and both weight sets (Doc: `webrtc-translation-review-2026-12-07.md`), FlashVSR+ (`services/face-restore/Dockerfile.gpu` line 1), maya2-native (`services/tts-maya/Dockerfile.gpu` line 1).
- Other licence notes in docs: Fish S2 Pro is research-licence only and was trialled but not integrated; IndexTTS 2.5 weights need separate authorisation above thresholds; MuseTalk weights refer commercial use to the HDTF owner; LatentSync 1.6 is OpenRAIL++; SeamlessStreaming weights are CC-BY-NC; VidDub excluded for licence. — Doc: `docs/gpu/quality-voice-upgrade-2026-10-08.md` table; Doc: `webrtc-translation-review-2026-12-07.md`
- MOSS and maya2 load custom model code (`trust_remote_code=True` for MOSS; the code files are among the checksummed files). — `services/tts-moss/app/engine.py` lines 36-39

Security posture (brief)
- Auth is optional and off by default (empty token map means everyone is "local"); services accept file paths and check they are inside the jobs volume. — `security.authenticate`; `services/speech-qc/app/main.py` `checked_path`
- The two-GPU stack generator writes resolved secrets into its output file and warns not to commit it. — `scripts/two_gpu_stack.py` docstring

### Inferences
- The CI failure is a one-line fix (add numpy and soundfile to `backend/requirements-test.txt` or install the package extras), but its existence means roughly 300 backend tests, including all the December gate logic (`test_maya_fit.py`, `test_heard_names.py`, `test_speech_candidates.py`), have had no automated signal during the period of fastest change.
- The licence position stated in project memory ("licensed models cover 31 target languages; XTTS/F5/Fish non-commercial") is undermined by XTTS and InsightFace remaining as scoring and tracking components; replacing the speaker encoder and the face identity model are prerequisites for a clean commercial claim. The December document says the same.
- `_synthesize_per_segment` mixes five engines, three gate families and caching in one function; most December fixes (e.g. `_ease_fit`, maya budgets, near-match thresholds) are added special cases keyed on language sets (`ROMANIZED_LANGUAGES`, `_CHECKED_ADAPTATIONS`, `FIRST_LANGUAGES`, `QWEN_LANGUAGES`, `_OTHER_SCRIPTS`), which is a maintainability and regression risk as languages are added.
- The phonetic name matcher (`_said`, `_frame`, `_names_as_written`) is a hand-tuned heuristic calibrated on one day's Kannada/Bengali takes; it loosens the content gate for exactly the lines (product names) where a mispronunciation matters most to a vendor demo. Its false-accept rate is unmeasured.

### Gaps
- I did not run the tests or CI, so the exact collection error and pass rate are not verified here.
- Licences of TBDub, maya2 and FlashVSR+ are as claimed in repository comments and documents; I did not read upstream licence texts (no web access by design).
- Dependency licence scanning (Python/npm packages) is not present in the repository as far as I searched; `npm audit` covers vulnerabilities only.

## What the project's own documents say about measured quality, performance, known issues and plans

### Takeaway
The documents are candid and consistently say the same thing: automated checks are proxies, nothing is certified by human listening or viewing, rendering dominates time, and the acceptance evidence is one two-minute English-to-Spanish two-presenter clip. All measured results in committed documents date from 3-9 October 2026 and pre-date the December renderer, voice and language changes.

### Cited Findings

Measured performance (documents)
- Rendering a 120.04 s clip fell from 491.60 s to 234.41 s with three TBDub renderers (2.10x), 260.79 s including mux and delivery review; speech was reused, so ASR, translation and TTS are excluded. "A fresh 30-minute end-to-end benchmark remains necessary." — Doc: `docs/gpu/performance-2026-10-09.md`
- TTS fixed-script trial, 19 Spanish lines: MOSS median RTF 0.433, mean speaker-embedding similarity 0.651, max duration error 0.12 s, 23.51 GiB peak; CosyVoice3 RL RTF 0.315, similarity 0.735, max duration error 3.18 s; Fish S2 Pro RTF 1.090, similarity 0.559. ASR "confidently verified 6/19 fixed MOSS takes and 4/19 Cosy takes". — Doc: `docs/gpu/quality-voice-upgrade-2026-10-08.md` "Measured speech comparison"
- Two-minute MOSS app render: TTS 143.0 s (later 82.08 s with cached first takes), rendering 394.3 s / 372.76 s; 9 then 13 of 19 lines with uncertain ASR; 27 then 22 motion review timestamps. — Doc: same file
- Speech screening cost: 84 quality measurements in 2.044 s, warm median 15.55 ms. — Doc: `docs/gpu/automatic-speech-screening-2026-10-09.md`
- Early same-GPU tests: 25.7-26.5 s for an 8 s crop with TBDub Student, about 190 s with a 30-step Teacher. — Doc: `webrtc-translation-review-2026-12-07.md` (working tree)
- Earlier baselines (3 Oct): 52 s fixture, MuseTalk 120.6 s total, LatentSync on four GPUs 271.2 s; rendering was 79.5% and 91.1% of total. — Doc: `docs/gpu/research-and-experiments.md` section 1

Measured quality (documents)
- Acceptance run (8 Oct): all 19 lines passed content checks from 58 takes; 0 failed content checks and 2 listening flags in the final encode; 11 temporal review points remained. — Doc: `docs/gpu/continuous-dubbing-2026-10-08.md` "Acceptance evidence"
- The VAD-based timing gate found five timing failures among 19 lines that file-length checks had missed; after repair, 19/19 passed with a largest ending difference of 0.3294 s. — Doc: `docs/gpu/spoken-duration-gate-2026-10-08.md`
- A user heard a stutter and a "sung" question that both ASR and timing gates had passed; this motivated the pitch/pause/repetition screening. Distill-MOS "scored the rejected sung question above the preferred take, so MOS never decides selection". — Doc: `docs/gpu/speech-listening-review-2026-10-09.md`; `automatic-speech-screening-2026-10-09.md`
- LatentSync turned-head challenge kept the original mouth on 68.5% of frames; this drove the move to TBDub. — Doc: `docs/gpu/translation-quality-2026-10-08.md`
- Timing refinement: total early finish 8.050 s to 4.244 s; lines ending more than 0.5 s early 6/19 to 3/19. — Doc: `docs/gpu/translation-timing-2026-10-08.md`
- Encoder change: mean face SSIM 0.99115 to 0.99266 on eight paired samples. — Doc: `performance-2026-10-09.md`

Stated limits and known issues (documents)
- "Passing automated checks does not certify human realism or production readiness." / "These rules are risk proxies, calibrated on a small sample." / "Human listening review remains necessary." — Doc: `continuous-dubbing-2026-10-08.md`; `automatic-speech-screening-2026-10-09.md`
- Translation review is "a same-model safeguard, not independent human review". — Doc: `translation-timing-2026-10-08.md`; echoed in `translate.py` and `quality.py` docstrings
- Checklist item still open: "Complete listening acceptance and default promotion." — Doc: `quality-voice-upgrade-2026-10-08.md` "Implemented checklist"
- HDR/10-bit and high-frame-rate sources are converted to 8-bit 25 fps; an early HDR trial produced orange highlights. — Doc: `webrtc-translation-review-2026-12-07.md`
- Face identity scan runs after Whisper while holding the speech lease; each window is cut to a lossless file and decoded again by the renderer. — Doc: `webrtc-translation-review-2026-12-07.md` section 2
- `docs/limitations.md` and `docs/architecture.md` still describe the CPU-era build (stages 4-6 "not implemented yet", "Single-speaker only", "No auth"). — Doc: `docs/limitations.md`
- `docs/gpu/mode2-batch.md` still describes quality mode as LatentSync 1.6 + CodeFormer + NLLB/XTTS, which no longer matches `modes.py`. — Doc: `docs/gpu/mode2-batch.md`; `backend/app/modes.py`

Planned or proposed work (documents)
- A listening/visual test set with unseen speakers, names, numbers, head turns, facial hair, speaker switches; tune score weights against human judgments. — Doc: `continuous-dubbing-2026-10-08.md` "Further work"
- A validated audio-visual synchrony model, learned identity comparison, beard segmentation. — Doc: same
- Clause-level timing with source word anchors; carrying render context across windows; pose-aware renderer routing; operator rejection of individual windows. — Doc: `translation-timing-2026-10-08.md`; `quality-voice-upgrade-2026-10-08.md`; `translation-quality-2026-10-08.md` "Remaining qualification queue"
- Evaluation protocol proposal: 24-40 consented real clips, blind paired listening by target-language speakers, at least 30 paired runs, 100+ jobs for p95; promotion needs >= 20% lower median latency plus a positive blind preference. — Doc: `research-and-experiments.md` section 6
- Candidate models listed for trial: TranslateGemma 12B/27B for translation, VoxCPM2, Qwen3-TTS, IndexTTS 2.5, Chatterbox for voice, Lip Forcing 14B and X-Dub for rendering, Voxtral realtime and Qwen3-ASR streaming for ASR. — Doc: `research-and-experiments.md` section 4; `quality-voice-upgrade-2026-10-08.md`; `webrtc-translation-review-2026-12-07.md`
- Latency proposals: start face identity scan in parallel with ASR, pass source handles instead of re-encoded window files, prioritise the first playable clause, duration prediction before synthesis, incremental (simultaneous) translation as research. — Doc: `webrtc-translation-review-2026-12-07.md` sections 1-2
- Replace non-commercial components (InsightFace identity scanner, XTTS speaker encoder) before public/commercial use. — Doc: `webrtc-translation-review-2026-12-07.md`

### Inferences
- The evidence base is narrow: nearly every quality number comes from one 120 s English-to-Spanish clip of two known presenters, iterated on repeatedly, with thresholds tuned on it. The 31 MOSS languages and six maya2 languages added on 7-10 December have no committed measurements at all; only code comments record them (e.g. characters-per-second table "Tamil, Bengali and Kannada were run end to end with these; te, mr and gu were not", `translate.py` lines 310-314).
- The documents' own proposed evaluation protocol (blind paired human review on a held-out corpus) has not been carried out, which matches the coordinator's statement.
- Documentation drift is material: the top-level `docs/*.md` and `mode2-batch.md` describe a different system from the one on the branch, so a newcomer reading docs first would be misled.

### Gaps
- `docs/gpu/plan-2026-10-04-use-cases.md`, `tbdub-evaluation-2026-10-08.md`, `quality-voice-fixes-2026-10-08.md`, `speakers.md`, `streaming-translation.md` and `docs/models.md` were not read in full; only licence lines and cross-references were checked.
- No document records failure rates, retry counts by language, or cold-start behaviour for the December line.

## Strengths, weaknesses, risks and bottlenecks (synthesis for the report writer)

### Takeaway
The project's distinctive strength is verification depth and honesty of evidence; its main weaknesses are latency (lip-sync and retry-driven TTS), brittleness (many hard gates built on exact ASR matching), an unvalidated quality claim (no human evaluation, no standard metrics), and licence and maintainability debt.

### Cited Findings

Strengths
- Triple content verification with two independent recognizers and no expected-text prompting, including a check of the final encoded file. — `speech_candidates.verify`; `tts.py` lines 1849-1862; `delivery_review.review`
- Source-relative timing and delivery screening rather than absolute thresholds. — `duration_gate.assess`; `speech_quality.assess`
- Native duration control in the main voice plus LLM rewrite with measured feedback, instead of relying on time-stretch. — `services/tts-moss/app/engine.py` (`tokens`); `duration_gate.fit`; `quality.rewrite_for_duration`
- Per-speaker voices tied to faces; only speaking frames are altered; original frames pass through. — `speakers.py`; `streaming.py` docstring
- Deterministic seeds, content-addressed caches at line, span and window level, revision and checksum pinning, evidence files for every decision. — `speech_candidates._select`; `streaming._fingerprint`
- Progressive HLS delivery and parallel renderers/voices with per-job GPU sets. — `streaming.py`; `gpu_sets.py`
- Studio revisions, per-line listening feedback, glossary, pronunciation dictionary, SRT/VTT. — `studio.py`; `options.py`
- Documents consistently refuse to over-claim. — Doc: all `docs/gpu/*2026-10-0[89]*.md`

Weaknesses and risks
- Lip-sync is 130-230 s of a 146-422 s job for a 24.7 s clip (coordinator measurement); the renderer path cuts lossless window files, re-decodes them, runs a 2-step diffusion model, a video super-resolution restorer and re-encodes. — coordinator brief; `streaming._render_span.cut`; `services/face-restore/app/main.py`
- TTS time varies 20x (10-200 s) with retries because acceptance is an exact normalised string match from ASR. — coordinator brief; `speech_candidates.verify`
- For the six maya2 languages plus Hebrew and Swahili only one recognizer (Whisper) listens, with a lower acceptance threshold (0.85) and a heuristic name matcher; these are also the languages with no pace control and a tempo-shift fit. — `speech_candidates.QWEN_LANGUAGES`, `accept_near`; `tts_maya.TEMPO`
- Translation is judged by the model that produced it; no independent metric or second model. — `translate.write_review_audit` ("same-model contextual revision; not independent validation")
- Segment-by-segment translation with two segments of context; no document-level pass, so terminology and register consistency across a long video depend on the glossary. — `translate._translate_segments`
- Meaning check applies only to the six maya2 languages (`_CHECKED_ADAPTATIONS`); the other 31 languages get budget-driven condensation without it unless quality review catches the change. — `translate.py` lines 359-361, 644-645
- Character-budget table covers 16 languages; the remaining languages (e.g. zh, ja, ko, ar, hi, ru) get a seconds hint only. — `translate.SPEECH_CHARS_PER_SECOND`
- Many hard-fail points with no retry on transient service errors; one bad line fails the job. — see quality-gates section
- Concurrency is one job per GPU set, with Whisper, speaker encoder and translation behind a global lock; ~40 s model start per service and a voice swap on two-GPU layouts add cold-start cost. — `orchestrator.speech_lock`; `gpu_sets.py`; `voice_swap.py`; coordinator brief
- Fixed 25 fps and 8-bit SDR output; 60 s default clip limit. — `streaming.FPS`; `config.py`; Doc: `webrtc-translation-review-2026-12-07.md`
- Non-commercial components (XTTS speaker encoder, InsightFace) remain on the default path. — `tts._speaker_embedding`; `latentsync_client.identities`
- Render retakes and the temporal-flag selection are disabled on the speed line (`TBDUB_AUTOMATIC_RETAKES=0`), so video quality on that line has no automatic gate at all. — `docker-compose.speed.yml` line 481
- CI not running backend tests; service tests never in CI; no GPU or end-to-end test. — `checks.yml`; `backend/requirements-test.txt`
- One recorded renderer failure (video decode-order error) and earlier NVDEC/NVML incidents with no automatic retry. — coordinator brief; Doc: `speech-listening-review-2026-10-09.md`

### Inferences
- Candidate improvement directions that follow directly from the code (for the report writer to weigh against the state of the art): (1) replace exact-match ASR gating with an error-rate threshold plus an independent second listener for Indic languages, and convert content/screening failures from job failure to "deliver flagged"; (2) add an independent translation-quality estimator and extend the meaning check beyond six languages; (3) add a learned lip-sync confidence score to gate and compare renders; (4) cut renderer fixed costs (no intermediate lossless files, persistent decoder, optional restoration) and measure where the 130-230 s goes for short clips; (5) run identity scan in parallel with ASR and remove the global speech lock where models differ; (6) replace XTTS speaker encoder and InsightFace with permissively licensed models; (7) fix CI and add service tests; (8) split `_synthesize_per_segment` and remove legacy engines; (9) run the blind human evaluation the documents already specify; (10) add standard metrics export and per-gate failure counters.
- The retry-heavy design trades latency for content certainty; whether that trade is right depends on a human evaluation that has not been done, since the same documents show ASR-passing takes that listeners rejected and ASR-failing takes that were correct speech.

### Gaps
- No profile of the December renderer for a short clip exists in the repository, so the split of the 130-230 s between window cutting, model compile/warm-up, inference, restoration, encode and assembly is unknown.
- No measurement of voice similarity, intelligibility (WER) or naturalness per language for the December line exists in committed files.
- Throughput under concurrent jobs on the eight-GPU layout (four sets) is not documented.
