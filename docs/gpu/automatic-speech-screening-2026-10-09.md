# Automatic speech screening

Quality translation with the verified MOSS bank now checks whole utterances for delivery risks and requests bounded complete retakes. No speaker names, sentence literals, timestamps, video IDs or rejected-take hashes appear in the decision policy. Existing manual listening reviews remain available for faults that the automatic checks miss.

## GPU models and evidence

- [Microsoft Distill-MOS](https://github.com/microsoft/Distill-MOS), package 0.9.1, variant 7. This model predicts degradation quality, with published English support. Its Spanish scores are advisory. In our calibration it scored the rejected sung question above the preferred take, so **MOS never decides selection or certification**, including for English pending broader validation.
- [TorchFCPE](https://github.com/CNChTu/FCPE), package 0.0.4: confident neural pitch estimates on CUDA. Pitch analysis combines register change, sustained flat pitch and differences from the corresponding original utterance.
- CUDA waveform analysis measures clipping, clicks and repeated sample blocks. The existing CUDA Silero VAD supplies internal pauses. Source pauses are preserved.

Models, spectrograms, resampling, pitch statistics and waveform diagnostics execute on GPU 7. CPU file decoding, hashing, request handling and small report serialization remain normal bookkeeping. There is no CPU inference fallback. Both neural checkpoint hashes and package wheel hashes are pinned. The Distill-MOS Hann window and pitch decoder offsets stay on CUDA. The equivalent CUDA MOS frontend differs from upstream by at most 0.000056 in our 26-wave comparison; confident pitch quantiles matched exactly.

## Decision policy

`source-relative-speech-quality-v1` conservatively requests another take when:

1. A confident flat pitch lasts at least 350 ms, exceeds the source hold by at least 200 ms, and the median pitch rises at least three semitones versus that source utterance.
2. A phrase up to eight seconds adds over 350 ms of internal silence, with its longest interruption exceeding 450 ms and the source longest pause by over 250 ms.
3. Repeated waveform blocks exceed six percent and exceed the source by four percentage points. Three consecutive matching blocks at 80–350 ms lags are required.
4. Clipping/click rates materially exceed both conservative thresholds and source rates.

Normal rising questions, ordinary emphasis, source pitch holds, source pauses and merely repeated words should not trigger these rules. Insufficient confident voicing becomes a visible review flag. These rules are **risk proxies**, calibrated on a small sample; they do not detect every stutter, every unnatural intonation or every kind of singing. Repeated-block analysis detects duplicated audio samples, not all repeated syllables. Long-phrase prosody still needs listening review.

## Retakes and safeguards

Quality starts with three reproducible candidates and allows three additional attempts by default. Complete content verification and voice/timing ranking still apply. Failed quality candidates are ineligible even if their timing or voice score is excellent. Timing-ready candidates receive priority; a quality-passing timing fallback remains available to the existing faithful translation rewrite process.

Delivery retakes use conversational conditioning and keep the requested duration. They use separate `delivery-NN.wav` cache files. Existing content repair takes retain their original articulated punctuation and natural duration, including the pronunciation/name safeguards. No words are spliced, no phonemes trimmed and no source motion is retimed by this feature.

Every selection stores its candidates, seeds, waveform hashes, source/target measurements, rejection reasons and delivery repair count. Cached measurements require matching waveform, source range, policy, checkpoint identity and CUDA device evidence. Final fitted audio and decoded AAC are checked again. Exhausted quality failures block export with evidence; infrastructure failures fail explicitly. Human listening review remains necessary.

## Configuration and UI

`TTS_AUTOMATIC_QUALITY_ENABLED` defaults to false in general configurations and is enabled in `docker-compose.tts-quality.yml`. It applies to verified MOSS Quality translations. The GPU activity service is required; screening also works when duration matching is disabled. Fast/preview speech skips neural delivery screening and the UI states that trade-off. Avatar/assistant synthesis is unchanged.

The main app shows checked utterances, delivery retakes, failures, uncertainty and final encode checks. A fingerprint change prevents old unchecked Quality spans from being presented as newly screened. Candidate seeds are retained so old complete waves can be evaluated without unnecessary synthesis.

## Validation and remaining work

The two known rejected takes trigger separate generic flags (interruption and sustained pitch). The other 17 selected takes pass. The preferred question also passes. CUDA corruption controls detect repeated samples, clipping and clicks; varying random audio, rising pitch and absent voicing provide controls. These tests establish these specific behaviors, not population-level detection accuracy.

An autonomous two-minute revision is run from parent `9232b2be5475457b8419702a204e4515`, with `speech_reviews` removed, rather than using the previously manually reviewed revision as its starting point. Reports and comparison artifacts are saved under `outputs/automatic-speech-qc-oct9` in the local review workspace. Results should be assessed against independent future videos and blind human ratings before loosening or broadening the prosody rules. Next work: a larger multilingual challenge set, source emotion/intent evaluation, learned stutter detection, and calibrated phoneme-to-mouth synchronization checks.

### Completed run

Autonomous job: `570c7924398c41a8bb026821e50e7848`. Final SHA256: `b84c20d02a108836b09ff49c527e4c4d51860efa848cab32893f44bc1aa55ada`.

- 19/19 decoded AAC utterances pass content, timing and automatic screening. Two boundary-sensitive recognition checks passed with real edge context and remain exposed for listening review (37.49 and 102.90 seconds).
- Both known rejected waveforms were excluded by generic quality flags; the lead-in selected an existing clean take and the question used one new conversational delivery take. No manual reviews were supplied.
- Seventeen fitted utterance hashes match the previously preferred video. In addition to the new question, the line at 47.42 seconds selected a different timing-passing candidate: ending error improves from +0.329 to −0.070 seconds and avoids the old 1.03× compression. Wording remains unchanged.
- 3,001 frames at 25 fps / 120.04 seconds; uniform PTS, sequential CUDA decode passed. Eleven existing motion-proxy flags remain; no appearance flags. This change does not resolve every existing visual concern.
- 84 quality measurements: 2.044 seconds combined analysis, warm median 15.55 ms. This cached revision is not a cold end-to-end performance benchmark. Rendering remains the dominant work.
- 225 backend/research regression tests passed, one existing test skipped; three local signal controls and ten browser regressions passed. Both local and deployed frontend builds passed. GPU corruption/normal-contour controls passed.
- Final deployed selection code replayed all 19 candidate decisions without synthesis. Final deployed export checks rechecked the finished encode successfully.

Local artifact: `outputs/automatic-speech-qc-oct9/automatic-speech-two-minute.mp4` in the review workspace. The review page includes the earlier preferred clip, the automatically generated clip and selection/delivery audits.
