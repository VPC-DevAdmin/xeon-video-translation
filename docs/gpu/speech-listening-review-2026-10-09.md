# Speech listening review — October 9, 2026

## Request and diagnosis

The reviewed two-minute Spanish delivery had an audible stutter around 36–37 seconds and an unnatural sung delivery of “¿Qué es un modelo?” around 38 seconds. These are the user's listening observations. Independent ASR and speech-duration checks passed both original takes, so those checks alone cannot certify natural prosody.

The raw selected waveforms correlate with the decoded delivered audio (lead-in 0.973, question 0.99995). This supports replacing the generated takes rather than changing AAC settings. No word boundaries were used to edit speech.

## Completed changes

- Added validated `speech_reviews` to job options: absolute source onset, exact utterance text, rejected waveform SHA256s, optional verified candidate preference, and per-utterance neutral/conversational delivery.
- Candidate selection excludes rejected waveforms, retains their evidence, and keeps bounded retry budgets. Preferred candidates must be generated, content verified, and eligible in the bank. Requests cannot prefer and reject the same take.
- A listening-only revision reuses verified audio in unaffected spans. Within a changed span, an additional guard requires every unreviewed fitted waveform, placement, duration, and text to remain unchanged. A broader revision or changed transcript disables listening-only reuse.
- Speech reviews require the verified MOSS bank. There is no CPU model fallback.
- Replaced the complete lead-in take and regenerated the question with conversational conditioning. Spanish wording and source timestamps stay the same.
- Ran the actual application revision, lip renderer, and final encoded-content/timing checks. The accepted introduction remains unchanged.

## Delivery evidence

Parent: `9232b2be5475457b8419702a204e4515`.
Completed revision: `0b61c2af20ba44b486268d9df0505b0f`.

Final video SHA256: `9d7b58e988404e21871392e0fc772706867d6c09d734d61ffe51cc55c2c97f04`.
1920×1080, 25 fps, 3001 frames, 120.04 seconds, AAC 256 kbps.

- 19/19 final encoded utterances pass content and spoken-timing checks.
- All other 17 fitted waveform checksums, placements, and durations match the parent.
- Lead-in internal silence: 0.712 → 0.164 seconds. Its speech endpoint differs from the source by +0.026 seconds.
- Question speech endpoint: +0.080 → −0.130 seconds relative to source. No internal VAD pause in either take. File length remains 1.84 seconds; no silent padding was added to satisfy the timing gate.
- Question median pitch diagnostic: approximately 176 → 145 Hz. Pitch extraction can mistake unvoiced speech or octave changes; this is supporting evidence, not a singing detector or a naturalness certificate.
- One prior ASR context-review flag remains at 102.9 seconds. The 11 prior temporal motion proxy flags remain; no chin/upper-face appearance flags were added.
- 122 local regression tests passed, including bounded rejection, verified preferences, exact text/source-clock guards, feedback validation, revision invalidation, and protection of unreviewed lines in mixed spans.

Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/prosody-oct9/review.html`.
Full video: `two-minute-speech-polish.mp4`. Comparison clip: `model-question-polished.mp4`.
Audit files include `listening-review.json`, `quality_report.json`, `delivery_review.json`, `pitch-review.json`, and `tests.log` in that output directory.

## Test recovery and limits

Backend CUDA access had failed before the trials (`torch.cuda.is_available() == False`, NVML unknown error); recreating only that container restored it. The first render then encountered CUDA error 100 opening an NVDEC decoder, and the video service restarted. The completed retry ran successfully with GPU services. Other application services were left running.

The speech engine, codec, independent recognition, VAD, identity encoder, and lip renderer remain on their assigned GPUs. These targeted changes do not replace automatic content or duration gates. Listening feedback is still needed for artifacts those gates cannot measure, including unnatural emphasis, singing, and some stutters.
