# Translation timing and continuity — 8 October 2026

## Outcome

Completed main-app render: `67e21ecbd4d141778fdba64e94cef9fe` (two minutes, English to Spanish, two presenters). Local result: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/translation-timing-oct8/final/timing-refined-two-minute.mp4`.

| Measurement | Previous render | New render |
| --- | ---: | ---: |
| Total early finish inside source utterances | 8.050 s | 4.244 s |
| Lines ending more than 0.5 s early | 6 / 19 | 3 / 19 |
| Largest face-region pixel change near 1:32 | 5.985 / 255 | 3.234 / 255 |
| Original source at the same location | 2.980 / 255 | 2.980 / 255 |

The pixel comparison uses the fixed region (1140, 50, 512, 512), resized to 128², over 91.76–93.20 seconds. It is a discontinuity diagnostic, not a perceptual rating or a lip-sync metric. Visual inspection of the corresponding frame sequences shows steadier lips. Original and translated video timestamps are regular at 25 fps; the jump was generated appearance change rather than missing presentation timestamps. A generated/source boundary at 92.20 seconds also contributed to discontinuity.

The new output has 3001 frames, 120.040 s of video and 120.003 s of audio. Rendering windows took 329.78 s on the dedicated Student GPU. Three early finishes remain: about 1.19 s near the data/costs line, 0.80 s near the model/dials explanation, and 1.12 s in the final sentence. The complete render accepted no wording adaptations; its gains came from better normal-rate take selection. It is not production-quality signoff.

## Implemented

- Quality take ranking penalizes both early finish and excess duration against the source utterance. Up to the configured normal-rate attempts are tried before rewriting; Fast keeps its lighter speech path.
- Short lines can use fuller wording; long lines can use concise wording. A separate model call checks factual equivalence, names, numbers, negation and required terminology. Uncertain decisions retain the previous take. This remains a same-model safeguard, not independent human review.
- Each proposed take is synthesized and checked against the complete requested speech. A wider GPU ASR search retries ambiguous adaptations without weakening exact-word or confidence checks.
- Subsequent rewrite passes use measured candidate duration, including rejected overlong takes. An unverified take may inform a rough duration estimate, but cannot replace published audio.
- Native voice pacing is bounded to at most a 10% slowdown for small residual mismatches. Unverified or worse takes are discarded. No unlimited slow stretching or silence insertion is used to fill speech intervals.
- Same-presenter pauses up to three seconds retain continuous TBDub rendering. Source natural pauses remain silent; different speakers always use separate face assignments.
- Actual spoken words and caption times are persisted, preserving original source transcript/times and original wording when adaptation succeeds. Translation checkpoints are refreshed. Edits clear stale spoken timings.
- Quality audits count only current-plan spans, preventing copied revision caches from polluting results. New audits include absolute utterance starts. Speech cache policy `translation-speech-oct8-v8` invalidates earlier timing policies.
- Main-app descriptions disclose extra Quality passes and remaining early finishes.

The full render above used policy v7. The final v8 code adds measured feedback for rejected candidates, a wider ASR retry, schema safeguards and absolute audit timestamps. Those additions have local regression tests and separate GPU voice probes; this two-minute output is not a full v8 benchmark. GPU probes retained original wording when speech could not be fully verified.

## Mouth quality investigation

A six-second A/B trial used the same source, Spanish driver, Student weights and seed on spare GPU 4. Reducing only the eye-distance floor made no geometric change because the motion envelope dominated. Reducing both margins changed the crop from 442² to 372². Visual inspection did not show a clear quality improvement; it was not promoted. The trial containers were removed after outputs were saved.

[TBDub's current documentation](https://github.com/TaoLiveAIGC/TBDub) specifies 512² face inputs and two Student steps. [V1.1's changelog](https://github.com/TaoLiveAIGC/TBDub/blob/master/CHANGELOG.md) describes checkpoint packaging and optional offload, rather than a newly trained quality model. More Student steps or an arbitrary higher resolution should not be advertised as quality improvements without an appropriate checkpoint and controlled evaluation.

## Next work and acceptance criteria

1. **Close remaining timing gaps.** Compare GPU TTS candidates on all 19 lines with fixed source references, complete text verification, native speaker similarity, clipping/click checks and measured duration. Aim for no unintended early finish above 0.5 s, excluding natural source pauses. Keep original facts; correct source ASR only when the recording supports the correction. Use consistent terminology for dials/parameters.
2. **Align clauses and gestures.** Split long paragraphs at meaningful source word boundaries. Match important translated terms and clause endings to the original gesture times. Whole-utterance duration matching cannot ensure that a pointing gesture coincides with the translated noun.
3. **Carry context between render windows.** Preserve motion conditioning for the same presenter, with compatible crop coordinates and explicit job/session ownership. Test speaker changes, shot cuts, cancelled jobs and cache reuse. Avoid pixel crossfades that reintroduce ghosting.
4. **Improve crop alignment.** Trial temporally stabilized per-frame GPU crop/warp and inverse compositing. Compare source facial texture, turn distortion, border seams and identity before promotion. Simple tighter crops were inconclusive here.
5. **Detect and rerender bad intervals.** Use tracked landmark discontinuities, source-relative appearance changes and speaker identity to flag suspicious output. Retry alternate seeds/context and select among complete verified candidates. Pixel-difference scores alone must not decide perceptual quality or encourage a frozen face.
6. **Evaluate voice alternatives.** [CosyVoice 3](https://github.com/QwenAudio/CosyVoice) documents Spanish, cross-language voice cloning and instruction control over speed. [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) also supports Spanish and voice cloning; use earlier project trials as baselines. Measure Spanish pronunciation, exact content, duration variability and voice identity on this hardware before replacing XTTS. Neither model's documentation establishes exact duration control for this footage.
7. **GPU utilization.** Speech, LLM, tracking and Student stay on their existing separate GPUs. Use spare GPUs for isolated candidate trials, then parallelize independent utterances or shots after stable context handling. Continuous windows of one shot have conditioning dependencies.

## Validation

142 distinct local backend/media/research regression checks passed across the targeted runs; two checks were skipped for the local environment. The frontend production image built successfully on the XE7740. GPU full-clip rendering, meaning-review probes and native voice/ASR probes completed. No new CPU neural model or model offload was added to the serving path.
