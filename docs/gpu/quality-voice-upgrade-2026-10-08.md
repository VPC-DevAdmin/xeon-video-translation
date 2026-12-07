# Quality voice and video upgrade — 8 October 2026

## Decision and evidence

Prioritize natural Spanish speech, complete content, stable speaker identity and timing. Model size and vendor benchmarks cannot establish the best voice for these two presenters. A native-speaker listening comparison remains part of acceptance.

| Candidate | Reason to evaluate | Constraint |
|---|---|---|
| [Fish S2 Pro](https://github.com/fishaudio/fish-speech) | 4B expressive multilingual model, released March 2026; strong published results | [Research license](https://github.com/fishaudio/fish-speech/blob/main/LICENSE) requires a separate written commercial license. Keep research evaluation separate from production integration. |
| [CosyVoice 3 RL](https://github.com/QwenAudio/CosyVoice) | Spanish, cross-language cloning, instruction control; RL checkpoint improves published content consistency | Upstream CAMPPlus defaults to CPU. Move neural reference encoders to CUDA, verify placement and test actual voices. RL weights are `llm.rl.pt` inside the base checkpoint repository. |
| [Qwen3-TTS 1.7B Base](https://github.com/QwenLM/Qwen3-TTS) | Spanish clone with CUDA language model and codec | Previous project trials produced content discrepancies on a longer Spanish line. Base cloning has different controls from CustomVoice/VoiceDesign. |
| [MOSS-TTS v1.5](https://github.com/OpenMOSS/MOSS-TTS) | 8B multilingual cloning, token duration and explicit pause control; released May 2026 | Isolated CUDA BF16/SDPA trial, full-precision CUDA codec. 4B local v1.5 offers 48 kHz stereo as another challenger. |
| [IndexTTS 2.5](https://github.com/index-tts/index-tts) | August 2026 Spanish extension, duration factor and emotion separation | Exact-duration functionality is explicitly not enabled. [Weights license](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE) requires separate authorization above its revenue/user thresholds, including affiliates. Check suitability before a business deployment. |
| [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) | Spanish cloning, alternative prosody controls | Include if the first candidates fail quality/content; confirm watermark, speaker fidelity and GPU placement. |

MOSS-TTS v1.5 and CosyVoice3 RL are integrated as explicit experimental choices. Prioritize MOSS for the next complete Spanish dubbing review because its native token duration control addresses the quiet-gesturing problem. Retain CosyVoice for its stronger source-speaker similarity in this fixture. Do not describe it as the proven highest-quality model or silently replace XTTS before the benchmark and listening gates pass. Fish and MOSS are expressive-speech research challengers; their published results do not prove superiority in this Spanish fixture. IndexTTS 2.5 corrects the older language limitation, but its release does not expose the precise duration feature described in the earlier paper.

## Implementation phases and acceptance

1. **Independent quality voice service.** Pin source/checkpoint revisions and checksums; isolate dependencies; CUDA language model, reference encoders, acoustic flow and vocoder; no CPU neural fallback. Keep CosyVoice warm on GPU 4 and MOSS on GPU 6 during comparison. Expose per-job voice engine and delivery, immutable revision changes, generation provenance, and fail explicitly if unavailable. Preserve assistant voice configuration.
2. **Voice comparison.** Same two speaker references, all 19 Spanish utterances, at least three seeded takes on difficult lines. Compare content verification, source-speaker similarity, signal defects, duration variability, generation time and blind naturalness. Vendor quality rankings remain hypotheses. Publish review audio and a full two-minute candidate video. Do not promote a candidate on timing alone.
3. **Timing refinement.** Reuse measured faithful rewrites with the new engine; retain names/numbers/negations and terminology. Preserve source pauses. Aim for no unexplained early finish over 0.5 s and no compression over 1.15×; disclose residual failures. Clause alignment needs source word anchors and translated semantic anchors, not equal character slicing. Implement independently after the voice baseline, so failures can be attributed.
4. **Mouth continuity.** Validate explicit job-owned causal state across compatible windows; reset at speaker/shot/crop changes, cancellation and cache gaps. No blending of different face images. Compare the 1:32 region against source motion and review all seams before enabling.
5. **Alignment and selective rendering.** Evaluate GPU landmark stabilization and inverse warps; preserve source beard/skin outside the necessary edit area. Flag excess generated motion relative to source, identity changes and discontinuities; selective rerender must also preserve speech-driven motion. A frozen face cannot win the quality gate. Keep the tighter crop trial disabled until a demonstrable improvement.
6. **Utilization and release.** Speech verification GPU 0, LLM 1, tracking 2, TBDub 3, CosyVoice 4, MOSS 6. Use remaining GPUs for isolated challengers and independent shots; causal windows stay ordered. Measure stage/queue times. Promote only after full-video content, timing, identity, texture, seam and listening review. Every output records engine/revision and quality compromises.

## Validation status

See `experiments/translation_quality/quality-voice-status.json` for actual completed work and results. GPU readiness, successful synthesis and human quality approval are separate states. Unimplemented phases remain unchecked.

## Implemented checklist

- [x] Pin and seal both quality models, including custom MOSS model code and codec.
- [x] Build independent CUDA 12.8 images; retain full precision acoustic models/codecs.
- [x] Audit learned reference encoders and all speech model parameter placement.
- [x] Expose both engines and delivery in Upload and Studio; immutable revisions regenerate speech.
- [x] Compare both presenters across 19 fixed Spanish lines; three takes on the Cosy reference-conditioning challenge.
- [x] Trial Fish S2 Pro separately under its research license; do not integrate business serving.
- [x] Implement MOSS native token duration control, bounded faithful rewrites and mandatory verification for changed wording.
- [x] Report uncertain speech checks; preserve source pauses and MOSS's native internal pacing.
- [x] Add source-relative CUDA discontinuity diagnostics to full render reports.
- [x] Run the first complete two-minute MOSS application render and validate its timeline/audio.
- [ ] Complete listening acceptance and default promotion.
- [ ] Add a pronunciation/terminology review for names and Spanish technical terms such as “dial”; keep the English analogy and meaning intact when choosing natural Spanish wording.
- [ ] Add clause-level timing using semantic correspondence and source word anchors.
- [ ] Add job-owned compatible latent continuation across windows, with explicit resets and cancellation cleanup.
- [ ] Add GPU moving face alignment/inverse warps; review beard preservation and seam behavior.
- [ ] Benchmark multiple independent TBDub workers before enabling a larger render pool.
- [ ] Evaluate MOSS Local Transformer v1.5 / 48 kHz and licensed IndexTTS 2.5 if the current voice finalists fail listening acceptance.

## Measured speech comparison

Exact results: [benchmark JSON](../../experiments/translation_quality/tts-benchmark-2026-10-08.json).

| Fixed-script trial | Takes | Median synthesis RTF | Mean speaker embedding similarity | Maximum raw duration error |
|---|---:|---:|---:|---:|
| MOSS v1.5, requested native duration | 19 | 0.433 | 0.651 | 0.12 s |
| CosyVoice3 RL, source phrasing | 19 | 0.315 | 0.735 | 3.18 s |
| Fish S2 Pro, research control | 3 | 1.090 | 0.559 | 2.21 s |

Lower RTF means faster generation. Measurements exclude cold load and the app's multiple-take/ASR/fitting work. MOSS peak PyTorch reserved memory was 23.51 GiB on one 96 GB RTX PRO 6000 Blackwell. CosyVoice's actual ONNX profile recorded 1,098 CUDA node calls for CAMPPlus and 864 for the speech tokenizer; no Conv/Gemm/MatMul/normalization/RNN operators ran on CPU. Host audio IO, text packing and shape operators remain visible host operations.

ASR confidently verified 6/19 fixed MOSS takes and 4/19 Cosy takes; the remaining takes were uncertain. Near-matches and low word confidence must not be described as verified speech. Embeddings and RTF do not establish naturalness, pronunciation, emotional delivery or a universal model winner. A previous neutral Cosy trial was excluded from the comparison because its earlier verifier trimmed benchmark WAVs in place; the current verifier checks temporary copies and preserves source hashes.

The first two-minute app render (`6b739f22eae74cbdb4953571f5f4b258`) used best-of-N content/timing/speaker checks: 19 lines, zero finishes over 0.5 s early, zero time-compressed lines, zero full-scale audio samples. Nine lines retained uncertain ASR results. The output has 3,001 frames at 25 FPS, video duration 120.040 s, and audio duration 120.003 s. Its TTS timing was 143.0 s and render timing 394.3 s; overlapped stages must not be added to infer total runtime. Source-relative motion diagnostics flagged 27 review timestamps; these are review candidates, not proven visible defects. Sampled frames around 1:32 retain softer facial/clothing texture than the original; this does not substitute for continuous video review.

The final pause-preserving render (`01d6e461041648ebbd14bd0dc39b1d42`) passed the complete app pipeline: 19 lines, zero finishes over 0.5 s early, summed early finish 0.351 s, zero time compression and zero full-scale samples. TTS took 82.08 s with cached first takes; rendering took 372.76 s. Thirteen lines retained uncertain ASR results. The renderer flagged 22 source-relative review timestamps. Frame/audio counts remain 3,001 at 25 FPS / 120.003 s audio. The higher uncertainty count is disclosed; neither comparison has received listening acceptance. UI selection of MOSS, Quality mode and conversational delivery was verified through a temporary private SSH tunnel.

## Deployment and reproduction

Models stay offline after download; the services reject missing/changed manifests and non-CUDA placement. On an existing GPU backend with the writable `models` volume:

```sh
docker cp experiments/translation_quality/download_cosyvoice.py polyglot-backend:/tmp/download-cosyvoice.py
docker exec -e HF_HUB_OFFLINE=0 polyglot-backend /opt/venv/bin/python /tmp/download-cosyvoice.py /models/cosyvoice3-oct8
docker cp experiments/translation_quality/download_moss.py polyglot-backend:/tmp/download-moss.py
docker exec -e HF_HUB_OFFLINE=0 polyglot-backend /opt/venv/bin/python /tmp/download-moss.py
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.tts-quality.yml build tts-cosyvoice tts-moss frontend
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.tts-quality.yml up -d --no-deps tts-cosyvoice tts-moss frontend
```

Deploy changed backend code and restart it only after application jobs and standalone benchmarks are idle. GPU 4/6 assignments need occupancy checks on other installations. Existing avatar and unrelated agentic services are outside this rollout. Experimental quality engines fail explicitly when their service is unavailable; they never silently generate speech on CPU or switch to XTTS.

Use `cosyvoice_trial.py` and `moss_service_trial.py` against the warm services, or `moss_trial.py` and `fish_trial.py` in isolated pinned candidate environments. `verify_voices.py` performs CUDA ASR and speaker checks without changing generated files. MOSS conversational instructions have a separate three-line sample; effectiveness remains a listening question.

Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/quality-voice-oct8/review.html`.
