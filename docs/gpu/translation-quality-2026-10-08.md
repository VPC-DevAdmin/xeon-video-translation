# Translation quality implementation — 8 October 2026

The audio, facial-texture and transparency changes are implemented locally and deployed to XE7740. They passed local signal and contract tests and short GPU trials. Production quality is still open: a turned-head challenge retains the original mouth on 68.5% of its frames. Preserve that disclosure until a replacement renderer passes motion and listening review.

## Completed work

- [x] Paste a moving union of the source and generated lips during speech. CUDA BiSeNet segmentation preserves cheek and beard pixels outside the mouth; three-frame mask support reduces region flicker without blending different face images. Occluder masks remain authoritative.
- [x] Fail with an actionable message if translation texture preservation cannot load its GPU parser. Bypass older denoise checkpoints that omit the masks and audit.
- [x] Keep original mouth frames for difficult poses or occlusions and record inclusive numeric fallback ranges. Count each exported window core once.
- [x] Pass guidance, seed and texture options through the multi-speaker pipeline. Existing assistant requests keep their separate rendering policy.
- [x] Quality speech tries at least two takes when verification succeeds. Rank by timing pressure, clipping/discontinuities and the resident XTTS CUDA speaker encoder. A fitting take receives no reward merely for being shorter. Another normal-rate take is preferred before changing XTTS latent speed.
- [x] Keep speaker reference files separate so later speaker selection cannot overwrite a reference captured by an earlier retake callback.
- [x] Keep overlap mixing and alignment padding in floating point, apply 4 ms fades at edits, and perform a final loudness/peak pass. Export 24 kHz PCM24. Report peak samples and speech timing interventions.
- [x] Cut lossless NVENC source windows in the supported 4:2:0 pixel format. The renderer exports the requested core frames directly; the backend remuxes them without another lossy encode. Wrong-length cores fail before assembly.
- [x] Reuse checksum-verified speech spans and render cores on retries. Corrupt or changed outputs invalidate their cache. Cache fingerprints include input/audio, windows, quality options, model revision and processing policy. Prefetch threads drain on failure.
- [x] Explain Fast/Preview quality compromises before submission, disclose webcam resolution, show fallback and speed intervention counts after completion, and link the quality report. Avoid promises of natural lips or real-time completion.
- [x] Add repeatable CUDA Qwen3-TTS and LatentSync comparison scripts and update the GPU candidate catalog.

Audio loading, serialization and lightweight DSP remain host operations. Neural speech generation, voice ranking, segmentation and rendering run on CUDA. Source decode and video encode use NVDEC/NVENC. The current RGB transfer interface is not a zero-copy pipeline.

## Tests and GPU evidence

Local validation: 113 backend tests, 28 face-mask/worker/timeline tests, 25 experiment-lab tests and the Next.js production build passed. Existing framework deprecation warnings remain.

Fixture: original two-presenter lightboard job `a1afbfb266754b2da08c911c83ffd68e`, English to Spanish. Hardware: eight RTX PRO 6000 Blackwell Server Edition cards, 96 GB each. Source baseline at start: `8703d41299a43f07f9b1a27e8c36fca3afbbb7f5`; these are local working changes. Deployment source hashes are saved separately. Short engineering trials do not establish p95 latency or human quality.

- Complete two-speaker test: 13.44 s, 336 frames, four windows, three speaker spans. Latest fresh pass took 132.26 s; completed through existing speech verification and duration fitting, maximum planned speed 1.109×, no last-resort fitting, 4.76% source-mouth fallback.
- Identical retry assembled in 1.27 s with every verified window and speech span reused. This measures recovery, not fresh generation throughput. Final audio: peak 0.84137, 24 kHz, zero full-scale samples.
- Eight-second beard/silence challenge: exact 7.2 s core, 180 frames, eight fallback frames. Initial 10-step and 40-step runs took 24.29 s and 37.83 s. Inspect exported motion and mask edges; still frames alone cannot qualify lip sync.
- Second-speaker turn challenge, source 39.76–47.76 s: 200 exported frames, 137 retained source mouth frames (68.5%), 119 turned frames before gate margins. This is a failure of full target-language lip-sync coverage despite stable facial preservation.
- An independent overlapping-sine regression preserves float headroom above 1.6 before normalization and the unclipped signal shape afterwards. Padding remains bit-exact for supported PCM formats.

Same WAV, track, seed 42 and exported core; DeepCache was disabled by the eight-GPU process pool and denoise resume was off:

| Steps | Guidance | Wall time | Exported frames |
|---|---|---|---|
| 20 | 1.0 | 22.58s | 180 |
| 20 | 1.2 | 27.58s | 180 |
| 20 | 1.5 | 27.51s | 180 |
| 40 | 1.0 | 27.59s | 180 |
| 40 | 1.2 | 38.64s | 180 |
| 40 | 1.5 | 43.95s | 180 |

Guidance 1.0 disables classifier-free guidance's extra branch, which explains part of its speed advantage. These trials remain unreviewed for synchronization and naturalness; serving defaults remain Fast 10 steps and Quality 40 steps. The varied timings include concurrent work and warm-state effects and are not a ranked performance benchmark.

An eight-second Quality window spent ~24 s waiting for denoise workers and ~10 s in decode/face preparation. Prefetch eliminated preparation time for the following window. Short spans often leave several worker GPUs idle. Investigate batching independent speaker windows and keeping the main preparation GPU separate from the first ordered denoise worker before claiming balanced utilization.

## New GPU speech trials

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) Base 1.7B and 0.6B were tested in an isolated CUDA 12.8 / PyTorch 2.7.1 environment using SDPA and BF16, with all weights resident on GPU. Each cloned both source speakers into Spanish on three lines. 1.7B used <5 GB peak reserved VRAM; synthesis was roughly real-time, excluding load and reference preparation. The smaller model was not faster on this tiny SDPA sample.

Both matched ASR on two lines. The longer second-speaker line had approximately 44% and 22% token edit discrepancies respectively. These are diagnostic disagreements, not a native-speaker WER measurement. Neither candidate is approved for serving. Speaker embeddings preferred the correct source speaker, but that does not establish pronunciation or naturalness.

A controlled 1.7B trial keeps BF16 reference prompts and generation, then runs only the audio decoder in CUDA FP32. The 5.76 s example increased from 3,542 to 117,684 distinct PCM24 samples; generation remained ~5.44 s versus ~5.43 s. Output lengths matched. This removes low-precision waveform quantization; listening and content checks must still pass. The difficult second-speaker line still had ~44% ASR token edit discrepancies with FP32 decoding. This candidate remains unapproved. Sample counts alone are not an audio quality metric.

The Base cloning checkpoint has no documented instruction control. CustomVoice/VoiceDesign style control does not automatically give a tone knob for a person's cloned voice.

## Remaining qualification queue

Follow-up: [TBDub replacement evaluation](tbdub-evaluation-2026-10-08.md)
now has four completed GPU trials and full-scene previews. The user's motion
review exposed inconsistent lips in the earlier output; the original mask
changes remain unqualified. Evaluate the new temporal renderer before further
LatentSync mask or step tuning.

1. [ ] Trial [CosyVoice 3 RL](https://github.com/QwenAudio/CosyVoice) on both speakers in Spanish. Compare at least three takes, clean source references, completeness, cross-language identity and naturalness. Verify ONNX preprocessing and speech weights use CUDA; do not reuse CosyVoice2 TensorRT claims as v3 results.
2. [ ] Trial [LipForcing 14B](https://github.com/cvlab-kaist/LipForcing) with the full Wan VAE as the quality baseline, then its tiny decoder for speed. Upstream reports ~37 GB with precomputed text embeddings and ~50 GB with live text encoding on H200. Single-card memory fits this hardware in principle; SM120 execution still needs validation. Install GPU ONNX detection. Its 1.3B weights are still listed as coming soon; reject any shortened final audio/video tail.
3. [ ] Trial [X-Dub Wan5B](https://github.com/KlingAIResearch/X-Dub) on a crop selected by our speaker track. Public release requires a single-person input and discloses flicker, identity/color drift and occasional noisy frames. Validate OpenMMLab SM120 kernels and paste-back geometry before full scenes. Do not apply internal-paper model claims to public weights.
4. [ ] Build a challenge set covering each speaker, frontal/slight-turn/profile poses, moustaches, large openings, hands and silence. Compare mouth sync and facial pixels outside the edit region. Retain failures and review audio/video in full motion.
5. [ ] Add explicit operator rejection of individual windows, pose-aware renderer routing, independent multilingual voice embeddings and ASR/content checks to the candidate adapters. Numerical proxies can reject obvious failures; human review must approve naturalness.
6. [ ] Qualify concurrency, cancellation, cold start, long-video memory, timestamp/color handling and commercial deployment constraints. Run a representative distribution of clips and languages before changing defaults or describing the app as production quality.

## Reproduction

CUDA-only Qwen runner, isolated environment with `qwen-tts==0.1.1` and a compatible CUDA torch wheel:

```bash
python experiments/translation_quality/qwen_trial.py manifest.json out/1.7b --revision MODEL_COMMIT
python experiments/translation_quality/qwen_trial.py manifest.json out/0.6b --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --revision MODEL_COMMIT
python experiments/translation_quality/qwen_trial.py manifest.json out/fp32 --decoder-fp32 --revision MODEL_COMMIT
```

The manifest supplies `language`, `references` keyed by speaker (`audio`, exact `text`) and `lines` (`speaker`, `text`, `slot_seconds`). Reports record resolved model revision, reference/output hashes, CUDA runtime, dtype, VRAM, slot pressure and timings. `production_approved` stays false. The retained initial trials predate reference-hash reporting; their exact copied references and environment lock are in the server trial folder.

```bash
python experiments/translation_quality/latentsync_sweep.py   --source /jobs/TRIAL/source.mp4 --audio /jobs/TRIAL/speech.wav   --track /jobs/SOURCE/input.mp4 --offset 450 --identity 0   --start-frame 10 --end-frame 190 --revision SOURCE_REVISION   --cache-policy OBSERVED_POLICY --output /jobs/TRIAL/sweep
```

A cache label does not reconfigure services. Confirm actual runtime policy and preserve logs. Current server evidence: `/home/user/translation-quality-oct8`, generated media `/jobs/translation-quality-oct8`. Local review: `/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/translation-quality-implementation-oct8/review.html`.
