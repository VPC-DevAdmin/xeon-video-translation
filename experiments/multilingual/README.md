# Multilingual evaluation and staged playback

Seven requested languages: Spanish, French, German, Portuguese, Japanese,
Mandarin (`zh` / model language `Chinese`), and Hindi. Hindi is a widely used
Indian language; it does not represent every language spoken in India.

## Current scope

`stage.json` records the proposed playback contract. Combined streaming remains
disabled until individual language evaluations pass. Production MOSS selection
still supports English and Spanish. Extra service languages require explicit
`MOSS_EXPERIMENTAL_LANGUAGES=fr,de,pt,ja,zh,hi` on an isolated service.
Independent QC requires `SPEECH_QC_EXPERIMENTAL_LANGUAGES` with the same codes.

`cases.json` fixes the accepted two-presenter source and checksum-verified,
separate Seamus/Chris references. Its text is a diagnostic translation fixture,
not evidence that the production translator has passed multilingual testing.
Proper names, a short question and longer technical statements exercise both
voices. The technical statement is also synthesized at the source duration.
Natural introductions deliberately avoid stretching retained English names.

Run from a control environment with `/jobs` mounted and access to the isolated
CUDA services:

```sh
python scripts/evaluate_languages.py \
  --manifest experiments/multilingual/cases.json \
  --output /jobs/683ed8c1b5404fb6a978c2d53b7d0981 \
  --moss-url http://127.0.0.1:8110 --qc-url http://127.0.0.1:8111
```

The runner resumes unchanged, checksum-verified results. It preserves requests,
reference hashes, pinned model reports, independent unprompted recognition,
CUDA speech activity, pitch/repetition/clipping diagnostics and runtime. Model
inference, codec, recognition, alignment, resampling and acoustic analysis use
CUDA. The CPU only schedules requests and handles files/metadata.

## Interpret results carefully

- ASR character error rate is a screening flag, not a listening score. It retains
  Hindi combining marks and handles text without spaces. Names, Japanese kanji
  versus kana and Mandarin alternate spellings can produce false mismatches.
- The pinned Qwen ASR supports all seven languages. Its forced aligner supports
  six of these; Hindi returns recognition without claiming word timestamps.
- DistillMOS was validated for English. Its raw outputs are retained for
  diagnosis, but cannot rank the seven languages or establish their quality.
- File duration is different from actual spoken duration. Inspect CUDA VAD
  intervals, trailing silence and word timestamps where available.
- A machine check cannot approve speaker identity, conversational delivery,
  accent or translation meaning. Native-language listening is a promotion gate.
- Portuguese dialect is not forced by the current model's generic language tag;
  do not label the output as a verified Brazilian or European dialect.

## Next gates, in order

1. **Speech trials.** Evaluate all seven on identical source references. Flag
   omissions, foreign-language drift, name pronunciation, long pauses, singing,
   repeated speech and duration misses. Compare natural versus native duration
   control without post-stretching audio. Keep every trial, including failures.
2. **Individual video samples.** Reuse the approved TBDub Student checkpoint,
   tracked crops, stable skin coloring and stabilized face matte. Render separate
   samples for both presenters before any language switching. Keep original
   source frame cadence. Store output provenance and export the samples locally.
3. **Translator and timing integration.** Run the actual translator on the full
   source, independently check meaning, and retry wording against measured
   speech duration. Remove English space/word-count assumptions for Japanese,
   Mandarin and Hindi. Hindi needs a validated word-alignment alternative before
   promoting word-level pause editing. Do not fake timestamps with other tags.
4. **Parallel workload test.** Measure TTS and rendering bottlenecks with 3 active
   languages, then 5. Share source analysis; keep translated audio and all QC
   separate. Reuse warm models and exact source conditioning. Assign GPUs using
   measured utilization rather than one complete pipeline per language.
5. **Combined early playback.** Use a common 25 fps source timeline and aligned
   chunk boundaries. Schedule initial chunks fairly across languages. Enable
   Play now per language after a validated initial buffer. Switch at the same
   source position only when target media is ready. Otherwise retain current
   playback with a visible pending selection. Never play new-language audio
   over old-language lips. Enable each download only after its final mux passes.

The future group job should expose per-language stage, rendered-through seconds,
validated-through seconds, ready ranges, errors and finished download URL. Group
progress must not hide a failed or slow language. A fast Spanish render must not
imply that Japanese or Hindi is ready. Keep subtitles tied to the active language.

## Source research

- [Pinned MOSS v1.5 model](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5/tree/cdd3b911b1585e3f2dbc7775ef10f9926f58850a): all requested synthesis languages and native token-duration control.
- [Qwen3 ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B): recognition coverage includes Hindi.
- [Qwen forced aligner configuration](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/blob/main/config.json): Hindi is absent from its supported languages. The locally pinned configuration was also checked.

Trial outputs contain source media/voice data and remain in the local/remote
artifacts directory. Keep generated media and credentials out of Git.

## Isolated service recipe

`compose.eval.yml` records the GPU assignments used by this evaluation: MOSS 6,
speech QC 7, renderer 3. GPU 0 is used briefly by the separate speaker-identity
script. It uses external model/job volumes, localhost-only ports and read-only
model/source mounts. Start it with a separate Compose project name so it cannot
replace production services:

```sh
LANGUAGE_EVAL_ROOT=/home/user/language-evaluation-oct10 \
LANGUAGE_VIDEO_QC_DIR=/tmp/video-qc-oct9 \
  docker compose -p multilingual-eval \
  -f experiments/multilingual/compose.eval.yml up -d --no-build
```

Use prebuilt, verified images. The old running production renderer image did not
contain SoundFile needed by encoded-video diagnostics; the existing Oct 9
quality image does. `requirements.txt` already includes that dependency, so a
fresh production build is needed before enabling those checks there. Video
checks also need separately verified SyncNet/RAFT assets. Missing checks must
fail explicitly rather than silently claiming a quality pass.

The speaker comparison loads the existing local XTTS checkpoint directly on
CUDA. It does not query a model registry or synthesize any XTTS speech. Reported
similarity includes comparison against the other speaker as a control.

The sample renderer creates one shared 25 fps NVENC source, then uses exact
frame offsets and separate source identities. Each sample has an 80 ms audio
lead and a short silent tail; it preserves speech samples without time stretch.
It muxes the rendered scene with AAC without re-encoding lip-sync pixels.
It supports checksum-verified resumption and never implicitly starts a new face
tracker on a shared geometry cache miss.

## First measured speech results

`results-2026-10-10.json` contains numeric results and limitations. All 35 trials
completed in a warm batch of approximately 82 seconds: about 80 seconds of MOSS
inference for 177 seconds of generated speech, with independent QC overlapping
synthesis. This is a speech-stage timing, not end-to-end video throughput.

The 7.44-second technical source passage naturally ranged from 5.76 seconds in
Portuguese to 10.72 seconds in German. Native duration control produced 7.52
seconds in all seven languages. The extra codec interval is not proof of exact
word alignment. Independent ASR agreed exactly on five controlled passages;
German and Hindi had small text discrepancies requiring listening review.
No controlled passage triggered clipping, click or repeated-waveform diagnostics.

All samples were closer to the intended speaker reference than to the other
speaker reference. Longer-passage similarity varies across languages, especially
for Seamus; do not equate this with a human rating or rank accents from it.
Japanese, Hindi and Portuguese introductions need explicit name-pronunciation
review. English-name transliterations inflate character errors in Japanese and
Hindi, and can also conceal a real pronunciation problem. Keep both hypotheses
open until someone listens.

Fourteen separate 1080p / 25 fps video samples completed, one per presenter per
language. Final mux frame counts, audio/video durations and file checksums were
verified after copying to the local machine. SyncNet estimated zero frame offset
in 13 samples, and one frame (40 ms) in the Hindi Chris sample. These uncalibrated
signals support review; they do not certify natural mouths or native speech.
The 14 samples took approximately 208 seconds of renderer wall time for 98
seconds of media; cold startup, preparation and transfer are separate. Rendering
remains substantially heavier than speech synthesis in this diagnostic workload.
All evaluation containers were stopped after export. All eight GPUs reported
zero allocated memory and utilization at that point.

## Reproducible video benchmark

`benchmark.py` reuses `experiments/video_benchmark` and its verified Oct 9 image
and cached checkpoints. Mount the complete experiments directory read-only at
`/experiments`, the jobs volume read-only at `/jobs`, the existing evaluation
cache at `/cache`, and a dedicated results directory at `/results`. No production
model/service configuration or media is modified. Set `HF_HUB_OFFLINE=1`.

```sh
python /experiments/multilingual/benchmark.py \
  --media /jobs/683ed8c1b5404fb6a978c2d53b7d0981 --output /results \
  --languages es,fr,de,pt --references --worker 7 --isolated
python /experiments/multilingual/benchmark.py \
  --media /jobs/683ed8c1b5404fb6a978c2d53b7d0981 --output /results \
  --languages ja,zh,hi --worker 2 --isolated
```

Run each worker in a separate container restricted to its assigned GPU.
`--isolated` uses a fresh process per dataset: the existing PyNvVideoCodec runtime
failed after several consecutive decoder creations in one warm process during
the first run. Completed, verified scores survived and the remaining work
completed after restarting both workers. The isolated mode avoids reusing that
CUDA decoder lifecycle. Checkpoint initialization uses a shared filesystem lock;
scoring still runs concurrently across GPUs. This adds model-loading overhead
to offline benchmarking, without changing the production rendering path.
After both workers complete, combine the reports:

```sh
python /experiments/multilingual/benchmark.py \
  --media /jobs/683ed8c1b5404fb6a978c2d53b7d0981 --output /results --finalize
```

All fourteen clips are measured in full. Each is split at the original speaking
window's end so its initial window can be compared with the same source frames
in the accepted V8 Spanish export. Seamus compares 122 frames starting at source
frame 94; Chris compares 188 frames starting at 992. V8's extra terminal padding
frame is outside both comparisons. The new texts differ from the accepted V8
translation, so image quality comparisons cannot establish phonetic accuracy.

Natural-duration tracking slightly changes Seamus's renderer crop smoothing.
For matched measurements every version uses the Spanish sample's audited ROI
sequence; remaining frames use each sample's own renderer ROIs. This keeps
measurement crops identical without changing the delivered videos. Full-clip
motion scores include the window split and must not be compared blindly with a
single uninterrupted full-video window.

The runner verifies candidate, original source, speech, baseline and normalized
source hashes; frame/crop metadata; pinned evaluator revisions; and checkpoint
consistency across both devices. A resumed dataset must match its complete
input identity. Missing observations stay unassessed. Paired metric differences
are only emitted when both measurements have full coverage. Results include
all eight raw metrics, coverage, per-window IQA minima/fifth percentiles,
encoded-media SyncNet diagnostics, provenance, HTML and CSV summaries. No
automatic realism percentage or language acceptance is produced.

`benchmark-results-2026-10-10.json` records the completed first run: 2,444 sample
frames plus 310 matching source and 310 V8 reference frames. Matched mouth IQA
scores were slightly higher in all fourteen samples (raw deltas +0.020 to
+0.560); face IQA deltas ranged from −0.00120 to +0.00454. These small changes
do not establish a perceptually better result. All paired image scores had full
measurement coverage. Silent-mouth metrics often had no eligible silence and
remain unassessed. Verified encoded-media SyncNet reports estimated zero offset
in thirteen samples and +40 ms in Hindi Chris, which had the lowest confidence.
Hindi and Japanese Chris are priority alignment reviews. The isolated runner
was tested on both Hindi samples: identical metric values and coverage, normal
process exits. Thirty-four local benchmark/language tests passed. All evaluation
containers exited; GPUs 2 and 7, and the other six GPUs, reported zero usage.

## Four-language expansion (October 10)

`cases-expansion.json` adds Gujarati (`gu`), Korean (`ko`), Tamil (`ta`) and
Punjabi in Gurmukhi (`pa`). Korean uses the pinned MOSS v1.5 and Qwen CUDA
services with isolated `ko` opt-ins. MOSS does not support the other three;
they use IndicF5 voice conditioning and IndicConformer CTC recognition. They
remain research trials rather than enabled production languages.

`cases-indic.json` and `indic_speech.py` run five speech trials per language,
using the identical English voice references. The pinned release includes both
the F5 flow model and Vocos weights; loading is strict. CUDA handles reference
resampling/gain, mel analysis, flow sampling, waveform decoding, and both ASR
networks. ONNX GPU I/O binding keeps encoder-to-decoder data on the GPU. CPU
neural fallback is rejected by execution-profile auditing. ONNX Runtime executes
small integer shape bookkeeping and boolean attention-mask construction on the
host; the audit allows only bounded metadata/mask operations and rejects host
neural tensor operations before returning
recognition. Runtime provider fallback is disabled. File I/O, text tokenization
and final CTC symbol decoding are also host operations. Models and Linux runtime packages are recorded
with hashes in `indic-runtime-lock.json`. Build the isolated image with the
locked packages in an `indic-wheelhouse` folder beside `Dockerfile.indic`.
No existing runtime image is modified.

IndicF5 requires the correct reference transcript and a generation duration.
The reference transcript is independently recognized from the checksum-verified
English reference audio. Duration estimation uses letter counts rather than
UTF-8 bytes, with a source-slot minimum for matched benchmark coverage; timed
trials explicitly target the source slot. These estimates are constraints, not
a learned duration prediction. Natural and timed trials can therefore coincide.
Output duration is quantized by the mel/vocoder frame size. Audio is never
time-stretched to fit, and video retains the common 25 fps source cadence.
Independent recognition, speech activity and listening remain necessary.

```sh
PYTHONPATH=/evaluation/scripts python /evaluation/indic_speech.py \
  --models /evaluation/indic-speech-models \
  --manifest /evaluation/cases-indic.json \
  --reference-transcripts /evaluation/reference-transcripts.json \
  --output /jobs/INDIC_JOB --qc-url http://127.0.0.1:8111
```

`--speech-only` and `--review-only` allow the independent phases to overlap
provisioning without regenerating verified speech. Gujarati, Tamil and Punjabi
receive independent recognition without claiming forced word alignment.
Punjabi Shahmukhi and regional dialect quality have not been evaluated.

Incremental benchmark batches pass `--anchor-report` with the original,
checksum-verified Spanish `video/reports.json`. This retains the same 122-frame
Seamus and 188-frame Chris source windows and the same crop geometry. Candidate
frames, baseline, original and normalized source, speech, evaluator revisions
and model weights are verified. Finalization expects every requested language
and both speakers; partial results cannot appear as a complete benchmark.
Use `--isolated` to retain the tested fresh-decoder-process lifecycle.

ASR comparisons across two different recognizers cannot rank language quality.
English reference conditioning in IndicF5 is an additional cross-language
identity risk: compare each generated voice with its English reference and
require native listening before promoting any language.

### Completed expansion results

`expansion-results-2026-10-10.json` records 20 additional speech trials and
eight complete video benchmarks, bringing the review collection to 11 languages,
55 speech trials and 22 video samples. The new audio contains 17 distinct
waveforms; each Indic technical natural/timed pair is identical. All matched
mouth/face image measurements have full coverage. New mouth IQA deltas range
from -0.104 to +0.527 and face deltas from -0.00256 to +0.00493 relative to
Spanish V8. These small mixed differences do not establish a perceptual gain.

All eight new encoded-video SyncNet estimates are zero offset, with provisional
confidence 3.89–5.71. Every new voice embedding is closer to its intended
presenter than the other presenter. Neither observation certifies naturalness.
Priority listening includes Tamil Chris technical speech (ASR character
difference about 21%), Tamil names, the Gujarati question/Chris passage and
Korean names/context. Script and proper-name differences can inflate ASR errors;
ASR models also differ between batches. No language has been promoted.

The audited Indic ASR encoder profile contains 1,757 CUDA operations, 480 small
integer metadata operations and three boolean mask operations on CPU. Its CTC
decoder contains two CUDA operations and no CPU operations. CPU neural execution
is rejected. All evaluation containers exited successfully; GPUs 0–7 reported
zero memory usage and zero utilization after release. Forty-one local tests
passed, and all 55 audio/22 video hashes and video frame counts were verified.
