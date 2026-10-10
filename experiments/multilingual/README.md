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
