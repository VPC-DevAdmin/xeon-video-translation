# Translated-video benchmark — October 9

Implemented on `quality/oct9-enhancements`. [Reproduction instructions](../../experiments/video_benchmark/README.md)
and [machine-readable evidence](video-benchmark-2026-10-09-results.json).

## Completed run

The CUDA-first THEval adapter evaluated the exact V8 two-minute export, V7 Spanish
baseline and aligned English source. Each scan decoded **3,001 frames**, assessed
**2,999 active-speaker frames** in **18 windows**, and yielded all eight aggregate
metrics. Two non-speaking gap frames are outside active-speaker scoring. All
eligible face/landmark observations were measured, with 100% detection coverage.
Seven Spanish windows contain no eligible 300ms silence; their silence metric
remains explicitly unassessed. Eleven windows contribute to silent-lip stability.

| Raw metric | English reference | Previous Spanish | Latest Spanish |
| --- | ---: | ---: | ---: |
| Scene aesthetics | 5.70913 | 5.72051 | 5.72009 |
| Mouth image quality | 18.42069 | 17.74125 | 17.74399 |
| Face image quality | 0.39928 | 0.36409 | 0.36420 |
| Lip movement diversity | 1.65466 | 1.80184 | 1.79555 |
| Head movement complexity | 13.76451 | 13.92562 | 13.92860 |
| Eyebrow movement | 0.01147 | 0.01107 | 0.01121 |
| Silent mouth variation | 0.01980 | 0.00883 | 0.00891 |
| Mouth/amplitude difference | 0.24641 | 0.26098 | 0.26144 |

Different metrics have different raw scales. Speaking-face image scores are
essentially unchanged; these tiny differences establish no perceptual improvement.
They are consistent with retaining the speaking-face generation while changing
outgoing silent handoffs. Dynamics are not monotonic quality scores; source English
and target Spanish have different phonemes, pauses and expression.

The separately hash-verified CUDA handoff checks improve from **4/5 flagged
transitions to 0/5**, with **65/65 contextual frames assessed** in each version.
These checks use provisional source-relative upper-head texture thresholds.
The benchmark preserves the existing **17/18 reliable SyncNet windows** and
requires review of **36.00–39.52 seconds**. It reuses the exact export's delivery
reports; it does not rerun speech recognition or certify lip anatomy.

Each fresh neural scan took **about 235 seconds**. The three-version comparison
used GPU 7; its owned container was removed afterward. GPU 2 and production services
were untouched. Models, cache, Docker image, runtime freeze, hashes and executed
adapter source snapshot were preserved. Seventeen local regression checks passed;
GPU smoke and complete scans passed. Local results contain JSON, a review page
with video/seek controls, and per-window/summary CSV files.

## Interpretation and next gate

This is an adapted THEval evaluation, not an official leaderboard submission.
No calibrated aggregate score or automatic quality-floor pass is claimed. The
source English video is useful for appearance/motion comparison; it is not matched
Spanish ground truth. CPU MediaPipe exists only in the isolated offline evaluator;
quality models, head pose, face detection, speech activity, RMS and decode use CUDA.

Before using scores as promotion gates, collect accepted/rejected examples and
several unseen clips with head turns, beards, overlapping speakers and shot cuts.
Use blinded listener/viewer ratings to calibrate each proxy and test sensitivity
on held-out examples. Identity and phoneme/viseme correctness remain separate
unmeasured dimensions; image-quality or timing scores alone cannot establish them.
