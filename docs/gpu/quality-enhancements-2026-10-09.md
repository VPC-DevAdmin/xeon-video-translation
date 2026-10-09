# Quality experiments — October 9

Branch: `quality/oct9-enhancements`. Accepted pipeline snapshot: `7042048`.
No merge or production default promotion has occurred. New controls default to off.

Follow-up: the tinted rectangle in `visual-v2` has a systemic compositing fix.
The tight `visual-v3-foreground` mask regressed head-turn mouths and was replaced
by `visual-v4-head-exterior`; see [the broad head correction](head-compositing-2026-10-09.md).
The next decoded-video, continuity and model comparisons are documented in
[the follow-up implementation](quality-next-2026-10-09.md). Broad head compositing
is mandatory in the branch renderer, independently of the experiment switches.

## Implemented

- [x] Score whole-word, single-speaker voice references with cached CUDA delivery analysis. Exclude overlapping speakers. Retain the established reference for content retries.
- [x] Offer separated references when an aligned `vocals.wav` already exists. Compare speaker identity before considering a separated reference; no new separation model is silently enabled.
- [x] Map bilingual clause boundaries, screen generated speech, retry complete utterances and recheck after fitting. Reject invalid/reordered mappings; expose uncertain coverage and retain the whole-utterance gate.
- [x] Add validated MOSS pause, IPA and continuation controls. Preserve display text and content verification. Continuation trims its reference prefix through the pinned processor's decoder.
- [x] Plan exact frame windows around silence and shot cuts. Bound long VAD requests with overlap. Preserve parallel workers and context without crossing hard cuts.
- [x] Add conservative skin color fitting and translation-only tracked crops. No image smoothing, frame interpolation or word splicing. Cache keys include the experiment parameters.
- [x] Add CUDA SyncNet and RAFT diagnostics, pinned assets, confidence checks and guarded complete-window retakes. A better sync score cannot authorize additional source-relative jump or texture flags.
- [x] Expose experiment use and uncertain phrase coverage in the existing quality report/UI.
- [x] Test isolated services on XE7740; render a two-minute visual comparison; create separate pipeline speech examples.
- [ ] User viewing/listening approval, additional source-video validation, then merge.

## GPU results

Two-minute `visual-v2` changes crop, color and render boundaries while retaining
the accepted speech. 1920×1080, 25 FPS, 3,001 frames, 120.04 seconds. CUDA NVDEC
sequential decode and uniform presentation timestamps passed. Decoded PCM is
identical to the accepted master. Exported speech checks: 0 content, timing or
delivery failures across 19 lines. Two existing recognizer review flags remain.

Three renderer workers completed the render/mux/delivery-review replay in
**283.00 seconds**. This excludes fresh transcription, translation and synthesis.
It is not a matched performance benchmark against the 260.79-second accepted
replay: different windows, cold worker caches and overlapping production work
make that comparison inconclusive. Treat the controls as possible quality gains,
not demonstrated speed improvements.

The moving-face excerpt's SyncNet confidence rose from 1.19 (unreliable) to 4.22
(reliable), with a one-frame estimated offset. Crop alignment also affects this
score; it does not establish better perceptual quality. Diagnostics are computed
on generated crops before color correction/composition. The two-minute render
has 32 advisory temporal flags and no appearance flags; these remain viewing cues.

Diagnostic controls passed: delaying audio 200 ms changed estimated offset by
five frames; a frozen face had zero mouth motion and was marked unreliable.
Confidence/flow thresholds remain provisional pending calibration on more videos.

The actual speech pipeline passed the intro and a multi-clause line. For the
latter, two internal boundaries differed from source timing by −0.16 and −0.36
seconds, within the 0.45-second gate. Several raw pilot takes changed names or
missed timing and were rejected. Cleaner references and continuation are not
universal improvements. The main comparison uses accepted audio; listen to the
separate examples before enabling new speech settings.

The initial color trial over-darkened a face on a head turn. The revised fit
excludes background/shirt pixels and limits Lab changes. It remains opt-in.

## Local checks

Final validation: targeted backend, MOSS service, tensor/reference parity tests,
TypeScript checking and `git diff --check`. Exact counts and GPU evidence are
recorded in `quality-enhancements-2026-10-09-results.json`.

## API controls

Pass this object inside job options for an explicit quality experiment. Select
MOSS on a host with speech verification, activity timing and delivery screening.
Enable each control separately when measuring its effect.

```json
{
  "translation_profile": "quality",
  "quality_enhancements": {
    "reference_selection": true,
    "clause_timing": true,
    "speech_control": "controlled",
    "boundary_planning": true,
    "color_mode": "stable_skin",
    "crop_mode": "tracked",
    "learned_video_checks": true
  }
}
```

`speech_control: "continuation"` is a separate trial. `phonemes` maps exact terms
to plain IPA. `separated_reference` requires reference selection and an existing
aligned vocals stem. Learned video checks require pinned diagnostic assets. A
tracked crop that cannot safely contain the visible face fails with a review
message; explicitly choose the fixed crop for that shot.

## Reproduce safely on XE7740

Use a separate branch checkout. Build a separate renderer image so it includes
`soundfile` (required by optional learned diagnostics). Do not restart the demo.

```sh
docker build -f services/lipsync-tbdub/Dockerfile.gpu -t polyglot-quality/lipsync-tbdub:oct9 services/lipsync-tbdub
python3 experiments/translation_quality/download_video_qc.py --root /tmp/video-qc-oct9
python3 experiments/translation_quality/isolate_services.py start --root /home/user/quality-oct9-branch --diagnostics /tmp/video-qc-oct9
docker exec -e PYTHONPATH=/app:/shared polyglot-quality-oct9-runner python /trial/experiments/translation_quality/enhancement_replay.py --name visual-v2
docker exec -e PYTHONPATH=/app:/shared polyglot-quality-oct9-runner python /trial/experiments/translation_quality/enhancement_synthesis.py --line 9 --clauses --name pipeline-clauses-v2
python3 experiments/translation_quality/isolate_services.py stop
```

Replay scripts intentionally use the frozen job
`570c7924398c41a8bb026821e50e7848` and trial container names. The helper refuses
colliding names and cleans up only its own labeled containers. Check free VRAM
and storage before starting. Trials share GPU devices with the existing demo,
so schedule a quiet period for performance measurements.

## Remaining promotion gates

1. Compare mouth detail, beard texture, skin color and motion against the accepted
   master at the intro, 36–40 seconds and 103–106 seconds. Listen to intact speech
   examples. Keep any setting that regresses disabled.
2. Run an ablation on several unseen videos, including profile faces, overlapping
   speakers, music and shot changes. Calibrate diagnostic reliability separately
   from perceptual ratings. Benchmark matched warmed workers under the same load.
3. Stage model trials from `experiments/translation_quality/new-model-candidates.json`.
   The pinned LipForcing 14B CUDA adapter and isolated trials are now documented in `quality-next-2026-10-09.md`; separate model storage is provisioned.
   its advertised 31 FPS is for the unreleased 1.3B model. LTX Dub-It and SAM-Audio
   require provider access. No terms or access requests were submitted.
4. Generated motion history is now an opt-in experiment with content-addressed
   dependencies. It serializes dependent speaker windows and remains disabled
   pending a demonstrated perceptual benefit; see `quality-next-2026-10-09.md`.
5. Merge after user approval. Default promotion is a separate decision supported
   by the additional-video and performance comparisons.

Official references: [MOSS controls](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_model_card.md),
[SyncNet](https://github.com/joonson/syncnet_python),
[RAFT](https://docs.pytorch.org/vision/stable/models/raft.html),
[LipForcing](https://github.com/cvlab-kaist/LipForcing),
[LTX Dub-It](https://docs.ltx.io/open-source-model/feature-guides/audio/dub-it-beta),
[SAM-Audio](https://github.com/facebookresearch/sam-audio).
