# Budapest 60 • translated speaker, end to end

This records the one end-to-end run that works today: a recorded take goes through the product translation pipeline (transcribe, translate, cloned voice, lip-sync) and the lip-synced speaker is placed in the Budapest scene with the scene ambience. It was run on the XE7740 on 30 December 2026 with the Parth take and Hungarian.

The scene itself, its locked files and the recording marks are described in [budapest-60.md](budapest-60.md). Read that first.

## Run

On the box, with the translation stack up and the six locked scene files under `$SCENES/budapest-60`:

```bash
export SCENES=/path/to/scenes BEN3=/path/to/ben3.safetensors DAVID=/path/to/normal-model.onnx
bash experiments/scene_backgrounds/ten_cities/motion/budapest60/translate_and_place.sh take.mp4 hu /data/work/budapest-take-001 5
```

To keep a job's approved speech and re-render only the mouth (for example after a renderer change), set `PARENT_JOB` to that job's id. The script then calls the backend's `revise` endpoint from the lip-sync stage. In practice the translation and voice vary from run to run, and a fresh job can fail the automatic speech check on one line; re-rendering from an accepted job avoids that.

The script writes `job/` (lip-synced take, dubbed speech, translation, quality report) and `out/picture.mp4`, `out/picture.scene.json` and `out/final.mp4`.

## Lip-sync settings used

The renderer default for this run is the Teacher model at 8 steps, with the speaker's own fine skin texture kept over the render and the restorer's teeth let through. That change lives on the branch `translation/mouth-teacher-dec30` (renderer service and compose defaults). The backend and every renderer must be started with the same variant and step count, or jobs fail with "TBDub replica differs from the frozen quality model".

Measured on the 48.7 s Parth take against the 2-step Student model with identical speech: cheek-shading steps over 6 levels fell from 85 frames to 25, one-frame jumps in mouth opening from 23 to 2. Some flashing remains. Motion and lip-sync were judged by a person on 15-second samples only.

## Where this departs from the scene guide

- **Translated-speech route.** The guide applies mouth edit files to the original take before lighting, with one matte from the camera original. This run mattes and lights the pipeline's lip-synced video instead, because the pipeline delivers a finished video and no edit files. The lip-synced video is 25 fps, so fine-detail recovery is off (`temporal_detail` and `supported_texture` are 0 in the audit file).
- **Length.** `place_short.py` is `place.py` with the 60-second check replaced by the take's own length and the end fade moved to its last eight frames. The plate still runs uncut from frame 0, so the tram crossing stays at 12.4–19.16 s.
- **Speech level.** The dubbed speech is lowered by 1.5 dB to sit near −18 LUFS before the unity mix with the ambience.
- **Surface normals on CPU.** The DAViD model ran with the CPU provider; the image on the box has no ONNX Runtime GPU build for its CUDA version.
- **Release checks.** The per-recording checks in the guide still need a person. They were not completed for this run.

## Not in the repository

The plate, ambience and other locked scene files, the model checkpoints and every render stay out of git. The scene files come from the production ZIP described in the scene guide.
