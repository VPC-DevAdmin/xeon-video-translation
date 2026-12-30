# London E5 V20 · SeedVR2 restoration trial

V19Mix remains the selected baseline. This experiment adds an opt-in source filter to Finish after native detail recovery and before speech patches and relighting. No production profile enables it. All five treatments share a single SeedVR2 3B FP16 pass. The AI reference is used only by the reviewer.

## Test conditions

Original English, 85% placement, V18 A+B plate, 25 Hz renderer frames 437–561, no speech edits, 120 delivered frames at 24 fps, 1920×1080. The track contains 321 lossless 416×416 crops at 60 Hz with handles. The registered crop follows the eyes using integer translation. The model outputs 832×832 PNGs in nine 49-frame batches with 13 frames of overlap, seed 42, default LAB color correction. All 125 selected input crops must equal the renderer's source pixels before restoration. The shared restoration pass took about four minutes including the initial 3B weight download on the XE7740.

The renderer downsamples the restored crop, subtracts input luma, removes broad changes with a 1.65 px Gaussian and caps the residual at ±12 levels. A–C blend 20%, 40% and 60% into forehead, cheeks and chin. D discounts inconsistent detail using motion compensation from both adjacent 60 Hz frames, capped at 85% on forehead, 68% on cheeks and 42% on chin. E replaces the inner face including eyes and mouth with the restored RGB, feathering at the perimeter. E is diagnostic only. The masks are calibrated for this shot. Review or replace them for any other speaker or camera setup.

## Findings

At 4.79 s the measured texture is the standard deviation of high-pass luma at photo resolution. The two correlation columns summarize repeatability of normalized high-frequency patterns on 60 low-change frame pairs per region, selected from the control. Encoding, movement and noise affect these numbers. They cannot establish identity or authentic pore detail.

| Render | Forehead | Lit cheek | Shaded cheek | Chin | Eye corr. | Mouth corr. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched V19Mix | 1.56 | 1.46 | 2.14 | 3.50 | .929 | .816 |
| V20A | 1.65 | 1.61 | 2.40 | 3.63 | .928 | .817 |
| V20B | 1.88 | 1.76 | 2.60 | 3.82 | .929 | .818 |
| V20C | 2.02 | 2.00 | 2.80 | 4.12 | .929 | .817 |
| V20D | 1.88 | 1.86 | 2.57 | 3.67 | .929 | .817 |
| V20E | 2.34 | 2.48 | 3.32 | 4.98 | .875 | .701 |
| Photo | 2.39 | 2.47 | 2.76 | 3.90 | — | — |

C gives the most convincing visible skin improvement of the protected variants. Its chin is slightly too coarse. D reduces temporal variation over C on forehead and cheek, though both show more absolute frame differences than the control. A is hard to distinguish at presentation size. B is a conservative improvement. E introduces stronger stubble, more conspicuous eyelids and tooth outlines. Inspect the blink at frame 44 and teeth at frame 63. The video retains the booth lighting around the eyes and the photo shows a different expression. No claim of long-term stability follows from five seconds.

## Reproduce

Use the existing V18 and V19 files on XE7740. From the project root, sync this directory's contents and shared/scene_render into /data/scene-dec10/scenes/london-e5-v20 so the latter appears as scene_render/. In that directory prepare the isolated CLI and dependency folder once.

```sh
git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git seed
git -C seed checkout f7362118d67db1045f4374428a0f5c814c7d0b7a
docker run --rm -v "$PWD":/work -w /work wow-gen:trailer python -m pip install --target /work/deps --no-deps rotary_embedding_torch==0.9.2 gguf==0.19.0
```

Check free GPU slots and adjust run.sh before running. Use a clean restored/ directory. Run `bash run.sh prepare` for the lossless track, CLI inference and cache. Inspect check437.png, check483.png and check557.png for original, model and protected treatment areas in green. Run `bash run.sh render` to render all six, or `bash run.sh V20C 1` for C on device 1. Cache hashes and the original scene audit accompany each output. Only this inference setup was tested on the XE7740.

Copy the six MP4s and matching scene JSONs to v20 alongside v19 and reference. With EXP pointing to this script directory, run the following from v20 on the review machine with NumPy, OpenCV and FFmpeg.

```sh
python "$EXP/deliver.py"
python "$EXP/review.py"
cp "$EXP/review.html" index.html
```

The publisher checks the source, plate, profile, restoration cache, timing and original AAC packet hashes. Only the final packet duration is trimmed. A matched five-second V19Mix encode controls for clip length. Both JSON reports also include the archived 15-second V19Mix at matching timestamps. Motion comparison files are re-encoded for review. Measurements use the delivered individual clips.

Run the unit tests from the repository root with `PYTHONPATH=shared:. python -m pytest experiments/scene_backgrounds/london_e5_v20 backend/tests/test_scene*.py`.
