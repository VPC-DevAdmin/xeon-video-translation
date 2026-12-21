# Source-first rendering for translation

The original upload supplies the presenter throughout the job. Prepare its matte and surface geometry once. Keep the recording in its own lighting while TBDub predicts speech. After the selected take is known, apply that local edit to the original, light the resulting speaker once, and composite in linear RGB. Both the untranslated control and translated version use the same camera, environment and finish.

## Enabling a scene

Install the updated shared package in the backend image and run the updated TBDub app on each participating worker. Set `SCENE_ROOT` to the backend's read-only scene directory (default `/models/scenes`). Submit a job in quality, fast or stream mode with `lipsync_backend=tbdub` and `options_json={"scene_id":"london_e5_source"}`. Leave pre- and post-stabilization disabled. Omitting the scene ID retains the existing translation path. There is no UI selector in this branch.

The first release targets a locked camera and one presenter, with SDR, square pixels, normalized orientation and even dimensions. It uses the existing 25 fps timeline. A full job needs a prepared source keyed by the SHA-256 of the **exact upload** and a moving plate covering the full duration at source resolution. The 30-second E5 sample covers only a subsection of the 48.72-second recording. Use the range commands below for that sample. A short plate causes a failure before the first segment is published. No automatic looping or stretching is applied.

## Preparing the source

Use a writable staging directory, then mount it read-only in the backend. Run these commands from the project root after setting `SOURCE`, `ROOT`, `BEN3_DIR` and `DAVID_MODEL`. BEN3 needs its implementation, weights, compatible Transformers and Pillow. Geometry uses OpenCV and ONNX Runtime with the project's DAViD BGR model. The stages can run in different environments. The examples use the XE7740. The default analysis devices are CPU and CPUExecutionProvider.

```sh
export PYTHONPATH="$PWD/shared:$PWD/backend:$PYTHONPATH"
PYTHONPATH="$BEN3_DIR:$PYTHONPATH" python -m scene_render --root "$ROOT" --source "$SOURCE" matte \
  --device cuda --ben3 "$BEN3_DIR/ben3.safetensors" --out alpha.mkv
python -m scene_render --root "$ROOT" --source "$SOURCE" geometry \
  --alpha alpha.mkv --david "$DAVID_MODEL" --provider CUDAExecutionProvider --out normals.npz
python -m scene_render --root "$ROOT" --source "$SOURCE" prepare \
  --alpha alpha.mkv --normals normals.npz
```

Preparation checks frame counts and dimensions and writes `sources/<sha256>/analysis.json`, lossless grayscale `alpha.mkv` and memory-mapped `normals.npy`. Existing prepared directories are immutable. Use a separate staging root to evaluate a different analysis. External analysis can enter through `prepare` with native FFV1 gray alpha and an NPZ containing `n[frames,height,width,3]` unit normals for the full-height square, horizontal crop origin `x0`, crop side `size` and `start=0`. A profile with zero directional terms can omit geometry.

## Preparing the London plate

Set `PLATE` to the E5 V8B background without a presenter. The two offsets in the calibration place the top left of the resized full source frame. The 85% scale, x=550 and y=162 include the 36-pixel London adjustment. For a different location, calibrate the horizon and lighting before rendering the translation. Adjust the profile against the original-speech control.

```sh
EXP="$PWD/experiments/scene_backgrounds/london_e5_source"
mkdir -p "$ROOT/london_e5_source"
cp "$EXP/scene.json" "$ROOT/london_e5_source/"
cp "$PLATE" "$ROOT/london_e5_source/plate.mp4"
(cd "$ROOT/london_e5_source" && python "$EXP/focus.py")
```

The profile controls exposure and directional strength in stops, color bounce from the visible sky and wall, blue spill at the boundary and on skin, focus, contrast and grain. The optional uint8 `defocus.npy` map puts the bridge behind the wall and railing. This is a calibrated approximation. Absolute lighting and scene geometry cannot be recovered from a single view. The camera response is Rec. 709 and the render assumes SDR inputs. No generative facial restoration is applied.

## Replaying the London test

The standalone test uses original frames 437 through 1186 and plate frames 0 through 749. Use the approved Gujarati WAV aligned to the entire source. The isolated worker must have access to the cached source face tracks or the existing tracking service. Run the speech helper in the TBDub environment with its app and model paths on PYTHONPATH. It uses 25 frames of context on either side of each 250-frame core. The backend normally plans these windows itself.

```sh
python "$EXP/speech_windows.py" "$SOURCE" "$GUJARATI_WAV" "$EDITS"
python -m scene_render --root "$ROOT" --source "$SOURCE" render \
  --scene london_e5_source --start 437 --frames 750 --device cuda --out control.mp4
python -m scene_render --root "$ROOT" --source "$SOURCE" render \
  --scene london_e5_source --start 437 --frames 750 --device cuda --out dub.mp4 \
  --edit "$EDITS/edit0.speech.npz" --edit "$EDITS/edit1.speech.npz" --edit "$EDITS/edit2.speech.npz"
ffmpeg -i control.mp4 -ss 17.48 -i "$SOURCE" -map 0:v -map 1:a -t 30 -c:v copy -c:a aac -b:a 192k -movflags +faststart V13-English.mp4
ffmpeg -i dub.mp4 -ss 17.48 -i "$GUJARATI_WAV" -map 0:v -map 1:a -t 30 -c:v copy -c:a aac -b:a 192k -movflags +faststart V13-Gujarati.mp4
python "$EXP/review.py" . "$V11E"
```

Standalone renders are unbadged review files. In production, the scene writer applies the configured badge during the H.264 encode and mux copies the video stream. The writer needs FFmpeg with libx264 and drawtext for enabled badges. The compositor uses PyTorch operations and software video I/O. The current TBDub service still requires CUDA. AMD and Intel hardware have not been validated.

## What to verify

* TBDub emits native RGBA tiles around the union of original and translated lips before its ordinary full-head review encode. The lower cheek and chin transition is feathered. The whole-head MP4 remains available to existing retake and motion-continuity checks. Its pixels are never the scene master.
* Each selected edit has an absolute start, rectangles and a checksum. Retakes, cache reuse and outgoing face tails preserve the chosen edit. Silent gaps use the same original source, matte and moving background. A single session retains illumination history across publishes. Grain uses the absolute frame number.
* Bounds, duration, checksum and final timing checks fail closed. The job's `scene.json` records analysis hashes, placement, plate and depth hashes, edit windows and watermark status. Optional final visual checks render an original-speech control with the same lighting and project face crops into the output coordinates.
* Compare native crops at 4.8, 10, 20 and 26.72 seconds. Check eyes, hair, hands, sweater and lanyard, then watch lip closure, teeth and the joins at normal speed. Compression can produce small decoded differences outside the edit. The review metrics measure those differences and frame timing. They cannot certify realism, audio sync or identity.
