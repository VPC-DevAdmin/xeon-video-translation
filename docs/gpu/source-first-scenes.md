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

## V14 London English comparison

These cumulative profiles leave V13 unchanged. All three use original speech, an 85% scale and the same 30 seconds of background motion. The renderer has no access to the photographic reference. The comparison script uses it only for display and measurements.

| Profile | Incremental change | Review focus |
| --- | --- | --- |
| V14A | `daylight_balance` uses broad samples from the original to warm skin and reduce bright overhead illumination. | Check forehead highlights, cheek shadows and hands. |
| V14B | `navy_detail` uses surface normals and recorded knit texture. The London `fabric_top` excludes the upper 38.5% of the native frame and fades in over the shoulders. | Check dark folds, the left sleeve in motion and any weave shimmer. Recalibrate the exclusion for another camera. |
| V14C | `plate_detail` adjusts wall and ground exposure, local contrast and the amount of blur on the floor and distant bridge. | Compare masonry and pavement detail with the sweater, then check the hairline. |

To reproduce, start from the prepared V13 assets described above. Use a new review folder with the original V13 English video and control manifest in the adjacent `v13/final` folder and the photographic guide in the adjacent `reference` folder. Run the profile staging step in a writable scene root. Its links point at the existing V13 assets.

```sh
python "$EXP/variants.py" "$ROOT"
for version in V14A V14B V14C
do
  python -m scene_render --root "$ROOT" --source "$SOURCE" render --scene "$version" \
    --start 437 --frames 750 --device cuda --out "$version.mp4"
  ffmpeg -i "$version.mp4" -i ../v13/final/V13-English.mp4 -map 0:v -map 1:a \
    -c copy -movflags +faststart "$version-English.mp4"
done
python "$EXP/compare_english.py" .
cp "$EXP/compare.html" index.html
```

The review checks matching source and plate hashes, placement, the absence of speech edits, audio payloads and the 25 fps grid. It compares fixed patches at frame 120 at the reference resolution. Fine detail is the standard deviation of luminance after subtracting a one-pixel Gaussian blur. The quiet-motion check uses the lowest quartile of V13 frame-to-frame changes in a fixed sweater patch. Higher texture contrast can increase these measurements even when the garment moves naturally. Use these diagnostics alongside visual review.

## V15 London detail and lighting experiments

V15 keeps the original English window at frames 437 through 1186, the London E5 plate from frame zero and the V14C placement at 85%. Each individual experiment enables one treatment at full strength. The combined profile balances the treatments after inspecting the individual renders. The AI still is a visual guide with different facial geometry and expression. No pixels from it enter the render.

| Test | Treatment | Combined setting |
| --- | --- | --- |
| A | Antialiased bicubic resize of premultiplied RGB and alpha, with an alpha bound and 22% less knit enhancement | On |
| B | Reinforce signed source luma detail supported by motion-aligned samples on both sides of the current frame | 0.52 |
| C | Bounded local contrast at three scales, reduced around strong edges and the matte | 0.80 |
| D | Modulate sky and wall light using normals and soft color and brightness masks for skin, dark fabric, hair, lanyard and highlights | 0.35 |
| E | Apply one shadow and highlight curve to the composite and vary the existing grain with exposure | 0.33 |

All new controls default to off. B uses CPU OpenCV DIS flow and needs a zero-origin constant-rate recording above 25 fps. It verifies each selected source frame against FFmpeg's 25 fps decode. Two frames on either side must be available. A failed alignment stops preparation. An incomplete neighborhood adds no detail. The cached signed correction is bounded to five 8-bit luma levels. It is applied before speech tiles and lighting. Allow about 2.4 GiB of additional disk per 1,218-frame 1080p source. The source, alpha and detail checksums are verified when loading the cache. D requires prepared normals and assumes this locked camera height. Its masks approximate materials and do not track individual accessories.

For a fresh isolated scene root, place the existing prepared source under `sources/`, the V14C profile at `base.json` and the existing plate and lens map under `london_e5_source/`. Use absolute paths for SOURCE, ROOT and EXP. EXP points to `experiments/scene_backgrounds/london_e5_source`. Run the detail step once per source. The render loop writes into the local v15 review folder or an equivalent staging directory on the render host.

```sh
python -m scene_render --root "$ROOT" --source "$SOURCE" detail
(cd "$ROOT" && python "$EXP/v15.py")
for version in V15A V15B V15C V15D V15E V15Mix
do
  python -m scene_render --root "$ROOT" --source "$SOURCE" render --scene "$version" \
    --start 437 --frames 750 --device "$DEVICE" --out "$version.mp4"
done
```

From the local v15 folder beside v14 and reference, with all six MP4 files and their scene manifests present, run the following. The review grids use FFmpeg with drawtext. Set REVIEW_FONT to a TrueType font path outside macOS.

```sh
for version in V15A V15B V15C V15D V15E V15Mix
do
  ffmpeg -i "$version.mp4" -i ../v14/V14C-English.mp4 -map 0:v -map 1:a \
    -c copy -movflags +faststart "$version-English.mp4"
done
python "$EXP/compare_v15.py"
python "$EXP/motion_v15.py"
```

Open index.html to switch stills or play the motion comparisons. The verification report measures the 95th percentile of absolute changes in fine contrast over the quietest quarter of V14C frame pairs for each patch. Fixed patches can include residual motion and encoding noise. At 4.8 seconds the combined eye, sweater and strap contrast increased 23%, 33% and 26% over V14C. Quiet sweater variation rose from 0.184 to 0.269. Inspect fast lip closure near 9.7 seconds, the gesture near 18.9 seconds and fabric motion near 20.3 seconds. The still cannot establish temporal quality.

## V16 London lighting, texture and focus

Each V16 profile starts from V15Mix at 85% and enables just one additional control at strength 1. All five accept values from 0 to 1 and default to zero. These profiles assume the original E5 waist-up presenter framing and the open sky at camera left. The masks use fixed source-frame height ranges and soft material cues from the recorded presenter. Recalibrate for other framing or lighting. No photographic target pixels enter the renderer.

| Test | Profile setting | Operation |
|---|---|---|
| V16A | `sky_light` | Use source normals and sampled sky and wall colors to shape hair and shoulder highlights, reduce the overhead forehead highlight and add lateral fill. Requires normals. |
| V16B | `material_shadows` | Separate fold shadows from weave contrast, add directional texture response and limit blue reflections on the mic and watch. Requires normals. |
| V16C | `reconstruction` | Add a confidence-weighted luma correction before speech edits. Require motion agreement on both sides of the source frame. Reduce the correction on skin, facial features and already enhanced knit. |
| V16D | `optical_match` | Constrain contour contrast to nearby foreground values with alpha-weighted samples. Soften the nearby facade using the lens map while protecting the bridge and ground. Requires defocus.npy. |
| V16E | `shot_calibration` | Apply fixed forehead highlight compression, selective shadow neutralization, a cloth contrast curve and less grain over the speaker. |

V16C uses the same verified native capture frames as V15 but keeps a separate cache. It projects a mildly blurred center frame onto the four neighboring sampling grids and maps the residuals back using bidirectional DIS flow. One bounded update adjusts the native grid by at most four 8-bit levels. Lack of subpixel displacement, large motion, inconsistent flow, occlusion or incomplete support can suppress the correction. The extra cache costs about 2.4 GiB at 1,218 frames of 1080p. It is optional for A, B, D and E.

Use an isolated scene root containing the existing prepared source, V15 detail cache and london_e5_source plate and depth assets. Copy the V15Mix profile alone into base.json. With the same environment as V15, run the following once for the new root.

```sh
python -m scene_render --root "$ROOT" --source "$SOURCE" reconstruct
(cd "$ROOT" && python "$EXP/v16.py")
for version in V16A V16B V16C V16D V16E
do
  python -m scene_render --root "$ROOT" --source "$SOURCE" render --scene "$version" \
    --start 437 --frames 750 --device "$DEVICE" --out "$version.mp4"
done
```

From the local v16 folder beside v15 and reference, with each original render and corresponding scene manifest present, run the matched review. The motion grid uses the same drawtext font setting as V15.

```sh
for version in V16A V16B V16C V16D V16E
do
  ffmpeg -i "$version.mp4" -i ../v15/V15Mix-English.mp4 -map 0:v -map 1:a \
    -c copy -movflags +faststart "$version-English.mp4"
done
python "$EXP/compare_v16.py"
```

The first tile in V16-motion.mp4 is V15Mix. Each comparison PNG pairs a frame at 4.8 seconds with the baseline and the AI still. Inspect poses.png and verification.json for the other poses and per-region variation. A larger change between frame pairs can reflect real motion or encoding noise as well as instability.

### V16Mix

The combined London profile retains V15Mix, including its temporal detail cache. It splits the forehead correction between sky light (0.72) and shot calibration (0.28), uses material shadows at 0.75 and optical matching at 1.0, and leaves V16C reconstruction disabled. The separate reconstruction cache is unnecessary for this profile.

Use the same V16 root and V15Mix base.json. Run from a separate v16mix review folder beside v15 and reference to keep the independent V16 reports intact. If rendering remotely, copy both V16Mix.mp4 and V16Mix.scene.json into the review folder before muxing.

```sh
(cd "$ROOT" && python "$EXP/v16.py" --mix)
python -m scene_render --root "$ROOT" --source "$SOURCE" render --scene V16Mix \
  --start 437 --frames 750 --device "$DEVICE" --out V16Mix.mp4
ffmpeg -i V16Mix.mp4 -i ../v15/V15Mix-English.mp4 -map 0:v -map 1:a \
  -c copy -movflags +faststart V16Mix-English.mp4
python "$EXP/compare_v16.py" --mix
```

V16Mix-pair.mp4 places V15Mix on the left. At 4.8 seconds, forehead luminance moved from 158.58 to 153.31 against 153.65 in the guide. Fine contrast in the nearby brick patch fell from 4.92 to 4.35 against 4.25. The quiet-frame sweater contrast change rose from 0.270 to 0.370 at the 95th percentile. Inspect the knit near 3.44 seconds for shimmer before selecting a delivery profile.

## V17 London motion and sound

V17 keeps the V16Mix English window, speaker position, 85% scale, source analysis and 25 fps timeline. The three new renderer controls default to zero. The outdoor mix and new plate are opt-in experiment assets. They leave the production audio defaults and existing scenes intact.

| Test | Change from V16Mix | Sound |
|---|---|---|
| A | Copy the original H.264 packets and verify their hash | Isolated original speech and synthesized stereo terrace ambience |
| B | `stable_materials=1` uses motion-aligned material masks and local contrast estimates with less enhancement during fast movement | Original |
| C | `shared_sensor=1` uses shared highlight compression, lens response and exposure-dependent luma and chroma noise. The final render uses x264 medium CRF 13, so this test also includes an encoding change | Original |
| D | `stable_edges=1` adjusts fractional coverage, blue spill and local reflected color at the boundary | Original |
| E | Replace the plate with a new assembly of the existing Wan takes and V7b departures, with continuous cloud drift, stronger river ripples and slightly higher traffic visibility | Original |
| Mix | B at 0.90, C at 0.78, D at 0.85 and E's plate | Same as A |

B and D use OpenCV DIS on quarter-size images. History contains the last guide image and smoothed fields. The renderer rejects unreliable correspondence and resets on cuts or discontinuous frame indices. It does not reuse previous RGB output. D cannot restore hair outside the recorded matte. The audio uses the V8 gust envelope and four V7b takeoff times. The ambience is procedural and makes no claim to reproduce a field recording of Tower Bridge.

### Reproduce the experiment

Run from the existing london-e5-05 artifact folder. EXP is the absolute path to experiments/scene_backgrounds/london_e5_source. Keep the original V8 layer scripts, V7b actors, V7 Wan files and adjacent london-def assets. The weather rebuild emits continuity.mp4 and gusts.csv. The audio pass needs NumPy, SciPy, SoundFile and a time-aligned mono stem from the voice isolator.

```sh
python "$EXP/weather_v17.py"
cd v17
ffmpeg -i ../v16mix/V16Mix-English.mp4 -vn -af 'pan=mono|c0=0.5*c0+0.5*c1' \
  -ar 48000 -c:a pcm_f32le -t 30 english.wav
```

For this run the XE7740 used its cached Inworld voice-isolator service in an offline container. Supply the original 30-second English input to its separate endpoint. Copy only vocals.wav to v17. The mixer checks timing and normalizes active speech against english.wav. A separate background stem from the indoor recording must stay out of the terrace mix. Keep the isolation service outside the compositor so the core renderer has no service-specific accelerator dependency.

Use an isolated ROOT with base.json copied from the V16Mix scene profile, existing sources and london_e5_source directories and continuity.mp4. Put the render outputs and manifests in v17 before review.

```sh
python "$EXP/sound_v17.py"
(cd "$ROOT" && python "$EXP/v17.py")
for version in V17B V17C V17D V17E V17Mix
do
  python -m scene_render --root "$ROOT" --source "$SOURCE" render --scene "$version" \
    --start 437 --frames 750 --device "$DEVICE" --out "$version.mp4"
done
python "$EXP/compare_v17.py"
```

The review writes the six English files, a side-by-side close-up, the visual grid, index.html and reports. Set REVIEW_FONT for FFmpeg drawtext as needed. Use keys 0 and 1 to isolate the audio difference, 2–5 for visual variants, and 6 for the mix. The visual grid and pair play the outdoor track. The encoded audio checks compare the stereo active level, pause level and three ten-second alignment windows. The visual checks use the same quiet V16Mix frame pairs across treatments. Variation measures include noise, true motion and codec differences. Read them together with the single-frame contrast and inspect the moving clips.
