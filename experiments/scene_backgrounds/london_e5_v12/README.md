# London E5 V12 motion trials

[Full-resolution comparison](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v12/index.html) · [Six synchronized videos](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v12/Comparison.mp4) · [Face and knit close-ups](../../../artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v12/Presenter.mp4)

These are independent experiments relative to [V11E](../london_e5_v11/README.md). Retain the same Parth translation at 85%, 36 px placement shift, daylight, timing, audio and motion layers. The generated reference is used only for comparison at 4.8 s. It supplies no pixels to the renderer. The approved London baseline remains unchanged.

## Treatments

- **V12A** restores the original aligned 85% source luma detail on opaque dark and light clothes and hardware. It replaces the output high and middle frequency bands with 132% and 122% of the input bands. Limit the correction to 25 levels on the byte scale. This bypasses the smoothing for those bands only. It preserves the low-frequency grade and avoids the matte boundary.
- **V12B** cuts the synthetic grain contribution by 82% outside protected areas. It tracks source luma detail using the V11 renderer's backward DIS flow. Reinforce matching, same-sign detail by up to 95% with a 28% contribution from the previous aligned band. Use the current source band alone at low confidence. Cap the correction at about 17 levels. This is a joint test of grain reduction and texture recovery.
- **V12C** increases tonal separation with an S-curve and a local contrast boost across masonry, fabric and hardware. Protect black and white extremes and reduce the effect around the cutout boundary. The face and hand masks remain locked in A–C.
- **V12D** tests a broad key from camera left and above capped at +0.59 EV, along with contrast in existing fine facial structure. The implementation adds luma equally to the channels. The eye, brow and lip masks remain locked. No warping or regeneration is applied.
- **V12D2** is an additional pass prompted by the pale appearance in D. Keep the full D result for comparison. Cap the revised key at +0.44 EV, scale changes by local RGB ratios, feather around protected features more broadly and introduce a small warm correction to the lit side. D and D2 both lock all pixels at and below y=568 and the tracked eye, brow and mouth interiors. Protection is only as accurate as the input masks.

## Reproduction

Use the staged scene and generated v11/combo scripts from the V11 recipe. Run from the repository root with Python, NumPy, OpenCV, FFmpeg and ffprobe installed.

```sh
scene=artifacts/review/scene-dec10/london-wan-stills/london-e5-05
mkdir -p "$scene/v12/check" "$scene/v12/motion"
cp experiments/scene_backgrounds/london_e5_v12/*.{py,html} "$scene/v12/"
cd "$scene"
python3 v12/build.py
python3 v12/refine.py
```

Transfer v12/{trials,treatments,look,render,revised,passes,variants}.py, weather.csv, run.sh and the generated refine subdirectory to /data/scene-dec10/scenes/london-e5-v12 on the staged XE7740. From that directory run the following with free GPUs. Each run generates a fresh V11E control and checks the protected pixels after quantization before compression.

```sh
bash run.sh 1 V12A,V12B
bash run.sh 2 V12C,V12D
bash refine/run.sh 4 V12D2
```

Merge both motion and check directories into the local v12/motion and v12/check. Keep the three log files. From the local scene directory run the following.

```sh
python3 v12/compare.py
python3 v12/review.py
python3 v12/detail.py
```

Review.py verifies the 12 controls, logs, presentation timestamps and audio payloads. It replaces the pre-encode comparisons with decoded frames, including the 4.8 s crops. The synchronized overview has V11E, A and B above C, D and D2. Presenter.mp4 shows the face for V11E, D and D2 above the clothing for V11E, A and B. In index.html hold B for V11E or select Photo to pause on the target frame.

The residual analysis reuses V11E bidirectional flow for all variants, excluding round-trip errors above 1.5 px. The seven sampled rectangles include moving boundaries. Residual changes can reflect local contrast, noise or grading. Use the 10% increase flag from V11 to trigger visual checks. Detail.py measures fine-band correlation with the actual staged input at 1080p. Compare.py measures local contrast at the generated still's resolution. These are different metrics. The single generated still cannot establish temporal stability or the authenticity of newly drawn details.

## Findings

All 12 regenerated control stills matched V11E before encoding. All 750 frames in each video passed the mask assertions and logs, timestamp and AAC payload checks. Review files include qa.txt, detail.txt, contrast.csv, residual.csv and brightness.csv.

| Trial | Best use | Largest 95th-percentile increase in motion-compensated residual |
| --- | --- | --- |
| A | Sharper mic and strap, slightly strong on dark knit | Knit +14.7% |
| B | Best fabric recovery. Wall-side knit contrast exceeds the reference. | Knit +13.1% |
| C | Brings out paving. Brick and distant bridge are too prominent. | Sleeve +14.6% |
| D | Demonstrates facial shading range. Forehead looks pale and eye sockets dark. | Face +12.2% |
| D2 | Best facial light trial. Still warmer on the lit side with visible eye socket contrast. | Face +10.9% |

Inspect 12.44 s for the sleeve, 24.2 s for knit, 26.28 s for speech and 26.72 s for head movement. No gross new trailing or flashing was evident in the inspected sequences. The numerical flags warrant normal-speed viewing at full size before promotion. The independent trials do not establish how the effects interact. No independent viewer study was run.
