# Lake Kawaguchi V5

V4C is the fixed reference. This is an opt-in experiment. All runs keep the original 85% translated foreground, temporal processing, tracked facial landmarks and normals, matte refinement, V4C grain, AAC stream and existing scene21.mp4. The control and the lighting inputs are separate. The code uses the original uncompressed foreground calculations from V4C before its last blend with the plate. Do not resize the foreground again.

| Test | Change |
|---|---|
| V5A | Use the original continuous depth weights. Change the far Gaussian sigma from 2.07 to 1.60 output pixels. Near bank and pine keep their existing focus. |
| V5B | Start at A. Use the face track to fill shadowed socket skin and reduce bright forehead exposure. Smooth gains preserve texture, with the tracked eyes, brows and lips protected. Lift upward-facing shoulder knit. |
| V5C | Start at B. Estimate the local navy color 32–64 px inside the sleeve. Suppress only the positive blue excess near the edge, limited by support, skin, color, position and opacity. Preserve linear luminance. |
| V5X | Separate diagnostic starting from A. Apply broad shadow fill and a cooler, asymmetric sky key to the full subject. Unlike B, the light carries through the eyes and mouth. No feature synthesis or geometric changes. |

## Reproduce

Copy the V5 scripts into two fresh, separate run directories on the XE7740. Each uses the existing scene tree mounted read-only and writes into the current directory. The scripts depend on the original scenes/kawa-c85-v4/render_v4.py and passes.py, V4C and V3 assets, the existing wow-gen:trailer image and patch. Set SCENE_ROOT to change the default /data/scene-dec10. The launcher accepts GPU. Only launch a job on an available device.

```sh
# In the A/B/C run directory
GPU=1 bash run.sh
# In a separate diagnostic directory
PATCH_FILE=balance.patch GPU=2 bash run.sh
```

For CPU unit tests, run with Python, NumPy and Torch from this directory.

```sh
PYTHONPATH=../kawaguchi_v4 python3 test_refinements.py -v
```

Copy v5-A.mp4, v5-B.mp4, v5-C.mp4 and v5-X.mp4 into artifacts/review/scene-dec10/kawaguchi-v5 alongside the existing kawaguchi-v4 folder with inputs/tfull85.npz and inputs/parth-alpha-85.mkv. Run from the project root with OpenCV, NumPy, FFmpeg and ffprobe.

```sh
code="$PWD/experiments/scene_backgrounds/kawaguchi_v5"
cd artifacts/review/scene-dec10/kawaguchi-v5
python3 "$code/audit.py"
python3 "$code/check_balance.py"
python3 "$code/compare.py"
python3 "$code/compare.py" --balance
cp "$code/compare.html" .
```

The synchronized pair videos are frame-aligned. For a full-frame wipe use the HTML viewer. The two browser players may drift slightly during playback. Pause to inspect a fixed time. The reel uses 16 seconds each for A and B, followed by C to the end. The separate diagnostic is outside that reel.

The audit decodes each movie, checks streams, hashes copied AAC payloads and records 102 evenly spaced measurements. Grayscale detail is the mean absolute residual from a 1.5 px Gaussian. Illumination metrics use mean 8-bit grayscale codes. Sleeve readings compare the median blue minus average red and green 6–20 px from the matte edge against 36–60 px inside, averaged across time. The swatches track the visible left and right sides of the image. These are diagnostics for this shot, not ground truth for on-location light or perception.
