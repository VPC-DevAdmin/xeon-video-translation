# Scene backgrounds

For the Fuji A–E trials, one-minute masters and rollout to London and the Grand Canyon, see the [layered motion implementation plan](../../experiments/scene_backgrounds/layered-motion-plan.md).

Follow the [realism plan](realism-plan.md) for the next camera and lighting tests.
Use the [realism review](realism-review.md) for every image and clip, including
the current best version. Report visible issues before recommending a change.

For the outdoor G10 experiment, see [Trees A–D and the eye-level camera test](trees.md).
For the three cumulative daylight experiments based on B, see [source cleanup, edge refinement and shared lighting](trees-refinements.md).
For the #3 baseline and the rim, skin color and camera tests on Trees, sunset and the restaurant, see [the three-scene comparison](three-scenes.md).
For the independent London, Mount Fuji and Grand Canyon tests, see [outdoor experiments 7–9](outdoor-experiments.md).
The daylight profile uses the same matched command and leaves the warm-room default intact.

Scripts that put the translated speaker into a generated moving scene. They were
written and run on the GPU host under `/data/scene-dec10` (mounted as `/work2`
inside the `wow-gen:trailer` container) and are kept here as they ran, including
the earlier attempts, so the path to the accepted method is reproducible.
Renders are not committed.

## Accepted method (December 2026)

Do not chain generated takes: each take restarts from one still, which carries no
motion, so cars reverse at the join and later takes drift into a time-lapse look.
Build the scene from **one short good take** as layers instead:

| Script | Purpose |
|---|---|
| `i2v.py`, `t2v.py`, `scenes/*.json` | Generate a take with Wan2.2 (prompt, negative prompt and seed per scene) |
| `layers/look.py` | Collect the good frames into one array |
| `layers/sprites.py` | Cut real car lights out of a clean stretch, with measured speed and direction |
| `layers/build.py` | Build the plate: each region loops on its own period, the boat crosses once, traffic is driven straight across an emptied bridge with random gaps |
| `layers/run7.sh` | Build, convert to 25 fps, crop, composite and check |
| `matte.py`, `comp.py` | Cut the speaker out (BEN3) and composite with edge clean-up, colour match, light wrap and grain |

## Matched indoor mode

Use this opt-in offline path for one presenter in a warm room. The
[implementation and validation plan](indoor-plan.md) covers the trial and rollout.
The existing `paste`, `graded` and bridge workflows are unchanged.

Run from the repo root with Python 3.11+, PyTorch, NumPy, OpenCV with DIS optical
flow, and FFmpeg/ffprobe with libx264. Direct HDR projection also uses the Radiance
HDR decoder, geq and v360 filters. Prepare a constant-rate SDR take and its
full-length lossless grayscale matte at the same size and frame rate. The
restaurant preset is tuned for landscape 1920×1080. Use the final translated
take for tracking so mouth positions match. Use one continuous take per run.

### Prepare geometry

Skip this step if you already have aligned tracks and normals. For new shots,
install MediaPipe and ONNX Runtime in the scene environment. On minimal Linux
images MediaPipe may also need libegl1 and libgles2. Supply the existing model
files under the following paths relative to `--models`.

- `mediapipe/face_landmarker.task`
- `mediapipe/hand_landmarker.task`
- `david/normal-model-vitl16_384.onnx`

```sh
python -m scripts.scene.matched.prepare take.mp4 alpha.mkv shot.npz \
    --models models --start 150 --frames 200
```

Frame numbers are zero-based. This example uses 6–14 seconds at 25 fps.
The optional preparation step uses CPU inference by default. Set `--provider`
to an installed ONNX Runtime provider to change normal estimation. Each
NPZ stores pixel landmarks, hand confidence, source frame offset, and a
fixed square crop of float16 normal maps. Allow RAM for the full normals
array (about 1.24 GiB for 1,500 frames at 384²), plus frame processing.
The crop follows the extent of the matte over the shot. Large lateral
movement may require splitting the shot. A missing face stops processing.

### Render

```sh
python scripts/scene/comp.py take.mp4 alpha.mkv room4k.hdr locked.mp4 matched \
    --tracks shot.npz
python scripts/scene/comp.py take.mp4 alpha.mkv room4k.hdr g10.mp4 matched \
    --tracks shot.npz --skin G10 --lighting warm_restaurant_night_2k.hdr
```

For the earlier separate caches use `--tracks t150b.npz --normals n150.npz`.
Use `--frames N` for a shorter prefix. Pass `--device cpu` to force CPU
or a PyTorch device supported by your build. The render defaults to the
PyTorch CUDA interface when available (also used on ROCm), otherwise CPU.
No custom GPU kernels or hardware video encoders are required here. The
older BEN3 matte extraction script still has its original device settings.

| Skin setting | What is protected |
|---|---|
| `locked` (default) | All opaque face pixels match the decoded source exactly before encoding. |
| `E` | Reduce blue spill with a shot-specific skin reference and preserve linear luminance before clipping. |
| `G10` | Apply E and 30% of the directional difference between source and room light, capped at ±0.10 stop. |

E and G10 keep eye and lip interiors out of correction and motion-align
only the correction fields. Both fall back to locked when skin samples
are insufficient. All modes adjust fabric, hair and silhouette separately.
The final JSON reports the effective mode and how many opaque face pixels
were checked against its reference. Any mismatch aborts publication.
Edges, translucent pixels and lossy H.264 output are outside this guarantee.

The background may be a 2:1 .hdr panorama, a prepared PNG/JPEG, or a
finished video at the source size and rate. A prepared plate bypasses
projection and tone mapping. Video starts at the source offset unless
`--background-start 0` or another offset is supplied. Short plates fail
instead of repeating. G10 takes its lighting from the HDR panorama or
a separate aligned `--lighting` HDR file, required for prepared plates.
A moving plate changes local bounce but the directional lighting stays
fixed for the shot. The compositor adds no generated background motion.

Use `--profile room.json` to override individual [restaurant
settings](matched/composite.py). For example, the alternate aisle framing uses

```json
{"yaw": -111, "pitch": -7.5, "hfov": 55, "vfov": 32.65, "exposure": 0.83, "defocus": 2.7}
```

Angles are degrees. Balance is an RGB gain triplet, defocus is in pixels at
1080p, edge_sigma is in output pixels, and grain is in normalized display
units. Key and bounce scale the clothing and edge lighting. Set grain to
zero to inspect the matte. An MP4 is published only after checking frame
count and rate. Output uses limited-range BT.709 video and the corresponding
source audio segment when present.

Run `python -m pytest tests/media/test_scene_matched.py` for CPU regression tests.

## Checks

| Script | What it shows |
|---|---|
| `layers/kymo.py`, `layers/kymo2.py` | Position-over-time picture of the bridge. Straight unbroken lines are good; V shapes are reversing cars; broken lines are fades |
| `lapse.py` | Frame-to-frame continuity of moving parts (about 0.7–0.8 natural, about 0.2 time-lapse) |
| `layers/check.py` | Largest frame change, detectable repeat period, bridge continuity |
| `motion.py`, `level.py`, `ends.py`, `speed.py` | Brightness, saturation and motion per take. `speed.py` does not detect the time-lapse fault |

## Known fault in legacy modes

The original `paste` and `graded` paths in `comp.py` write output with BT.601 colour maths and no colour tags, so players
that assume BT.709 show slightly shifted colour. This is the first item of the
relighting work.

Everything else (`final*.sh`, `cont.py`, `bridge.py`, `scene*.py`, `soft*.py`,
`layers/run[3-6].sh`, `layers/diag*.py`, `layers/pick.py`, `layers/geo.py`) is the
record of earlier attempts and one-off diagnostics.
