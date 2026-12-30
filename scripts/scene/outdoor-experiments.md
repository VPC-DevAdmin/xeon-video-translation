# Outdoor experiments 7–9

These are independent tests on the London, Mount Fuji and Grand Canyon G10 demo scenes. The renderer's default lighting is unchanged. The three [location profiles](profiles/locations/) identify both the prepared PNG and the sharp source by SHA-256. The existing matched demo requires only the prepared PNG and its lighting HDR. The one-time depth step requires the original, unblurred PNG.

| Option | Change from the scene's control |
|---|---|
| `--delight` (#7) | Measure localized blue excess left after cleanup against the current shot's skin reference. Reduce only supported excess and soften the strongest parts of the fitted source-light field. Keep the existing temporal filtering, linear luma normalization and eye/lip lock. |
| `--estimate-light` (#8) | Omit `--lighting`. Use a linearized clean plate to estimate broad sky, ground and side illumination, a directional key, bounded diffuse skin color and fabric bounce. The rim remains enabled only in rim or color mode. The estimator assumes neutral unseen fill. Surface color, sky and actual incident light cannot be separated reliably from one SDR view. |
| `--optics SHARP_PNG DEPTH_NPZ` (#9) | Use a landmark-limited crop and a relative depth map to interpolate five defocus radii in linear light. The control HDR drives the lighting and the new plate supplies local reflections. Camera framing is an estimate based on annotated horizon and headroom, without recovered lens intrinsics. |

Each test uses the same source pixels and geometry. The optional integer `presenter_x` in the profile aligns the speaker with the demo shot. The renderer shifts the background into source coordinates and shifts the verified composite back before encoding. It checks the outgoing matte strip for every frame and rejects offsets that would wrap the speaker.

## Reproduce

Run from the repository root with the [matched rendering dependencies](README.md#matched-indoor-mode). Use the original demo package's `backgrounds/` and `originals/` folders. Supply the translated take, lossless matte, aligned tracks and normals from frames 150–349 and the original 2K HDR maps. The optional depth preprocessing uses Pillow, Transformers and a local Depth Anything V2 Small checkpoint. Both stages accept a PyTorch device and default to CPU below. Existing depth caches are protected from overwrite.

```bash
set -eu
device=${DEVICE:-cpu}
out=$(mktemp -d ./outdoor-XXXXXXXX)
for s in london fuji canyon; do
  refine=shared
  hdr=quadrangle_sunny_2k.hdr
  if [ "$s" = canyon ]; then refine=rim; hdr=qwantani_sunset_2k.hdr; fi
  sharp="$PWD/originals/$s.png"
  (cd "$out" && PYTHONPATH="$OLDPWD" python -m scripts.scene.matched.depth_map \
    "$OLDPWD/models/DAv2S" "$sharp" --device "$device")
  for version in base 7 8 9; do
    flags=(--lighting "$hdr")
    case "$version" in
      7) flags+=(--delight) ;;
      8) flags=(--estimate-light) ;;
      9) flags+=(--optics "$sharp" "$out/$s.depth.npz") ;;
    esac
    python scripts/scene/comp.py parth-gu.mp4 parth-alpha.mkv "backgrounds/$s.png" \
      "$out/$s-$version.mp4" matched --tracks t150b.npz --normals n150.npz \
      --skin G10 --profile "scripts/scene/profiles/locations/$s.json" \
      --refine "$refine" --device "$device" "${flags[@]}" > "$out/$s-$version.json"
  done
done
```

For a different frame, update the pixel offset, hashes, and the framing annotations in delivery pixels. The target row is the eye line, 249 for this shot. The crop is anchored horizontally at a fraction of the image width and stops at the maximum safe top crop. Use `--focus-only` below to test focus alone. All methods are opt-in. The indoor #6 profile remains unchanged.

## Original framing and subtle motion

For a controlled comparison, extend the version list above with `focus motion` and add these two cases to the same loop.

```bash
focus)  flags+=(--optics "$sharp" "$out/$s.depth.npz" --focus-only) ;;
motion) flags+=(--optics "$sharp" "$out/$s.depth.npz" --focus-only --ambient) ;;
```

Both variants preserve the original angle of view and horizon. The focus pass applies the #9 depth filter to the full plate after the same Lanczos scaling as the baseline. The motion pass keeps a fixed reflection and lighting reference. Motion starts at zero on the first output frame and repeats every 60 seconds. Each layout is tied to the original 1920×1080 delivery frame and verified source hash. London adds bridge traffic and a ferry. Fuji adds ripples and a launch. Grand Canyon adds drifting shade and a gliding bird. These procedural elements use hand-placed masks and paths. A different background needs its own layout.

To export silent H.264 backgrounds with the same focus and motion, run this in the same shell after depth preprocessing.

```bash
for s in london fuji canyon; do
  python -m scripts.scene.matched.loop "scripts/scene/profiles/locations/$s.json" \
    "originals/$s.png" "$out/$s.depth.npz" "$out/$s-loop.mp4"
done
```

The export contains 1,500 frames at 25 fps. The exact end pose at 60 seconds is omitted to avoid a duplicate frame on repeat. Use the in-render flags for a presenter composite to avoid an intermediate lossy encode.
