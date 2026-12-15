# Comparing the #3 lighting baseline across three scenes

All changes are opt-in. Use the same presenter, matte, geometry, source range, audio and random seed throughout. The controls are the original Trees camera, Qwantani sunset and the revised Warm Restaurant Night view. The restaurant profiles use the earlier warm material response and approximate the combined key direction with the first angular moment of HDR luminance.

| Version | Setting | Change from previous step |
|---|---|---|
| 3 | `--refine shared` | Reproduce source cleanup, fractional edges and shared directional lighting. |
| 4 | `--refine rim` | Add a directional highlight to eligible hair and dark cloth. |
| 5 | `--refine color` | Also apply a bounded diffuse color response on tracked skin. |
| 6 | `--refine color` with the eye-level profile and its matching plate | Reproject the camera and orient the HDR light to match. |

## Reproduction

Use [the matched inputs](README.md#matched-indoor-mode). The test geometry starts at frame 150 of the translated take, with 200 frames at 25 fps. The plate generator checks the source and PNG hashes. The renderer also verifies the plate, lighting panorama and camera profile. The archived restaurant and sunset projections use the exact original horizontal and vertical fields of view, which were rounded separately. The eye-level cameras use square pixels and a vertical crop. Use the original PNGs when local FFmpeg builds produce different encodings.

Run this Bash example from the repo root in an environment containing the matched renderer dependencies. Provide the indicated files in the current directory and use a new output directory.

```bash
set -eu
out=$(mktemp -d ./lighting-study-XXXXXXXX)
for scene in trees sunset indoor
do
    case "$scene" in
        trees) pano=quadrangle_sunny_8k.hdr; light=quadrangle_sunny_2k.hdr ;;
        sunset) pano=qwantani_sunset_2k.hdr; light=$pano ;;
        indoor) pano=room4k.hdr; light=warm_restaurant_night_2k.hdr ;;
    esac
    for camera in "$scene" "$scene-eye-level"
    do
        python -m scripts.scene.matched.plate "scripts/scene/profiles/$camera.json" \
            "$pano" "$out/$camera.png"
    done
    for v in 3 4 5 6
    do
        camera=$scene
        case "$v" in
            3) mode=shared ;;
            4) mode=rim ;;
            5) mode=color ;;
            6) mode=color; camera=$scene-eye-level ;;
        esac
        python scripts/scene/comp.py parth-gu.mp4 parth-alpha.mkv \
            "$out/$camera.png" "$out/$scene-$v.mp4" matched \
            --tracks t150b.npz --normals n150.npz --frames 200 --skin G10 \
            --lighting "$light" --profile "scripts/scene/profiles/$camera.json" \
            --refine "$mode" > "$out/$scene-$v.json"
    done
done
```

## Limits of the model

The rim term uses the outward coverage gradient, projected surface normals, texture, material eligibility and the HDR color near the dominant direction. It is strongest for backlighting, attenuates toward the camera and stays inside the matte. Strength is heuristic. Local occluders and multiple specular light paths are unknown. The mask is tuned to this speaker's dark sweater, hair and accessories. Avoid extrapolating to another wardrobe without a review.

The diffuse term uses nine spherical harmonics per color channel in linear light after plate white balance. Peak suppression preserves chromaticity. The skin gains use 30% of the estimated deviation from neutral, clamped to ±15% before masking and luma normalization. Motion compensation stabilizes the gain field. The eye and lip interiors are explicitly restored from the source. This is a lighting adjustment, with no generation or reshaping of facial features.

The assumed eye-height horizon is row 249 of 1080. Trees shifts the crop at fixed yaw and pitch. Sunset levels the pitch from −1° to 0° and keeps 62° horizontal coverage. The restaurant levels the pitch from −3° to 0°, narrows the field from 68° to 52° and changes yaw from −111° to −92° to move the nearby chair out of the way. This last comparison includes the new room view and its lighting direction. The source lens and physical camera height are unknown. A panorama supports rotation and crop, with no parallax from a change in camera position.

## Self-assessment

**Keep #3 on Trees, #4 at sunset and #6 in the restaurant.** Use the same baseline when evaluating the next change. The scores below are subjective estimates of whole-frame realism. No version has been validated against a real on-location recording.

| Scene | #3 Shared light | #4 Add rim | #5 Add skin response | #6 Change camera |
|---|---|---|---|---|
| Trees | **6.5/10**. Plausible cheek contrast. Retain the dark foliage behind the shoulders. | 6.5/10. A slight lift to the right sleeve. Too small to prefer reliably. | 6.5/10. Almost neutral color response. The cool left brow remains. | 6/10. The higher horizon puts steps behind the head and bright grass behind both arms, emphasizing the cutout. |
| Sunset | 6/10. The front exposure works but the dark shoulder has little response to the sun. | **6.5/10**. A restrained warm highlight on the screen-right sleeve helps. The hair still looks too uniform. | 6/10. Cooler sky fill is plausible, but the face looks grayer beside the golden sky. | 5.5/10. The sun crowds the top of the image and the ridge crosses the head. |
| Warm indoor | 6.5/10. Facial shadows work. The chair and lights make the placement look staged. | 6.5/10. Slight warmth at the left edge. Same placement problem. | 6.5/10. The face fits the lamp color better, though the warmth looks a little strong in close-up. | **7/10**. Clearer standing space in the aisle, upright walls and fewer lights tangential to the head. Some cool color persists near the left eye and the hands. |

I compared shuffled strips at 0, 2.20, 4, 5.60 and 7.92 seconds and inspected native crops. The orders were 5/3/6/4 for Trees, 3/5/4/6 for sunset and 5/6/4/3 indoors. Camera changes were recognizable. I had also seen a preliminary sunset test. Confidence is moderate for indoor placement and low for fine distinctions in the lighting. This was one review with hidden labels. Independent viewer testing and continuous long-shot playback remain outstanding.

Across the three scenes, color and silhouette are medium concerns. The diffuse light estimate can amplify the existing cool shadows. The rim helps fabric more than hair. No major change to facial shape, expression, fingers or badge stood out. Texture is a low concern at delivery size, while the abrupt difference in focus between knit and landscape remains noticeable. The outdoor plates have stationary foliage and water. The indoor view has no independent room motion. A real camera height and matching lens would be needed to establish perspective accuracy.

### Evidence

All three #3 replays matched the previous MP4s byte for byte. Each original covers the same 200 frames at 1080p25 with limited-range BT.709 tags and identical audio. In each clip 7,999,102 opaque face samples matched the selected reference before encoding. The 444,371 opaque eye and lip samples also matched the source. Within each scene #3 and #4 had the same protected face digest. Re-encoding can introduce small differences.

In full-range decoded 8-bit units, the sunset rim added 18.4 red levels to the screen-right contour versus 0.01 on the left. The same right-edge change on Trees was 1.9. The restaurant gained 4.0 on the left. These are per-frame means sampled 2–7 pixels inside each matte boundary over rows 420–754 and then averaged across the shot. They describe a change in the image, with no calibrated reference for ideal brightness.

The #5 change in mean RGB for equal-weighted forehead and cheek patches was (−0.3, +0.1, 0.0) on Trees, (−3.2, +0.6, +6.0) at sunset and (+10.0, −3.4, −9.1) in the restaurant. The fixed patches include small movements. Color normalization uses linear luminance, so decoded brightness can shift slightly. I saw no obvious pop in adjacent frames around the largest red contour steps at 1.40 seconds on Trees, 5.76 seconds at sunset and 2.72 seconds indoors.

For the next restaurant comparison, keep the #6 camera and try half of the skin color response. This would separate the placement improvement from a possible excess of warmth. Keep the camera direction and exposure fixed during that test.
