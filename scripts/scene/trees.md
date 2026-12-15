# Trees daylight comparison

**Keep B for the next test.** Correcting the lighting orientation helped the shoulder a little. Open shade darkened the sweater far more than the face. Extra reflected light recovered some sleeve texture but made the arms look slightly flatter. The four versions still look composited.

## Reproduction

This is an offline experiment for the existing translated presenter. It uses the matched compositor, precomputed tracks and normals, an 8K Quadrangle Sunny panorama for the image and the matching 2K linear HDR file for lighting. See the [scene instructions](README.md) for the lossless matte, aligned geometry and dependencies. The display plate is a still. The original reference used FFmpeg 8.1 on the Mac for projection and the project GPU container for compositing. SHA-256 checks reject the wrong scene, panorama or control plate. If an FFmpeg build encodes PNGs differently, use the archived plates or validate a new profile before using its hashes.

Run from the repository root with the referenced assets. The geometry caches start at source frame 150 and cover 200 frames of a 25 fps recording. Use fresh output paths.

```bash
scene=scripts/scene/profiles/trees.json
light=quadrangle_sunny_2k.hdr
python -m scripts.scene.matched.plate "$scene" quadrangle_sunny_8k.hdr trees.png
python -m scripts.scene.matched.plate "$scene" "$light" daylight.png --control

render_courtyard() {
    python scripts/scene/comp.py parth-gu.mp4 parth-alpha.mkv trees.png "$1" matched \
        --tracks t150b.npz --normals n150.npz --frames 200 --profile "$scene" \
        --lighting "$light" --skin G10 "${@:2}"
}
render_courtyard A.mp4 --frozen-light daylight.png
render_courtyard B.mp4
render_courtyard C.mp4 --shade
render_courtyard D.mp4 --ground-bounce
```

For a locked reference, use B's command with `--skin locked` in place of G10. For the separate eye-height test use `profiles/trees-eye-level.json` in both the plate and render steps, give the new plate its own filename and use B's lighting. The full profile paths are relative to `scripts/scene`.

## What changed

- **A** keeps the old 111° yaw and −1° pitch for skin, sunlight and edge reflection. The new replay matched the original Trees MP4 byte for byte. This is a deliberately mismatched control.
- **B** uses 132° yaw, zero pitch and the actual Trees plate for reflection. The sun direction comes from the brightest point of the calibrated HDR, using the mirrored camera axes from the skin fit. This assumes a single dominant above-horizon sun. The comparison changes the light orientation and the associated edge reflection together.
- **C** removes direct sun on clothing and hair, and blocks a 1.5° radius around the sun in the skin lighting map. The diffuse sky and visible lawn remain. G10 already limits bright sources, removes mean exposure and caps the directional term at ±0.10 stop. C therefore tests an intentionally conservative shade approximation. It does not model detailed canopy shadows or automatically adapt camera exposure.
- **D** adds RGB irradiance from below the horizon to B. Nine diffuse spherical harmonic coefficients per channel are evaluated against smoothed surface normals. The measured color is normalized against a front-facing surface. Strength is an experimental 28% per unit with a 56% maximum gain per channel. The spatial and color masks target this speaker's dark sweater and hair, with exclusions around the face, neck, hands, watch and central badge. This is a wardrobe-specific approximation. Validate on each new person.

**Camera correction.** The original script was described as producing a horizon at row 249. Its 1,662-row image was cropped 291 pixels from the top, leaving the horizon at row 540. All four comparisons preserve that exact background. The extra eye-level view crops 582 pixels from the top, giving row 249 without rotating the light. Both projections and the earlier reflection image were regenerated and matched their saved hashes. The real source camera height is unknown.

## Self-assessment

I compared B and C with labels hidden before choosing the parent for D. A second shuffled review showed B, D, C, A in that order. I inspected full views at 0, 2.2, 4, 5.6 and 7.92 seconds, then enlarged the head and shoulders. These are subjective judgments. Confidence is moderate that C is weakest and low on the ordering among A, B and D. No independent viewers have rated these versions.

| View | Score | Main visible cue | What works and what to do |
|---|---|---|---|
| A | 6/10 | Soft face against bright lawn, subdued shape on the screen-right shoulder | Clear pose and knit detail. Keep as baseline. |
| B | 6.5/10 | A cool patch remains around the screen-left temple and jaw at the opening | Best shoulder and sleeve shape around 2.2 s. Keep as the next control. |
| C | 5.5/10 | At 5.6 s the dark hair and almost flat sweater separate from the still-bright face | Credible diffuse light on the face alone. Revise the relationship between face and torso before trying shade again. |
| D | 6/10 | Forearm and sleeve shadows lose some shape, particularly near 2.2 s | More visible weave. Keep B's contrast for now. |
| Eye-level B | 6/10 | More bright grass behind both elbows makes the outline easier to see | Plausible height, but the stairs now run closer to the head. Keep the primary framing until the source camera is calibrated. |

All four share a medium concern around the silhouette and focus transition, a low concern about texture at delivery size, and uncertain source perspective. C's lighting mismatch is high. A, B and D still have a moderate mismatch. The hands, lanyard and face remain recognizable in the sampled frames. A static canopy is still a giveaway in motion.

### Measurements

Mean full-range 8-bit luma over all 200 decoded frames, using the same screen-space rectangles. The shoulder region spans x 1070–1149 and y 475–554. The sleeve uses x 1160–1229 and y 570–679. The central face uses x 850–986 and y 192–342. These are fixed patches, so they include motion and compression.

| View | Screen-right shoulder | Screen-right sleeve | Central face |
|---|---:|---:|---:|
| A | 51.13 | 38.03 | 118.13 |
| B | 55.39 | 41.63 | 118.05 |
| C | 38.77 | 31.44 | 118.05 |
| D | 58.20 | 46.13 | 118.05 |

Every treatment passed the pre-encode check on 7,999,102 opaque facial pixels against its selected reference. B and D have the same protected-pixel hash. Only the locked reference checks directly against the decoded source. All four outputs have the same AAC payload, 200 frames at 1080p25 and limited-range BT.709 tags.

**Source check** — at 2.2 seconds the cool tint around the screen-left brow and cheek was already present in the translated source. A 12 × 12 patch starting at (828, 306) was fully opaque in the original matte. Median decoded RGB was (139, 111, 118) in the source, (139, 111, 115) in locked and (141, 113, 101) in B. G10 reduced the blue component there. This sample cannot explain the entire silhouette or identify which light caused the tint.

**Next test** — retain B. Check partial hair, ear and jaw pixels over dark and light backgrounds, then compare the existing source against a neutral capture in open shade before changing skin gains. Use the [realism plan](realism-plan.md) for the remaining camera, motion, independent review and hardware work.
