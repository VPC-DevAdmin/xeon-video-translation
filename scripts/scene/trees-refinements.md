# Trees B refinements

**Advance 1 to another controlled comparison. Keep B as the control.** The sweater looks more neutral in 1. The three experiments still look like a presenter against a separate background on inspection. Most of the visual difference is small at delivery size. Production defaults are unchanged.

## Reproduce

Use the same still Trees plate, translated presenter, alpha, tracking and normals as [the B run](trees.md). The caches start at frame 150. The range is 200 frames at 25 fps. Use fresh output paths and the same device for all runs.

```bash
render_trees() {
    python scripts/scene/comp.py parth-gu.mp4 parth-alpha.mkv trees.png "$1" matched \
        --tracks t150b.npz --normals n150.npz --frames 200 --skin G10 \
        --lighting quadrangle_sunny_2k.hdr --profile scripts/scene/profiles/trees.json "${@:2}"
}
render_trees B.mp4
render_trees 1.mp4 --refine source
render_trees 2.mp4 --refine edges
render_trees 3.mp4 --refine shared
```

Compare each step with its immediate predecessor. Only the last flag is required. The modes require aligned G10 daylight with direct light. The existing insufficient-sample fallback disables the refinements and reports locked skin. The new modes use the existing PyTorch and OpenCV stack. This run used the project CUDA host, with synthetic CPU tests. AMD and Intel hardware remain untested.

1. **Source cleanup.** Estimate residual blue relative to the shot's skin measurements, with a small green correction in supported magenta regions. Partially flatten fitted source shading on the face by up to 0.14 stop beyond G10. Reduce blue and overhead highlights on dark, near-neutral material. This is a heuristic for this blue backdrop and dark sweater. A genuinely blue garment could be affected. Optical flow smooths skin corrections. The current frame supplies detail and the original eye and lip interiors.
2. **Add edge refinement.** Estimate original wall color outside the raw matte and relit foreground color just inside. Partly unmix decoded boundary pixels and bound them with nearby foreground color. Blend toward lightly smoothed fractional coverage where interior support exists. Keep the opaque facial core fixed. Lost hair detail cannot be recovered from coverage alone.
3. **Add shared lighting.** Apply a broad directional field from the same HDR sun and smoothed normals to skin and material. Reduce the earlier material sun term by 28%. The combined skin illumination term is limited to −0.30 to +0.36 stop before masking. This approximates direction and leaves visibility and cast shadows unresolved.

## Review

I first judged shuffled frame strips at 0, 2.20, 4, 5.60 and 7.92 s, then compared larger head and upper-body crops. The hidden order was B, 3, 1, 2. I slightly favored the third view and could barely separate the second and fourth. I also inspected the synchronized playback samples, source, matte, diagnostic backgrounds and selected native crops. These are subjective scores with low confidence in the ranking. No independent viewers or matching on-location control were available.

| Run | Realism | Observation | Decision |
|---|---|---|---|
| B | 6.5/10 | Plausible shoulder shape. The blue screen-left sleeve at 2.20 s and cool jaw at the opening draw the eye. | Retain control |
| 1 | 6.5/10 | Slight preference. More neutral sleeve, preserved knit texture, expression and badge. Purple near the screen-left brow and on the hand at 1.20 s remains. | Advance for comparison |
| 2 | 6.5/10 | Slightly crisper ear against gray at 2.20 s. The smooth hair contour and cool jaw are still visible. No consistent gain on Trees. | Retain 1 |
| 3 | 6.5/10 | More shape on the screen-left cheek by 6.20 s, but the darker cheek and arm still look softly studio-lit against the sunny lawn. | Revise |

Shared concerns are **medium** for lighting, color, silhouette and focus. The sweater has a smooth, continuous outline against uniformly soft foliage. The upper screen-right hair lacks the source texture. **Low** concern for texture at delivery size and for placement in the waist-up crop. Actual lens, camera height and foot contact are unknown. No gross change to facial geometry, expression, hands or clothing stood out in the samples. The canopy remains static, a **medium** motion concern. Audio identity and cadence were checked mechanically. Perceptual lip sync, longer takes and continuous human viewing remain unverified.

## Measurements

The new B matched the previous MP4 byte for byte. The four originals and comparison have the same audio payload, limited-range BT.709 tags and 200 frames at 1080p25. Each render matched its selected face reference on 7,999,102 opaque pixel samples before compression. Steps 1 and 2 have the same face digest. Each new step additionally matched the decoded source exactly on 444,371 opaque eye and lip samples. The remaining facial shading and color can change.

Mean values over 200 decoded full-range RGB frames, using 8-bit units and BT.709 luma weights. Rectangles are fixed in screen space, so they include motion and codec effects. Sleeve spans x 620–693 and y 576–689, cheek x 828–839 and y 306–317, shoulder x 1070–1149 and y 475–554. The earlier study used a different grayscale conversion. Compare within this table.

| Run | Screen-left sleeve blue minus green | Screen-left cheek luma | Screen-right shoulder luma |
|---|---:|---:|---:|
| B | 8.35 | 116.95 | 55.68 |
| 1 | 4.13 | 118.98 | 55.02 |
| 2 | 4.15 | 119.01 | 55.03 |
| 3 | 3.95 | 111.74 | 55.01 |

A paired pre-encode replay of 1 and 2 used identical grain and held reflected light fixed. Mean absolute channel change over raw matte values between 0.015 and 0.985 was 2.69/255. The peak frame mean was 2.87 at 1.20 s. I checked that frame, the largest single-pixel event at 0.48 s and the largest step in the central face patch difference between 2 and 3 at 6.20 s. No obvious break appeared in those samples. The replay of 2 matched its original file exactly. The 2.20 s black, gray, white and Trees tests show a cool tint extending inside the silhouette. The translated source already has some of this color. Changing the edge alone cannot remove it.

**Next single test.** Keep 1 fixed and compare a short neutral-background capture of the same presenter with the existing blue-wall capture under matched light. Check whether the brow, jaw and hand still read purple against Trees while retaining the original skin texture. This would test the source-spill hypothesis before increasing skin correction.
