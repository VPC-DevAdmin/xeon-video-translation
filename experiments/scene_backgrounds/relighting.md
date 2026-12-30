# Relighting the river presenter while preserving the performance

For new work, use [Seine F](benchmark/README.md) as the human-reviewed reference. This earlier S3b study documents a translated input and the original lighting diagnosis.

14 December 2026 · [S3b composite](../../artifacts/review/scene-dec10/parth-river-layers-s3b.mp4) · [Background review](README.md)

**Start with a version that leaves the face untouched.** Match the scene's soft evening light on the sweater, collar and hair, clean up the sleeve fringe, and slightly reduce the contrast between the presenter and his surroundings. Then compare a second version that also changes the *broad illumination* on his skin. Keep the original translated frames as the only source of facial detail. This gives a practical choice between exact face pixels and a closer lighting match.

## What the local footage establishes

The boat and bridge no longer need to drive the grading decision. In S3b the most conspicuous mismatch is the downward, relatively warm illumination on the presenter against an open, blue-hour sky. The dark areas around the eyes and below the jaw contribute to the indoor impression. The nearest stone railing also looks quite soft, which separates the two layers visually. These are visual judgments. The scene behind him cannot tell us exactly what light reaches his face from behind the camera.

Across 25 frames from 0 to 48 seconds, the skin samples changed very little between the two latest composites. The earlier translated room clip has similar framing and timing. I used it as a comparison, without assuming it was the exact input to the compositor.

| Sample | [Room and jaw translation](../../artifacts/review/two-gpu-dec8/parth-gu-room-jaw.mp4) | [River S3](../../artifacts/review/scene-dec10/parth-river-layers-s3.mp4) | River S3b |
|---|---|---|---|
| Forehead | 186, 163, 141 | 186, 163, 137 | 186, 163, 137 |
| Screen-left cheek | 163, 135, 119 | 164, 135, 114 | 163, 135, 114 |
| Screen-right cheek | 169, 140, 119 | 169, 140, 116 | 169, 140, 116 |
| Sweater | 27, 33, 45 | 25, 32, 44 | 25, 32, 44 |

These are median **encoded RGB values** on a 0–255 scale under the same decoding assumption. They do not measure color temperature, skin reflectance or the direction of light. The blue channel was already slightly lower in the river skin samples. Avoid warming the whole face further or using the blue sky as a skin color target.

**First fix the color path.** FFprobe reports limited-range BT.709 primaries, transfer and matrix in the room clip. It reports all four fields as unknown in S3b, S3, S2 and S1. Changing only the assumed matrix from BT.709 to BT.601 moved the S3b screen-left cheek sample from (163, 135, 114) to (160, 134, 115). That difference is comparable to some of the proposed subtle adjustments. Missing tags do not establish that playback is wrong. Trace the actual RGB↔YUV conversion, round-trip a known gray ramp and color patches, and set metadata to match the measured output. The [existing encoder](../../services/lipsync-tbdub/app/encoder.py#L98-L104) already handles a hardware-specific full-range case. Copying its tags blindly to another encoder could make the result worse.

## Software choice for AMD Instinct and Intel Crescent Island

Follow the [GPU software plan](../../docs/gpu/software-plan.md). Use the existing Blackwell system for development, AMD Instinct with ROCm for the first migration and Intel GPU D-series (Crescent Island) for the next. Keep GPU math in shared PyTorch operations. Maxine and Relighting NIM are excluded from the implementation because they add an NVIDIA dependency. Measure the new stage independently on each system.

Recover or regenerate the aligned full-person matte from the clean source first. Test a face mesh from [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) as a source of landmark data for the offline comparison. Keep the tracking interface separate so the deployed tracker can change. Measure tracking and transfer costs before selecting a production implementation.

### Research behind the design

| Approach | Evidence and fit | Decision |
|---|---|---|
| Predict lighting multipliers | [Google Portrait Light](https://research.google/blog/portrait-light-enhancing-portrait-lighting-with-machine-learning/) estimates surface orientation and light visibility, then applies an upsampled illumination multiplier to the photograph. [Total Relighting](https://research.google/pubs/total-relighting-learning-to-relight-portraits-for-background-replacement/) treats the matte, light transport and background as related problems. | **Use the multiplier principle.** It keeps the translated image in place. Google's example adds directional light to stills. Adapting it to video and suppressing old lighting need separate testing. |
| Face geometry with a virtual light | [Meet-Relight](https://github.com/chenchen-t/meet-relight) demonstrates a face mesh, a compact room-light estimate and target-to-source lighting ratios in a browser. | Lower-dependency design reference for soft frontal fill. Faces, ears, hands and clothing need different handling. A face mesh alone will not solve the whole upper body. |
| Video harmonization from the actual scene | [HarmoVid, CVPR 2026](https://arxiv.org/abs/2605.28811) tackles flicker and soft boundaries. [UniLumos](https://github.com/alibaba-damo-academy/Lumos-Custom/blob/main/UniLumos/README.md) provides a workflow with foreground and background video inputs. | Closest research match for arbitrary uploaded scenes. Consider an offline lighting guide if an authored environment map is inadequate. No verified production-ready HarmoVid deployment was established in this review. |
| Dynamic generative relighting | [FlashRelight](https://github.com/vivoCameraResearch/FlashRelight) separates removal of existing light from adding target illumination. Its [published weights](https://huggingface.co/JiahuiSheng/FlashRelight) process 49 frames at 480 × 832. [LiveLight](https://github.com/mayuelala/LiveLight) provides streaming point-light control. [Pixel Cube](https://arxiv.org/abs/2606.02919) uses per-frame HDR control and video diffusion. | Useful if hard source shadows dominate. These methods synthesize appearance. Any direct output must be kept out of the delivered face, especially the mouth and teeth. Fixed dusk lighting does not need a dynamic lighting model. |

## Lighting setup for this shot

Use one fixed environment per approved scene. A 16:9 river image shows only the view behind the subject. Stretching it around a sphere would turn the river lights into fictitious frontal sources. Use a lighting-only panorama and keep the existing layered video visible.

- Start with [Durban Pier Dawn](https://polyhaven.com/a/durban_pier_dawn), a CC0 environment with an overcast blue sky and warm lamps. Rotate once to place the open sky above and ahead of the face, keeping bright localized sources behind or to the side. Disable rotation during playback. This choice is based on illumination, independent of geography.
- Compare with a simple artist-authored sky dome and a broad neutral fill near camera height. Retain natural skin undertones. Lift the deep shadows under the brow and chin gently. Keep the cheeks and forehead from picking up a blue cast.
- Let shoulders, collar and hair pick up slightly more cool sky light than the face. First remove existing edge contamination. Try a faint warm edge only if a plausible nearby lamp is present. Distant bridge bulbs do not justify an orange outline or moving flashes on skin.
- Keep the camera, horizon, grain, focus and background motion fixed during the comparison. Test a sharper foreground railing in a separate pass. For future booth captures, diffuse the overhead light and add a broad neutral front light. Record a gray card and an empty frame once per setup.

## How to keep the person's appearance

**Exact mode.** Keep the translated face, ears, hands and other visible skin unchanged. Use tracked, padded protection masks. Feather the transition *outside* protected skin. Change the clothing and opaque hair interior first. Match the environment to the existing face where necessary. Check pixel equality in the protected opaque regions before final encoding. A new lossy encode can still change decoded values.

**Subtle mode.** Use tracked surface orientation and a fixed scene lighting profile to estimate how illumination varies across the presenter. All displayed texture still comes from the aligned translated video. Brightness changes can affect perceived facial shape, so this mode needs a human comparison even when no geometry changes.

1. Estimate light on the clean aligned presenter before the river is added. Use the source performance where available so generated jaw motion cannot drive the light estimate. Apply the result to the stabilized, lip-synced frame with the same transforms. Reuse it across languages only if geometry and timestamps agree.
2. Fit a low-order spherical harmonic estimate of the room lighting over stable, diffusely lit facial regions. Use a neutral calibration reference when available. Evaluate the room and scene profiles on the same tracked normals in a common coordinate system. Use the mesh for shading only. For the sweater and hair, start with broad masked adjustments based on the sky and fill. Keep uncertain regions unchanged.
3. Work with linear-light floating-point RGB. Inside the reliable foreground, compute the **difference of the logs of two smoothed shading fields**, one from the target environment and one from the room. Smooth with a normalized mask, excluding the background, uncertain edges, specular highlights, deep black pixels, mouth, eyes and text. Fill excluded features from broader surrounding illumination. A direct division of detailed images would transfer artifacts.
4. Start with a blur standard deviation of 8–12% of tracked face width. Smooth the light estimate over 3–5 aligned frames with motion confidence. Reset on cuts and tracking failure. Use the same broad facial gain across the mouth and teeth, or lock the entire face. Avoid a stationary pasted mouth patch. Keep logo and badge detail intact.
5. Apply a scalar gain to skin to preserve linear RGB channel ratios. Start with 30% of the guide correction and clamp the final skin correction to ±0.10 stop, about 0.93–1.07×. Try ±0.25 stop on clothing. Permit a mild channel-dependent adjustment on fabric only in the first test. Roll off before clipping. These are proposed conservative trial settings.
6. Composite once using the original soft matte in linear light. Fall back to unity gain wherever the guide is untrustworthy. Never average the speaker's RGB across frames, warp his features or use generated face detail. Keep the existing audio and timeline.

For estimated room shading Y, target shading G, valid foreground weight W and Gaussian smoothing B, use positive shading values on a shared exposure scale.

```text
smooth(X) = B(W * X) / max(B(W), epsilon)
delta     = log2(smooth(G) + epsilon) - log2(smooth(Y) + epsilon)
stops     = clamp(strength * temporally_aligned(delta), -limit, +limit)
result    = translated_linear_RGB * 2 ** stops
```

Set stops to zero in locked regions and when no valid support exists. Use an eroded matte to estimate the field, extend reliable gains to edges and keep the original matte for the final blend. A single portrait cannot fully separate skin reflectance from illumination. Reject unreliable fits and use the protected version. Quotient relighting cannot recover clipped highlights or reconstruct details lost in a hard shadow.

## Smallest experiment that answers the question

Render the same 6–14 s section in three versions. It includes open hands, speech, head motion and the boat exit. Verify color handling in all three.

| Take | Change | What it tests |
|---|---|---|
| A | S3b lighting, matched encode | Current baseline |
| B | Exact mode with clothing and hair response plus edge cleanup | Whether the face can stay completely unchanged |
| C | B plus the bounded face and hand luminance correction | Whether a small change to shading is worth making |

Show them unlabeled at normal playback size. Ask which looks filmed on the river and whether any take changes the person's perceived features, complexion, expression or mouth. Then inspect the hairline, blinking, teeth, sweater, hands and badge at 100%. Reject flickering skin, a glowing silhouette, dental or eye changes, edge leakage and visible texture loss. Prefer B on a tie. Recheck the winner over all 1,218 frames, including the final smile, and on other skin tones before making a default. Match source timestamps and audio exactly.

## Measurement and scope

FFmpeg decoded every 50th frame from index 0 through 1200 at native 1920 × 1080, forcing limited-range BT.709 to full-range RGB24 for the table. The sample rectangles in top-left pixel coordinates, with exclusive upper bounds, were forehead (883,178)–(945,202), screen-left cheek (853,291)–(875,319), screen-right cheek (961,286)–(984,313), sweater (711,565)–(760,640). Samples are fixed regions and can include small pose changes. For the matrix check only the input matrix assumption changed.

This was a local color analysis and review of published methods. The saved composites do not include a separate aligned S3b alpha matte or the exact render recipe. No person was regenerated, no model installed or benchmarked, and no video or production code was changed.
