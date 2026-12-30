# Keeping a translated presenter in one location for a minute

**Start with [Seine F](benchmark/README.md), the first scene to pass human realism review.** Use its 15-second English delivery as the visual benchmark across locations. Copy the [scene brief](benchmark/scene-brief.md) for each candidate. The earlier Fuji, London and lounge choices remain useful within their own settings. Longer and translated cuts need independent review.

See the [presenter scene guide](presenter-scenes.md) for current practices, the [V25 terrace control](london_e5_v25/README.md) and the [Tower Bridge lounge test](london_lounge/README.md).

## Background research from 14 December 2026

For the current implementation sequence, see the [GPU software plan](../../docs/gpu/software-plan.md) and [S3b relighting study](relighting.md). The next hardware targets are AMD Instinct followed by Intel Crescent Island.

**Primary Mount Fuji render** — Use [Lake Kawaguchi V4C](../../artifacts/review/scene-dec10/kawaguchi-v4/v4-C.mp4) with the speaker at 85% for demos and future comparisons. Keep the camera's view of the speaker clear. The [V4 recipe](kawaguchi_v4/README.md) produces this version as pass C. The V5 variants and foreground pine mockup remain experiments.

**London E5** — Keep [V9E](london_e5_v9/README.md) as the approved 30-second baseline. The [V11 photographic matching plan](london_e5_v11/README.md) compares the original inputs, composite and generated target, then defines how to test the changes against independent viewer feedback.

**Build a 60-second background before rendering the presenter.** For the river, keep the bridge and skyline fixed, animate the water in small regions and let the boat leave once at normal speed. For the busy square, use a continuous recorded crowd or rendered 3D extras behind the presenter. Both can sit inside an AI-designed location. If the whole background must be generated, test a model trained for continuation against this layered version.

The strongest evidence comes from the river. The traffic breaks down while the boat is still moving plausibly. One speed control cannot fix both. The square has a second problem even if every generated frame is perfect. The same cyclist comes back on a schedule.

## What the exports show

The four full composites below contain 1,218 frames each at 1920 × 1080, 25 fps, or 48.72 seconds. Decoded frame timestamps advance by 40 ms throughout. That rules out irregular presentation timestamps in these files as the explanation. Changed timing can still be baked into the pictures. The original unprocessed generation, commands and per-clip seeds for these composites were unavailable.

| Export | Where to look | What I found |
|---|---|---|
| [River v12](../../artifacts/review/scene-dec10/parth-river6-v12.mp4) | Right side of the bridge, 8–11 s | Individual red and white points turn into a row of yellow lights around 9.7 s. The moving lights flicker and lose their paths. The boat at left continues off screen. Other unusually large background changes occur at 14.68 and 19.68 s. |
| [River v13](../../artifacts/review/scene-dec10/parth-river6-v13.mp4) | Boat roof light, 7–16 s | The background matches v12 at normal speed through 9 s, then advances at approximately **¼ speed**. At 13, 29 and 45 s it matches v12 at 10, 14 and 18 s. The change around 9.68 s in v12 therefore moves to about 11.7 s. The boat takes until about 16 s to lose its light off the left edge, versus about 11 s in v12. |
| [Square v11](../../artifacts/review/scene-dec10/parth-square4-v11.mp4) | Cyclist at left around 4, 23.52 and 43.04 s. Pedestrians at right around 18–20 s. | Background motion repeats every **488 frames / 19.52 s**. The two largest side-region changes are at 19.52 and 39.04 s, about 3.7 times the median change. Walking figures overlap and smear near the return. I couldn't reliably count extra limbs in this defocused export. |
| [Square v10](../../artifacts/review/scene-dec10/parth-square3-v10.mp4) | 9.12, 18.24, 27.36 and 36.48 s | Much quieter scene. The background recurs every 228 frames / 9.12 s. The first wrap is only 1.29 times the median change. A quiet scene can still repeat. |
| [Standalone square](../../artifacts/review/scene-dec10/square3-long15.mp4) | 4.68 and 9.68 s | The two largest changes in the outer edges occur here. The clip is actually 365 frames / 14.60 s. The timing is consistent with roughly five-second pieces. It does not establish which model, join or interpolation method was used. |

![Nearest matching river frames and the position of the moving boat's light](river-timing.png)

I matched each v13 frame independently to all v12 frames using the left and right background. Across all 1,218 frames, the largest deviation from a timeline that switches to quarter speed at 9 s is **0.75 of a v12 frame**. The roof light travels about 52 pixels from 8 to 9 s and just 16 pixels from 9 to 10 s in v13. The evidence supports retiming relative to v12. It cannot tell us which speed is physically correct for every car.

**First diagnostic on the generation machine.** Retrieve the native frames, each continuation before blending, the assembled background before and after frame-rate conversion, and the composite. Compare the same scene time at 4–6, 8–11, 14–16 and 18–20 s. Log the checkpoint and adapter hashes, seed, expanded prompts, native fps, frame count, overlaps, interpolation and any speed curve. If people deform in native output, change generation or use controlled motion. If clean frames become extra legs only between native frames, bypass interpolation on moving figures and compare a native-rate source. If only the wrap fails, change assembly. A clean 25 fps export alone cannot distinguish those causes.

## How to build the first two scenes

### River, using the existing take first

1. Recover the background-only v12 source. Use a clean frame near the beginning for buildings, railing, trees and lamps. For water behind the moving boat, combine unobstructed areas from before and after its passage. Check the clean frame for leftover reflections. The saved presenter composite hides part of the river and cannot supply a complete clean background by itself.
2. Keep the boat, wake and corresponding reflection together at v12 speed until they exit. Mask the bridge traffic separately. Try the still bridge first, then a few small lights traveling on fixed paths at the speed seen in the first eight seconds. Keep stationary lamps separate. Avoid copying a corrupted row of lights into the still.
3. Animate only open water and reflections using clean, forward-moving regions. Try 113, 137 and 157 **output** frames per region at 25 fps, adjusting each cut to a close match in brightness and motion. Stagger the start phases. The regions will cycle individually while the entire pattern stays varied. Keep connected reflections together. If a seam shows, use a short local blend over texture or choose another cut. Never dissolve two different positions of a person or boat.
4. Export a 1,500-frame master. Inspect without the speaker first. Then trim to the translated clip by frame index. Reuse the master across speakers and languages. A clean still with subtle water is the fallback if a motion layer fails.

For a new AI plate, begin with an empty still that already has the correct lens, light and scale. Try this image-to-video prompt for the water pass.

> Locked tripod at eye height on a riverside terrace at blue hour. The stone bridge, skyline, lamps and railing remain fixed. A light breeze makes small irregular ripples on the water. Reflections gently break and reform directly under each lamp. Steady exposure, real-time motion, one continuous view. The central standing area is empty.

Keep camera movement, cuts, exposure shifts, time lapse, boats, traffic and pedestrians out of this pass. Enforce the motion area in compositing even when a prompt asks the model to keep everything else still.

### Square, preserving real walking motion

- **Fastest reliable trial** — capture or obtain a cleared 60–75 s tripod shot at the intended camera height, angle and fps. Keep its pedestrians, occlusions, ground and shadows together. Replace the skyline, upper façades or signage with an AI-designed still where a stable architectural boundary hides the join. Use the full recorded shot as the realism control.
- **Fully synthetic alternative** — render a small number of rigged background walkers on a ground plane aligned to the vanishing point. Vary entry times and routes. Keep footsteps planted, shadow direction consistent and walkers behind the presenter. An empty square with a working fountain is the lower-effort version.
- **If generating passersby** — give each a short one-way crossing between natural occluders, such as a doorway and the presenter. Select complete good crossings and play them once. A first/last-frame constraint suits a fountain far better than a cyclist who has to reappear at the start. Keep the camera stable and let one salient event be enough.

## Which generation technology to test

These are task-specific choices based on released workflows and research. Published demonstrations of long duration do not establish usable pedestrian motion for a minute on this project's hardware.

| Priority | Evidence | Project decision |
|---|---|---|
| 1. Selective motion | [Video Textures](https://www.microsoft.com/en-us/research/publication/video-textures/) uses short source sequences for continuously changing imagery. [DreamLoop](https://arxiv.org/abs/2601.02646) combines matching endpoints with static regions and motion tracks. | Start with deterministic masks and the existing generator. Match motion across the seam as well as appearance. Use identical endpoints for cyclic textures only and drop duplicate endpoints. This route does not require a new model. |
| 2. A continuous Wan experiment | [Stable Video Infinity 2.0 Pro](https://github.com/vita-epfl/Stable-Video-Infinity/tree/svi_wan22) supplies high- and low-noise adapters for Wan2.2-I2V-A14B. Its [conditioning design](https://github.com/vita-epfl/Stable-Video-Infinity/blob/svi_wan22/docs/svi/svi_2.0_pro.md) keeps the original first-frame latent and carries the preceding clip's final latent forward. | First check whether the missing scene runner already uses SVI. Otherwise try the official pipeline in isolation. Loading just the adapters into the trailer worker misses the conditioning change. If already in use, prioritize masks and a different continuation baseline. |
| 3. Independent long-video comparison | [LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) was trained for continuation and provides a coarse-to-fine generation path. [Reference Forcing](https://arxiv.org/abs/2611.21559) studies the benefit of correcting drift with original regional references. | Compare the base LongCat video model on the same still and motion brief. The project's LongCat avatar experiment serves a different purpose. Use the initial clean scene as a geometry reference throughout. Treat Reference Forcing as research, with no assumption that it plugs into Wan. |
| 4. Local control or repair | [ATI](https://github.com/bytedance/ATI) provides trajectory control on Wan2.1. [VACE](https://github.com/ali-vilab/VACE) supports masked video editing and reference inputs. | Use only where a deterministic layer cannot do the job. Try a short tracked boat path or a localized bridge repair. Restore all pixels outside the mask from the approved plate. |
| 5. External comparison | [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) documents outputs up to 15 seconds. [Google's Veo 3.1 model page](https://docs.cloud.google.com/gemini/platform/models/veo/3-1-generate?hl=en) lists 4, 6 or 8 seconds. [Google Cloud extension](https://docs.cloud.google.com/gemini/platform/models/video/extend-videos?hl=en) adds seven seconds for Veo. | Use a background-only reference for a short benchmark if desired. These durations still require joining or continuation. No need to transmit the presenter. |

**Settings worth checking now.** The [trailer worker on main](https://github.com/VPC-DevAdmin/xeon-video-translation/blob/5e97d2b4fcf3889a7067662151c474b448f662f2/scripts/trailer/worker.py#L72-L82) uses 81 frames at 16 fps and optional end-image guidance for I2V, matching the frame count and rate in [Wan's shared configuration](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/shared_config.py). Its negative prompt penalizes stillness and includes face-performance terms. Give backgrounds their own preset. Remove anti-stillness terms for a locked shot, disable dramatic prompt expansion and log the actual input prompt. Do not assume these trailer settings generated the river.

For an SVI pilot use the [authors' Wan 2.2 Pro example](https://github.com/vita-epfl/Stable-Video-Infinity/tree/svi_wan22) with landscape dimensions 832 × 480, CFG 4, one motion latent, five overlapping frames and 15 fps. Start with four clips to cover the failure window. The [reference script](https://github.com/vita-epfl/Stable-Video-Infinity/blob/svi_wan22/inference_svi_2.0_pro.py) keeps 81 frames from the first and 76 per subsequent clip at those settings. Twelve clips give 917 frames, about 61.1 seconds. Check the actual saved frame count. Convert once by elapsed time to 25 fps and trim to 1,500 frames. Simply labeling 16 fps footage as 25 fps would speed it up by 56%, a separate possible failure to test. Verify model and dependency terms for the intended use before adopting a new stack.

## Fit with the translation service

The checkout was `feature/assistant-quality-oct17` at `4ac964b`. I also reviewed the local snapshots of `origin/main` at `5e97d2b` and `translation/room-sound-dec10` at `1852a2f`, plus the [earlier scene study](../../research_notes/Scene%20backgrounds/scene_backgrounds_report.md). I found the exports and a trailer generator, but no versioned recipe tying the December scene renders to exact generation settings.

- Preserve the translated face. The [December TBDub branch](https://github.com/VPC-DevAdmin/xeon-video-translation/blob/1852a2fc72dbe09a1196dc34390651db956efa3f/services/lipsync-tbdub/app/engine.py#L157-L169) defaults to a mouth and jaw edit. A face blend mask is insufficient for hair, fingers, the badge and the lanyard. Track a separate full-person matte from aligned source frames, protect the changed jaw, and share it across languages when timing and geometry agree. For a fixed booth, compare [BackgroundMattingV2](https://github.com/PeterL1n/BackgroundMattingV2) with an empty shot of the actual capture area. [SAM 2](https://github.com/facebookresearch/sam2) can track the person for existing uploads. Refine soft edges separately.
- Match the scene to the camera height and key light. Use the same stabilization transform on the foreground and matte. Composite in linear light, remove old background spill at hair and fingers and match focus, noise and black level. Compare against the original face at full resolution. Replace source-room ambience with an appropriate quiet bed when available, preserving speech timing.
- For file delivery, add an optional composition step after stabilization and before [watermark and mux](https://github.com/VPC-DevAdmin/xeon-video-translation/blob/5e97d2b4fcf3889a7067662151c474b448f662f2/backend/app/pipeline/orchestrator.py#L1365-L1410). For live preview, [StreamJob._publish](https://github.com/VPC-DevAdmin/xeon-video-translation/blob/5e97d2b4fcf3889a7067662151c474b448f662f2/backend/app/pipeline/streaming.py#L525-L533) creates HLS segments earlier. Apply the same background timeline to speech **and** gaps by absolute frame number. Never restart the scene per window or composite a piece twice. Keep a scene manifest and a content hash in the render cache key.

## A decision after one pilot

Use the same presenter and audio for every comparison. Start with a 20-second river and square test. Compare the current export, a still, the layered approach and one continuation model with three seeds. Keep failed seeds in the results. If the model cannot clear 20 seconds, prioritize the layered master. Run the leading candidates to 60 seconds, including a full minute of background-only review and the existing 48.72-second translated clip. Use a genuine minute-long presenter clip for the final end-to-end check.

1. Record the **first visible defect time**, seconds needing repair, usable takes per attempt and GPU minutes per approved minute. Examine the native output and the 25 fps master. Flag unusually large changes in fixed architecture, abrupt changes in tracked speed, jumps at joins and recurring distinctive events. Review flags at normal speed. Low motion can also mean a frozen scene.
2. Have reviewers watch unlabeled composites once at delivery size. Ask when they first noticed something unnatural and whether the person appears to be there. Inspect anatomy, foot sliding, occlusions, hair and hands separately. [VBench 2.0](https://arxiv.org/abs/2503.21755) distinguishes physical and anatomical fidelity from conventional visual quality. A single smoothness score cannot clear a crowd shot.
3. Proposed release bar for a curated master — 1,500 frames, no visible time jumps, repeated signature event, anatomical failure or seam across the full minute, and no change in speech sync. If a region fails, replace that layer and rerun this check. Keep a verified still available for every scene.

## Reproducing the measurements

Run `python experiments/scene_backgrounds/audit.py` from the repository with NumPy and OpenCV installed. An optional folder argument selects a different copy of the five named local MP4s. The clips are local review artifacts and may be absent from another checkout.

The [audit](audit.py) scales to 480 × 270 grayscale and measures mean absolute pixel changes over a subsample of the outer 20% on each side. For the two square composites it compares the observed repeat period with offsets one second either side. For v11 the mean absolute error is 1.30 gray levels at 19.52 s versus 5.17 and 5.15 at the neighboring offsets. River matching uses minimum Euclidean distance on the side strips between rows 25 and 139. The boat measurement is a brightness threshold in a small crop, accurate to roughly four pixels before blur. These are diagnostics specific to this framing. No new model, GPU render, blind panel or 60-second output was tested in this review.
