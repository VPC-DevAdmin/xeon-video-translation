# GPU software plan for translation and presenter relighting

14 December 2026 · Planned work · [XE7740 results](xe7740-validation-2026-10-03.md) · [River relighting study](../../experiments/scene_backgrounds/relighting.md)

**Build the relighting and compositing stage once in PyTorch. Qualify it on AMD Instinct first, then on Intel GPU D-series (Crescent Island).** Use the current Blackwell server to develop the feature and capture comparison results. Keep existing translation jobs working while each stage moves. Neither migration target has passed the project tests yet.

## Target systems

| Order | Hardware | Software and evidence needed |
|---|---|---|
| Development | Dell XE7740 with RTX PRO 6000 Blackwell | Keep the deployed environment available for comparisons and rollback. New scene code must run without Maxine, NIM, TensorRT, custom CUDA kernels or NVIDIA codec imports. |
| First migration | AMD Instinct | Select the exact card and pin a Linux, driver, ROCm and PyTorch combination from the [AMD compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html). Start with eager PyTorch and FP32 lighting math. |
| Next migration | Intel GPU D-series, Crescent Island | Use D270 as the reference candidate for 2027 planning. [Intel's D270 report](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html) describes preproduction hardware and PyTorch XPU builds. Confirm the production card, driver, PyTorch build, supported operations and available media hardware on the intended host before scheduling deployment. |

Keep hardware identity separate from the PyTorch device name. [ROCm reuses the torch.cuda interface](https://docs.pytorch.org/docs/main/notes/hip.html), so check `torch.version.hip` before selecting NVIDIA libraries. On Crescent Island, `torch.xpu` is the candidate [PyTorch interface](https://docs.pytorch.org/docs/main/notes/get_start_xpu.html). An Intel GPU test on another product cannot qualify Crescent Island.

Maintain one implementation with separately pinned runtime images for each platform. Run a startup test on the assigned device and log the GPU model, runtime, precision, operator results and active codecs. Avoid assumptions about the number of GPUs, memory per device or peer access.

## Visual benchmark for new scenes and runtime changes

[Seine F](../../experiments/scene_backgrounds/benchmark/README.md) is the first human-reviewed realism pass. Preserve the accepted file and compare the same original English performance before changing language, length or runtime. Compare the decoded export at normal speed with sound, then inspect the camera, gesture, lighting and motion checkpoints. Record a new review for each delivery in the [scene brief](../../experiments/scene_backgrounds/benchmark/scene-brief.md). Matching a checksum verifies the stored reference only. The XE7740 result does not qualify other devices or translated output.

## First milestone — relight the river presenter

1. **Recover aligned inputs.** Obtain the clean translated frames, full-person alpha matte, skin protection masks and background-only master for S3b. The saved composite is a visual reference. Verify frame timestamps, stabilization transforms and color conversion with a gray ramp and color patches.
2. **Prepare each scene once.** Store its 60-second background, lighting orientation, exposure and nine low-order spherical harmonic coefficients per color channel for diffuse light. Derive them from a fixed HDR panorama or a simple sky and fill setup. Version these assets together. Background generation stays offline and independent of the serving GPU.
3. **Apply lighting on the assigned GPU.** Pass device-resident tensors into the scene stage. Estimate broad source and target shading from tracked geometry. Smooth the gain across aligned frames, preserve the original soft matte and apply the bounded correction to the translated pixels in linear light. Use unity gain when confidence fails. Keep the face, ears, hands and other skin locked by default. Compare optional subtle skin shading using the [S3b trial settings](../../experiments/scene_backgrounds/relighting.md).
4. **Preserve timing.** Apply the stage after lip-sync and stabilization, before watermarking and final encoding. Address the background by absolute frame time through speech and gaps. Carry lighting state across windows, reset at cuts and use the same timeline for preview and final delivery. Include the scene, matte, lighting mode and algorithm revisions in cache keys.

## Work needed beyond the scene stage

| Boundary | Change to make | Verification |
|---|---|---|
| Device selection and monitoring | Separate backend, device index and media capabilities in [configuration](../../backend/app/config.py). Replace reliance on [nvidia-smi](../../backend/app/operations.py) with a provider for each platform. Pass the selected device into tensor operations. | Start a worker per target with NVIDIA libraries absent. Report unsupported operations and unexpected host transfers. |
| Models and tracking | Isolate the CUDA checks in [TBDub](../../services/lipsync-tbdub/app/engine.py) and [face parsing](../../services/lipsync-tbdub/app/foreground.py). Test matting, landmarks, lip-sync, restoration, ASR, translation and speech synthesis individually. Audit compiled extensions and attention kernels. | Use recorded inputs to test each stage before a full translation. Compare masks, mouth timing, speech coverage and memory use. Keep a working service on the original host until its replacement passes. |
| Decode and encode | Move [PyNvVideoCodec dependencies](../../services/lipsync-tbdub/requirements.txt), [decode](../../services/lipsync-tbdub/app/decoder.py) and [encode](../../services/lipsync-tbdub/app/encoder.py) into the NVIDIA media adapter. Probe decode and encode independently on each destination. | Test actual H.264 input and output at 1080p/25, timestamps, color range, pixel formats and transfer cost. If the accelerator lacks a required codec, benchmark a separate media device. Use explicit FFmpeg software codecs for comparison and report their cost separately. |
| Delivery | Remove the assumption that a GPU implies NVENC from [window assembly](../../backend/app/pipeline/windowed.py), [watermarking](../../backend/app/pipeline/watermark.py) and [WebRTC](../../services/ingest-webrtc/app/gpu_media.py). | Validate file delivery, streaming preview and live capture separately. Require the chosen media path to pass its own readiness test. |

## Release sequence and decision criteria

- [ ] **Blackwell baseline.** Compare the same 6–14 s river segment with current lighting, protected skin and optional subtle shading. Save the input hashes, decoded frames, masks, output timestamps and model versions. Prefer protected skin on a tie.
- [ ] **AMD Instinct.** Replay the fixtures with the ROCm build. Test lighting first, then the media adapters, then the complete translation. Record unsupported operations before attempting mixed precision or compilation.
- [ ] **Crescent Island.** Repeat the same sequence on production hardware with its supported stack. Keep the same image-quality criteria. Choose the codec path based on observed host capabilities.

For each target, check exact equality of protected opaque pixels against that run's translated input before encoding. Review hair, hands, teeth, shadows and badge detail in motion. Repeat on the 1,218-frame S3b sequence and a genuine 1,500-frame minute at 25 fps. Require continuous timestamps, unchanged audio timing and no new visible flicker, seams or identity changes.

Measure warm and cold startup, time to first playable output, sustained fps, peak memory, host transfers and total job time. Report lighting alone and end-to-end results separately. For live 25 fps playback, verify bounded queues over the full minute. Apply the relevant [existing product targets](eight-gpu-upgrade-plan.md#5-acceptance-targets) before switching traffic. Keep the prior worker and approved background available for rollback.
