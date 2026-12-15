# Open-source lip synchronisation / visual dubbing of existing video, and post-sync face restoration (state as of December 2026)

Research date: 2026-12-10. Every figure below is dated by its source. "Unverified" means I could not confirm it from a primary source in this session. Where a model in the brief could not be checked against a primary source, it is listed under Gaps with what is only recalled background knowledge, clearly marked.

## 1. Which open video dubbing / lip-sync models lead in 2026 (including TBDub)?

### Takeaway
The 2026 open frontier for true video-to-video dubbing has moved from masked-inpainting U-Nets (Wav2Lip, MuseTalk, LatentSync) to mask-free video-DiT "editors" on a Wan-style stack: X-Dub (Kling, ICML 2026), its production fork TBDub (Alibaba Taobao/Tmall, Sept 2026, Apache-2.0, 2-step distilled student), Lip Forcing (KAIST, June 2026, 2-step causal/streaming) and VidDub (Nov 2026, 2-step). TBDub is a real, public, Apache-2.0 model and, in its own human study, beats X-Dub, LatentSync, KeySync and Lip Forcing; there is no independent evaluation of it yet.

### Cited Findings

**TBDub (the pipeline's current renderer)**
- TBDub = "TBDub: Production-Oriented Visual Dubbing", arXiv 2609.06144, submitted 5 Sep 2026, authors from Taobao & Tmall Group (Alibaba). It extends X-Dub (a mask-free video-editing dubber) with (a) task-adaptive post-training of the video DiT on livestream/green-screen production data, giving a 30-step Teacher, and (b) DMD/DMD2-style distillation into a 2-step Student — [arXiv abstract](https://arxiv.org/abs/2609.06144); [GitHub README](https://github.com/TaoLiveAIGC/TBDub)
- Licence: code and released Teacher/Student weights are Apache-2.0; README states third-party dependencies and checkpoints keep their own licences. Named dependencies: Wan2.2 VAE (taken from KlingTeam/X-Dub), facebook/hubert-large-ll60k audio encoder, MediaPipe Face Landmarker for detection/landmarks. README lists current version as V1.1 (2026) — [GitHub README](https://github.com/TaoLiveAIGC/TBDub)
- It is true dubbing (edits an existing video): detect/crop face, align to 512x512, encode reference video to latents, DiT generates target latents, decode, colour-statistics correction, paste face region back into source. `--cropped-input` skips detection and paste-back — [GitHub README](https://github.com/TaoLiveAIGC/TBDub)
- Checkpoint: ~12.59 GB BF16 DiT per variant, ~15.27 GB with shared files. DiT parameter count is not stated; the paper says X-Dub "inherits a Wan-style latent video generation stack" — [GitHub README](https://github.com/TaoLiveAIGC/TBDub); [arXiv HTML](https://arxiv.org/html/2609.06144)
- Teacher: 30 steps, reference CFG 2.0, audio CFG 6.0. Student: 2 steps, sigma shift 1.0, no CFG pass, `--motion-from-latents` — [GitHub README](https://github.com/TaoLiveAIGC/TBDub)
- Published throughput (single NVIDIA H20, 512x512, VAE-encode through VAE-decode, excludes preprocessing/audio encoding/file output): Teacher 0.51 FPS, Student 7.13 FPS (13.93x overall, 42.49x on the DiT stage) — [arXiv HTML Table 4/5](https://arxiv.org/html/2609.06144)
- Stage profile for one 376-frame sample (six 77-frame clips, 462 computed frames incl. overlap): Teacher VAE-enc 9.29 s / DiT 696.77 s / other 5.15 s / VAE-dec 23.54 s = 734.75 s; Student VAE-enc 9.27 s (17.6%) / DiT 16.40 s (31.1%) / other 3.55 s / VAE-dec 23.54 s (44.6%) = 52.76 s — [arXiv HTML Table 5](https://arxiv.org/html/2609.06144)
- VRAM (process peak, RTX PRO 5000 72 GB, 376 frames / 15.04 s): Teacher 27.95 GiB (19.49 GiB with `--cpu-offload`), Student 27.93 GiB (15.01 GiB with offload). Single cold runs including output: Teacher 563.6 s (595.3 s offloaded), Student 63.1 s (82.1 s offloaded). Longer inputs need more memory because final VAE decode spans the whole sequence — [GitHub README](https://github.com/TaoLiveAIGC/TBDub)
- Objective metrics, 38 TalkVid clips (self-driven): X-Dub FID 9.96 / CSIM 0.88 / LSE-C 5.66 / LSE-D 9.28; Lip Forcing 4.34 / 0.91 / 6.13 / 8.37; KeySync 16.19 / 0.86 / 6.97 / 7.82; LatentSync 3.70 / 0.97 / 7.76 / 7.00; TBDub Teacher 9.40 / 0.91 / 6.80 / 7.98; TBDub Student 9.10 / 0.91 / 7.16 / 7.89; ground truth LSE-C 6.28 / LSE-D 8.35 — [arXiv HTML Table 2](https://arxiv.org/html/2609.06144)
- Human MOS (0-5, 114 ratings/method), lip-sync / identity / visual quality: KeySync 2.75 / 2.40 / 2.33; LatentSync 1.91 / 2.23 / 1.87; Lip Forcing 2.18 / 2.88 / 2.52; X-Dub 3.57 / 2.83 / 2.88; TBDub Teacher 3.71 / 3.78 / 3.78; TBDub Student 3.85 / 3.72 / 3.80 — [arXiv HTML Table 3](https://arxiv.org/html/2609.06144)
- Stated limits: single-person footage only (picks highest-scoring face per frame); detection gaps up to 0.4 s interpolated, longer gaps raise an error; quality bounded by input resolution/compression, very small or blurry faces limit teeth/lip detail and "may need a separate super-resolution stage"; Linux + NVIDIA only; preprocess caches are Python pickle — [GitHub README](https://github.com/TaoLiveAIGC/TBDub); [arXiv HTML Sec. 7](https://arxiv.org/html/2609.06144)
- A web search found no independent evaluations or reviews of TBDub beyond the paper and its release pages (Dec 2026) — [search result summary pointing at HF paper page](https://huggingface.co/papers/2609.06144)

**X-Dub (TBDub's parent)**
- "From Inpainting to Editing: Unlocking Robust Mask-Free Visual Dubbing via Generative Bootstrapping", Kling Team (Kuaishou), arXiv 2512.25066 (Dec 2025, revised Mar 2026), ICML 2026. A masked DiT generator creates lip-altered companion videos; a mask-free DiT editor is trained on those pairs. Final dubber uses 77-frame clips; Whisper audio encoder, DWPose masks, SAM 2 occluder segmentation in data prep — [PMLR](https://proceedings.mlr.press/v306/he26au.html); [arXiv HTML](https://arxiv.org/html/2512.25066)
- HDTF results (PSNR / FID / FVD / Sync-C / CSIM): Wav2Lip 27.41 / 15.48 / 530.9 / 7.66 / 0.807; VideoReTalking 25.19 / 11.30 / 327.9 / 7.48 / 0.745; Diff2Lip 28.72 / 12.25 / 348.3 / 7.90 / 0.790; MuseTalk 29.54 / 8.12 / 258.2 / 6.41 / 0.824; LatentSync 31.33 / 8.04 / 235.5 / 8.16 / 0.847; X-Dub mask-free 34.43 / 7.03 / 176.6 / 8.56 / 0.883 — [arXiv HTML Table 1](https://arxiv.org/html/2512.25066)
- X-DubBench (440 hard pairs, real + AI-generated, speech + singing, six languages), FID / FVD / Sync-C / CSIM / human-verified success rate: Wav2Lip 19.33 / 631.6 / 5.09 / 0.738 / 62.95%; VideoReTalking 17.54 / 342.0 / 5.13 / 0.684 / 59.09%; Diff2Lip 17.13 / 378.5 / 4.70 / 0.705 / 71.82%; MuseTalk 17.52 / 294.3 / 2.21 / 0.672 / 60.00%; LatentSync 13.60 / 265.1 / 6.28 / 0.801 / 59.77%; X-Dub 9.35 / 214.3 / 7.28 / 0.850 / 96.36% — [arXiv HTML Table 2](https://arxiv.org/html/2512.25066)
- User study MOS (realism / lip sync / identity / overall): Wav2Lip 2.56 / 2.80 / 3.07 / 2.35; VideoReTalking 3.00 / 3.09 / 3.58 / 3.22; Diff2Lip 2.63 / 2.91 / 3.22 / 2.62; MuseTalk 2.45 / 2.35 / 2.98 / 2.49; LatentSync 2.91 / 2.81 / 3.62 / 3.16; X-Dub 4.40 / 4.50 / 4.40 / 4.66 — [arXiv HTML Table 3](https://arxiv.org/html/2512.25066)
- Public release: Wan-based weights at KlingTeam/X-Dub on Hugging Face; third-party reviews report Apache-2.0, single-person only, ~21 GB VRAM (licence and VRAM not confirmed from the official repo) — [search summary citing third-party review](https://freedom251.com/apps/x-dub/)

**LatentSync 1.5 / 1.6 (the pipeline's alternative)**
- ByteDance; true V2V dubbing by masked latent inpainting on an AnimateDiff/Stable-Diffusion U-Net with Whisper audio embeddings; trained with SyncNet, LPIPS and TREPA losses. v1.5 released 2025-03-14 (temporal layer, better Chinese, 8 GB inference VRAM, 256 px); v1.6 released 2025-06-11, trained at 512x512 to fix blurry teeth/lips, 18 GB inference VRAM — [official README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)
- README recommends `inference_steps` 20-50 and `guidance_scale` 1.0-3.0; higher guidance improves sync but "may cause distortion or jitter" — [official README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)
- Licence: repo code reported as Apache-2.0 with no carve-outs (Sept 2026 licence audit article); Hugging Face model card for LatentSync-1.5/1.6 is tagged openrail++ — [Creative AI News, 16 Sep 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/); [HF LatentSync-1.6](https://huggingface.co/ByteDance/LatentSync-1.6)
- Dependencies: Whisper (tiny), InsightFace landmarks for face alignment, released `stable_syncnet.pt` (94% accuracy on VoxCeleb2/HDTF), code borrowed from AnimateDiff, MuseTalk, StyleSync, SyncNet, Wav2Lip — [official README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)
- Speed: 1.31 FPS on NVIDIA H20 at "default best configuration" in TBDub's benchmark (Sept 2026) — [TBDub arXiv Table 4](https://arxiv.org/html/2609.06144). A third-party table claims ~6 fps (v1.6) and ~12 fps (v1.5) on an RTX 4090; unverified — [search summary citing aggregator](https://studio.aifilms.ai/blog/latentsync-1-6-musetalk-1-5-open-source-lip-sync-dubbing)
- No newer version than 1.6 (June 2025) surfaced in searches as of Dec 2026 — [official README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)

**MuseTalk 1.5**
- Tencent Music Lyra Lab; open-sourced April 2024, v1.5 March 2025 (adds perceptual, GAN and sync losses, two-stage training, spatio-temporal sampling); single-step latent inpainting (not iterative diffusion) on an SD-1.4-derived U-Net with ft-mse VAE and whisper-tiny; 256x256 face region; 30+ FPS on a Tesla V100 — [sync.so explainer, 22 Jul 2026 (vendor blog)](https://sync.so/blog/what-is-musetalk); [paper](https://arxiv.org/html/2410.10122v3); [official repo](https://github.com/TMElyralab/MuseTalk)
- Licence: code MIT; README says trained models are "available for any purpose, even commercially". Appended dependency manifest lists sd-vae-ft-mse, Whisper and face-parsing.PyTorch as MIT, DWPose as Apache-2.0 — [official repo](https://github.com/TMElyralab/MuseTalk); [Creative AI News, 16 Sep 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/)
- Quality position: fastest open option but weakest on hard content: Sync-C 2.21 and 60% success on X-DubBench; MOS lip-sync 2.35 in X-Dub's study — [X-Dub arXiv](https://arxiv.org/html/2512.25066). On OmniSync's AIGC benchmark, however, MuseTalk has the highest success rate of the older baselines (92.2% all videos, 67.8% stylised) — [OmniSync arXiv Table 2](https://arxiv.org/html/2505.21448v2)

**Wav2Lip, VideoReTalking, Diff2Lip (older baselines)**
- Wav2Lip: the official repo has no licence file and the weights carry LRS2's academic-use terms; a Sept 2026 audit classes commercial use as prohibited — [Creative AI News, 16 Sep 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/)
- All three are consistently behind LatentSync/X-Dub on FID, FVD and human MOS (numbers above) — [X-Dub arXiv](https://arxiv.org/html/2512.25066); [OmniSync arXiv](https://arxiv.org/html/2505.21448v2)

**OmniSync, KeySync, Lip Forcing, VidDub, others from 2025-2026**
- OmniSync (Renmin Univ. + Kling, arXiv 2505.21448): mask-free DiT lip-sync with Whisper audio, 50 denoising steps, "progressive noise initialisation" (start at tau=0.92), dynamic spatio-temporal CFG. HDTF: FID 7.86, FVD 199.6, CSIM 0.875, LSE-C 7.31 (LatentSync 8.52 / 216.9 / 0.859 / 8.05). AIGC-LipSync benchmark (615 generated videos): success 97.4% all / 87.8% stylised vs LatentSync 75.0% / 35.6%. Paper does not state that code or weights are released — [OmniSync arXiv](https://arxiv.org/html/2505.21448v2); [project page](https://ziqiaopeng.github.io/OmniSync)
- KeySync (Imperial College London + Meta, arXiv 2505.00497): two-stage keyframe + interpolation video-diffusion lip-sync, high resolution, explicit leakage-free masking, occlusion handled with a pre-trained video segmentation model that removes occluders from the mask; code and weights stated as available. A Hugging Face mirror lists apache-2.0, official licence not confirmed — [KeySync arXiv](https://arxiv.org/html/2505.00497v1); [HF mirror](https://huggingface.co/toninio19/keysync/blob/main/README.md). Speed 1.05 FPS on H20 — [TBDub arXiv Table 4](https://arxiv.org/html/2609.06144)
- Lip Forcing (KAIST, arXiv 2606.11180, June 2026): V2V lip-sync that distils a 14B audio-conditioned teacher into causal 2-step students with no inference-time guidance (Sync-Window DMD + SyncNet reward). Authors report 14B student 39.8x faster than teacher, ~4.7x faster than LatentSync, best FVD; 1.3B student 31 FPS on one H100; 14B checkpoint peaks ~37 GB GPU memory (~50 GB without precomputed text embeddings). Code at cvlab-kaist on GitHub; licence not verified — [project page](https://cvlab-kaist.github.io/LipForcing/); [HF model card](https://huggingface.co/JinhyukJang/lipforcing); [arXiv](https://arxiv.org/pdf/2606.11180). Independently measured 2.83 FPS (14B, full Wan VAE) on H20 — [TBDub arXiv Table 4](https://arxiv.org/html/2609.06144)
- VidDub (arXiv 2611.03404, 2 Nov 2026, rev. 18 Nov 2026): full-context diffusion editor for offline dubbing with "replacement-aware" supervision (mouth reconstruction loss masked on unpaired audio, mouth supervised only by AV sync), distilled to a 2-step student; masking the conflicting source-mouth loss improves cross-audio Sync-C by 0.833; GitHub repo LAW1223/VidDub linked; dataset, VidDub-Bench and evaluation code "will be" released — [arXiv abstract](https://arxiv.org/abs/2611.03404)
- EfficientSync (arXiv 2608.18832, 2026) reports 166 FPS with a deformation-based reference-texture approach; ComplexSync (arXiv 2609.29225, 2026) targets real-time lip-sync in complex scenarios. Neither was inspected beyond title/abstract-level search results — [EfficientSync](https://arxiv.org/pdf/2608.18832); [ComplexSync](https://arxiv.org/pdf/2609.29225)
- LongCat-Video-Avatar 1.5: MIT code and weights per model card (audio-driven avatar, not a mouth-only editor) — [Creative AI News, 16 Sep 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/)
- LTX-based "LipDub" tool and Lightricks' "Dub-It" IC-LoRA (regenerates speech and lips on LTX-Video/LTX-2) exist; commercial terms follow Lightricks' model licence, not checked here — [MindStudio blog](https://www.mindstudio.ai/blog/lipdub-open-source-multilingual-lip-sync-ai-video); [LTX blog](https://ltx.io/blog/open-source-lip-sync-models)

**InfiniteTalk / MultiTalk and other Wan-based audio-driven generators**
- InfiniteTalk (MeiGen-AI, arXiv 2508.14033; code/weights released 19 Aug 2025): "sparse-frame video dubbing" — keeps reference keyframes and re-synthesises the rest, so lips, head, body and expression all follow the new audio; 480p and 720p; Apache-2.0 weights; default 40 steps, 4 steps with lightx2v LoRA, 8 with FusionX; TeaCache, APG, fp8 quantisation, low-VRAM flag; multi-person weights; audio CFG 3-5. Known issues: camera motion mimicked "though not identically"; SDEdit improves camera accuracy but adds colour shift; FusionX reduces identity preservation and worsens colour shift past ~1 minute — [official repo](https://github.com/MeiGen-AI/InfiniteTalk); [HF card](https://huggingface.co/MeiGen-AI/InfiniteTalk); [arXiv](https://arxiv.org/abs/2508.14033v1)
- One practitioner test on an RTX 4090 (2025) judged MultiTalk still ahead of Wan 2.2 S2V for lip-sync, with S2V limited by FPS and long-term consistency — [Civitai article](https://civitai.com/articles/18873)
- Wan-S2V is positioned as "audio-driven cinematic video generation" from an image, not mouth-only dubbing — [Wan-S2V arXiv](https://arxiv.org/html/2508.18621v1). TalkVerse-5B claims comparable lip-sync/quality to 14B Wan-S2V at 10x lower inference cost — [TalkVerse arXiv, Dec 2025](https://arxiv.org/html/2512.14938)
- EchoMimicV3 is a 1.3B unified multi-task human-animation model (includes a lip-sync task) — [EchoMimicV3 arXiv](https://arxiv.org/html/2507.03905v3)
- SadTalker: image-driven (not V2V); Apache-2.0 "except third-party components" which need separate audit — [Creative AI News, 16 Sep 2026](https://www.creativeainews.com/articles/open-source-lip-sync-licenses-commercial-use-2026/)

**Commercial reference point**
- NVIDIA Maxine LipSync NIM (proprietary, not open) sustains about two concurrent 30 FPS streams at 720p/1080p on an RTX 4090 — [NVIDIA docs](https://docs.nvidia.com/nim/maxine/lipsync/performance-results)

### Inferences
- Benchmarking the existing pipeline against published numbers: a 24 s clip at 25 fps is ~600 frames, so 130-230 s is 2.6-4.6 fps end to end. TBDub's own cold-run figure (63.1 s for 376 frames incl. output on an RTX PRO 5000 72 GB, i.e. ~6 fps) scales to roughly 100 s for 600 frames, and the H20 core-only figure (7.13 FPS) to ~84 s. The pipeline is therefore within about 1.3-2.3x of the authors' published Student numbers, and is plainly running the 2-step Student (the Teacher would take ~15 minutes for 24 s). The remaining gap is likely preprocessing, audio encoding, model load, paste-back and file I/O, which the published FPS excludes.
- Switching to LatentSync would not be faster: 1.31 FPS on H20 versus 7.13 for TBDub Student in the same benchmark, and it scored lowest in TBDub's human study. Its role is a different-failure-mode fallback, not a speed option.
- TBDub-class mask-free editors and LatentSync have different licence risk profiles: TBDub's stack (Apache weights, Wan VAE, HuBERT, MediaPipe) avoids InsightFace; LatentSync's alignment uses InsightFace models that are non-commercial (see section 4/licence notes).
- All TBDub-versus-others human scores come from TBDub's own authors on 38 clips from their production-adjacent domain; treat rankings among X-Dub/TBDub/Lip Forcing/VidDub as unsettled.

### Gaps
- Not verified from primary sources this session (searches did not return them or budget ran out); the following are recalled background knowledge only and must be checked before use: Hallo/Hallo2/Hallo3 (Fudan; image-driven portrait animation, MIT code; Hallo3 on CogVideoX), EchoMimic v2 (Ant Group, half-body, image-driven, Apache-2.0), Sonic (Tencent, image-driven, non-commercial licence), LivePortrait (Kuaishou, MIT code, video-to-video expression retargeting, depends on InsightFace), JoyVASA (JD, image-driven, MIT), MultiTalk (MeiGen, Wan 2.1 based, Apache-2.0), OmniAvatar (Wan-based, image+audio), FantasyTalking (Alibaba, Wan 2.1 based), Wan 2.2 S2V and Wan-Animate (Apache-2.0; Animate does character replacement/motion transfer from a driving video), HunyuanVideo-Avatar (Tencent community licence with territorial exclusions), StableAvatar (infinite-length image-driven), VideoReTalking (Apache-2.0 code, 3-stage with expression neutralisation), Diff2Lip (non-commercial). None of these except LivePortrait/Wan-Animate/InfiniteTalk/MultiTalk V2V modes edits an existing video.
- SyncAnyone (arXiv 2512.21736, "Implicit Disentanglement via Progressive Self-Correction") exists but I found no confirmation of released code/weights or licence.
- OmniSync code/weights release status and licence not confirmed.
- No verified LSE-C/FID tables for MuseTalk 1.5 specifically (published comparisons do not say which MuseTalk version was used).
- InfiniteTalk has no published numeric speed or VRAM figures in its README; no figure for a 96 GB card was found.
- Official X-Dub repo LICENSE and VRAM not read directly.

## 2. Which are fast enough for near-real-time or streaming, and what speed-ups are documented?

### Takeaway
Real-time open lip-sync exists in two forms: single-step GAN-like inpainting (MuseTalk, 30+ FPS on old GPUs, hundreds of FPS for the core network on Blackwell with FP16 + torch.compile) and, since mid-2026, 2-step distilled video DiTs (Lip Forcing 1.3B at 31 FPS on an H100; TBDub Student at 7 FPS on an H20). For TBDub Student, the DiT is no longer the bottleneck: VAE decode (45%) and encode (18%) dominate, so VAE-side and pipeline-side work is where remaining speed-up lies.

### Cited Findings
- Step distillation is the largest documented lever: TBDub 30 -> 2 steps via DMD/DMD2 gives 42.49x on the DiT stage and 13.93x overall (0.51 -> 7.13 FPS, H20) with MOS equal or better than the teacher — [TBDub arXiv](https://arxiv.org/html/2609.06144)
- After distillation, TBDub Student time splits: VAE decode 44.6%, DiT 31.1%, VAE encode 17.6%, other 6.7% (376 frames, 52.76 s) — [TBDub arXiv Table 5](https://arxiv.org/html/2609.06144)
- TBDub pipeline-level options: `--preprocess-cache` (reuse face crops/bboxes), `--cropped-input` (skip detection and paste-back), `--per-chunk-audio`; `--cpu-offload` saves VRAM but costs time (63.1 -> 82.1 s) so should be off on a large-memory GPU — [TBDub README](https://github.com/TaoLiveAIGC/TBDub)
- Lip Forcing: causal (autoregressive) 2-step students without CFG, enabling streaming; 1.3B student 31 FPS on H100; 14B student 39.8x faster than its teacher — [project page](https://cvlab-kaist.github.io/LipForcing/); 14B variant measured at 2.83 FPS on H20 with the full Wan VAE — [TBDub arXiv Table 4](https://arxiv.org/html/2609.06144)
- VidDub also distils to two function evaluations (trajectory regression + distribution matching) for offline dubbing — [arXiv abstract](https://arxiv.org/abs/2611.03404)
- MuseTalk: 30+ FPS at 256x256 on a V100 (official). A community (non-official) Blackwell-optimised fork reports on an RTX 5090: FP32 51 FPS at batch 1 / 205 FPS at batch 8; FP16 395 FPS at batch 8 (1.93x, ~27% less VRAM, 59.85 dB PSNR vs FP32); FP16 + TF32 + torch.compile(max-autotune) 210 FPS at batch 1 / 574 FPS at batch 8. These are core-network numbers from an uploader's page, not independently verified — [official paper](https://arxiv.org/html/2410.10122v3); [community HF page](https://huggingface.co/marcosremar2/MuseTalk1.5)
- A practitioner on an A100 reported needing to drop MuseTalk output below ~15-18 fps to keep up with live audio before optimisation, i.e. end-to-end real time is harder than the headline core FPS suggests — [DEV Community post](https://dev.to/frankfu/navtalk-update-revolutionary-200ms-response-time-for-real-time-digital-human-experience-3089)
- InfiniteTalk: 40 steps default; 4 steps with lightx2v LoRA, 8 with FusionX; TeaCache; fp8 quantisation; LCM distillation and sparse attention on the to-do list — [official repo](https://github.com/MeiGen-AI/InfiniteTalk)
- LatentSync: only documented knob is `inference_steps` (20-50); frame-by-frame design lets occluded or non-speaking frames be skipped entirely — [README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md); [paper](https://arxiv.org/html/2412.09262v2)
- EfficientSync claims 166 FPS (deformation-based, non-diffusion) — [arXiv 2608.18832](https://arxiv.org/pdf/2608.18832)

### Inferences
- For the existing pipeline (TBDub Student), fewer steps is exhausted (already 2). Remaining candidates, in order of expected yield from the published profile: (1) cut VAE decode/encode cost (lighter/tiny Wan-VAE decoder, chunked or parallel decode, compile) since it is ~62% of core time; (2) remove non-core overhead the published FPS excludes (model load kept warm, cached preprocessing, audio features, encode/mux); (3) parallelise 77-frame clips across GPUs if more than one is available; (4) torch.compile/TensorRT on the DiT gives at most a fraction of the remaining 31%. None of (1)-(4) is documented by the TBDub authors; they are inferences from the stage profile.
- Lip Forcing's 1.3B student is the only open diffusion V2V lip-sync with a published real-time figure on a single data-centre GPU, but it scored below TBDub and X-Dub in TBDub's human study (14B variant), so it trades quality for speed.
- MuseTalk is the only mature, permissively licensed option with large real-time headroom, at the cost of 256 px mouths that then need restoration.

### Gaps
- No published TensorRT numbers for MuseTalk, LatentSync or TBDub were found; no TAESD/tiny-VAE swap results for any lip-sync model; no DeepCache/LCM results for LatentSync. These are widely discussed techniques but I found no sourced measurements.
- No speed figures on RTX PRO 6000 Blackwell-class (96 GB) hardware for any model. H20 is weaker than H100-class cards, so absolute FPS should be higher there, by an unverified factor.
- Lip Forcing 1.3B quality versus TBDub Student has no independent comparison.

## 3. Known failure modes and fixes

### Takeaway
Masked-inpainting models (Wav2Lip, MuseTalk, LatentSync) fail mainly through mask artefacts, reference leakage, blur and identity loss around the mouth; mask-free DiT editors (OmniSync, X-Dub, TBDub) were built specifically to fix occlusion, profile and stylised-face failures and have far higher success rates on hard content, but they inherit video-diffusion problems (cost, clip stitching, dependence on input quality). Documentation of silence handling is thin everywhere.

### Cited Findings
- Hard-content success rate (human-verified) is the clearest robustness signal: on X-DubBench, mask-based models succeed 58-72% of the time (LatentSync 59.8%, MuseTalk 60.0%, Wav2Lip 63.0%) versus 96.4% for mask-free X-Dub — [X-Dub arXiv Table 2](https://arxiv.org/html/2512.25066). On AIGC-LipSync, LatentSync 75.0% (35.6% on stylised characters), MuseTalk 92.2% (67.8%), OmniSync 97.4% (87.8%) — [OmniSync arXiv Table 2](https://arxiv.org/html/2505.21448v2)
- Blurry teeth and lips: widely reported for LatentSync 1.5 (256 px); v1.6 trained at 512 px specifically to address it — [HF LatentSync-1.6](https://huggingface.co/ByteDance/LatentSync-1.6)
- Jitter/distortion: raising LatentSync guidance scale improves sync but "may cause distortion or jitter" — [README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)
- MuseTalk failure modes (vendor blog, July 2026): identity drift around the mouth (moustache, lip shape, lip colour not always preserved); frame-independent generation causing flicker; loss of fine detail from the 256 px crop; degradation on profiles, low light and multi-speaker footage — [sync.so](https://sync.so/blog/what-is-musetalk)
- Occlusion: most models assume an unobstructed mouth; KeySync uses a video segmentation model to exclude occluders from the inpainting mask — [KeySync arXiv](https://arxiv.org/html/2505.00497v1). X-Dub uses SAM 2 occluder segmentation in its data pipeline and notes that occlusion masks can add slight blur and occasional lip degradation — [X-Dub arXiv](https://arxiv.org/html/2512.25066). LatentSync's per-frame design allows simply skipping occluded frames — [LatentSync paper](https://arxiv.org/html/2412.09262v2)
- Leakage / muted mouths: KeySync frames "expression leakage" from the source video as a core problem for cross-audio dubbing — [KeySync arXiv](https://arxiv.org/html/2505.00497v1). VidDub identifies the same root cause: self-reconstruction training makes the source mouth a conflicting target when audio is replaced; masking the mouth reconstruction loss on unpaired audio adds +0.833 Sync-C — [VidDub arXiv](https://arxiv.org/abs/2611.03404)
- Identity and visual quality after dubbing: X-Dub scored only 2.83 identity / 2.88 visual MOS on production livestream content; TBDub's domain post-training lifted these to 3.78 / 3.78 — [TBDub arXiv Table 3](https://arxiv.org/html/2609.06144)
- Paste-back colour: TBDub applies colour-statistics correction before pasting the face region back — [TBDub README](https://github.com/TaoLiveAIGC/TBDub). InfiniteTalk reports colour shift with SDEdit and over long durations — [InfiniteTalk repo](https://github.com/MeiGen-AI/InfiniteTalk)
- Multiple faces: TBDub and the public X-Dub release are single-person only; InfiniteTalk ships dedicated multi-person weights — [TBDub README](https://github.com/TaoLiveAIGC/TBDub); [InfiniteTalk repo](https://github.com/MeiGen-AI/InfiniteTalk)
- Detection dropouts: TBDub interpolates face-detection gaps up to 0.4 s and errors on longer gaps — [TBDub README](https://github.com/TaoLiveAIGC/TBDub)
- Low-quality input: TBDub output is bounded by input resolution; severe compression, blur or tiny faces limit tooth/lip detail — [TBDub arXiv Sec. 7](https://arxiv.org/html/2609.06144)
- Stylised/non-human faces: mask-based baselines often fail outright — [X-Dub arXiv](https://arxiv.org/html/2512.25066)

### Inferences
- For turned heads, occlusion and beards, the evidence favours mask-free DiT editors (X-Dub/TBDub, OmniSync) over LatentSync/MuseTalk, because they see the whole unmasked face and do not rely on a landmark-defined mask; the pipeline's current renderer is already in the more robust family.
- Mouth movement during silence is best handled outside the model (voice-activity gating: pass original frames through where the target audio is silent, which LatentSync's authors explicitly note is easy in per-frame designs); for clip-based DiT editors this has to be done at clip or blend level.
- Guidance is a sync-versus-fidelity dial in every diffusion model here (LatentSync README; Lip Forcing's stated trade-off; InfiniteTalk audio CFG 3-5), so "exaggerated mouths" are typically an over-guidance symptom; distilled no-CFG students fix the strength at distillation time.

### Gaps
- No source specifically documenting a fix for mouth opening during silence, or systematic per-condition (profile angle, beard, fast speech) benchmarks across models.
- No sourced comparison of teeth temporal stability between LatentSync 1.6 and TBDub.
- Fast-speech robustness is not measured in any source read.

## 4. Face restoration / super-resolution after lip-sync

### Takeaway
The best-known restorers with good quality (CodeFormer and its video successor KEEP) are under the NTU S-Lab License 1.0 (non-commercial without permission); GFPGAN (Apache-2.0) and SeedVR2 (Apache-2.0, one-step video diffusion) are the commercially usable choices verified here. Per-frame image restorers are documented to flicker; video-aware methods (KEEP, SeedVR2 and 2025-2026 research successors) address that. With a 512 px mask-free renderer, the case for a restoration pass is weaker than with 256 px MuseTalk/LatentSync 1.5.

### Cited Findings
- CodeFormer: NTU S-Lab License 1.0; redistribution/use for non-commercial purposes; commercial use requires contacting the contributors; Replicate's hosted API states commercial use is not allowed — [official repo](https://github.com/sczhou/CodeFormer)
- KEEP (ECCV 2024, "Kalman-Inspired Feature Propagation for Video Face Super-Resolution"): builds on CodeFormer and recurrently propagates the latent state from previous frames for temporal stability; official repo is also NTU S-Lab License 1.0 (wrappers under MIT/Apache do not change the model licence) — [KEEP arXiv](https://arxiv.org/html/2408.05205v1); [Replicate readme quoting licence](https://replicate.com/zsxkib/keep/readme)
- Per-frame restorers are temporally inconsistent: CodeFormer "hallucinates unnatural and inconsistent face details" on video — [KEEP arXiv](https://arxiv.org/html/2408.05205v1)
- GFPGAN: Apache License 2.0 per the official TencentARC README (a downstream copy notes "except for the third-party components listed below", so the LICENSE exceptions should be read) — [official README](https://raw.githubusercontent.com/tencentarc/gfpgan/master/README.md)
- SeedVR2 (ByteDance Seed, arXiv 2506.05301): one-step diffusion-transformer video restoration at arbitrary resolution via adversarial post-training; Apache-2.0 for code and weights (3B and 7B models); claims over 4x faster than prior multi-step diffusion video restorers; model card warns it is not robust to heavy degradation or very large motion and can over-sharpen lightly degraded inputs — [SeedVR repo](https://github.com/ByteDance-Seed/SeedVR); [HF SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B); [arXiv](https://arxiv.org/abs/2506.05301)
- RestoreFormer++: official repo exists and borrows code from GFPGAN; licence text not confirmed — [official repo](https://github.com/wzhouxiff/RestoreFormerPlusPlus)
- Newer video face restoration research (2025-2026): DicFace (Dirichlet-constrained codebook, temporally coherent), "Efficient Video Face Enhancement with Enhanced Spatial-Temporal Consistency", and TIGER (June 2026, identity/geometry/generative priors; compared against SeedVR2 and KEEP). Licences and code availability not checked — [DicFace arXiv](https://arxiv.org/pdf/2506.13355); [arXiv 2411.16468](https://arxiv.org/pdf/2411.16468); [TIGER arXiv](https://arxiv.org/pdf/2606.24336)
- MuseTalk's 256 px output is said to need a restorer such as GFPGAN for HD/4K, adding processing time — [sync.so](https://sync.so/blog/what-is-musetalk)
- TBDub's authors suggest a separate super-resolution stage only for very low-resolution inputs — [TBDub arXiv Sec. 7](https://arxiv.org/html/2609.06144)
- Dependency licence flag: InsightFace's pretrained models (e.g. buffalo_l, antelopev2; SCRFD detectors trained on its data) are for non-commercial research only and require a separate commercial licence, even though the Python library code is MIT. This affects LatentSync's alignment and many restoration/face-swap pipelines — [InsightFace README](https://raw.githubusercontent.com/deepinsight/insightface/HEAD/README.md)

### Inferences
- If the pipeline's post-pass is CodeFormer (or KEEP), it is a commercial-licence liability; GFPGAN is the drop-in permissive image restorer and SeedVR2 the permissive video-consistent one, but SeedVR2 is a multi-billion-parameter DiT and would add material time to a pipeline whose problem is already speed.
- A restoration pass after a 512 px renderer risks trading identity (MOS identity is where TBDub leads) for sharpness and introducing flicker if it is per-frame; whether it is still needed should be decided by watching output with and without it.

### Gaps
- GPEN licence, RestoreFormer++ licence, and speed (fps) and VRAM for CodeFormer, GFPGAN, KEEP and SeedVR2 were not verified from primary sources this session. Recalled, unverified: GPEN's repo carries a non-commercial-style licence; GFPGAN/CodeFormer run tens of fps per 512 px face on modern GPUs; both commonly use RetinaFace/facexlib detection and a face-parsing model whose licences also need checking.
- No source measuring restoration applied specifically after lip-sync (effect on sync scores, identity, teeth flicker).

## 5. Evaluation: automatic metrics and their correlation with human judgement

### Takeaway
SyncNet-based LSE-C/LSE-D remain the default sync metrics but are documented to correlate weakly, even negatively, with human ratings, and they reward models trained against SyncNet. The TBDub study is a clean example: LatentSync wins every objective metric and comes last in human MOS. Human study or success-rate labelling on cross-audio (not self-reconstruction) tests is what the 2025-2026 papers actually rely on.

### Cited Findings
- Definitions: LSE-D is the average distance between lip and audio embeddings from SyncNet; LSE-C is the average confidence — [Wav2Lip paper](https://arxiv.org/pdf/2008.10010)
- THEval (Nov 2025) reports correlation with human evaluation of -0.148 for LSE-C and -0.255 for LSE-D versus 0.870 for its own composite, and says SyncNet "is not stable" and is influenced by mouth cropping, image quality and brightness — [THEval arXiv](https://arxiv.org/pdf/2511.04520)
- VoiceCraft-Dub (ICCV 2025) found human sync ratings mostly above 4 even at poor LSE-D values of 7-10, with a correlation coefficient of 0.36, concluding LSE-D is a reference metric only — [VoiceCraft-Dub supplemental](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Sung-Bin_VoiceCraft-Dub_Automated_Video_ICCV_2025_supplemental.pdf)
- TBDub: LatentSync has the best LSE-C (7.76), LSE-D (7.00), FID (3.70) and CSIM (0.97) in the objective table yet the lowest MOS on all three axes (1.91 / 2.23 / 1.87); the authors state SyncNet metrics have "limited, domain-dependent correlation with human perception" and that full-reference metrics only apply in self-driven settings — [TBDub arXiv Tables 2-3, Sec. 7](https://arxiv.org/html/2609.06144)
- Models can exceed ground truth on SyncNet: ground-truth LSE-C is 6.28 in TBDub's set while LatentSync scores 7.76 and TBDub Student 7.16 — [TBDub arXiv Table 2](https://arxiv.org/html/2609.06144)
- LatentSync ships its own "stable SyncNet" (94% accuracy on VoxCeleb2/HDTF) plus `eval_sync_conf.sh`; test videos must go through LatentSync's preprocessing for the score to be valid — [LatentSync README](https://raw.githubusercontent.com/bytedance/LatentSync/main/README.md)
- Standard metric set in 2025-2026 papers: FID/FVD (realism), CSIM (ArcFace-style identity similarity), LMD (landmark distance), LPIPS/PSNR/SSIM (self-reconstruction only), no-reference IQA (NIQE, BRISQUE, HyperIQA), plus human-verified generation success rate on hard benchmarks — [X-Dub arXiv](https://arxiv.org/html/2512.25066); [OmniSync arXiv](https://arxiv.org/html/2505.21448v2)
- VidDub evaluates cross-audio sync and visual-speech recognition (lip-reading intelligibility of the output) rather than only self-driven reconstruction, and plans to release VidDub-Bench and unified evaluation code — [VidDub arXiv](https://arxiv.org/abs/2611.03404)
- Benchmarks for hard content: X-DubBench (440 pairs), AIGC-LipSync (615 generated videos) — [X-Dub arXiv](https://arxiv.org/html/2512.25066); [OmniSync arXiv](https://arxiv.org/html/2505.21448v2)

### Inferences
- SyncNet scores are usable as a regression alarm within one model and one preprocessing path, not for ranking different models; a model trained with a SyncNet loss (LatentSync, Lip Forcing's SyncNet reward) is advantaged on that metric.
- Self-reconstruction metrics (PSNR, FID against the source, CSIM) reward leaving the mouth unchanged, so a model that leaks the original mouth can score best; cross-audio tests plus human viewing are required.
- This matches the practice of judging motion by watching the video rather than by scale-free sync metrics.

### Gaps
- "LipScore" and VBench-style lip-sync dimensions: no source found describing them or their human correlation.
- AV-offset and landmark mouth-aperture measures: used in practice, but I found no source quantifying their correlation with human ratings.
- THEval's exact methodology for the 0.870 figure was not read in full.

## 6. Beyond the mouth: whole-face / whole-performance re-animation for dubbing

### Takeaway
The only open, permissively licensed model verified here that deliberately re-animates more than the mouth of an existing video is InfiniteTalk (sparse-frame dubbing: head, body and expression follow the new audio while keyframes anchor identity and camera). It regenerates the frames rather than editing them, with documented camera-fidelity, colour-shift and identity caveats, so it is not yet a reliable drop-in for faithful translation of real footage.

### Cited Findings
- InfiniteTalk introduces "sparse-frame video dubbing": preserve selected reference keyframes to keep identity, iconic gestures and camera trajectory, and generate everything else (lips, head, body, expression) from audio; streaming generator for unlimited length — [arXiv 2508.14033](https://arxiv.org/abs/2508.14033v1)
- Caveats from the authors: output mimics the original camera movement "though not identically"; SDEdit improves camera accuracy but causes colour shift and suits short clips; acceleration LoRAs reduce identity preservation; long-video camera control still planned — [InfiniteTalk repo](https://github.com/MeiGen-AI/InfiniteTalk)
- Mask-free editors keep everything outside the mouth from the source by design (X-Dub/TBDub preserve appearance, motion, background, occluders and lighting), i.e. they do not adapt expression or head motion to the new speech — [TBDub README](https://github.com/TaoLiveAIGC/TBDub); [X-Dub arXiv](https://arxiv.org/html/2512.25066)
- Lightricks' Dub-It IC-LoRA on LTX regenerates speech and lips jointly (audio-video model) — [LTX blog](https://ltx.io/blog/open-source-lip-sync-models)
- Wan-S2V and similar 14B generators are image/prompt-driven "cinematic" generators and were reported as weaker on long-term consistency than MultiTalk in one practitioner test — [Wan-S2V arXiv](https://arxiv.org/html/2508.18621v1); [Civitai article](https://civitai.com/articles/18873)

### Inferences
- For translation of real footage where the original performance should be kept, mouth-region editing (TBDub class) remains the reliable approach; whole-performance regeneration (InfiniteTalk class) is better suited to cases where the source motion clashes with the new language's timing, at the cost of fidelity to the real recording and much higher compute (40 steps of a Wan 14B-class model, or 4-8 with LoRAs).
- No open model was found that edits a real video's expression/head pose to match new prosody while provably preserving the rest of the original pixels.

### Gaps
- LivePortrait video retargeting, Wan-Animate, FacEDiT (arXiv 2512.14056, facial motion infilling), and SyncAnyone were not examined; their suitability for dubbing is unverified.
- No independent reliability study (success rate on real talking-head footage) of InfiniteTalk V2V was found, and no speed numbers for it.
