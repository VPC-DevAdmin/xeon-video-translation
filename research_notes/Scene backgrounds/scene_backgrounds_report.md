# Scene backgrounds: placing a real speaker in a chosen moving scene

Date: 10 December 2026. Web research only; nothing was downloaded or run. Licence lines were read from repo
LICENSE files and model cards through a summarising fetch tool, so re-open the LICENSE files before legal sign-off.
All quality numbers are the authors' own. No independent evaluation was found for any model listed.

## Headline

No open, commercially clean model does the whole job (keeps the speaker's own pixels, takes a background video,
and relights the speaker to match). The route that works with clean licences today is: cut the speaker out, composite
over a pre-rendered scene loop, and match colour, edges, grain and focus with classical compositing. Light
*direction* is the open problem; the first version should solve it by scene design, with a model-based lighting
guide as an experiment.

## Route comparison

| | A. Cut out, composite, grade | B. Generate scene around speaker | C. Regenerate speaker in scene |
|---|---|---|---|
| Speaker's face pixels | Kept exactly | Kept (composited back) | Regenerated |
| Lip-sync | Untouched | Untouched | Lost; must be redone at 16 fps source |
| Fixed scene menu | Yes | No, scene generated per clip | Yes |
| Resolution / fps | Native 1080p / 25 | 720p, 81-frame chunks, seams | 720p, 77-frame chunks, seams |
| Time for a 30–60 s clip | Minutes (estimate, unmeasured) | 6–12 chained segments; tens of minutes or more | Same or worse |
| Clean model | SAM 2.1 + BEN3 | Wan2.1-VACE-14B (Apache-2.0) | Wan2.2-Animate-14B (Apache-2.0) |
| Main risk | Light direction mismatch; hair shimmer | No relighting of speaker; colour drift at seams | Identity drift (owner rejected this in trailer work) |

Recommendation: A.

## Cut-out (matting)

No temporally consistent *video* matting model is commercially usable: MatAnyone / MatAnyone 2 (NTU S-Lab,
non-commercial), VideoMaMa (CC BY-NC + Stability Community), GVM (academic only), RobustVideoMatting (GPL-3.0,
weights unstated, research-agreement training sets), BRIA RMBG (CC BY-NC weights).

Clean options, ranked:
1. **BEN3** (Prama, MIT; proprietary ~38k-image training set) for per-frame alpha, gated and tracked by
   **SAM 2.1** (Meta, Apache-2.0 code and checkpoints). Risks: BEN3 embeds DINOv3 weights under Meta's DINOv3
   licence (not read); per-frame, so hair can shimmer and needs our own temporal smoothing; 1024 px inference; vendor
   keeps its best hair model for the paid product; weeks old.
2. **Sapiens2 matting-1B** (Meta, May 2026): human-specific soft alpha. Custom licence that bans "biometric
   processing"; needs a legal read; training data unstated.
3. **BackgroundMattingV2** (MIT, says commercial use permitted) with a clean plate. Training-set terms not verified;
   needs an empty shot of the background; unmaintained.

BiRefNet (MIT code and weights) is the pragmatic choice only if the training-data rule is relaxed: its maintainer
says DIS5K has a strict licence.

## Relighting and blending

Every diffusion relighter regenerates the foreground through a VAE at 480–720p in 25–57-frame passes.
- Takes a background **video** and is commercially tagged: **UniLumos** (Alibaba DAMO, Wan2.1-1.3B base). Weights
  tagged Apache-2.0 on a gated card; the official code repo has **no LICENSE file**; an Apache-2.0 re-implementation
  exists in a ComfyUI wrapper. 480x832, 49 frames, 12 fps. Face is regenerated.
- Licence-clean but text- or HDRI-conditioned only: Lumen, Relit-LiVE, Cosmos DiffusionRenderer, Light-A-Video,
  TC-Light, IC-Light v1 (background *image* only; its bundled BRIA matting is non-commercial).
- Fail: IC-Light v2 (non-commercial), RelightVid (CC BY-NC-SA), NVIDIA DiffusionRenderer SVD and UniRelight
  (non-commercial), GenCompositor (academic), Harmonizer (CC BY-NC-SA), HarmoVid and Relightful Harmonization (no
  release), SwitchLight (proprietary product).
- Pixel-preserving: PCT-Net colour harmoniser (MPL-2.0; trained on iHarmony4, provenance risk; unmaintained) and
  classical compositing.

Classical steps that matter: work in linear light; Lab mean/variance colour transfer from the scene near the
subject, smoothed over time; light wrap; edge defringe and 1–2 px feather; denoise then re-grain both layers alike;
match sharpness and depth of field; match black level and haze; apply the scene's camera sway to the speaker.

Untested idea for light direction without touching face detail: run a relighter at low resolution, take the
low-pass ratio relit/original, and apply it as a gain map to the original 1080p pixels.

## Scene generation

- Wan 2.2 T2V/I2V-A14B (Apache-2.0) is already on the box: 720p, 16 fps, 5 s, about 80 GB on one GPU.
- Loop closure: use the same still as first and last frame (the trailer worker's `end` field already does
  first/last-frame conditioning with Wan2.2 I2V). Community reports say about 3 s loops work best.
- To 1080p/25 fps: SeedVR2 (Apache-2.0) or FlashVSR v1.1 (Apache-2.0; a FlashVSR variant is already used by the
  project's face-restore service) and Practical-RIFE (MIT).
- Fail or conditional: all Tencent Hunyuan models (licence excludes EU, UK, South Korea); LTX-2.x (paid licence
  above USD 10M group revenue); CogVideoX-5B (registration, visit cap).

## Scene design rules (so a chest-up speaker fits)

- Locked camera, eye-height, medium lens look; say "static shot filmed from a tripod, fixed camera, no zoom".
- Background slightly out of focus; nothing sharp at the speaker's distance.
- Soft, broad light with no hard sun from one side (overcast street, dusk, studio, window-lit interior), so a
  speaker lit softly from the front agrees with it. Offer each scene mirrored and pick the side that matches the
  measured key side of the speaker's face.
- Motion in the background only (people, traffic, leaves, screens), away from where the head and shoulders sit.
- No ground contact needed: chest-up framing shows no feet.
- First version: 4–6 scenes, each a seamless loop of 3–5 s, or a longer non-looping clip.

## Where it goes in the pipeline

After lip-sync and before the final mux. The renderer changes only mouth and jaw inside the source frame, so the
matte can be computed from the source video in parallel with speech synthesis and reused on the lip-synced frames.
Room sound from the source should be replaced by the scene's own ambience, since the conference noise no longer
matches the picture.

## Proof of concept (needs approval before any download or box work)

Clip: `artifacts/inputs/Parth-speaking.mp4` and its Gujarati render.
1. Download SAM 2.1 (hiera-large, about 0.9 GB, Meta, Apache-2.0) and BEN3 (PramaLLC/BEN3 on Hugging Face, MIT;
   size not stated on the card). Run in a throwaway container on a free GPU.
2. Generate two scene loops with the Wan 2.2 already on the box (about 35 minutes each on one 80 GB GPU; needs a
   GPU the trailer work is not using).
3. Composite with classical matching only (colour, wrap, grain, defocus). Deliver: matte-only view, plain paste,
   and graded composite, side by side.
4. Owner watches for: hair edge shimmer, light direction, colour and sharpness match, whether it reads as filmed
   there.
5. Only if light direction is the remaining complaint: try the gain-map lighting guide (UniLumos through the
   Apache-2.0 wrapper, after reading its gated card), as a separate approved step.

## Not verified

- DINOv3, Sapiens2 and SAM 3 licence texts; DIS5K and VideoMatte240K terms.
- UniLumos model-card body and licence file (gated); Panda-70M terms behind its training data.
- BEN3 checkpoint size, release date and any independent hair-edge comparison.
- Speed and memory of matting and compositing on this box (nothing was run).
- Whether Wan 2.2 holds a locked camera and a clean loop for each scene; depends on prompt and seed.
- Any claim of realism: only a person watching can judge it.
