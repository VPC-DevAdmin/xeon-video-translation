# Budapest 60 • speaker integration guide

Use the same background for every speaker and language. The camera looks from Pest toward the Chain Bridge and Buda Castle at dusk. The presenter stands on the camera side of the iron railing. The tram runs behind both. There is no ferry, presenter, speech or language-specific treatment in the production plate.

[Watch the finished background](../artifacts/scenes/budapest-60/Budapest-60s.mp4) · [Review the crossing](../artifacts/scenes/budapest-60/Tram-crossing.mp4) · [Integration scripts](../experiments/scene_backgrounds/ten_cities/motion/budapest60/)

## Production contract

Unpack the production ZIP at the repository root if the files are absent. Use [plate.mp4](../artifacts/scenes/budapest-60/plate.mp4) inside `artifacts/scenes/budapest-60/`. Keep the six inputs and SHA256SUMS together. The entry point checks their hashes against the release manifest before it touches a recording. The preview and the 10-second excerpt are optional review files.

| File | Role |
| --- | --- |
| plate.mp4 | Locked camera, silent H.264 4:4:4, 1920 × 1080, Rec.709 SDR, 25 fps, exactly 1,500 frames. Focus and environmental motion are baked. |
| scene.json | Full-size placement, source relighting and shared camera response. No second background defocus. |
| crossing.json | Zero-based timeline. Frame 310 at 12.400 s is the first visible part of the cab. Frame 479 at 19.160 s is the first clear frame. |
| tram-light.csv | One row per frame with image-left and image-right window illumination and sky obstruction. Values include temporal smoothing. Do not apply another time shift. |
| rail.npy | Native 8-bit iron coverage in locked plate coordinates. Used only to receive subtle occlusion from a new silhouette. |
| ambience.wav | Independent 60-second, 48 kHz, 24-bit stereo ambience with the approach and departure timed to the crossing. No dialogue. |

The viewing copy has the final shared lens, grain and camera movement plus sound. Placing somebody over that copy doubles those treatments and makes the light and rail masks drift. Keep frame 0 at program time zero. Leave the plate uncut and unlooped. For a different duration or cue, version a new scene instead of sliding the layers separately.

## Record a compatible take

1. Lock the camera on a tripod at eye height, level, with stabilization, portrait blur, beauty processing, auto white balance and auto exposure disabled. Start around a 35–45 mm full-frame equivalent and adjust distance to the framing marks. Keep both eyes and gesturing hands in focus.
2. Prefer native 1080p50, 1/100 s shutter. Native 25 fps at 1/50 s is supported. Use a daylight-balanced, large soft key a little above the lens and slightly to camera left. Start at 5,000–5,600 K with broad neutral fill. Aim for the shadow cheek within about half a stop of the key cheek. Avoid hard coloured backlights, bright overhead sheen and strong hand shadows. The moving tram light is added later.
3. Record a grey card at the face plane before the take. Set neutral white balance and place an 18% grey card near 40–45 IRE on a Rec.709 monitor. Retain texture on dark clothing and highlight detail on skin. Match the source to the card once for the whole shot. Never force different complexions to the same RGB value.
4. Use a plain, matte backdrop with good contrast against hair and clothing. Separate the speaker from it by roughly 2 m. Check motion blur on open fingers, hair and glasses. Avoid blue or green reflected colour. Record close-mic speech with no music, room crowd or pre-mixed street bed.
5. At 1920 × 1080 put the centre of the face near x=960, crown at y=80–105 and eyes at y=235–265. Aim for shoulders 540–640 px wide and elbows inside x=440–1480. The entire silhouette over the take must fit one 1080-pixel-wide crop for the surface model. Keep hands inside this area. The centre post should disappear behind the torso. Check a wide gesture before recording.
6. Record handles, then supply a zero-origin, constant-rate, 60.000 s SDR Rec.709 MP4 with synced clean speech. Keep at least 0.4 s of natural stillness at either end for the fade. A sustained glance at the passing tram is unnecessary. Allow natural movement without changing the framing. Set speech near −18 LUFS with headroom for the ambience.

## Run from the repo root

Use the project Python environment with FFmpeg/ffprobe, PyTorch, NumPy, OpenCV, Pillow, ONNX Runtime, BEN3 and the local DAViD normal model. No Wan job or new scene generation is needed. Keep at least 10 GB free for analysis and the output. The defaults use CPU. Set DEVICE and PROVIDER independently for backends installed on the chosen host.

```bash
tool=experiments/scene_backgrounds/ten_cities/motion/budapest60
export BEN3=/absolute/path/to/ben3-checkpoint
export DAVID=/absolute/path/to/david-normals.onnx
export DEVICE=cpu
export PROVIDER=CPUExecutionProvider
PYTHONPATH=shared python "$tool/place.py" --root artifacts/scenes --check
bash "$tool/integrate.sh" /absolute/path/to/take.mp4 ./budapest-take-001
```

Use a **new** output directory. The script creates silent `picture.mp4`, an audit file `picture.scene.json` and `final.mp4` with dialogue and one copy of the ambience. The check command verifies the assets and exercises the finish on an empty matte. It does not evaluate a speaker.

Source preparation is cached under `artifacts/scenes/sources/<source SHA-256>/`. Keep the original file byte-identical to reuse its analysis. A new recording gets its own analysis. If the camera or speaker misses the marks, correct the recording once before analysis or reshoot. Leave the environment, cue sheet and masks alone.

### What happens automatically

1. Sample the original onto the 25 Hz output grid. Generate a native-resolution FFV1 grey BEN3 alpha and a single stable DAViD crop for normals. Above 25 fps only, recover fine detail from five neighbouring source frames. Native 25 fps uses an isolated temporary profile with both recovery gains disabled. No synthetic pores or facial reconstruction.
2. Stabilize fractional alpha, decontaminate spill and retain fine hair. The additional feather uses a 0.8 px Gaussian blended at 44% on the body and up to 76% at the crown. Inspect an approximately 3–5 px transition at clean 1080p silhouette edges. Do not erode hair or feather the entire RGB frame.
3. Apply the source profile in linear light. Base exposure is −0.115 EV, with normal-dependent key and overhead terms, sky fill, material response and sampled environmental colour. Keep the original face, teeth and wardrobe. The shared renderer adds bounded edge colour from the adjacent scene.
4. At each absolute frame, use window energy on the appropriate outer edge and reduce the exposed sky fill as the tram blocks it. Full obstruction reduces the outer-edge fill by up to 5.5%. The prefiltered signals ramp in and out. The front of the face should stay stable. Use the tracked silhouette to shade only the receiving iron and ledge. The baked tram already affects the rail.
5. Composite premultiplied RGB at 1:1. Apply the shared contrast, highlight spread, lens warp, drift and push once. Add one sensor finish with 26B's extra one-code-value luma noise restricted to the background through the transformed matte. Apply the eight-frame fades to the entire picture and 0.32-second fades to the mix. No separate opacity animation on the person.
6. Mix once at unity with the ambience, peak-limit the mix and copy the encoded picture into the final MP4. The approach is audible before the cab enters. For a hard cut, use the lower-level command without `--fade` and omit the audio fades too.

### Translated speech

The wrapper expects a synchronized source take with audio. For translated mouth edits, use the same original source for matte, geometry and detail. Pass the translation pipeline's ordered native-grid NPZ edit files to the lower-level command. They must cover frames [0, 1500) exactly once. The renderer applies them before lighting. Mux the aligned dubbed speech in place of the source audio using the mix in [integrate.sh](../experiments/scene_backgrounds/ten_cities/motion/budapest60/integrate.sh). No second matte or relight on the dubbed result.

```bash
PYTHONPATH=shared python "$tool/place.py" --root artifacts/scenes \
  --source /absolute/path/to/take.mp4 --ben3 "$BEN3" --david "$DAVID" \
  --device "$DEVICE" --provider "$PROVIDER" --fade \
  --edit /absolute/path/to/first.npz --edit /absolute/path/to/second.npz \
  --out ./translated-picture.mp4
```

## Release checks for each recording

| Time | Inspect at normal speed, then at 200% |
| --- | --- |
| 4 s and 10 s | No exposed centre finial beside the face. No hard halo against the hillside. Check for screen colour on skin, pinholes between fingers, and preserved collar and hair texture. |
| 12.36–12.48 s | The bumper reaches the left edge at 12.400 s. Light begins gently. No white flash on the face. |
| 14–17 s | Railing stays in front of the vehicle and behind the speaker. Warm spill travels left to right. No whole-face colour pulse, rail through clothing or repeated matte outline. |
| 19–20 s | Check the tail, return of sky fill and decay of the sound. No residual light on the speaker. |
| 30, 45 and 59 s | River and traffic continue. No drift between subject and plate or exposure pumping. Speech and mouth stay synchronized. End fade affects the entire frame. |

Compare a neutral shirt or grey patch to the muted ironwork. Inspect both at normal size first. For a new complexion, preserve the recorded colour differences. If a source fails, check the card, capture light, placement, cadence, matte and speech timing in that order. Do not paint fixes into Budapest. This preset still requires a human release check on each new speaker.

## Provenance and delivery

The scene extends the approved 26B look with continuous river, traffic and architecture animation. The complete crossing uses a Wan 2.2 generated front cab, a retimed and mirrored section of passenger footage and the approved articulated section and departure. The rail, wire, lights and moving glass are composited in plate coordinates. Window and passenger details can repeat in a frame-by-frame inspection. The existing 15-second interview was not repeated to fill the minute.

The production ZIP contains the frozen inputs, their checksums, this guide and the integration scripts. Use it with the repository's `shared/scene_render` code. The other scripts in the experiment directory record the build process and rely on historical XE7740 trial assets. They are not part of normal speaker integration.
