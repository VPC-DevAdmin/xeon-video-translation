# Budapest 26B Hungarian full take

This experiment uses the entire original Parth take and the Budapest blind selection #3 (26B). The presenter scale is 1.0. The Hungarian dub retains the original reference to Intel Vision in Las Vegas. The Budapest setting is a composite. The Hungarian voice is synthesized from the English source.

## Timing and image

- Track all 2,923 native frames with 10 repeated frames of context at each end for restoration only. Match the 1,218 frames on the project's 25 Hz analysis clock to the recorded source.
- Synthesize eight timed utterances with the Hungarian XTTS model. The fourth field in each row of `lines.json` guides pronunciation. The third field is the written caption. Use five consecutive TBDub edits with up to a second of neighboring speech on each side.
- Start with the approved 375-frame clean plate. Overlap successive sections for 36 frames starting at frames 335, 664 and 1003. Distant events can recur. Apply the tram, wire and dynamic spill after extending the clean plate so the tram passes once. Use a fixed pre-tram colour sample for the broad ambient lighting calculation.
- Continue the shared camera and 26B background grain for the whole shot. Warm temporal filters for 20 frames before each interior render range. Join lossless RGB segments before the single 24 fps Rec.709 encode.
- Mix only Hungarian speech, the existing tram effect and a quiet ambience bed with bird departures disabled. Include selectable Hungarian captions.

## Replay

The scripts depend on the existing XE7740 scene tree and model volumes. Run them in an isolated `/data/scene-dec10/scenes/budapest-hu26b` workspace. Use a fresh workspace for changed inputs because the restoration, patch and lossless render steps reuse completed intermediates. The original English trials remain read-only.

1. Run `bash setup.sh` and `bash build.sh` to prepare the scene and full-length restoration. The inherited 15-second configuration flag selects the V21 treatment. The frame count comes from `crop.py`.
2. Run `bash run.sh 1 modelcheck.py`, `bash run.sh 2 badge_full.py` and `bash run.sh 1 plate.py`. Run `bash revise.sh` to reproduce the chosen speech takes, align them, transcribe the result and export patches. Check `revised/check.log` against the script.
3. Run `bash deliver.sh` after checking GPU availability. It uses devices 0, 1, 2, 5 and 6.
4. Copy `silent.mp4`, `silent.sha256`, `revised/hungarian.wav` and the five revised quality JSON files to the local review folder beside the existing wan-b-05 folder. From inside the review folder run `sound.py`, then `ffmpeg -i soundtrack.wav -c:a aac -b:a 224k Hungarian.m4a`, then `finish.sh` with Bash and `verify.py` with Python. The Python scripts use NumPy, SciPy, SoundFile and OpenCV.
