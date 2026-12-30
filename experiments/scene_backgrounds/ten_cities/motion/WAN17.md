# Budapest Wan 17 photographic comparison

All branches retain the 16A hillside, the existing Wan 03 tram and the 13Mix river plate. Parth comes from the recorded English source at scale 1.0. The three AI edits are evaluation inputs only. The two comparison controls are 16Mix for continuity and 16A for attribution.

## Run

Use a separate directory for each suffix A, B, C, D, E, F and Mix on the scene worker. Name each directory `cities-motion-NearTram-B-wan17<suffix>` next to the existing 16A assets. Stage motion_near.py, wan17_study.py and render_wan17.sh in each directory. Run `bash render_wan17.sh DEVICE` inside it. The 375 samples include temporal history and produce 360 frames at 24 fps. The video is a review intermediate without muxed dialogue. No new model inference or image generation is required.

## Review

Run review_wan17.py from artifacts/review/ten-cities-01/motion/near-tram/wan-b-17 with OpenCV and NumPy. Each suffix directory should contain the worker manifest, pipeline.json, window.csv, axles.csv and face.csv. Supply each original Budapest.mp4 or the lossless three-frame H.264 samples in proof/17<suffix>.mp4. Provide the matching proof/16A.mp4 or the original wan-b-16/A/Budapest.mp4. Use the existing 16 photo-study alongside this directory.

For smaller transfers, extract frames on the worker with the command below. Replace the destination with the study name for each case. Preserve the BT.709 tag and the identical local decoder. Worker-side RGB previews may round differently.

```sh
ffmpeg -i Budapest.mp4 -vf 'select=eq(n\,36)+eq(n\,192)+eq(n\,300)' -vsync 0 -frames:v 3 -c:v libx264 -preset ultrafast -qp 0 -colorspace bt709 -movflags frag_keyframe+empty_moov proof-sample.mp4
```

The review checks the parent assets, render settings, per-stage order, tram traces and the internal tracked light holdouts. It requires an exact 16A pixel match and recalculates the reference register. It writes a local study/index.html, data.js, PNGs and CSVs. The stored findings describe this run. Reassess them when changing the treatment. Frame medians omit occluded patches as in the original survey. The separate sleeve scan measures the final composite, including optics, material contrast and wrap. No still comparison can certify motion.
