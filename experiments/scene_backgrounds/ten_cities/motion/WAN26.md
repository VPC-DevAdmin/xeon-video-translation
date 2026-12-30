# Budapest Wan 26 grain study

## Selected treatment

Use **Wan 26B** (blind clip #3) for the next Budapest render. Keep Parth
at 100% and use the 25Mix scene with an additional 1.0 level of background
luma grain. The selected preview is `Budapest-26B-English-7-12s.mp4`
in the wan-b-26 review folder. The existing 15-second master remains 25Mix.

Render a zero-increment 25Mix control and four background treatments on
the same original English frames. The only change is additional independent
achromatic noise in the existing sensor stage. A, B, C and D use standard
deviations of 0.6, 1.0, 1.4 and 1.8 full-range 8-bit levels. All four
share the same new unit-noise sequence. The preexisting noise remains
unchanged. The background weight uses the speaker alpha projected through
the same lens and camera grid. Full coverage protects Parth completely.
Partial coverage fades the added noise through the matte.

The workers consume the entire source history. Source frames 175 through
299 relative to the take are delivered through the 25-to-24 fps converter
and common x264 settings. Each output has 120 frames covering [7, 12).
The reference is a fresh 25Mix encode with these same cut points.

## Running the study

Stage motion_near.py, wan26_scene.py and render_wan26.sh in fresh sibling
directories cities-motion-NearTram-B-wan26{Control,A,B,C,D} on the existing
worker next to cities-motion-NearTram-B-wan25MixFull. Run the shell script
with the GPU index in each. Keep earlier input directories in place.

Copy the job media, CSVs, pipeline.json, worker.sha256, Budapest.scene.json
and logs into matching subfolders under wan-b-26. From there, run
review_wan26.py in the motion Python environment. Keep wan-b-25, MixFull,
the English 15-second master and its grain-check/CLIP.npz tracking data
beside the study. The script preserves a local randomized key across reruns.
Each numbered clip is a stream copy with the same English audio excerpt.

Review the numbered clips in index.html before consulting key.json or the
separately authored results.html. The 200% movie has simultaneous crops from
each clip. PNG stills use nearest-neighbor replication of decoded RGB
samples without video recompression. Display each sheet at native pixels
for exact 2x viewing. The viewer can also fit it to a smaller screen.

Run python -m unittest check_wan26 from the motion directory. The optional
Playwright smoke test check_wan26_viewer.cjs runs from the review folder.

## Measurement

blind-metrics.json lists the median temporal standard deviation of the
finest diagonal detail in decoded limited-range luma, using consecutive
frame differences divided by sqrt(2). Tracked forehead patches follow the
same coordinates in every clip. This is a diagnostic of fine texture and
encoding, not an absolute sensor-noise measurement. It can include
residual movement and is distinct from the pre-encode grain setting.
