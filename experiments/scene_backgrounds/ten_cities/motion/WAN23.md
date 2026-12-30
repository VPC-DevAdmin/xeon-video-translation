# Budapest Wan 23 brighter window variation

The five-second test covers seconds 4 through 9 of the same Budapest shot.
Parth stays at 100%. Use 22Mix as the previous treatment and 22Control as
the reference with fixed windows. Keep the 19A focus, 21Mix traffic, base
plate, camera, grain, tram and original English audio.

In 22Mix the effective change depended on the brightness of each small window
relative to its surround. Wan 23 normalizes each selected light profile once
in registered space and staggers 17 changes. Fourteen lights dip and return,
three brighten with a ceiling set by the red, green or blue channel nearest
clipping. Use a common scalar for all three channels. Apply this pass once in
place of 22Mix at the same point after the highlight grade. Keep the broad
21Mix facade adjustment disabled.

| Trial | Maximum core attenuation | Minimum retained level |
| --- | ---: | ---: |
| 23A | 26.5% | 73.5% |
| 23B | 39.5% | 60.5% |

The trials use identical opening masks and clocks. The percentages refer to
graded RGB values at the strongest window before the shared finish. Most
pixels change less. Light levels are hand-directed for this five-second cut.
Extend the schedule before using it for a longer take.

## Run

Stage motion_near.py, wan23_scene.py and render_wan23.sh beside the archived
22Mix job in new directories cities-motion-NearTram-B-wan23A and
cities-motion-NearTram-B-wan23B. Run `bash render_wan23.sh GPU_INDEX` in
each. Local checks run with `python -m unittest check_wan18 check_wan20 check_wan21 check_wan22 check_wan23`
in the motion environment.

Copy each worker's Budapest.mp4, Budapest.scene.json, worker.sha256, pipeline.json,
CSVs, sources and log to the corresponding A or B folder in wan-b-23. Run
review_wan23.py and palace_wan23.py from wan-b-23 alongside wan-b-22. The
viewer uses the 22Mix master in the adjacent folder.

## Review

View the wide shots first, then the synchronized stacked crop. The metric
arrays in results.json are ordered 22Mix, 23A, 23B. Each uses 22Control
at the identical timestamp. Regional brightness uses 8-bit Rec. 709 luma
and color drift uses the relative change in the mean red-to-blue ratio.
The window summary uses the same 17 fixed nine-pixel-square samples for
all three clips, so six of those sites are outside the 22Mix selection.

The small-view measurement downsamples the 720 × 192 palace crop to
270 × 72, equivalent to viewing the whole frame at 720 pixels wide. It
counts pixels separated by at least 10 grayscale levels from the steady
control and takes the median over 120 frames. This estimates how much of
the treatment survives scaling. It cannot establish perceived realism.
