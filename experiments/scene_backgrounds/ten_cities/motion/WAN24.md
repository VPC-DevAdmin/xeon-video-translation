# Budapest Wan 24 architectural lighting

Compare four 5-second tests to the approved 23A cut at 4–9 s. Keep original
English Parth at 100%, the 19A focus, the 21Mix quay and 20Mix bridge traffic,
the 23A exposure curves and the shared camera, grain and grade.

| Trial | Change from 23A |
| --- | --- |
| 24A | Vary warmth across selected existing lit openings with a zero-luma color shift. |
| 24B | Vary resting intensity across those same openings. Give a few dimmer rooms partial shading. |
| 24C | Separate direct light from lit stone. Retain the bridge strings, temper the bright crown, model the tower and palace washes, and give isolated lamps a local halo. |
| 24Mix | Evaluate all three controls together in one pass. |

These are relative display color adjustments. Neither correlated color
temperature nor illuminant spectra can be inferred reliably from the rendered
plate. The bridge strings stay in the existing warm-white family. The 33
opening locations are visual estimates on this plate, including several
along the lower rooftops. They do not establish occupancy of actual rooms.

## Processing

Freeze spatial weights from the registered frame before applying the 23A
window curves. Apply the static controls to the modulated image immediately
after that hook and before the tram, foreground and shared finish. The color
direction has zero dot product with Rec. 709 luma weights. Limit its length
at highlight headroom. Multiply all channels by the same gain for intensity.
The stone adjustment uses warm luminance inside architectural boundaries.
There is no new time-dependent tint, exposure curve, blur of the plate, or
camera move. The road, river and moving reflections retain 23A's timeline.
The illumination study does not rebuild the river reflections.

## Reproduction

Use fresh sibling folders cities-motion-NearTram-B-wan24{A,B,C,Mix} near
the 23A worker. Stage motion_near.py, wan24_scene.py and render_wan24.sh.
Run `bash render_wan24.sh GPU_INDEX` in each. The 23A snapshot and all
its predecessors must remain intact. The worker evaluates the original
375-frame source history. Only the 125 selected source frames are encoded,
yielding 120 output frames at 24 fps. Use the CPU motion environment for
`python -m unittest check_wan18 check_wan20 check_wan21 check_wan22 check_wan23 check_wan24`.

Copy each job's Budapest.mp4, Budapest.scene.json, worker.sha256, pipeline.json,
CSVs, logs and sources to the matching review subdirectory under wan-b-24
beside wan-b-23. Run review_wan24.py from the review directory. The mux uses
the exact 23A audio stream. Run the viewer from index.html. The palace clip
has five synchronized rows with identical scaling. Each side-by-side clip
has 23A on the left and separate palace and bridge crops under both shots.

## Measurements

The review tracks the palace shift by template matching on 23A, then samples
the same 9 × 9 areas across all five clips. Median per-opening red/blue ratios
and luma over 120 frames yield the reported 10th and 90th percentiles across
openings. Hillside values are the median luma of the four rooms immediately
above the palace. The palace step is the 99th percentile absolute change
from frame to frame of the regional mean luma difference against 23A.
The crown statistic measures the top strip of the nearer bridge tower.
These regional statistics check for broad flicker or unintended changes.
They cannot judge naturalness or rule out isolated artifacts.
