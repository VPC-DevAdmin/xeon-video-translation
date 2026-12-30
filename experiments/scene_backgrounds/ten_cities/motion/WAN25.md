# Budapest Wan 25Mix

The five-second worker is `NearTram-B-wan25Mix`. The full 15-second worker
is `NearTram-B-wan25MixFull`. Both use the original English source at
100% scale and the saved tram take. Both start from the 24Mix inputs,
keep the selected 19A focus and use one shared camera and grain pass.

## What changed

24B multiplied the image inside a window that was already dimmed by 23A.
That affected the masonry as well as the light. 24Mix also changed its
color, making the dark contour easier to see. The last opening of the
four above the palace, centered near (710,134) before the camera move,
showed the clearest reversal at about 8.67 seconds of the full take.

25Mix estimates ambient stone color once per opening in plate coordinates.
It varies excess radiance over that floor and scales the color shift with
the light. The outer glow and core share one exposure, adjacent supports
share pixels, and 24C handles the independent lighting of stone and lamps.
The floor is an estimate from a rendered plate, not a measured radiance map.

## Full take

Keep the 23A event times and the 21 quay traffic trajectories through
the original 4–9 second interval. Evaluate the traffic using absolute
time throughout the take. Continue the light changes on nine existing
openings after 9 seconds, at independent times and the same strength.
The previously generated tram occludes these layers. There is no loop
or crossfade at the short test boundaries. There is no new river
reflection pass for individual window events.

## Reproduce and check

Stage motion_near.py, wan25_scene.py and render_wan25.sh in a fresh
cities-motion-NearTram-B-wan25MixFull worker beside the existing 24Mix
snapshot and its dependencies. Run `bash render_wan25.sh GPU_INDEX`.
Collect Budapest.mp4, the scene and pipeline manifests, worker.sha256,
logs, source files and CSVs in wan-b-25/MixFull. Preserve the short
test in Mix alongside it.

Run `python -m unittest check_wan25` in the motion directory. From the
wan-b-25 review folder, run review_wan25_full.py with the motion Python
environment. It uses the original 15-second English audio from 18Mix,
the registered 19A control, and the short 25Mix video. It checks hashes,
exposure timing, foreground diagnostics and traffic, then creates the
English master and the synchronized lighting review. The master uses
stream copy for both video and audio.

Measure the window center and edge from 3 seconds onward using tracking
on 19A. The edge test checks for a dark contour followed by a brighter
rim. Luma percentiles over the final six seconds summarize the visibility
of each later change. Also watch the full frame. The local measurements
cannot distinguish a convincing interior light change from a distraction.
