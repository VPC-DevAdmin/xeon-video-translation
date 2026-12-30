# Budapest Wan 21 post-tram study

The trial exports seconds 4 through 9 of 20Mix, exclusive of 9. The source and mask,
Parth at 100%, the registered plate, the approved 19A optics, bridge traffic and
all common camera and sensor stages stay in the original pipeline. The 20B
vehicles travel on the bridge deck. They do not traverse the separate road
below the palace. The experimental single quay light in 05G was absent from
the 05Mix lineage.

The new traffic is estimated in 1920 × 1080 plate coordinates. The two
directions follow slightly offset lines above the stone wall. Vehicle bodies
are 23 to 27 px long with continuous subpixel travel of 51 to 64 px/s.
Occlude the radiance changes with the original quay poles before filtering
to the 19A focus, and with the iron foreground afterwards. The normal 17E
water stage sees this bank before the presenter and common camera. Vehicle
sizes and paths are visual estimates, not a survey of traffic on this road.

Five masonry regions and three small glazings vary with independent smooth
rise, hold and return times. These are artistic adjustments to illumination,
not newly activated lamps. Keep the steady lights, bright sky and shadowed
recesses as references. The Plus sensitivity test uses the same geometry
with a 1.22 multiplier on moving vehicle light and 1.36 on the new local
building adjustments. Neither multiplier applies to overall exposure.

## Reproduce

Use new sibling worker folders named cities-motion-NearTram-B-wan21Mix and
cities-motion-NearTram-B-wan21Plus alongside the archived 20Mix worker.
Stage motion_near.py, wan21_scene.py and render_wan21.sh. Run
`bash render_wan21.sh GPU_INDEX` in each. The source pipeline evaluates
the complete 375-frame history for parity. Only source offsets 100 to 224
enter the 25 to 24 fps writer. The logged 360 motion samples describe the
parent timeline. The output contains 120 frames. The new effects are
evaluated only within this cut. A future longer version must extend the
routes and envelopes over the whole take before encoding.

Copy both workers' Budapest.mp4, Budapest.scene.json, worker.sha256,
pipeline.json, CSVs, sources and logs into Mix and Plus under
artifacts/review/ten-cities-01/motion/near-tram/wan-b-21. Run review_wan21.py
from there with the adjacent wan-b-20 review intact. View index.html at
normal speed first. The comparison clips show the complete view at half
size, the palace at native resolution and a 1.43× crop of the road.
Results in results.json are measurements of encoded 8-bit luma in fixed
patches, with columns for 20Mix, 21Mix and 21Plus. Compare each trial's
patch mean to the corresponding original frame to reduce the effect of
camera drift. Local changes include the inherited grade and compression.
