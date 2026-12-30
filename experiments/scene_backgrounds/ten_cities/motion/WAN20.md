# Budapest Wan 20 motion study

Chris selected 19A in the still comparison. Each job uses its far-city Gaussian sigma of 2.35 in the 1672 px coordinate system and zero architectural contrast attenuation. The 19A control runs with the same source history, camera, face, grade, grain, near ironwork, water and original Wan tram departure as the four tests. These are compositing studies using the existing generated elements. The English source starts at frame 437 with Parth at 100%.

| Worker suffix | Change beyond 19A |
|---|---|
| Control | None. Render 19A in motion. |
| A | Twelve staggered dim-and-recover events in existing warm window groups, with weaker local spill on adjacent stone. |
| B | Insert additional vehicles between the original passes on both carriageways. Preserve road projection, speed, pier occlusions and the same lens for lights and cars. |
| C | Advect a broad, cool attenuation field across the distant hillside, preserving bright emitters and the near bridge. |
| Mix | Apply A, B and C with the same events, paths and timing as the single trials. |

## Reproduction

In five fresh XE7740 folders named `cities-motion-NearTram-B-wan20{Control,A,B,C,Mix}` beside the archived 19A worker, stage `motion_near.py`, `wan19_study.py`, `wan20_scene.py` and `render_wan20.sh`. Run `bash render_wan20.sh GPU_INDEX` once per job. Keep the 19A and earlier folders intact. The worker reads the lossless 13Mix parent and replaces the city's prior optical contribution. The 17E reflection pass samples the resulting bank. The full-frame camera and sensor run once after the presenter and tram.

Collect each job's Budapest.mp4, Budapest.scene.json, worker.sha256, pipeline.json, CSVs, job sources and logs in the corresponding suffix folder under `artifacts/review/ten-cities-01/motion/near-tram/wan-b-20`. Run `review_wan20.py` with that folder as the working directory. This verifies the locked worker settings, copies original English audio from the 18Mix master, checks stream hashes, constructs the synchronized 19A and 20Mix comparison and measures all output frames. Review at full speed with the [switchable player](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-20/index.html). The comparison's bottom two rows show native palace and bridge crops.

## Playback findings

The strongest change is moving traffic. All five deliverables passed the 360-frame check. The master video streams match the XE7740 outputs and the English audio stream matches 18Mix exactly. The camera, tram axle and window timing, integration and shadow logs agree with the 19A still job. In 20C and 20Mix the inherited facial exposure calculation varies from the still job by at most 0.000097 stop. The protected facial regions have zero recorded adjustment from that pass.

| Render | 3.25–7 s | 7–11 s | 11–15 s |
|---|---:|---:|---:|
| 19A | 10.97% | 10.65% | 9.91% |
| 20A | 10.99% | 10.66% | 9.88% |
| 20B | 20.08% | 16.66% | 18.80% |
| 20C | 11.00% | 10.65% | 9.91% |
| 20Mix | 20.09% | 16.69% | 18.80% |

These figures measure median changing area inside the bridge road crop at x 1280–1549 and y 411–471, with shared camera motion compensated. Compare pairs 12 frames apart inside each interval after a 2 px Gaussian filter. Count changes larger than five luma levels. This quantifies the duration and local visibility of activity, without measuring traffic accuracy or perceived realism.

A sampled window near x 646 dips from about 148 to 139 at 5–6 seconds in A before returning to 148 at 8 seconds. It is a small local cue. The hillside mean in C varies by about one level from the 5th to the 95th percentile. The change is difficult to identify at the full framing. No abrupt global exposure shift was apparent. 20Mix is the first playback candidate. Compare it directly with 20B to judge how much the lights and atmosphere contribute. These are candidate renders, with 18Mix retained as the selected motion baseline.
