# Budapest Wan 18Mix

Chris selected the [15-second 18Mix master](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-18/Budapest-18Mix-English.mp4) as the Budapest baseline. Preserve the original English presenter at 100%, the approved tram departure and its light interaction, the ledge shading, the rail, camera move, grain and audio. Use the existing 1920 × 1080, 24 fps output from `NearTram-B-wan18MixMotion` for the control. The [motion review](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-18/motion/assessment.md) predates the selection.

Master SHA-256 `f7efc904d3a73402f408f67429bed86f8b660736c15703612c900b82b501177d`

## What changes after the tram leaves

The face and its surroundings are already close to the Seine F brightness relationship. The largest remaining difference in motion lies above the river. More activity at the railing risks drawing attention away from the speaker.

| Decoded 1080p master, 3.25 s to end | 18Mix | Seine F |
|---|---:|---:|
| Median face / adjacent background brightness | 1.291 | 1.267 |
| Background brightness beside head | 79.66 | 79.86 |
| Background blue / red beside head | 1.020 | 0.886 |
| Mid-scale contrast on left and right, gray levels | 9.10 / 9.38 | 4.05 / 3.89 |
| Median diameter of compact warm highlights at 8 s | 11 px | 27 px |
| Side area changing in half a second | 5.49% | 10.24% |
| Upper portion changing, rows 100–502 | 0.89% | 12.07% |
| Lower portion changing, rows 503–729 | 13.62% | 6.95% |

The [measurement script](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-18/motion/planning/compare.py) compensates for the camera and samples the outer 480 px on each side. Motion is the median area changing by more than five gray levels after a 2 px Gaussian filter over 270 pairs 12 frames apart. Contrast is the standard deviation of the difference between 1 and 4 px Gaussian filters in inset side crops at rows 125–329. Highlight diameter uses the area of compact warm regions and includes some windows. Architecture, boat coverage and visible water differ by location. These measures describe the image and cannot isolate lens blur or physical speed.

## Proposed next comparisons

Run each independently from 18Mix. The following settings are starting points for review.

1. **19A · Far focus.** Follow the [focus calibration and stopping rule](#focus-calibration-and-stopping-rule) below first. The candidate is native sigma 2.35, with 1.88 retained as control. Apply the optical response once to the city and the signed traffic change at their working resolution in `wan11_city.py`, before baking the plate. Keep deck, underside, towers, piers and vehicles coherent. Reject a fuzzy underside, sharp patches, doubled halos or loss of the palace silhouette.
2. **19B · Motivated light.** Broaden three to five existing lamp groups on the quay and hillside flanking the presenter. Give selected bright sources an 18–24 px soft footprint at 1080p with smaller cores. Warm nearby surfaces in scene coordinates. Keep surrounding luma near 79–81 and try a blue/red ratio of 0.95–0.99. Preserve the cool sky, skin and existing highlight roll-off. Check occlusion during the tram exit and update visible water reflections from the same sources. Reject light that follows his head, repeated glow passes or synchronized pulsing.
3. **19C · Sustained traffic.** Stagger opposing passes on the existing bridge road through roughly 3–7, 7–11 and 11–15 seconds. Use small vehicle silhouettes, paired lights where resolved and real interruptions by bridge structure. Keep the river current unchanged. Test for quiet continuous movement above the waterline, with 4–7% upper and 7–9% combined changing area as exploratory ranges. Do not enlarge cars or accelerate the river to hit a number.

Review matched frames at 1.5, 4, 8 and 12.5 seconds, then watch the full clips at normal size and speed. Check the last three seconds separately. Combine only improvements that survive playback, then remeasure because the focus pass changes both lamp size and traffic visibility.

## Focus calibration and stopping rule

The previous sigma 3.0 proposal used contrast over the outside city crops. Bright lamps and window density influence this statistic. Beside the head on image right, removing warm highlights and their immediate neighborhoods from the measurement reduces 18Mix mid-scale contrast from 9.12 to 4.67. On the left it falls from 5.71 to 4.65. Keep lighting locked during focus selection. Defer lamp size changes until after the optical test.

### Evidence

- [Held et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3088122/) show how blur patterns interact with perspective and relative depth in perceived scale. [O’Shea, Govan and Sekuler](https://pubmed.ncbi.nlm.nih.gov/9488884/) found that both blur and contrast contribute to depth perception. [Enns and MacDonald](https://pubmed.ncbi.nlm.nih.gov/22984991/) found that selective clarity attracts gaze during content viewing. None establishes an ideal pixel setting for a presenter.
- [Sheng et al.](https://www.cs.purdue.edu/cgvlab/www/resources/papers/Sheng-CVPR-2024-A.pdf) describe thin-lens defocus and occlusion artifacts. For a fixed lens focused at distance s, the defocus diameter at distance z relative to infinity is |1 − s/z|. The project estimates s = 1.30 m and the central rail at 1.30 + 2.02 = 3.32 m in `korzo_camera.py` and `korzo_v11.py`. This implies about 61% of far defocus at the rail. Distant architecture approaches a common blur. Keep the 7° geometry, rail, hand focus and presenter unchanged.
- A 4.5 px rail edge divided by 0.61 gives a rough upper guide of 7.4 px at the skyline if all edge spread came from optical defocus. Real source softness, compression, material and sampling contribute too. This is a consistency check, not a recovered lens or a hard limit. Treat 6.5–7.5 px as a trial range specific to this dome probe at 1080p.

| Source | Skyline edge, px | Rail edge, px | Mid-scale contrast beside head, warm lights excluded, left / right |
|---|---:|---:|---:|
| V9b | 14.18 | 5.61 | 1.87 / 2.07 |
| 18Mix | 5.49 | 4.53 | 4.65 / 4.67 |
| Preferred Budapest reference | 8.75 | 3.66 | 3.49 / 4.00 |
| Seine F | 12.78 | 6.90 | 2.61 / 3.19 |

Run `python audit_wan18_focus.py ../../../../artifacts/review/ten-cities-01/motion` from this directory. [Results](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-18/motion/planning/focus.json) list each median and valid sample count. The audit takes 23 frames per master at 0.5 s intervals from 3.5 through 14.5 s and resizes [the Budapest still](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-10/reference.png) to 1080p. It measures local 10–90% transitions across the Budapest dome or Seine roofline and selected rail edges. The reference has only two dome profiles. Different materials, lighting and staging limit cross-scene ratios. V9b is a historical warning, not a controlled experiment.

Contrast is the standard deviation of the luma difference between Gaussian scales 1 and 4 px at x 605–734 and 1085–1214, y 160–329. Exclude warm pixels above luma 145 with red minus blue above 26 and a 12 px margin. Use the same pixel selection for each estimate. For native sigma s on the 1672 grid, the extra variance relative to 18Mix is v = (s² − 1.88²) × (1920/1672)². Add v to each measurement filter's variance. Approximate dome width as sqrt(5.49² + 2.563² × v) for a Gaussian step. These are predictions on decoded luma. Linear-light rendering, projection, bloom, texture and encoding will change the result.

| Native sigma | Predicted dome edge, px | Predicted masked contrast, left / right |
|---|---:|---:|
| 2.20 | 6.4 | 3.98 / 4.11 |
| 2.35 | 6.9 | 3.70 / 3.88 |
| 2.50 | 7.3 | 3.45 / 3.66 |
| 3.00 | 8.8 | 2.76 / 3.00 |

### Decision

Compare 18Mix, 2.35 and one control with sigma 1.88 and a 15% reduction in mid-scale architectural contrast only. Preserve local means and existing emitter brightness. Apply this to the architecture in scene coordinates, never to a patch following the head. Show randomized, unlabeled, matched views at 4, 8 and 12.5 seconds, followed by normal-speed playback of the winner against 18Mix. Ask which looks most like one camera recorded the speaker there. Check landmark legibility and whether the silhouette attracts attention separately.

Use a practical decision rule. Require a clear preference over baseline at two or more timestamps, no more conspicuous edge around hair or sleeves and a sustained advantage in playback. If tied, retain 18Mix. Lock the winning focus for lighting and traffic work. Reopen only when geometry, source, resolution or a specific visible failure changes. A score alone cannot promote a version.

## Wan 19 still comparison

### Human selection

Chris and a second human reviewer both chose **view 1, Wan 19A**, in the [blind set](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-19/key.json). These are overall preferences across the set. No timestamp-specific votes were reported. The earlier self-assessment narrowly favored 19C.

Carry 19A forward as the still winner. Hold the far-city and traffic sigma at 2.35 native pixels with zero additional architectural contrast reduction. The next comparison is 19A against the 18Mix motion baseline at normal speed, with Parth at 100% and lighting and traffic timing held fixed. Check the tram exit, hair and shoulder separation, and bridge lights after clearance before adopting a new motion baseline.

The requested 19A–C comparison is now available in the [blind viewer](../../../../artifacts/review/ten-cities-01/motion/near-tram/wan-b-19/blind/index.html). Reviewer labels are assigned once per set. Keep the key separate until picks are recorded. The original 18Mix selection remains in force.

| Trial | Far sigma at 1672 px | Architectural mid-scale attenuation setting |
|---|---:|---:|
| Control | 1.88 | 0% |
| 19A | 2.35 | 0% |
| 19B | 1.88 | 15% |
| 19C | 2.20 | 8% |

The attenuation parameter scales a band of log luminance before focus, with emitter protection and local energy compensation. It does not predict a percentage reduction in total measured detail. The renderer registers the original high-resolution mosaic, subtracts the old city contribution, adds its replacement and adjusts the signed vehicle contribution with the same optics. The river reflection pass continues to read the actual bank lights. The camera, tram, ironwork, matte, presenter, lighting recipe and sensor remain on the approved path.

For each fresh XE7740 work directory named `cities-motion-NearTram-B-wan19{Control,A,B,C}` beside the immutable 18Mix study, stage `motion_near.py`, `wan18_study.py`, `wan19_study.py` and `render_wan19.sh`. Run `bash render_wan19.sh GPU_INDEX`. The still writer consumes the full source history and emits only frames 96, 192 and 300. Copy each job’s PNGs, CSVs, manifest, pipeline audit and job sources to its own Control, A, B or C directory under the new review root. Run `python review_wan19.py REVIEW_ROOT` with OpenCV, NumPy and Pillow on the Mac. It verifies the control against both archived common exposures before creating an anonymous viewer. The manually written assessment is specific to the key and must stay with this review set. No motion candidate has been promoted.
