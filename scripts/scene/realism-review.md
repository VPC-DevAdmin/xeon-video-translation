# Realism review for every image and clip

Use this review for incoming references, trial renders and final exports. **Start with a direct verdict and a reason.** Would this pass as one camera recording a person in that place? Give the image its own assessment before ranking versions. A better composite can still fail.

## How to look

1. View the entire image at the intended delivery size with the settings and version label hidden when practical. Record the first thing that breaks the illusion, or say that nothing stands out. For a clip, watch at normal speed before pausing.
2. Inspect at native resolution. Compare the source, candidate, previous best and a real control when available. Name the exact region or timestamp. Describe the visible cue first, then the possible cause and a test. Call a cause confirmed only when the evidence isolates it.
3. Use **high** for an obvious giveaway at normal size, **medium** for a cue that persists on inspection and **low** for a subtle issue visible mostly in a crop. Use **clear** when checked without a finding and **unknown** when evidence is missing. Include what works and what must be preserved.
4. For a set, give each image a verdict and record shared findings once. For video inspect representative frames, transitions and the worst frames. A still cannot establish motion, tracking stability or audio sync.

| Check | Where to look | Evidence that would change the diagnosis |
|---|---|---|
| Light and shadows | Forehead, brow, nose, chin, collar, shoulders, hands, ground and visible lamps | Compare direction, softness and strength with real shade and direct light. Check whether the subject could be sheltered. |
| Environmental color and exposure | Skin highlights and shadows, white collar, badge, sweater and background neutrals | Compare with source spill, gray reference and lighting orientation. A colorful wall alone cannot prescribe a skin tint. |
| Silhouette and occlusion | Hair, ears, jaw, sleeve, finger gaps, lanyard and moving edges | Check source and matte on light and dark backgrounds. Distinguish real edge contrast from a fringe. |
| Focus and depth | Eyelashes, knit, nearest surface, distant trees, steps and architecture | Compare plausible lens blur at successive distances and inspect halos where depth changes. |
| Camera texture | Grain in shadows, compression, sharpening, highlight roll-off and black level | Compare at the same scale before and after encoding. Separate camera artifacts from chat preview resizing. |
| Perspective and placement | Horizon, verticals, vanishing lines, plausible human scale, occlusions and contact points | Use known dimensions or camera metadata when possible. A waist-up shot cannot show foot contact. |
| Fidelity | Face shape, hairline, expression, skin tone, teeth, hands, watch, logo and badge | Check against the aligned source. Match locked opaque facial pixels exactly before encoding. For G10 check its own reference and inspect changes against the source independently. |
| Motion and sound | Speech, blinks, gestures, matte stability, light drift, wind, background actors, repeated motion and sync | Check the full clip and frame sequence across suspected defects. Mark untested for stills. |

## Scoring and decisions

A score is a subjective shorthand for the viewing impression, with no claim of a measured probability. Score realism independently of whether the rendering technique is impressive.

- **1–3** — conspicuous broken geometry, anatomy or compositing.
- **4–5** — reads as separate layers at a glance.
- **6** — initially plausible, with a clear giveaway on inspection.
- **7–8** — convincing at delivery size, with a localized concern on close inspection.
- **9–10** — no convincing giveaway found under the stated viewing conditions. Independent testing is still needed.

Use **revise**, **advance to a controlled comparison**, or **retain previous**. A high-severity finding requires revision. Identity, speech, timing and anatomy failures override the score. An unverified result is never labeled production-ready. Use the [independent test](realism-plan.md#5-validate-independently-and-decide-whether-to-ship) for release decisions.

## Copy for each review

> **Verdict and confidence** — Would I believe this was filmed there? Give a score, viewing size and what was actually inspected.
>
> **Strongest evidence** — List the most important issues in severity order. For each, give location or time, observation, possible cause, uncertainty and one way to check it.
>
> **What works** — Identify details to preserve, including identity and performance.
>
> **Checks** — Record a severity or status for each row above. Include measurements separately from impressions and identify unavailable evidence.
>
> **Decision and next test** — Name the version to keep, the single change to try and what would count as a win.

## Baseline review • 15 December 2026

The supplied Trees screenshot is approximately 506 × 281. At that size it reads as a real speaker placed in a separate scene. The sweater contour and the contrast between soft facial lighting and bright grass draw attention first. The eye line is plausible. The watch, lanyard and hand pose remain credible. **6/10, revise.** Confidence is moderate. The reduced image cannot establish fine matte quality.

I also reviewed matched stills 2.2 seconds into five eight-second G10 tests. This is a non-blind review. Trees was inspected at 1080p as well as at preview size. The other four judgments are from 704 × 396 views. The screenshot and the 2.2-second still show different gestures. All scores below are provisional still-image impressions.

| Image | Verdict | Strongest visible issue | What works | Next single test |
|---|---|---|---|---|
| Trees | 6/10, revise | The shaded-looking face and shoulders read separately from the bright lawn. Cool color remains around the screen-left temple and jaw at full size. | Diagonal tree line, scale, sweater weave and fingers | Align the existing plate and lighting transforms while holding framing fixed. |
| Lawn | 6/10, revise | The flat hedge and soft grass read as a backdrop. The dark sleeves separate cleanly from both. | Improved camera height and clear hands | Compare a measured change in focus with exactly the same light. |
| Earlier sunny view | 5/10, retain Trees | Wide view and small roofline make the speaker look unusually large relative to the courtyard. | The face is readable and collar detail survives. | Keep the corrected camera as the baseline. |
| Warm restaurant | 6/10, revise placement | Table, doorway and speaker do not give a convincing sense of shared scale. | Warm light on clothing is plausible. Preserve the preferred G10 treatment. | Reconstruct camera height and field of view with the room geometry. |
| Sunset | 5/10, revise | The bright sun behind the screen-right shoulder has little visible counterpart on hair or fabric. | Clear silhouette, legible hands and expression | Test visibility-dependent highlights on exposed material, with the face fixed. |

| Image | Light | Color | Edges | Focus | Texture | Perspective |
|---|---|---|---|---|---|---|
| Trees | High | Medium | Medium | Medium | Low | Low |
| Lawn | Medium | Medium | Medium | Medium | Unknown | Low |
| Earlier sunny view | Medium | Medium | Medium | Medium | Unknown | High |
| Warm restaurant | Low | Medium | Medium | Low | Unknown | High |
| Sunset | High | Medium | Medium | Medium | Unknown | Medium |

No gross anatomy issue stands out in these frames. Exact source fidelity, motion and sound are outside this still review. The previously logged 7,999,102 opaque facial pixels matched their selected G10 reference before encoding in the courtyard trial. That check cannot decide whether the result looks filmed outdoors. Sun visibility, spill color and lens settings remain hypotheses until the controlled comparisons.
