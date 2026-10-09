# Restore the rendered mouth during head turns

The first rectangle fix (`source-face-mask-cuda-v1`, commit `e318356`) was
rejected in viewing review. Its source skin mask excluded beard and feathered
inside the face. The small lip union could not protect the whole moving lower
face, particularly during yaw. Original-language mouth/beard pixels could blend
into the generated translated face. Raw generation hashes were unchanged, but
those hashes did not cover the final compositing operation.

## Replacement

`head-union-exterior-cuda-v2` treats skin, mouth, beard/hair, ears and neck as one
opaque head region. It combines source and rendered silhouettes, permitting
changed mouth outlines within 16 pixels of source head support at 512px crop
resolution. A small morphological close fills classifier holes. The feather
sits outside this combined silhouette; no separate internal beard/lip feather
or temporal frame blending remains. Background outside the exterior feather
comes from the original video. This restores the earlier full rendered lower
face without tinting the whole rectangular backdrop.

Both fixed and tracked crops, baseline/stable color, retakes and settling tails
use the policy. Readiness and cached core/tail fingerprints require the new
policy. Source parser conditioning can be reused because its checkpoint and
crop content are unchanged. All parsing, mask morphology and compositing remain
on CUDA using the already pinned BiSeNet checkpoint.

A new render audit records lip pixel counts and minimum alpha. Any source or
rendered lip pixel cut by the mask stops that render for review. Absence of
recognized lip pixels is recorded as null, not a passing lip measurement.
This is a compositing safeguard; it cannot certify the model's generated lip
shape or perceptual quality.

## Validation

Regression tests now compare final composite mouth/beard pixels with the earlier
whole-crop compositor, including profile silhouettes, classifier holes and
tracked crops. The old test requiring source beard pixels away from lips was
removed because it encoded the behavior responsible for the regression.

The new two-minute comparison uses exactly the accepted speech, source frames,
seeds and render plan. Results, CUDA checks and delivery validation are saved in
`head-compositing-2026-10-09-results.json`. Viewing approval is still required
before merging; production containers remain on the accepted version.

Reproduce with isolated branch services and:

```sh
docker exec -e PYTHONPATH=/app:/shared polyglot-quality-oct9-runner python /trial/experiments/translation_quality/enhancement_replay.py --name visual-v4-head-exterior
```
