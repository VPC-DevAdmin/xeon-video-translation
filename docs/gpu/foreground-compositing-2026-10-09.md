# Remove the tinted face rectangle

**Superseded after viewing review.** The v1 mask removed the rectangle but
introduced mouth/beard artifacts on head turns. Raw generated-frame parity did
not verify the final composite. See `head-compositing-2026-10-09.md` for the
replacement and broader mouth protection checks. The measurements below describe
the rejected v1 candidate.

The branch comparison had a faint red rectangle around the presenter near
35.8–36.5 seconds. The renderer color-corrected an entire square crop, including
the backdrop, and pasted it through a square feather. Skin-based fitting alone
did not constrain where that correction was visible.

## Fix

TBDub now uses the existing BiSeNet face-parser checkpoint on CUDA to define
source face support. Background, clothes and neck stay in the source frame.
The blend feathers inward, and its final resized alpha is clipped to hard
source support so resampling cannot leak color into the surrounding backdrop.
Hair and beard stay from the source except immediately around edited lips.
The source/generated lip union stays opaque, preventing the old mouth from
showing through a changed mouth shape. There is no temporal image blending.

This applies to every TBDub render, including fixed and tracked crops, baseline
and stable color settings, retakes and silent settling tails. It is a renderer
fix rather than a frame-specific patch. The generation model, seeds and speech
selection remain unchanged. The branch is still unmerged; production containers
were not replaced.

Source segmentation is cached with exact crop content and parser weight hash.
Empty/unreliable source face segmentation fails with a review message rather
than falling back to a square paste. Worker readiness and output validation
require the new compositing policy. Core and tail caches include that policy,
so earlier cached rectangles cannot be reused.

## Dependency

The parser reuses `/models/musetalk/face-parse-bisent/79999_iter.pth` from the
existing shared model volume. Its pinned SHA256 is
`468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567`.
`TBDUB_FACE_PARSE_DIR` can select another directory containing the same file.
The full checkpoint includes its ResNet backbone; no second checkpoint download
or model inference on CPU is required. Missing or different weights fail startup.

The architecture is reused from this project's LatentSync parser at `e88f45c`.
Its MIT license is retained beside the vendored files. The only architecture
change permits loading the complete checkpoint without redundant backbone
pretraining. Source and generated parsing, mask construction, resizing and
compositing stay on CUDA. Small tracking metadata and file I/O remain host work.

## Verification

Local regression checks cover unchanged pixels on colored backgrounds inside
the crop, an opaque moving mouth, preserved beard outside the edited lips,
generated segmentation that invents face/lips in source background, tracked
crops and rejection of older workers. Counts and GPU evidence are recorded in
`foreground-compositing-2026-10-09-results.json`.

The two-minute `visual-v3-foreground` comparison uses the accepted waveform.
Check the fixed passage around 35–38 seconds, plus the intro and later profile
head turns. Viewing approval is still needed before merging.

Reproduce with the isolated services helper and:

```sh
docker exec -e PYTHONPATH=/app:/shared polyglot-quality-oct9-runner python /trial/experiments/translation_quality/enhancement_replay.py --name visual-v3-foreground
```

Renderer images must be rebuilt or use the exact branch app mounted read-only.
Keep the production demo on its accepted image until this branch is approved.
