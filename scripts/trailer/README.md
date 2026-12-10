# Movie trailer booth scripts

Turn a short clip or a headshot of one person into a 20-second, 24 fps movie trailer with that person as the lead.
These are the working scripts from the December 2026 trials; results and model choices are in
`docs/gpu/singing-and-trailer-booth-review-2026-12-08.md`.

## Pipeline

1. **Reference frames.** `pickrefs.py` picks sharp, front-facing frames from a selfie clip; `pickposes.py` and
   `pickwin.py` pick front, 20-degree and 45-degree frames from a guided head-turn take. A single headshot also works
   if it is large enough (a 641 px photo was fine, a 179 px one was not).
2. **Stills.** `shots3.py` writes one still job per shot (`jobs/qie/*.json`) and a plan file (`plan3.json`).
   Qwen-Image-Edit-2511 puts the person into each scene from the reference frames.
3. **Shots.** Each chosen still becomes a 5-second clip with Wan2.2-I2V-A14B (`jobs/i2v/*.json`); scenery clips use
   Wan2.2-T2V-A14B (`jobs/t2v/*.json`).
4. **Screening.** `mouth.py` measures mouth movement and closed-eye runs per clip and proposes the steadiest
   3.5-second window. `sheet.py` makes start/middle/end contact sheets. Neither replaces watching the clip.
5. **Assembly.** `assemble.py` cuts scenery, two text cards, three lead shots and the title card, and interpolates
   each clip from 16 to 24 fps on its own so motion is never blended across a cut.

## Queue

`supervisor.sh` runs `worker.py` in a loop inside one container per GPU. Jobs are JSON files; a worker claims one with
an atomic `mkdir`, writes the result next to the others, and a job that fails three times moves to `failed/`. The
queue survives restarts and dropped connections: anything unfinished is picked up again.

Job fields: stills take `ref` (list of images), optional `crop`, `seed`, `prompt`. Shots take `image`, `prompt`,
`seed`, optional `end` (a last frame to land on) and optional `neg_drop` (terms to remove from the negative prompt).

## What worked

- **Fixed camera** needs saying outright: "Static shot filmed from a tripod, fixed camera, the framing does not
  change, no zoom". Without it the model pushes in hard.
- **Head turns**: asking for "45 degrees and no further" overshoots to a profile and loses the face. Start on a
  three-quarter still, set the frontal still as `end`, and have the person turn *to* the camera. Make the
  three-quarter still by editing the frontal still, with angled reference frames if there are any.
- **Dolly-in** from chest-up to head-and-shoulders, and **small gestures** with a gloved hand (collar, cape, cloak,
  bandana), hold likeness well. Camera orbits and wide shots do not: keep the face large in frame.
- **Expression**: keep the expression of the reference and hold it still. Closed-mouth references give a closed
  mouth; an open-smile headshot should keep its smile (drop the no-teeth terms with `neg_drop`), because forcing the
  lips shut looks strained.
- **Wind** in hair and clothing adds life without moving the face.
- Describe hair and beard as they are in the photo; a wrong colour word changes them. Do not name things you do not
  want in the picture. Cover skin other than the face so tones never have to match.
