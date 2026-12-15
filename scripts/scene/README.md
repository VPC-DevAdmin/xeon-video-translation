# Scene backgrounds

Scripts that put the translated speaker into a generated moving scene. They were
written and run on the GPU host under `/data/scene-dec10` (mounted as `/work2`
inside the `wow-gen:trailer` container) and are kept here as they ran, including
the earlier attempts, so the path to the accepted method is reproducible.
Renders are not committed.

## Accepted method (December 2026)

Do not chain generated takes: each take restarts from one still, which carries no
motion, so cars reverse at the join and later takes drift into a time-lapse look.
Build the scene from **one short good take** as layers instead:

| Script | Purpose |
|---|---|
| `i2v.py`, `t2v.py`, `scenes/*.json` | Generate a take with Wan2.2 (prompt, negative prompt and seed per scene) |
| `layers/look.py` | Collect the good frames into one array |
| `layers/sprites.py` | Cut real car lights out of a clean stretch, with measured speed and direction |
| `layers/build.py` | Build the plate: each region loops on its own period, the boat crosses once, traffic is driven straight across an emptied bridge with random gaps |
| `layers/run7.sh` | Build, convert to 25 fps, crop, composite and check |
| `matte.py`, `comp.py` | Cut the speaker out (BEN3) and composite with edge clean-up, colour match, light wrap and grain |

## Checks

| Script | What it shows |
|---|---|
| `layers/kymo.py`, `layers/kymo2.py` | Position-over-time picture of the bridge. Straight unbroken lines are good; V shapes are reversing cars; broken lines are fades |
| `lapse.py` | Frame-to-frame continuity of moving parts (about 0.7–0.8 natural, about 0.2 time-lapse) |
| `layers/check.py` | Largest frame change, detectable repeat period, bridge continuity |
| `motion.py`, `level.py`, `ends.py`, `speed.py` | Brightness, saturation and motion per take. `speed.py` does not detect the time-lapse fault |

## Known fault

`comp.py` writes its output with BT.601 colour maths and no colour tags, so players
that assume BT.709 show slightly shifted colour. This is the first item of the
relighting work.

Everything else (`final*.sh`, `cont.py`, `bridge.py`, `scene*.py`, `soft*.py`,
`layers/run[3-6].sh`, `layers/diag*.py`, `layers/pick.py`, `layers/geo.py`) is the
record of earlier attempts and one-off diagnostics.
