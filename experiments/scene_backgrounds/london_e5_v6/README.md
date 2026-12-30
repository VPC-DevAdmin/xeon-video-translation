# E5 V6 continuous Wan landings

Run from artifacts/review/scene-dec10/london-wan-stills/london-e5-05 with these scripts in v6/. Requires FFmpeg, Python with OpenCV and NumPy, V5 green plates and peck takes, V5c control, v5/original.mp4 with the 85% translated presenter, and the existing E5 scene inputs. No speaker regeneration.

1. Run `python3 v6/jobs.py`. Stage a short ledge above a visible floor and prepare the rail view. Odd jobs also supply an end image to the existing XE7740 i2v3.py.
2. Upload v6/wan PNG and JSON files plus launch.sh to /data/scene-dec10/scenes/london-e5-v6 on the XE7740. Confirm the six GPU slots are available before running bash launch.sh there. Retrieve t0-a.mp4 through t5-a.mp4 to v6/wan. The remote runner skips existing outputs.
3. Run `python3 v6/review.py` and `python3 v6/detail.py`. Inspect the generated contacts against the fixed floor and bar. These frame numbers and placements are specific to this batch.
4. Run `python3 v6/scene.py && python3 v6/finish.py && python3 v6/compare.py && python3 v6/seams.py`. The outputs are London-E5-V6.mp4 and compare.mp4 in v6/. The comparison lines up contacts independently against V5c at 25 fps.

| Action | Wan source | Source contact | Output frame |
|---|---|---:|---:|
| Far rail | t4 | 12 | 96 |
| Near rail | t5 | 15 | 137 |
| Far pavement | t3 | 54 | 219 |
| Near pavement | t1 | 57 | 269 |

Native 16 fps takes are played one frame per 25 fps output frame through touchdown, speeding up the generated slow movement. The perched portion of t5 holds selected frames for timing. Approach translation extends the short green-screen field of view and ends before the rail grip. The descent uses a single fixed transform from perch to pavement. Only shadow opacity changes around ground contact. Each bird cuts from the rail to the jump take while perched and from the jump to a V5 feeding take after lowering its head. No standing replacement, synthetic wing fold or animated focus at contact.

Rejected t0 for disappearing below the floor and t2 for a blurred drop into an abrupt pose. t3 still has uneven wing detail and a deep crouch. t1 extends its legs unusually far. The upper frame edge clips some wing tips near launch. Check the far bird's change of pose at the rail edit and the ground feeding joins as well as all four landings.

## Appearance review — V6 rejected

Run `python3 v6/identity.py` after finishing the composite to compare the same frames before and after keying. The rail and descent sheets use zero-based frame numbers. The descent crops follow the bird so they show anatomy and markings, not velocity.

- At 6.52–6.56 s the far bird already changes feather tone in t4 frames 79–80. At 6.60 s the edit switches to t3 frame 0. The dark walking bird becomes a stockier, pale gray bird with two distinct wing bars and both feet planted. Replace t4 and match its final planted pose to the actual starting frame of the departure take. Reject transitions that rely on a final-frame change in plumage.
- At 9.92–10.60 s t1 frames 36–53 show unstable head, neck, wing and leg shapes. At 10.84 s the folded bird looks like a pigeon again. This all happens within one source. Reject t1 before compositing. Compare candidate raw takes through every wingbeat and landing, including the frames between the chosen reference poses.
