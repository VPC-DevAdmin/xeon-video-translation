# London E5 · V23

These experiments run against V22Pier on the original English shot. The review folder is `artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v23`. Open `index.html` for synchronized comparisons, individual files and full-resolution stills. Check the full clips when judging texture, since comparison strips are re-encoded. No production preset changed.

## Assessment

**V23Mix is my preferred cut.** It combines A–E and G, keeping the tripod framing. V23All includes all seven treatments. The exposure change is coherent in All but its slight reframing and resampling cost some detail. Compare the two at 12 seconds. Both versions retain the repaired pier, V22 brick scale and V22Pier's audio.

| Cut | Finding |
|---|---|
| A | The largest change to Parth. Fill reaches the lower cheek and chin and the hotspot is less apparent. The tracked median forehead minus lower-cheek lightness falls from 19.38 to 11.35 L*. No abrupt changes seen on movement. His face still has stronger color contrast than the AI reference. |
| B | The cheek looks less embossed at 4.21 s. Tracked forehead detail changes less from frame to frame, from 1.93 to 1.76 levels. Finer details remain softer than the reference. Only the existing motion-protected restoration residual is reduced, with maxima of 42% on skin and 22% on chin. No eye or lip replacement. |
| C | Small improvement around the hair, with residual cool color by the temple and jaw. No obvious trailing fingers. The coarse blue-edge statistic rounds to the same value as the control. Coverage is refined using nearby source information and motion, so this cannot recreate missing hair strands. |
| D | Clouds now move between the spires. A previously static sky sample goes from 0.31 to 4.07 levels of temporal variation. Removing sprites stops their abrupt disappearance. The deck is quieter and the architecture still has generated details. Paving joints are slightly stronger. |
| E | Plate grain is less brittle at native size. Neighbor correlation rises from 0.024 to 0.381 at essentially the same amplitude. Little difference in a scaled preview. |
| F | Both layers move together and cool slightly under passing cloud. The exposure change peaks near 12.3 s. No stepped movement seen, but the extra transform slightly softens detail. The presenter transform stays at 85% and the complete picture has 0.24% overscan. |
| G | One bird takes off at output tick 185, about 7.71 s, while two keep feeding. Branch centroid range falls from 9.6 × 4.0 to 3.6 × 1.4 px. The departure draws less attention than the old four-bird cue, although individual wings remain soft in flight. The right bird is close to the frame edge. |
| Mix | The face is less harsh and the environmental motion is calmer. Tracked forehead variation falls about 12%, with no obvious expression or identity change. The reference retains cleaner skin color, stronger definition around hair and less purple in shadow. |
| All | Similar to Mix with F enabled. Smooth movement and dimming, though a little softer. Stationary-patch metrics in F and All include camera motion and changes in exposure. |

## Controls and measurements

The shot runs from source-analysis frame 437 through 811 on the 25 Hz timeline. V22's direct writer selects 360 frames at 24 fps. The input is the verified original English source. Every video has the same encoded audio packets as V22Pier, including its quiet exterior bed. No added wing sound, new Wan inference or new face model pass. V23D and G use the calibrated V18 Wan takes, with the original timing preserved in D. The still is generated and has different features and expression. It is a lighting and optics guide and supplies no presenter pixels.

The review script checks file metadata, source and restoration provenance, plate hash, frame count, timing and audio. It decodes all frames and tracks the eye region. Forehead, upper cheek, lower cheek and under-chin L* use the same registered patches as the V22 follow-up. The median gap uses the forehead and lower cheek. The related 5th–95th percentile range and raw values appear in `summary.json`. Forehead step measures the change of a high-pass signal, including motion and compression. A decrease alone cannot establish better realism. Grain correlation is the median horizontal neighbor correlation in differences between consecutive frames in a brick patch. The adjacent sky and formerly masked sky samples exclude both departure windows. See `sky.png` for the spatial pattern. Dark areas show little change. No playback performance test was conducted on the demo hardware.

## Reproduction

Use the calibrated E5 workspace, local V18 and V22 assets and existing XE7740 V18–V22 directories. The GPU runner imports V22's London finish and V21's verified cache. The two optional shared finishing hooks are identities in the base class. The V18 actor drawing code accepts a cue iterator and retains its existing schedule by default.

```bash
EXP="$PWD/experiments/scene_backgrounds/london_e5_v23"
JOB="$PWD/artifacts/review/scene-dec10/london-wan-stills/london-e5-05"
REMOTE=/data/scene-dec10/scenes/london-e5-v23
mkdir -p "$JOB/v23"
(cd "$JOB" && python "$EXP/environment.py")
rsync -a --exclude __pycache__ "$EXP/" shared/scene_render "xe7740:$REMOTE/"
cd "$JOB/v23"
rsync -a V23*-plate.mp4 sheltered.npy "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh V23A 1 V23B 2 V23C 4 V23E 5 V23F 6 && bash run.sh V23D 2 V23G 4 V23Mix 1 V23All 5"
rsync -a "xe7740:$REMOTE/V23*.mp4" "xe7740:$REMOTE/V23*.scene.json" .
python "$EXP/review.py"
python "$EXP/gallery.py"
```

Local requirements include FFmpeg, FFprobe, NumPy, OpenCV and soundfile. Run the CPU checks with the existing PyTorch test environment and the repository's shared package on PYTHONPATH.

## V23All follow-up · traffic and falling leaves

V23H uses V23All's 85% original English shot including drift and cloud dimming. It replaces the old clipped center-span sprites with a continuous two-lane route. The left grille becomes a shaded arch opening. The right tower occludes vehicles from x 570 to 660 before they reappear in the portal. A foreground rod and the parapet still occlude the cars. Each car uses a roof crop from the existing E5 traffic sheet. The four vehicles have individual speed, spacing and direction. The roadway is composited before the V23G pigeon actions.

The rightward lead car traverses the left opening at 0.29–1.08 s and the right at 10.25–10.75 s. The oncoming taxi traverses the right at 0.75–1.21 s and the left at 10.46–11.25 s. These are center positions in the registered plate, subject to small shifts in the finished shot. The vehicles intentionally read as a few pixels of moving roof. The passages and perspective are approximations based on the generated scene.

V23I adds three separately timed leaves. Their outline and color samples come from the branch plate. The renderer projects a cupped blade with roll and pitch, integrates seven shutter samples, and adds optical softness before the shared camera move, exposure and grain. Two leaves pass left of the presenter. The third glides from above and briefly passes in front of the sleeve on the left of frame. The measured overlap is ticks 285–291 at 24 Hz, using a threshold of 50 changed dark sleeve pixels in the delivered frames. The exact outline is intentionally soft. All audio streams are copied from the English control. The two supplemental clips leave V23All and the original V23 comparisons unchanged.

Run from the same job workspace and XE7740 setup as above, retaining the matching sheltered branch coverage. The traffic-only rebuild checks branch coverage without overwriting the existing plates.

```bash
(cd "$JOB" && python "$EXP/environment.py" --traffic)
rsync -a --exclude __pycache__ "$EXP/" "$JOB/plates/branch.png" "$JOB/v23/V23H-plate.mp4" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh V23H 1 V23I 2"
cd "$JOB/v23"
rsync -a "xe7740:$REMOTE/V23[HI].mp4" "xe7740:$REMOTE/V23[HI].scene.json" .
python "$EXP/crossings.py"
```

Inspect `V23H-arches.mp4` for the two traffic directions and `V23HI-comparison.mp4` for the full shot and elbow. The latter uses a magnified crop which exaggerates the visibility of the crossing. Judge the effect at normal scale in `V23I-English.mp4`.
