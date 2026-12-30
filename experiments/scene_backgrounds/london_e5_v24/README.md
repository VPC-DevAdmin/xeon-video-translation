# London E5 V24

The seven cuts use the V23I English source, 85% placement, shared V23 exposure and drift, V21 cached detail, V23H traffic and the V23I pigeon schedule. The generated photograph is displayed only in the review. Its expression, hands, head proportions and lighting differ. No presenter pixels come from it. This experiment leaves the production preset unchanged.

Open `artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v24/index.html`. Each comparison plays V23I, the treatment and the static reference in one time-locked movie with the treatment audio. Use full clips for fine detail. Stills show the wide view and face at 4.21 s, hands at 5.67 s and additional architecture or leaf crops where relevant.

## Findings

| Cut | Observation and limitation |
| --- | --- |
| A | The violet front hairline approaches the neutral reference. The 90th percentile of blue minus green in a tracked hair patch drops from 14 to 6 levels, versus 18 to 17 in a sleeve patch. The outline stays steady. This is a color correction and cannot recover absent strands. |
| B | The moving finger shadow is less purple and slightly lighter than V23I, still visibly directional at 5.67 s. Tracking uses the printed wordmark with temporal interpolation through occlusion and a soft paper mask. The base lighting estimate uses nearby visible pixels. No text reconstruction or perspective warp. The photo has a different hand pose. |
| C | The image-right cheek loses some embossed texture during speech. Peak restoration in the patch is about 22% and forehead chroma rises slightly. Skin still appears coarser than the still. No eye or mouth replacement. |
| D | The drainpipe seam and rounded courses improve, with some loss of the reference's variation. Local material comes from the existing V22 atlas under the original illumination, with a nominal 16.5 px pitch. The plate is fixed before the shared move. The arch return is darkened above traffic. |
| E | The first two leaves read more clearly against the sky, particularly the second at 5.4 s. The larger profile draws more attention. The last pass over the sleeve at about 12 s remains intact. A static reference cannot establish natural motion. |
| F | Video packets match V23I. Reuse V22's exterior AAC with the same English voice and early reflections. The increased bed is audible through pauses. I prefer the quieter control. |
| Mix | Most convincing overall picture. Texture is steadier than V23I and the wall holds through drift. The badge remains the strongest giveaway. The quieter alternate copies Mix video and V23I audio packets. |

The review decodes all 360 frames at 24 Hz per cut. The median absolute frame difference of a registered cheek high-pass signal falls from 0.527 to 0.486 L* in Mix. That includes grain, speech and codec variation. It cannot establish identity or eliminate all flicker. The maximum step in mean luma of the wall patch is 0.204 levels versus 0.210. The 5th percentile stereo RMS over 50 ms rises from -44.14 to -41.20 dBFS in F and Mix. These results cover only this 15-second shot. No booth playback test.

## Reproduction

Use the V23I scene and V22 audio assets. Run from the repository root in the existing local review environment with FFmpeg, OpenCV, NumPy, soundfile and PyTorch. Choose available GPU indices on the XE7740. The render uses the shared finish installed with V23 and reads the V21–23 directories.

```bash
EXP=$PWD/experiments/scene_backgrounds/london_e5_v24
JOB=$PWD/artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v24
REMOTE=/data/scene-dec10/scenes/london-e5-v24
mkdir -p "$JOB"
(cd "$JOB" && python "$EXP/track.py")
rsync -a --exclude __pycache__ "$EXP/" "$EXP/../london_e5_v23/fall.py" "$EXP/../london_e5_v22/warehouse.png" "$JOB/badge.npy" "xe7740:$REMOTE/"
ssh xe7740 "cd $REMOTE && bash run.sh V24A 1 V24B 2 V24C 4 V24E 5 && bash run.sh V24D 6 V24Mix 7"
rsync -a "xe7740:$REMOTE/V24*.mp4" "xe7740:$REMOTE/V24*.scene.json" "$JOB/"
PYTHONPATH=$PWD/shared:$EXP:$EXP/../london_e5_v23 python -m pytest -q "$EXP/test_variants.py" "$EXP/../london_e5_v23/test_study.py"
(cd "$JOB" && python "$EXP/review.py" base A B C D E F Mix report)
```
