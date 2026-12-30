# London E5 V4 still comparisons

Run from artifacts/review/scene-dec10/london-wan-stills/london-e5-05. Set scripts to the absolute path of this experiment folder. Use the existing E5 r3 folder and the r2/gain.csv exposure curve. Source frames 562–686 use the native-accent Gujarati V2 clip and its original 85% placement. The control is r3/E5-L.mp4.

1. Run python3 "$scripts/prepare.py" to make r4/job from the V3 scripts.
2. Place the job files with the unchanged r3/job/bg.mp4 and r3/job/new85.mp4 in a separate directory under /data/scene-dec10/scenes on the XE7740. Run bash run.sh in that folder using an available GPU. run.sh defaults to device 1.
3. Fetch result-{L,A,B,C}.mp4 into r4. Compare result-L.mp4 to r3/result-L.mp4 before finishing. Both encoded controls had SHA-256 1ceb3b93371cf009d2a1bbd12a3681f6f06d204b87996e5a97920d50b4ae89d4 in the original run.
4. Run python3 "$scripts/finish.py" and python3 "$scripts/sheets.py" with NumPy, OpenCV and FFmpeg available. Copy compare.html into r4/stills and open locally.

A and B are isolated changes from L. C applies both linear gains before compositing, adjusts coverage at the existing hair edge and uses a shared mild optical blur and grain. The face protection mask reduces gain changes over eyes, brows and lips. The lighting field is estimated from the E5 plate and existing surface normals. Independent H.264 encodes can cause small differences away from the treatment.

## Half facial grain

Run python3 "$scripts/half.py" from the same scene folder. Copy r4/half/job into its own remote directory with the same new85.mp4 and bg.mp4 inputs and run bash run.sh there. Compare result-C.mp4 with the earlier result-C.mp4, then fetch result-H.mp4 to r4/half. Run python3 r4/half/finish.py followed by python3 "$scripts/half_review.py". The H pass halves the added noise amplitude using the tracked face oval with a four-pixel Gaussian transition. The other V4C terms, random samples and finishing steps are shared. The PNG comparisons use decoded delivered frames, so small encoding differences are possible outside the oval.
