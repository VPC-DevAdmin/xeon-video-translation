# London E5 V7 flight test

The 15-second V7 test is in artifacts/review/scene-dec10/london-wan-stills/london-e5-05/v7/London-E5-V7-H.mp4. Run local commands from london-e5-05 with these scripts copied into v7. Requires FFmpeg, NumPy, OpenCV, the approved v5/clean.mp4 without actors, v5/wan/feed.png and peck1.json, v5/job/new85.mp4, and the existing Kawaguchi 85% matte for inspection. V5 and V6 remain intact.

## Reproduce the takes

Use the existing XE7740 directory /data/scene-dec10/scenes/london-e5-v7. The server's i2v3.py loads Wan2.2 I2V A14B and skips completed names. Both launch scripts use GPUs 0, 1, 2, 4, 5, 6 and 7. Verify availability before running.

1. Run `python3 v7/jobs.py`. Copy the PNG and P0–P6 JSON files from v7/wan and launch.sh to the remote directory. Run `bash launch.sh` there. Download p0-a.mp4 through p6-a.mp4 to v7/wan.
2. Run `python3 v7/extend.py`. This uses the airborne frames from P0, P1 and P3 as continuation inputs. Copy the new PNG and JSON files and extend.sh to the remote directory, run `bash extend.sh` there and retrieve P7–P13. Both batches use 81 frames per take at 16 fps and 40 steps.
3. Run `python3 v7/review.py` to make crop sheets and the bounding boxes used for keying. The selected frame indices are specific to the existing batch. P2 stayed too low and P6 receded. P10 and P11 approached standing poses in flight. P12 was an alternate.
4. Run `python3 v7/verify.py`, `python3 v7/preview.py 0 125 175 245` and `python3 v7/scene.py`. The preview is for placement only. Copy bg.mp4, composite.sh and finish.py to the remote directory and run `bash composite.sh` there with GPU 1 available. This verifies the V5 updated translation hash, uses frames 437–811 of the 85% matte and renders the V4C H variant with 50% facial grain using the new background.
5. Retrieve London-E5-V7-H.mp4 into v7. Run `python3 v7/qa.py` and `python3 v7/tracks.py`. The muted half-speed clip shows seconds 8–12.4, preserving each frame once. The black cells in the tracking sheet indicate an exited bird.

## Review

| Position | Launch | Wan takes | Last visible frame |
| --- | --- | --- | --- |
| Rear left | 9.20 s | P3 to P9 | 256 |
| By wall | 9.44 s | P0 to P7 | 255 |
| Nearest | 9.64 s | P1 to P8 | 263 |
| Right | 9.76 s | P0 facing right | 248 |

The actors share feeding performances P4 and P5 with different timing. The wall and right birds walk in opposite directions using P13. Three birds climb left. The fourth keeps its walking direction and exits right. It emerges from behind Parth between about 4.4 and 6 seconds. The walk and the launch meet at the same reference pose through the feeding sequence. The compositor supplies translation, scale, individual grade, shutter blur and contact shadows. Wan supplies the poses, wingbeats and steps. Airborne takes are played frame for frame at 25 fps to shorten the generated slow motion.

The ground sequence and sleeve occlusion are the strongest portions. The close bird has indistinct wing shapes and the more distant bird loses detail against the wall. P0 is shared by two birds. Reassess the flight crops at normal speed before adopting V7 as a final demo.
