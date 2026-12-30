# E5 V7b departure review

Use the existing V7 scene directory and source takes. Copy these scripts into v7b alongside v7 under london-e5-05. Run from london-e5-05.

    python3 v7b/verify.py
    python3 v7b/scene.py
    python3 v7b/finish.py
    python3 v7b/qa.py
    python3 v7b/compare.py
    python3 v7b/tracks.py

The scripts require the V7 H render, v7/bird0.csv through bird3.csv from the V7 verification pass, the source takes and bounds, clean V5 plate, gain, 85% presenter matte and matching new85 audio. The local finishing pass replaces the combined old and new flight areas behind the matte and re-encodes the video. The half-speed comparison shows both sides of the terrace with the central presenter area cropped out.

V7b retains the ground performances and launch timing. The three left birds pitch up before accelerating over the parapet. The right bird continues the P0 launch with P7, banks toward the camera and exits above the window. The initial V7 exit through the right edge has been removed.

The verification uses the entire keyed silhouette and an approximate rail line in 1920×1080 coordinates with an eight-pixel margin. The rear, wall and nearest birds first clear this line on frames 240, 247 and 254. V7 cleared it on 244, 251 and 256 respectively. The right bird stays left of the doorway and passes left of the steel bracket. These checks measure the projected paths only. The right climb is steep and the source wing motion remains soft.
