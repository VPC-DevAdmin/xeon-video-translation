# London E5 V5c landing test

Copy these Python files into v5c/ under the existing london-e5-05 scene directory. Run from london-e5-05 with the V5 Wan takes, V5 analysis helpers, r2 assets, full presenter master at v5/original.mp4 and V5b control in place.

    python3 v5c/check.py
    python3 v5c/scene.py
    python3 v5c/finish.py
    python3 v5c/compare.py

At 25 fps the rail contacts are frames 100 and 128, and the pavement contacts are 219 and 269. The anchor stops at contact. The final Wan braking stroke continues while the body compresses and the registered resting pose takes over through frame +9. Both birds reuse land1. Check for repeated wing motion and feather softness during the fold.

contacts.mp4 plays each frame once at 10 fps. inspection.png shows each landing at offsets -4, -2, 0, 2, 4, 6, 9 and 11.
