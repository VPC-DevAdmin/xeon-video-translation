"""Generate the five-second departure edit manifest on the raw 832x480 grid.

All indices are zero-based. Take ranges exclude stop. The late coupler needs
another two frames to clear the right edge after the red marker disappears.
"""

import json
import sys
from pathlib import Path

import numpy as np

from inspect_line2 import decode, steps

EXITS = {
    "exitD": (1, [499, 546, 569, 592, 640, 672, 702, 783, 809, 852]),
    "exitB": (14, [506, 519, 545, 565, 605, 632, 676, 730, 761, 811, 857]),
}


def build(exit_take):
    a = steps(decode("passC"))
    # Backward integration from the common rear guide. The driver doors
    # and bellows are better landmarks than yellow pixels before frame 44.
    side = [float(491 - a[i + 1 :, 3].sum()) for i in range(12, 65)]
    first, tail = EXITS[exit_take]
    positions = side + tail
    assert np.isfinite(positions).all() and np.all(np.diff(positions) > 0)
    # Smooth fit to B's rail projection with its rear guide at 2.25s.
    path = [round(491 + 18.6 * (i - 54) - 0.041 * (i - 54) ** 2, 2) for i in range(76)]
    assert positions[0] <= path[0] and positions[-1] >= path[-2] - 10
    offsets = [62, 62, 39, 21, -3, -6, -4, -23, -23, 20, 20]
    return {
        "ranges": [["passC", 12, 65], [exit_take, first, first + len(tail)]],
        "positions": positions,
        "path": path,
        "heights": [0, 104, 126, 154, 253, 285, 348, 369, 390, 405, 480],
        "roof": [97, 108],
        "rail": [417, 401],
        "sigma": 1.65,
        "contour": [
            [n] + [round(x + dx, 2) for dx in offsets] for n, x in enumerate(path)
        ],
        "collector": [630, 651, 672, 694, 714, 735, 755, 774, 794, 814, 834],
    }


if __name__ == "__main__":
    Path("line2.json").write_text(json.dumps(build(sys.argv[1]), indent=1))
