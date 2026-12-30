"""Review the practical lighting under matched timing, camera and audio."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import lum, packet, publish
from review_d import comparison

NAMES = ["LoungeJ-English.mp4", "LoungeL-English.mp4"]
PATCHES = {
    "sconce": np.s_[254:313, 1795:1851],
    "lamp": np.s_[748:808, 131:223],
    "wall": np.s_[500:600, 1795:1853],
    "reflection": np.s_[727:774, 277:312],
    "sky": np.s_[210:320, 245:475],
    "collar": np.s_[537:545, 1266:1274],
    "forehead": np.s_[313:335, 1294:1350],
    "strap": np.s_[676:682, 1291:1297],
    "badge": np.s_[994:1000, 1334:1340],
    "watch": np.s_[858:864, 1529:1535],
    "sleeve": np.s_[666:751, 1564:1628],
    "sweater": np.s_[649:723, 1160:1235],
}


def sample(frame):
    y = lum(frame)
    residual = y - cv.GaussianBlur(y, (0, 0), 1)
    stats = {}
    for name, r in PATCHES.items():
        b, _, red = frame[r].mean((0, 1))
        stats[name] = [
            round(float(v), 2) for v in (y[r].mean(), red / b, residual[r].std())
        ]
    return stats


def review():
    a, b = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "JL"]
    for name in (
        "analysis",
        "detail",
        "start",
        "windows",
        "restoration",
        "motion",
        "plate_source",
        "aligned_sha256",
        "badge_sha256",
        "depth_sha256",
        "joinery_source",
    ):
        assert a[name] == b[name], name
    assert b["scene"] == "LoungeL" and b["profile"]["scale"] == 0.85
    assert b["profile"] == dict(a["profile"], grain=1.61)
    for k, v in a["integration"].items():
        assert b["integration"][k] == v
    assert (
        b["flush_trim_source"]
        == hashlib.sha256(
            Path(__file__).with_name("joinery_k.png").read_bytes()
        ).hexdigest()
    )
    publish("LoungeL")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    frames = {
        "J": "LoungeJ-101.png",
        "K": "LoungeK-window-concept.png",
        "L": "LoungeL-101.png",
    }
    still = {
        k: sample(cv.resize(cv.imread(f), (1920, 1080))) for k, f in frames.items()
    }
    print(still, flush=True)
    motion = []
    regions = ["lamp", "sconce", "wall", "reflection", "sky"]

    def observe(i, frames):
        motion.append([[lum(f[PATCHES[r]]).mean() for r in regions] for f in frames])

    comparison(
        NAMES,
        "JL",
        ("J   /   Original lighting", "L   /   Reflected light and flush window"),
        observe,
    )
    steps = np.abs(np.diff(motion, axis=0)).max(0).T
    result = {
        "fields": ["Y", "R/B", "Y high-pass sigma1 standard deviation"],
        "still": still,
        "max_step_J_L": dict(zip(regions, steps.tolist())),
    }
    print(result["max_step_J_L"])
    Path("lounge-l.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
