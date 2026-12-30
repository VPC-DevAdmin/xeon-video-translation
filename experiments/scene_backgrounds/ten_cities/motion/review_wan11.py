"""Run in near-tram/wan-b-11 beside the unmodified 10C control."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import audit
from review_line2 import label
from review_wan06 import writer
from review_wan08 import review
from review_wan10 import column, tile

KEYS = ["10C", "11T", "11A", "11B", "11C", "11D", "11Mix"]
TITLES = [
    "10C   Baseline",
    "11T   Traffic",
    "11A   Ambient",
    "11B   Cooler fill",
    "11C   Practicals",
    "11D   Promenade",
    "11Mix   Combined",
]
FILES = [Path("../wan-b-10/Budapest-10C-English.mp4")] + [
    Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]
]
CONTROL = "c668c8d92dfa5b7da3ac85413ccc71411d6ded26d0b83b403b1957ca4d3a6588"
REGIONS = {
    "sky": (360, 16, 460, 42),
    "head_left": (721, 159, 784, 331),
    "head_right": (1035, 159, 1098, 331),
    "hill": (1283, 74, 1599, 144),
    "quay": (145, 361, 556, 519),
    "bridge": (1651, 327, 1712, 369),
    "forehead": (851, 173, 958, 214),
    "collar": (1005, 442, 1017, 455),
    "pavement": (235, 1038, 430, 1070),
}


def verify():
    logs = {}
    base = json.loads(Path("../wan-b-10/C/pipeline.json").read_text())
    records = Path("T/traffic.csv").read_bytes()
    for key in KEYS[1:]:
        folder = Path(key[2:])
        m = json.loads((folder / "Budapest.scene.json").read_text())
        p = json.loads((folder / "pipeline.json").read_text())
        assert p["worker"] == m["treatment"]["name"]
        assert p["control"] == m["treatment"]["base_plate"]
        assert m["treatment"]["source_plate"] == base["control"]
        for k in (
            "city_sigma_native",
            "input_frames",
            "checked_frames",
            "unique_motion_frames",
            "ordered_once_per_input",
            "city_focus_calls",
        ):
            assert p[k] == base[k], k
        assert p["deck_changes"] == 360 and p["city_focus_calls"] == 1
        assert p["lighting"] == ("ABCD" if key == "11Mix" else key[2:])
        assert (folder / "traffic.csv").read_bytes() == records
        for name, sha in m["source_assets"].items():
            if name.startswith(("wan09_", "wan10_", "wan11_", "motion_near.")):
                assert (
                    hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()
                    ).hexdigest()
                    == sha
                ), name
        logs[key] = p
    rows = np.loadtxt("T/traffic.csv", delimiter=",")
    assert len(np.unique(rows[:, 0])) == 360
    steps = []
    for lane, car in np.unique(rows[:, 1:3], axis=0):
        path = rows[(rows[:, 1] == lane) & (rows[:, 2] == car)]
        assert (np.diff(path[:, 0]) == 1).all()
        assert np.allclose(np.diff(path[:, 3]), (-0.052 if lane else 0.047) / 24)
        dx = np.diff(path[:, 4])
        assert np.all(dx * (-1 if lane else 1) > 0)
        steps.append(
            [
                int(lane),
                int(car),
                int(path[0, 0]),
                int(path[-1, 0]),
                round(float(dx.min()), 3),
                round(float(dx.max()), 3),
            ]
        )
    logs["paths_lane_id_first_last_min_dx_max_dx"] = steps
    Path("pipeline.json").write_text(json.dumps(logs, indent=2))


def traffic():
    idx = [0, 1, -1]
    sources = [
        cv.VideoCapture(str(FILES[i]), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for i in idx
    ]
    movie = writer("Traffic", 1920, 1080, FILES[0])
    board = np.full((1080, 1920, 3), 23, np.uint8)
    for i, k in enumerate(idx):
        label(board, TITLES[k] + "    /    2x", 14, 360 * i + 29)
    for n in range(360):
        for i, cap in enumerate(sources):
            ok, im = cap.read()
            assert ok
            y = i * 360 + 40
            board[y : y + 320] = cv.resize(
                im[336:496, 960:], (1920, 320), interpolation=cv.INTER_CUBIC
            )
        movie.stdin.write(board.tobytes())
        if n in (108, 136, 192, 221, 259, 320):
            cv.imwrite(f"Traffic-{n}.png", board)
    movie.stdin.close()
    for cap in sources:
        cap.release()
    assert movie.wait() == 0 and audit("Traffic.mp4") == audit(FILES[0])


def levels():
    stats = {}
    for k in ["reference", *KEYS]:
        im = (
            cv.resize(
                cv.imread("reference.png"), (1920, 1080), interpolation=cv.INTER_CUBIC
            )
            if k == "reference"
            else cv.imread(k + "-8s.png")
        )
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        d = {
            name: round(float(g[y:b, x:r].mean()), 2)
            for name, (x, y, r, b) in REGIONS.items()
        }
        d["beside_head"] = round((d["head_left"] + d["head_right"]) / 2, 2)
        d["upper_windows"] = round(
            float(np.partition(g[125:150, 636:724].ravel(), -150)[-150:].mean()), 2
        )
        stats[k] = d
    Path("levels.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    verify()
    review(
        keys=KEYS,
        titles=TITLES,
        files=FILES,
        digest=CONTROL,
        fields=("wan10",),
        assets=("wan07_city.py", "wan10_city.py"),
        workers=None,
        baseline_folder="C",
        column_fn=column,
        tile_fn=tile,
        layout=lambda t: np.vstack((np.hstack(t[:4]), np.hstack(t[4:]))),
    )
    levels()
    traffic()
    Path("Review.html").write_bytes(
        Path(__file__).with_name("wan11_review.html").read_bytes()
    )
