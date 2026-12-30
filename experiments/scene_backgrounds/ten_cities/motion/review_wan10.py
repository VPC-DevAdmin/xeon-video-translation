"""Build matched Wan 10 reviews in wan-b-10 with the wan-b-08 control beside it."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_line2 import label
from review_wan08 import review
from review_wan09 import DIGEST

KEYS = ["08Mix", "10A", "10B", "10C", "10D", "10Mix"]
TITLES = [
    "08Mix   Baseline",
    "10A   Bridge",
    "10B   Waterfront",
    "10C   Common lens",
    "10D   Atmosphere",
    "10Mix   Combined",
]
FILES = [Path("../wan-b-08/Budapest-08Mix-English.mp4")] + [
    Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]
]
AREAS = {
    "tower": (1608, 136, 1908, 367),
    "underside": (1286, 448, 1530, 487),
    "pier": (1560, 476, 1783, 542),
    "quay": (130, 398, 557, 517),
    "palace": (8, 132, 585, 254),
    "hill": (1283, 65, 1599, 143),
}


def column(img, title, still=False):
    src = cv.resize(img, (1920, 1080), interpolation=cv.INTER_CUBIC) if still else img
    board = np.full((1080, 640, 3), 23, np.uint8)
    label(board, title, 14, 30)
    board[42:402] = cv.resize(src, (640, 360), interpolation=cv.INTER_AREA)
    # Keep the tower crown and the entire foundation in a common view.
    board[407:740] = cv.resize(
        src[106:606, 960:], (640, 333), interpolation=cv.INTER_AREA
    )
    board[745:] = cv.resize(src[73:576, :960], (640, 335), interpolation=cv.INTER_AREA)
    return board


def tile(img, title):
    b = np.full((540, 480, 3), 23, np.uint8)
    label(b, title, 12, 30)
    b[42:338] = img[296:592, 1440:]
    b[342:] = img[352:550, 110:590]
    return b


def layout(t):
    return np.vstack((np.hstack(t[:4]), np.hstack(t[4:] + t[:1])))


def transitions(im):
    """Estimate isolated 10-90 transitions along the local gradient. Proxy only."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    g = cv.GaussianBlur(gray, (0, 0), 1)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=0.125)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=0.125)
    mag = np.hypot(gx, gy)
    # Sparse, separated local maxima. Reject overlapping bright lamp cores.
    v, u = np.where((mag == cv.dilate(mag, np.ones((7, 7), "uint8"))) & (mag > 2.6))
    keep = (u >= 11) & (v >= 11) & (u < im.shape[1] - 11) & (v < im.shape[0] - 11)
    v, u = v[keep], u[keep]
    if not len(u):
        return None, 0
    offsets = np.arange(-9, 9.1, 0.25, dtype="f")
    dist = offsets[None, :] / mag[v, u, None]
    samples = cv.remap(
        gray,
        (u[:, None] + dist * gx[v, u, None]).astype("f"),
        (v[:, None] + dist * gy[v, u, None]).astype("f"),
        cv.INTER_LINEAR,
    )
    widths = []
    for a in samples:
        lo, hi = a[:10].mean(), a[-10:].mean()
        if hi - lo < 22 or hi > 224 or np.ptp(a) > 1.22 * (hi - lo):
            continue
        profile = np.maximum.accumulate((a - lo) / (hi - lo))
        x, y = np.interp([0.1, 0.9], profile, offsets)
        if -8 < x < 0 < y < 8:
            widths.append(y - x)
    return (round(float(np.median(widths)), 2) if widths else None), len(widths)


def analyze():
    frames = [
        cv.resize(
            cv.imread("reference.png"), (1920, 1080), interpolation=cv.INTER_CUBIC
        )
    ]
    frames += [cv.imread(k + "-8s.png") for k in KEYS]
    data = {}
    for k, frame in zip(["reference", *KEYS], frames, strict=True):
        data[k] = {}
        for area, (x, y, r, b) in AREAS.items():
            region = frame[y:b, x:r]
            w, count = transitions(region)
            g = cv.cvtColor(region, cv.COLOR_BGR2GRAY).astype("f")
            detail = (
                cv.GaussianBlur(g, (0, 0), 1.25) - cv.GaussianBlur(g, (0, 0), 3.25)
            ).std()
            data[k][area] = {
                "width_px": w,
                "samples": count,
                "mid_detail": round(float(detail), 2),
            }
    Path("focus.json").write_text(json.dumps(data, indent=2))
    board = np.full((980, 1728, 3), 23, np.uint8)
    for i, (title, src) in enumerate(
        zip(
            ("Reference still", "08Mix   Baseline", "10Mix   Combined"),
            [frames[0], frames[1], frames[-1]],
            strict=True,
        )
    ):
        b = board[:, i * 576 : i * 576 + 576]
        label(b, title, 12, 31)
        b[44:514] = src[130:600, 1344:]
        b[520:] = src[94:554, 4:580]
    cv.imwrite("Focus.png", board)


def verify():
    logs = {}
    for k in KEYS[1:]:
        folder = Path(k[2:])
        m = json.loads((folder / "Budapest.scene.json").read_text())
        info = json.loads((folder / "pipeline.json").read_text())
        assert (
            info["worker"] == m["treatment"]["name"]
            and info["control"] == m["treatment"]["base_plate"]
        )
        assert (
            info["input_frames"] == info["checked_frames"] == 375
            and info["unique_motion_frames"] == 360
        )
        assert info["ordered_once_per_input"] == [
            "light",
            "background",
            "camera",
            "grain",
        ]
        assert (
            info["city_focus_calls"] == int(k != "10D")
            and info["max_delta_below_row624"] == 0
        )
        for name, sha in m["source_assets"].items():
            if name.startswith(("wan09_", "wan10_", "motion_near.")):
                assert (
                    hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()
                    ).hexdigest()
                    == sha
                ), name
        logs[k] = info
    Path("pipeline.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    verify()
    review(
        keys=KEYS,
        titles=TITLES,
        files=FILES,
        digest=DIGEST,
        fields=(),
        assets=("wan07_city.py",),
        workers=None,
        baseline_folder="Mix2",
        column_fn=column,
        tile_fn=tile,
        layout=layout,
    )
    analyze()
    Path("Review.html").write_bytes(
        Path(__file__).with_name("wan10_review.html").read_bytes()
    )
