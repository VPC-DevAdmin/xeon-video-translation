"""Read only. Run from motion with the review motion root as the argument."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from edges_v9 import spread


def measure(frame, case):
    g = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype("f")
    assert g.shape == (1080, 1920)
    # Sample clean short sections, perpendicular to the skyline.
    if case == "SeineF":
        city = [
            spread(g[120:183, x - 3 : x + 4].T, 15)
            for x in (1122, 1168, 1320, 1340, 1390, 1400)
        ]
        rail = [
            spread(g[551:595, x - 4 : x + 5].T, 9) for x in (197, 338, 425, 1418, 1506)
        ]
    elif case == "reference":
        city = [spread(g[76:84, x - 23 : x + 24], 15) for x in (162, 244)]
        rail = [
            spread(g[612:658, x - 4 : x + 5].T, 9) for x in (206, 335, 426, 1420, 1510)
        ]
    elif case == "V9b":
        city = [spread(g[88:98, x - 21 : x + 22], 16) for x in (192, 264)]
        rail = []
        for x in (42, 325, 360, 457, 1460, 1510, 1760, 1830):
            y = round(509 + (610 - 443) * (1920 / 1672) * (1 - (x - 960) / 4612))
            rail.append(spread(g[y - 17 : y + 18, x - 6 : x + 7].T, 9))
    else:
        city = [spread(g[78:85, x - 22 : x + 23], 15) for x in (184, 259)]
        rail = [
            spread(g[y - 17 : y + 18, x - 4 : x + 5].T, 9)
            for x, y in (
                (197, 643),
                (338, 641),
                (425, 641),
                (1418, 631),
                (1506, 630),
                (1623, 629),
            )
        ]
    # Keep regions away from presenter, even during head movement. Mask out
    # highlights and their immediate surroundings in a second measurement.
    mid = cv.GaussianBlur(g, (0, 0), 1) - cv.GaussianBlur(g, (0, 0), 4)
    light = (g > 145) & (frame[:, :, 2].astype("f") - frame[:, :, 0] > 26)
    clean = (
        cv.dilate(
            light.astype("uint8"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))
        )
        == 0
    )
    result = {"city_px": city, "rail_px": rail}
    # Use the variance-addition identity for Gaussian filters to predict
    # the response of the two measurement bands. No image is exported.
    if case == "18Mix":
        for sigma in (2.2, 2.35, 2.5, 3.0):
            variance = (sigma**2 - 1.88**2) * (1920 / 1672) ** 2
            for label, x in (("L", 605), ("R", 1085)):
                patch = g[130:360, x - 30 : x + 160]
                band = cv.GaussianBlur(
                    patch, (0, 0), np.sqrt(1 + variance)
                ) - cv.GaussianBlur(patch, (0, 0), np.sqrt(16 + variance))
                selection = clean[160:330, x : x + 130]
                result[f"projected_{sigma}_{label}"] = [
                    band[30:-30, 30:-30][selection].std()
                ]
    for k, x, r, y, b in (
        ("outer_L", 30, 450, 125, 330),
        ("outer_R", 1470, 1890, 125, 330),
        ("inner_L", 605, 735, 160, 330),
        ("inner_R", 1085, 1215, 160, 330),
    ):
        region = mid[y:b, x:r]
        result[k] = [region.std()]
        result[k + "_masked"] = [region[clean[y:b, x:r]].std()]
    return result


def report(frames, case):
    series = [measure(a, case) for a in frames]
    out = {}
    for k in series[0]:
        data = np.array([a[k] for a in series])
        out[k] = [round(float(np.nanmedian(data)), 2), int(np.isfinite(data).sum())]
    return out


def samples(path):
    cap = cv.VideoCapture(str(path))
    try:
        for i in range(360):
            if not cap.grab():
                raise RuntimeError(f"{path} at {i}")
            if i >= 84 and i % 12 == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"{path} at {i}")
                yield frame
    finally:
        cap.release()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    near = root / "near-tram"
    paths = {
        "V9b": root / "v9b/Budapest-English.mp4",
        "18Mix": near / "wan-b-18/Budapest-18Mix-English.mp4",
        "SeineF": near / "wan-b-13/SeineF-English.mp4",
    }
    results = {k: report(samples(p), k) for k, p in paths.items()}
    ref = cv.imread(str(near / "wan-b-10/reference.png"))
    results["reference"] = report(
        [cv.resize(ref, (1920, 1080), interpolation=cv.INTER_CUBIC)], "reference"
    )
    print(json.dumps(results, indent=2))
