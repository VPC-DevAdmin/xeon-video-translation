"""Review the rendered shots and the exact unobstructed surface streams."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import audit
from review_line2 import label
from review_wan06 import writer
from review_wan07 import masters
from review_wan12 import BUD, PAR, REF, REF_SHA, crops, score, view

KEYS = ["12Mix", "13A", "13B", "13C", "13D", "13E", "13Mix"]
LABELS = [
    "12Mix   Baseline",
    "13A   Broadband",
    "13B   Perspective",
    "13C   Faster ripples",
    "13D   Reflected lamps",
    "13E   Reflected colour",
    "13Mix   Combined",
    "Seine F   Benchmark",
]
FILES = [Path("../wan-b-12/Budapest-12Mix-English.mp4")] + [
    Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]
]
SHA = "b4f89b0b0c00758a2e766780cb8cf88fb1ae541869e7bcb445cf09362326eedd"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    assert digest(REF) == REF_SHA
    audit(REF)
    base = json.loads((FILES[0].parent / "Mix/pipeline.json").read_text())
    data = {}
    for k in KEYS[1:]:
        folder = Path(k[2:])
        manifest = json.loads((folder / "Budapest.scene.json").read_text())
        pipeline = json.loads((folder / "pipeline.json").read_text())
        assert pipeline["control"] == manifest["treatment"]["base_plate"]
        assert manifest["treatment"]["river_input"] == base["control"]
        for field in (
            "input_frames",
            "checked_frames",
            "ordered_once_per_input",
            "unique_motion_frames",
            "city_sigma_native",
            "lighting",
            "water_checks",
            "city_focus_calls",
        ):
            assert pipeline[field] == base[field]
        assert digest(folder / "Open.mp4") == manifest["treatment"]["open_sha256"]
        for f in (
            "wan12_water.py",
            "wan13_water.py",
            "motion_near.py",
            "motion_near.sh",
        ):
            src = Path(__file__).with_name(f)
            expected = manifest["source_assets"][f]
            if f == "motion_near.py" and digest(src) != expected:
                # Wan 14 added another presenter path to the same entry point.
                src = Path("../wan-b-14/proof/original.py")
            assert digest(src) == expected, f
        trace = np.loadtxt(folder / "river.csv", delimiter=",")
        assert np.array_equal(trace[:, 0], np.arange(360)) and np.isfinite(trace).all()
        data[k] = {
            **pipeline,
            "max_open_mean_step": float(abs(np.diff(trace[:, 1])).max()),
        }
    Path("pipeline.json").write_text(json.dumps(data, indent=2))
    return masters(
        KEYS,
        FILES,
        SHA,
        fields=("wan10", "wan11", "deck", "source_plate"),
        assets=("wan11_city.py", "wan10_city.py", "wan07_city.py"),
    )


def capture(path):
    r = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    assert r.get(5) == 24 and r.get(7) == 360
    return r


def spectra(patches):
    # Use the same filtering and taper as the independent 12Mix diagnosis.
    data = []
    for patch in patches:
        v = np.stack([cv.GaussianBlur(np.float32(a), (0, 0), 1.1) for a in patch])
        v -= v.mean(0)
        p = np.mean(
            abs(np.fft.rfft(v * np.hanning(len(v))[:, None, None], axis=0)) ** 2,
            axis=(1, 2),
        )
        freq = np.fft.rfftfreq(len(v), 1 / 24)
        p[0] = 0
        p /= p.sum()
        data.append(
            [
                p[freq > 1].sum() * 100,
                p[freq > 3].sum() * 100,
                freq[p.argmax()],
                100 * p.max(),
            ]
        )
    return np.median(data, axis=0).round(3).tolist()


def weave(patches):
    """Fraction of spatial power near the two reported 24 px wave vectors."""
    result = []
    for seq in patches:
        v = np.array(seq, dtype="f")
        v -= v.mean(0)
        _, h, w = v.shape
        v -= v.mean((1, 2), keepdims=True)
        v *= np.outer(np.hanning(h), np.hanning(w))
        p = (abs(np.fft.rfft2(v, s=(128, 128), axes=(1, 2))) ** 2).mean(0)
        yy = np.fft.fftfreq(128)[:, None]
        xx = np.fft.rfftfreq(128)[None, :]
        mask = (np.hypot(xx, yy) > 1 / 42) & (np.hypot(xx, yy) < 1 / 5)
        lobes = (np.hypot(xx - 0.0136, abs(yy) - 0.0394) < 0.014) & mask
        result.append(100 * p[lobes].sum() / p[mask].sum())
    return round(float(np.median(result)), 2)


def openings(img, title, paris, n):
    tile = np.full((270, 960, 3), 22, np.uint8)
    label(tile, title, 12, 30)
    if n < 78:
        label(tile, "Full view until 3.25 s", 595, 30)
        tile[40:265, 280:680] = cv.resize(img, (400, 225), interpolation=cv.INTER_AREA)
        return tile
    label(tile, "3 separate gaps   /   5x", 585, 30)
    regions = [PAR[i] for i in (0, 2, 4)] if paris else BUD[:3]
    for i, (x, y, r, b) in enumerate(regions):
        cx, cy = (x + r) // 2, (y + b) // 2
        patch = img[cy - 22 : cy + 22, cx - 31 : cx + 31]
        tile[40:260, 5 + 320 * i : 315 + 320 * i] = cv.resize(
            patch, (310, 220), interpolation=cv.INTER_CUBIC
        )
    return tile


def open_check(patches):
    v = np.stack(patches).astype("f")
    v -= v.mean(0)

    def c(a, b):
        return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))

    def width(z):
        return next((i for i in range(1, 44) if c(z[:, :, :-i], z[:, :, i:]) < 0.5), 44)

    # Average spatial power over time, excluding the first two x bins.
    window = np.outer(np.hanning(v.shape[1]), np.hanning(v.shape[2]))
    spectrum = np.mean(abs(np.fft.rfft2(v * window, axes=(1, 2))) ** 2, axis=0)
    spectrum = np.fft.fftshift(spectrum, axes=0)
    power = spectrum.copy()
    power[:, :2] = 0
    step = np.abs(np.diff(v, axis=0)).mean((1, 2))
    return {
        "x_half_px": width(v),
        "y_half_px": width(v.transpose(0, 2, 1)),
        "spectral_peak_pct": round(float(100 * power.max() / power.sum()), 2),
        "max_step_vs_median": round(float(step.max() / np.median(step)), 2),
    }


def main():
    cv.setNumThreads(2)
    audio = check()
    readers = [capture(f) for f in [*FILES, REF]]
    clear = [capture(Path(k[2:]) / "Open.mp4") for k in KEYS[1:]]
    movies = {
        k: writer(k, 1920, 1080, FILES[0])
        for k in ["12Mix-vs-" + v for v in KEYS[1:]]
        + ["River", "Open-river", "Open-detail", "Clear-gaps"]
    }
    series = [[[] for _ in (PAR if i == 7 else BUD)] for i in range(8)]
    tiles = [[[], []] for _ in clear]
    faces = []
    rail = []
    for n in range(360):
        shots = [r.read()[1] for r in readers]
        raw = [r.read()[1] for r in clear]
        assert all(x is not None for x in shots) and all(
            x.shape == (200, 1920, 3) for x in raw
        )
        faces.append([im[140:342, 845:985].mean() for im in shots[:-1]])
        rail.append([im[618:628, 195:430].mean() for im in shots[:-1]])
        panels = []
        strip = []
        gaps = []
        for i, (img, title) in enumerate(zip(shots, LABELS, strict=True)):
            if n >= 78:
                for arr, (x, y, r, b) in zip(
                    series[i], PAR if i == 7 else BUD, strict=True
                ):
                    arr.append(cv.cvtColor(img[y:b, x:r], cv.COLOR_BGR2GRAY))
            panels.append(view(img, title, i == 7))
            strip.append(crops(img, title, i == 7))
            gaps.append(openings(img, title, i == 7, n))
        for i, k in enumerate(KEYS[1:], 1):
            board = np.hstack([panels[0], panels[i], panels[7]])
            movies["12Mix-vs-" + k].stdin.write(board.tobytes())
            if n == 192:
                cv.imwrite("comparison-" + k + ".png", board)
        grid = np.vstack(
            [
                np.hstack([strip[i], strip[j]])
                for i, j in [(0, 7), (1, 2), (3, 4), (5, 6)]
            ]
        )
        movies["River"].stdin.write(grid.tobytes())
        gap_view = np.vstack(
            [np.hstack([gaps[i], gaps[j]]) for i, j in [(0, 7), (1, 2), (3, 4), (5, 6)]]
        )
        movies["Clear-gaps"].stdin.write(gap_view.tobytes())
        if n == 192:
            cv.imwrite("Clear-gaps.png", gap_view)
        open_grid = np.full((1080, 1920, 3), 20, np.uint8)
        for i, f in enumerate(raw):
            # Arrange A/B/C above D/E/Mix in two rows of three crops.
            j, k = divmod(i, 3)
            tile = open_grid[j * 540 : j * 540 + 540, k * 640 : k * 640 + 640]
            label(tile, LABELS[i + 1], 12, 32)
            for x, y in [(165, 44), (1210, 296)]:
                tile[y : y + 244] = cv.resize(
                    f[22:185, x : x + 428], (640, 244), interpolation=cv.INTER_CUBIC
                )
            for idx, y in enumerate([22, 124]):
                tiles[i][idx].append(
                    cv.cvtColor(f[y : y + 54, 140:620], cv.COLOR_BGR2GRAY)
                )
        movies["Open-river"].stdin.write(open_grid.tobytes())
        detail = np.full((1080, 1920, 3), 20, np.uint8)
        for i, idx in enumerate([2, 4, 5]):
            row = detail[i * 360 : i * 360 + 360]
            label(row, LABELS[idx + 1] + "    /    quay", 14, 29)
            label(row, "Bridge", 984, 29)
            for j, x in enumerate((138, 1204)):
                row[40:, j * 964 : j * 964 + 956] = cv.resize(
                    raw[idx][22:182, x : x + 478],
                    (956, 320),
                    interpolation=cv.INTER_CUBIC,
                )
        movies["Open-detail"].stdin.write(detail.tobytes())
        if n == 192:
            cv.imwrite("River.png", grid)
            cv.imwrite("Open-river.png", open_grid)
            cv.imwrite("Open-detail.png", detail)
        if n % 60 == 0:
            print(n, flush=True)
    for r in readers + clear:
        assert not r.read()[0]
        r.release()
    for name, p in movies.items():
        p.stdin.close()
        assert p.wait() == 0 and audit(name + ".mp4") == audio, name
    result = {}
    for i, k in enumerate([*KEYS, "Seine F"]):
        values = [score(s) for s in series[i]]
        stats = {
            m: round(float(np.median([s[m] for s in values[:6]])), 3) for m in values[0]
        }
        stats.update(
            dict(
                zip(
                    ["pct_over_1hz", "pct_over_3hz", "dominant_hz", "peak_pct"],
                    spectra(series[i][:6]),
                    strict=True,
                )
            )
        )
        stats["old_wave_band_pct"] = weave(series[i][:6])
        if i < 7:
            for title, d in [("face", faces), ("rail", rail)]:
                a = np.array(d)
                stats[title + "_max_mean_change_vs_control"] = round(
                    float(abs(a[:, i] - a[:, 0]).max()), 3
                )
        result[k] = {"medians": stats, "regions": values}
        if 0 < i < 7:
            result[k]["open_far_near"] = [open_check(seq) for seq in tiles[i - 1]]
        print(k, stats, flush=True)
    Path("Water.json").write_text(json.dumps(result, indent=2))
    Path("Review.html").write_bytes(
        Path(__file__).with_name("wan13_review.html").read_bytes()
    )


if __name__ == "__main__":
    main()
