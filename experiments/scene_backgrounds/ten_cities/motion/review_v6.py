"""Run from the v6 review folder with matching worker inputs under wan/."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from comparisons import FONT
from plume import run
from review import BASE, FF, REF, camera, packet, same_clock
from verify import digest

TRIALS = {
    "T": "Trafalgar",
    "P": "Prague",
    "A": "Budapest",
    "B": "Budapest",
    "C": "Budapest",
    "D": "Budapest",
    "D2": "Budapest",
    "D3": "Budapest",
    "D4": "Budapest",
    "D5": "Budapest",
    "D6": "Budapest",
}


def movie(folder, city):
    return str(Path(folder, city + "-English.mp4"))


def verify(trial):
    city = TRIALS[trial]
    record = json.loads(Path(trial, city + ".scene.json").read_text())
    assert Path(trial, "trial.txt").read_text().strip() == trial
    for k in ("start", "analysis", "windows", "detail", "restoration"):
        assert REF[k] == record[k]
    assert record["profile"]["scale"] == 1
    for k, sha in record["source_assets"].items():
        if k.endswith(".npy"):
            assert REF["source_assets"][k] == sha
        else:
            assets = (
                Path(trial, "wan")
                if trial in ("C", "D", "D2", "D3", "D4", "D5", "D6")
                else Path("wan")
            )
            assert digest(Path(trial if k == "trial.txt" else assets, k)) == sha, k
    file = movie(trial, city)
    assert same_clock(file) and packet(file) == packet(BASE)


def frames(path, rect, skip=0):
    cap = cv.VideoCapture(path)
    x, y, w, h = rect
    series = []
    for n in range(360):
        ok, f = cap.read()
        assert ok
        if n < skip:
            continue
        z, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        p = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        p[:, 2] += [dx, dy] + p[:, :2] @ np.float64([x, y])
        lum = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        series.append(
            cv.warpAffine(lum, p, (w, h), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP)
        )
    cap.release()
    return np.float32(series)


def water(path, seine=False):
    a = frames(path, (0, 420, 490, 510), 168)
    x, y = (154, 696) if seine else (109, 736)
    p = a[:, y - 425 : y - 414, x - 42 : x + 42].mean((0, 1))
    # First bright-to-dark crossing on the left of a single post.
    fall = (p[:8].mean() - p) / (p[:8].mean() - p[24:58].min())

    def crossing(target):
        i = np.flatnonzero(fall > target)[0]
        return i - 1 + (target - fall[i - 1]) / (fall[i] - fall[i - 1])

    region = a[:, 16:121, 30:455] if seine else a[:, 184:224, 175:428]
    return {
        "edge_px": crossing(0.9) - crossing(0.1),
        "water_temporal_sd": region.std(0).mean(),
        "water_adjacent_mad": np.median(abs(np.diff(region, axis=0)).mean((1, 2))),
    }


def danube(path):
    """Test for repeated motion one V6A fold apart, beyond the moving boat."""
    stats = water(path)
    # Same image coordinate system as the other measurements. Keep clear
    # of the outer post, presenter, boat and shadows on the kerb.
    for name, x, width in (("left", 174, 258), ("right", 1738, 148)):
        stack = frames(path, (x, 604, width, 303), 168)
        stack -= stack.mean(0)
        # 2 pi / 0.054 at 941 lines = 133.54 pixels in the delivery.
        bands = []
        for top, height in ((0, 40), (104, 54)):
            a = stack[:, top : top + height]
            b = stack[:, top + 134 : top + height + 134]
            bands.append(
                {
                    "repeat_corr": (a * b).mean()
                    / np.sqrt((a * a).mean() * (b * b).mean()),
                    "upper_sd": a.std(0).mean(),
                    "lower_sd": b.std(0).mean(),
                }
            )
        stats[name] = bands
    return stats


def weir(path):
    result = {}
    for side, l, r in (("left", 25, 453), ("right", 1414, 1639)):
        a = frames(path, (l, 420, r - l, 200))
        x, y = np.meshgrid(np.arange(r - l, dtype="f"), np.arange(48, 117, dtype="f"))
        strip = np.array(
            [cv.remap(f, x, y + 0.049 * (x + l), cv.INTER_LINEAR) for f in a]
        )
        m = strip.mean(2)
        # One row measured along the fall. Report maximum-gradient location
        # separately to distinguish a moving edge from an exposure pulse.
        g = np.diff(m, axis=1)
        peak = g.mean(0).argmax()
        start = max(0, peak - 5)
        weights = np.maximum(g[:, start : peak + 6], 0)
        height = (
            weights @ np.arange(weights.shape[1]) / np.maximum(weights.sum(1), 1e-6)
        )
        result[side] = {
            "row_sd": m[:, 29].std(),
            "crest_sd_px": height.std(),
            "texture_sd": strip[:, 24:36].std(0).mean(),
        }
    return result


def fountain(path):
    a = frames(path, (0, 450, 475, 225))
    # Lower right curtain. Estimate downward travel over three frames
    # after removing static texture for each one-second window.
    offsets = []
    activity = []
    for b in np.split(a[:, 71:141, 150:184], 15):
        b = b - b.mean(0)
        corr = []
        for d in range(18):
            u = b[:-3, 5:51]
            v = b[3:, 5 + d : 51 + d]
            corr.append((u * v).mean() / np.sqrt((u * u).mean() * (v * v).mean()))
        offsets.append(int(np.argmax(corr)))
        activity.append(np.mean(np.diff(b, axis=0) ** 2) ** 0.5)
    post = a[:60, 109:133, 377:391]
    return {
        "jet": run(path),
        "curtain_step_rms": activity,
        "curtain_step_cv": np.std(activity) / np.mean(activity),
        "curtain_3f_travel_px": offsets,
        "bus_column_step_p95": np.percentile(abs(np.diff(post.mean(1), axis=1)), 95),
    }


def grid(title, items):
    cmd = FF.copy()
    filters = []
    for i, (folder, city, crop, label) in enumerate(items):
        cmd += ["-i", movie(folder, city)]
        filters.append(
            f"[{i}:v]{crop}scale=960:540:flags=lanczos,setsar=1,pad=960:580:0:40:color=0x101d2a,drawtext=fontfile='{FONT}':text='{label}':fontcolor=0xffdea0:fontsize=21:x=22:y=9[c{i}]"
        )
    filters.append(
        "[c0][c1][c2][c3]xstack=inputs=4:layout=0_0|960_0|0_580|960_580[grid]"
    )
    output = title + ".mp4"
    sp.run(
        cmd
        + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[grid]",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )
    assert same_clock(output) and packet(output) == packet(BASE)
    sp.run(
        FF + ["-ss", "1.35", "-i", output, "-frames:v", "1", title + ".png"], check=True
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "water":
            items = [
                ("../v4", "SeineF", "", "Seine F   /   Benchmark"),
                ("../v4", "Budapest", "", "Budapest   /   V4"),
                ("A", "Budapest", "", "V6A   /   Lighter rail blur"),
                ("B", "Budapest", "", "V6B   /   Stronger rail blur"),
            ]
            measure = lambda p: water(p, "SeineF" in p)
        elif job == "danube":
            items = [
                (
                    trial,
                    "Budapest",
                    f"crop=704:396:{x}:566,",
                    f"V6{trial}   /   {side} rail",
                )
                for x, side in ((0, "Left"), (1216, "Right"))
                for trial in ("A", "C")
            ]
            measure = danube
        elif job == "motion":
            items = [
                (folder, TRIALS[key], crop, TRIALS[key] + "   /   " + label)
                for key, crop in (
                    ("T", "crop=512:288:0:410,"),
                    ("P", "crop=896:504:1024:416,"),
                )
                for folder, label in (("../v5", "V5"), (key, "V6"))
            ]
            measure = lambda p: fountain(p) if "Trafalgar" in p else weir(p)
        else:
            raise ValueError(job)
        for folder, _, _, _ in items:
            if folder in TRIALS:
                verify(folder)
        stats = {
            path: measure(path)
            for path in dict.fromkeys(
                movie(folder, city) for folder, city, _, _ in items
            )
        }
        Path(job + ".json").write_text(json.dumps(stats, indent=2, default=float))
        grid(job, items)
