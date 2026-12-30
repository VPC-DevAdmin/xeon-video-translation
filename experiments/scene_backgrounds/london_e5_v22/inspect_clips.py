"""Build aligned three-way video strips and measure the individual deliveries."""

import json
import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from publish import ALL, BASE, FF, REF, packet, verify

LABELS = {
    "V22A": "Grain",
    "V22B": "Light and edges",
    "V22C": "Focus",
    "V22D": "Sky and river",
    "V22E": "Masonry",
    "V22F": "Sound",
    "V22Mix": "Combined",
    "V22Select": "Original wall",
    "V22Pier": "Pier repair",
}
# 512 x 344 inspection window. Fixed placement in both clips and the still.
WINDOWS = {
    "V22A": (1000, 120),
    "V22B": (1040, 230),
    "V22C": (209, 160),
    "V22D": (183, 0),
    "V22E": (1008, 0),
    "V22F": (1080, 240),
    "V22Mix": (1056, 210),
    "V22Select": (1056, 210),
    "V22Pier": (1000, 0),
}
TICKS = (0, 44, 63, 115, 175, 233, 246, 277, 313, 342, 359)
BRICKS = [(1030, 50, 1180, 150), (1300, 50, 1450, 150), (1530, 10, 1680, 155)]


def reader(stack, path):
    return stack.enter_context(
        sp.Popen(
            FF
            + [
                "-threads",
                "2",
                "-i",
                path,
                "-vf",
                "scale=in_color_matrix=bt709:out_range=full",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            stdout=sp.PIPE,
        )
    )


def header(w, label):
    bar = np.full((42, w, 3), (41, 30, 20), np.uint8)
    cv.putText(
        bar,
        label,
        (17, 29),
        cv.FONT_HERSHEY_SIMPLEX,
        0.68,
        (233, 240, 243),
        1,
        cv.LINE_AA,
    )
    return bar


def three(frame, label, window):
    x, y = window
    return np.vstack(
        [
            header(512, label),
            cv.resize(frame, (512, 288), interpolation=cv.INTER_AREA),
            frame[y : y + 344, x : x + 512],
        ]
    )


def still(frame, label):
    return np.vstack(
        [
            header(640, label),
            cv.resize(frame, (640, 360), interpolation=cv.INTER_AREA),
            frame[140:680, 990:1630],
            frame[0:210, 145:785],
            frame[518:698, 191:831],
        ]
    )


def lum(a):
    return a @ np.array([0.0722, 0.7152, 0.2126], dtype="f")


class Audit:
    def __init__(self):
        self.samples = {
            k: []
            for k in [
                "river",
                "seam",
                "bricks",
                "face",
                "eyes",
                "mouth",
                "chin",
                "static",
                "cheek",
                "shoulder",
                "hair",
                "branch",
            ]
        }
        self.first = None

    def push(self, f):
        out = self.samples
        out["river"].append(lum(f[620:665, 280:470]))
        band = lum(f[15:105, 403:435])
        out["seam"].append(band[:, 17:27].mean() - band[:, 4:9].mean())
        out["bricks"].append([lum(f[y:b, x:r]) for x, y, r, b in BRICKS])
        out["static"].append(lum(f[45:148, 1320:1390]).mean())
        crop = lum(f[210:570, 1140:1500])
        if self.first is None:
            self.first = crop[140:198, 110:235].copy()
        _, score, _, (u, v) = cv.minMaxLoc(
            cv.matchTemplate(crop, self.first, cv.TM_CCOEFF_NORMED)
        )
        if score < 0.65:
            raise ValueError(score)
        for name, (x, y, r, b) in {
            "face": (136, 98, 210, 130),
            "chin": (154, 288, 201, 302),
            "eyes": (116, 157, 232, 186),
            "mouth": (135, 238, 218, 271),
            "cheek": (229, 193, 250, 213),
        }.items():
            out[name].append(
                crop[v + y - 140 : v + b - 140, u + x - 110 : u + r - 110].copy()
            )
        # Compare dark edge colors at the same screen locations using the V21 track.
        for name, area in [
            ("hair", f[v + 144 : v + 168, u + 1124 : u + 1154]),
            ("shoulder", f[625:720, 1015:1110]),
        ]:
            a = area.astype("f")
            mask = (a[:, :, 1] < 54) & (a[:, :, 0] > a[:, :, 1]) & (a[:, :, 1] > 10)
            out[name].append(
                float(np.percentile((a[:, :, 0] - a[:, :, 1])[mask], 90))
                if mask.any()
                else 0.0
            )
        branch = f[:152, 210:403].astype("f")
        yy, xx = np.nonzero((branch[:, :, 2] - branch[:, :, 0]) > 25)
        out["branch"].append([xx.mean(), yy.mean()])

    def finish(self):
        z = self.samples
        d = np.array(z["river"])
        d -= d.mean(0)
        d = d[:, d.std(0) > 1.5]

        def corr(lag):
            a, b = d[:-lag], d[lag:]
            return float(np.mean(a * b) / np.sqrt(np.mean(a * a) * np.mean(b * b)))

        result = {
            "seam": float(np.median(z["seam"])),
            "water103": corr(103),
            "branch_range": np.ptp(z["branch"], axis=0).tolist(),
            "brick_step_max": float(abs(np.diff(z["static"])).max()),
        }
        for k in ["hair", "shoulder"]:
            result[k + "_blue"] = float(np.median(z[k]))
        noise = []
        for patch in zip(*z["bricks"]):
            a = np.asarray(patch)
            noise.append(float(np.median(np.diff(a, axis=0).std((1, 2))) / np.sqrt(2)))
        result["noise"] = noise
        for k in ["eyes", "mouth", "face", "chin", "cheek"]:
            s = np.stack(z[k])
            high = np.stack([a - cv.GaussianBlur(a, (0, 0), 1.15) for a in s])
            result[k] = {
                "texture": float(np.median(high.std((1, 2)))),
                "step": float(np.diff(high, axis=0).std((1, 2)).mean()),
                "p95": float(np.percentile(np.diff(high, axis=0).std((1, 2)), 95)),
            }
        return result


def run(name):
    path = Path(name + "-English.mp4")
    verify(path)
    title = name + "    /    " + LABELS[name]
    ref = cv.resize(cv.imread(str(REF)), (1920, 1080), interpolation=cv.INTER_CUBIC)
    window = WINDOWS[name]
    fixed = three(ref, "AI reference    /    still", window)
    out = name + "-comparison.mp4"
    cmd = FF + [
        "-f",
        "rawvideo",
        "-s",
        "1536x674",
        "-pix_fmt",
        "bgr24",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        path,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "13",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        out,
    ]
    audit = Audit()
    baseline = Audit() if name == "V22A" else None
    with ExitStack() as stack:
        streams = [reader(stack, p) for p in [BASE, path]]
        writer = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            left, right = [
                np.frombuffer(s.stdout.read(1080 * 1920 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for s in streams
            ]
            row = np.hstack(
                [
                    three(left, "V21    /    control", window),
                    three(right, title, window),
                    fixed,
                ]
            )
            writer.stdin.write(memoryview(row))
            if i == 115:
                cv.imwrite(
                    name + "-comparison.png",
                    np.hstack(
                        [
                            still(left, "V21    /    control"),
                            still(right, title),
                            still(ref, "AI reference    /    still"),
                        ]
                    ),
                )
                cv.imwrite(name + "-full.png", right)
                if baseline:
                    cv.imwrite("V21-full.png", left)
                    cv.imwrite("photo-full.png", ref)
            if i in TICKS and name == "V22Mix":
                cv.imwrite(f"pose-{i}.png", row)
            audit.push(right)
            if baseline:
                baseline.push(left)
        writer.stdin.close()
        assert writer.wait() == 0
        for s in streams:
            assert not s.stdout.read(1) and s.wait() == 0
    verify(out, (1536, 674))
    assert packet(out, "a") == packet(path, "a")
    for key, data in [(name, audit), ("V21", baseline)]:
        if data:
            v = data.finish()
            Path(key + "-measures.json").write_text(json.dumps(v, indent=2))
            print(key, v["seam"], v["water103"], v["noise"], flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    for n in sys.argv[1:] or ALL:
        run(n)
