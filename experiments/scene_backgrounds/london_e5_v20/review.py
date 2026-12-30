"""Evaluate decoded deliveries, including changes in protected regions."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver import BASE, ENC, FF, FILES, NAMES, verify
from reference import PHOTO, frame, stats

LABELS = [
    "V19Mix    control",
    "V20A    20%",
    "V20B    40%",
    "V20C    60%",
    "V20D    adaptive",
    "V20E    full face",
    "AI photo    still",
]
X, Y, W, H = 1140, 210, 360, 360
PATCHES = {
    "forehead": (136, 98, 210, 130),
    "cheek": (229, 193, 250, 213),
    "eyes": (116, 157, 232, 186),
    "mouth": (135, 238, 218, 271),
}


def panel(im, label):
    _h, w = im.shape[:2]
    bar = np.full((38, w, 3), (44, 32, 21), np.uint8)
    cv.putText(
        bar,
        label,
        (14, 26),
        cv.FONT_HERSHEY_SIMPLEX,
        0.61,
        (225, 233, 237),
        1,
        cv.LINE_AA,
    )
    return np.vstack((bar, im))


def grid(views):
    tiles = [panel(img, label) for img, label in zip(views, LABELS)]
    return np.vstack(
        [np.hstack([tiles[i] for i in row]) for row in [[0, 1, 2, 3], [0, 4, 5, 6]]]
    )


def metrics(samples):
    data = np.asarray(samples, dtype=np.float32)
    diff = np.diff(data, axis=0)
    energy = np.sqrt((diff**2).mean(axis=(2, 3)))
    quiet = energy[:, 0] <= np.median(energy[:, 0])
    out = {}
    for j, name in enumerate(NAMES + ["V19Mix archived"]):
        hi = np.stack([f - cv.GaussianBlur(f, (0, 0), 1.15) for f in data[:, j]])
        rms = hi.std((1, 2))
        norm = hi / np.maximum(rms[:, None, None], 0.1)
        corr = (norm[1:] * norm[:-1]).mean((1, 2))
        delta = data[:, j] - data[:, 0]
        step = np.diff(delta.mean((1, 2)))
        out[name] = {
            k: round(float(v), 4)
            for k, v in {
                "texture": np.median(rms),
                "quiet_correlation": corr[quiet].mean(),
                "quiet_rms": energy[quiet, j].mean(),
                "mean_abs_change": abs(delta).mean(),
                "p95_abs_change": np.percentile(abs(delta), 95),
                "max_brightness_step_vs_control": abs(step).max(),
                "worst_step_frame": np.argmax(abs(step)) + 1,
            }.items()
        }
    return out


def review():
    cv.setNumThreads(2)
    for path in FILES:
        assert verify(path) == (1920, 1080)
    target = cv.imread(str(PHOTO))
    still = cv.resize(target, (1920, 1080), interpolation=cv.INTER_CUBIC)[
        Y : Y + H, X : X + W
    ]
    samples = {p: [] for p in PATCHES}
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W * 4}x{(H + 38) * 2}",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        "five.m4a",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "scale=out_color_matrix=bt709",
        *ENC,
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "motion.mp4",
    ]
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                sp.Popen(
                    FF
                    + [
                        "-threads",
                        "2",
                        "-i",
                        p,
                        "-vf",
                        f"crop={W}:{H}:{X}:{Y},scale=in_color_matrix=bt709:out_range=full",
                        "-frames:v",
                        "120",
                        "-pix_fmt",
                        "bgr24",
                        "-f",
                        "rawvideo",
                        "-",
                    ],
                    stdout=sp.PIPE,
                )
            )
            for p in [*FILES, BASE]
        ]
        writer = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        strips = []
        for name in NAMES[1:]:
            strip_cmd = cmd.copy()
            strip_cmd[strip_cmd.index("-s") + 1] = f"{3 * W}x{H + 38}"
            strip_cmd[-1:] = ["-threads", "2", name + "-comparison.mp4"]
            strips.append(stack.enter_context(sp.Popen(strip_cmd, stdin=sp.PIPE)))
        for i in range(120):
            images = [
                np.frombuffer(s.stdout.read(H * W * 3), np.uint8).reshape(H, W, 3)
                for s in streams
            ]
            mosaic = grid(images[:-1] + [still])
            writer.stdin.write(mosaic.tobytes())
            for j, stream in enumerate(strips, 1):
                row = [
                    panel(images[0], LABELS[0]),
                    panel(images[j], LABELS[j]),
                    panel(still, LABELS[-1]),
                ]
                stream.stdin.write(np.hstack(row).tobytes())
            if i in (0, 19, 43, 44, 45, 46, 47, 48, 49, 63, 82, 97, 115, 119):
                cv.imwrite(f"pose-{i}.png", mosaic)
            gray = np.stack([cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in images])
            if not i:
                template = gray[0, 140:198, 110:235].copy()
            _, score, _, (x, y) = cv.minMaxLoc(
                cv.matchTemplate(gray[0], template, cv.TM_CCOEFF_NORMED)
            )
            if score < 0.65:
                raise ValueError((i, score))
            for key, (a, b, c, d) in PATCHES.items():
                samples[key].append(
                    gray[:, b + y - 140 : d + y - 140, a + x - 110 : c + x - 110].copy()
                )
        for stream in [writer, *strips]:
            stream.stdin.close()
            assert stream.wait() == 0
        assert all(s.wait() == 0 for s in streams)
    verify("motion.mp4")
    for name in NAMES[1:]:
        assert verify(name + "-comparison.mp4") == (3 * W, H + 38)
    scores = {k: metrics(v) for k, v in samples.items()}
    Path("stability.json").write_text(json.dumps(scores, indent=2))
    shots = [frame(f) for f in FILES] + [target, frame(BASE)]
    summary = {
        n: stats(f) for n, f in zip(NAMES + ["AI photo", "V19Mix archived"], shots)
    }
    Path("reference.json").write_text(json.dumps(summary, indent=2))
    for key in PATCHES:
        print(
            key,
            [
                (k, v["texture"], v["quiet_correlation"], v["mean_abs_change"])
                for k, v in scores[key].items()
            ],
        )
    for j, name in enumerate(NAMES[1:], 1):
        tiles = []
        for i in [0, j, 6]:
            s = shots[i]
            tiles.append(
                panel(
                    np.vstack(
                        [
                            cv.resize(s, (604, 340), interpolation=cv.INTER_AREA),
                            cv.resize(
                                s[180:482, 997:1299],
                                (604, 604),
                                interpolation=cv.INTER_CUBIC,
                            ),
                        ]
                    ),
                    LABELS[i],
                )
            )
        cv.imwrite(name + "-comparison.png", np.hstack(tiles))


if __name__ == "__main__":
    review()
