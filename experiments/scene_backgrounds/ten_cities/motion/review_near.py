"""Verify the six matched renders, then generate the layout and light tests."""

import json
from contextlib import chdir
from pathlib import Path

import cv2 as cv
import numpy as np

from review import packet, same_clock
from review_motion_v11 import writer
from review_motion_v15 import OUTPUT, deliver, label

BASE_DIR = Path("../v20-motion/V20Empty").resolve()
TAKES = ["A", "B", "C"]
LABELS = [
    "Empty    /    Control",
    "A    /    Full passage",
    "B    /    Departing",
    "C    /    Arriving",
]


def get_frame(cap):
    ok, frame = cap.read()
    assert ok and frame.shape == (1080, 1920, 3)
    return frame


def extract(f):
    # Same image-left side of head, shoulder and ironwork in all frames.
    return np.hstack([f[45:681, 475:981], f[374:1010, 0:454]])


def diagnostic(k, a, b):
    return np.vstack(
        [
            np.hstack(
                [
                    label(k + "    /    Spill off", 960),
                    label(k + "    /    Spill on", 960),
                ]
            ),
            np.hstack([extract(a), extract(b)]),
        ]
    )


def evidence(take, off, on):
    table = np.loadtxt(take + "-wire/window.csv", delimiter=",")
    lut = table[((2 * np.arange(360) + 1) * 25) // 48]
    assert (lut[:, 0] == np.arange(360)).all()
    peak = int(lut[:, 2].argmax())
    rest = {"A": 316, "B": 151, "C": 221}[take]
    a, b = cv.VideoCapture(str(off)), cv.VideoCapture(str(on))
    measures = []
    samples = {}
    name = take + "-lighting.mp4"
    with writer(name, 680) as w:
        for n in range(360):
            x, y = get_frame(a), get_frame(b)
            page = diagnostic(f"{take}     {n / 24:.2f} s", x, y)
            w.stdin.write(page.tobytes())
            # Subtract after low-pass filtering to reject codec residuals.
            delta = cv.GaussianBlur(y.astype("f") - x.astype("f"), (13, 13), 3)
            red = delta[:, :, 2]
            measures.append(
                [
                    n,
                    *(
                        float(np.percentile(p, 0.998 * 100))
                        for p in (
                            red[80:240, 755:980],
                            red[428:663, 513:750],
                            red[568:640, 44:496],
                        )
                    ),
                    float(np.abs(delta[213:327, 902:1015]).mean()),
                ]
            )
            if n in (peak, rest):
                samples[n] = page
                cv.imwrite(f"{take}-{n}-full.png", y)
                if n == peak:
                    cv.imwrite(
                        take + "-gain.png",
                        np.uint8(np.clip(128 + 12 * extract(delta), 0, 255)),
                    )
        w.stdin.close()
        assert w.wait() == 0
    cv.imwrite(take + "-lighting.png", np.vstack([samples[peak], samples[rest]]))
    a.release()
    b.release()
    data = np.asarray(measures)
    np.savetxt(
        take + "-gain.csv",
        data,
        delimiter=",",
        header="frame,hair_p998,shoulder_p998,rail_p998,face_mae",
    )
    return {
        "peak_s": peak / 24,
        "clear_s": rest / 24,
        "peak_red_and_face_mae": data[peak, 1:].tolist(),
        "clear_red_and_face_mae": data[rest, 1:].tolist(),
        "sky_occlusion_1pct_s": [
            float(t[0]) / 24
            for t in (lut[lut[:, 4] > 0.01][0], lut[lut[:, 4] > 0.01][-1])
        ],
    }


def main():
    cv.setNumThreads(2)
    with chdir("Empty-wire"):
        deliver(BASE_DIR, "NearTram-Empty-wire")
    source = Path("Empty-wire") / OUTPUT
    streams = {}
    for k in TAKES:
        for suffix in ("", "-off"):
            tag = k + "-wire" + suffix
            with chdir(tag):
                deliver(BASE_DIR, "NearTram-" + tag)
            streams[k + suffix] = Path(tag) / OUTPUT
    caps = [
        cv.VideoCapture(str(path)) for path in [source, *[streams[k] for k in TAKES]]
    ]
    name = "Control-A-B-C.mp4"
    with writer(name, 1168) as w:
        for n in range(360):
            batch = [
                np.vstack(
                    [
                        label(title + f"     {n / 24:.2f} s", 960),
                        cv.resize(
                            get_frame(cap), (960, 540), interpolation=cv.INTER_AREA
                        ),
                    ]
                )
                for cap, title in zip(caps, LABELS)
            ]
            page = np.vstack([np.hstack(batch[:2]), np.hstack(batch[2:])])
            w.stdin.write(page.tobytes())
            if n in (24, 84, 106, 168, 222, 263, 314, 354):
                cv.imwrite(f"comparison-{n}.png", page)
        w.stdin.close()
        assert w.wait() == 0
    for cap in caps:
        assert not cap.read()[0]
        cap.release()
    result = {}
    for k in TAKES:
        assert np.array_equal(
            *[
                np.loadtxt(k + "-wire" + suffix + "/window.csv", delimiter=",")
                for suffix in ("", "-off")
            ]
        )
        result[k] = evidence(k, streams[k + "-off"], streams[k])
        print(k, result[k], flush=True)
    for path in [
        source,
        *streams.values(),
        name,
        *[k + "-lighting.mp4" for k in TAKES],
    ]:
        assert same_clock(path) and packet(path) == packet(BASE_DIR / OUTPUT), path
    Path("verification.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
