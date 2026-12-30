"""V20 far-bank tram, matched control and V19Mix reference at original speed."""

import json
from contextlib import chdir
from pathlib import Path

import cv2 as cv
import numpy as np

from review import packet, same_clock
from review_motion_v11 import writer
from review_motion_v15 import OUTPUT, deliver, label

FERRY = (Path("../v19-motion/V19Mix")).resolve()
CONTROL = "V20Empty"
TEST = "V20Tram"
VERSIONS = ("V19Mix", CONTROL, TEST)


def main():
    cv.setNumThreads(2)
    for key in VERSIONS[1:]:
        with chdir(key):
            deliver(FERRY, key)
    paths = [FERRY / OUTPUT, Path(CONTROL) / OUTPUT, Path(TEST) / OUTPUT]
    caps = [cv.VideoCapture(str(path)) for path in paths]
    names = ["V19Mix-vs-V20Tram.mp4", "Buda-closeup.mp4"]
    stats = []
    spots = []
    with writer(names[0], 944) as wide, writer(names[1], 808) as detail:
        for n in range(360):
            images = []
            for cap in caps:
                ok, f = cap.read()
                assert ok and f.shape == (1080, 1920, 3)
                images.append(f)
            timestamp = f"{n / 24:05.2f} s"
            panels = []
            for j in [0, 2]:
                f = images[j]
                full = cv.resize(f, (960, 540), interpolation=cv.INTER_AREA)
                crop = cv.resize(
                    f[405:629, :672], (960, 320), interpolation=cv.INTER_CUBIC
                )
                panels.append(
                    np.vstack(
                        [
                            label(VERSIONS[j] + "    /    " + timestamp, 960)[:40],
                            full,
                            label("Buda quay and river    /    1.43x", 960),
                            crop,
                        ]
                    )
                )
            grid = np.hstack(panels)
            close = []
            for j, title in [
                (1, "Control    /    empty quay"),
                (2, "Candidate    /    tram"),
            ]:
                crop = cv.resize(
                    images[j][440:560, :640], (1920, 360), interpolation=cv.INTER_CUBIC
                )
                close.extend(
                    [
                        label(title + "    /    fixed 3x    /    " + timestamp, 1920),
                        crop,
                    ]
                )
            pair = np.vstack(close)
            wide.stdin.write(grid.tobytes())
            detail.stdin.write(pair.tobytes())
            if n in (54, 178, 292, 336):
                cv.imwrite(f"compare-{n}.png", grid)
                cv.imwrite(f"bank-{n}.png", pair)
                cv.imwrite(f"full-{n}.png", images[2])
                spots.append(
                    np.vstack(
                        [
                            label("Empty quay    /    Tram      " + timestamp, 1344),
                            np.hstack([f[450:570, :672] for f in images[1:]]),
                        ]
                    )
                )
            # Confirm visibility in the exported composite, with the presenter,
            # near post and camera movement still applied.
            a, b = images[1:]
            delta = cv.absdiff(a, b)
            bank = delta[480:536, :640].mean(2)
            signal = np.maximum(0, bank - 10)
            x = np.arange(640)
            stats.append(
                [
                    n,
                    signal.sum(),
                    (signal * x).sum() / max(1, signal.sum()),
                    delta[562:615, :570].mean(),
                    delta[562:615, 1420:].mean(),
                ]
            )
        for pipe in (wide, detail):
            pipe.stdin.close()
            assert pipe.wait() == 0
    for cap in caps:
        assert not cap.read()[0]
        cap.release()
    for path in paths + names:
        assert same_clock(path) and packet(path) == packet(paths[0])
    cv.imwrite("stills.png", np.vstack(spots))
    a = np.array(stats)
    np.savetxt(
        "visibility.csv",
        a,
        delimiter=",",
        header="frame,bank_signal,centroid,left_river_mae,right_river_mae",
    )
    active = a[a[:, 1] > 0.03 * a[:, 1].max(), 0]
    result = {
        "first_last_visible_s": [active.min() / 24, active.max() / 24],
        "peak_bank_difference_frame": int(a[:, 1].argmax()),
        "river_mae_left_right": a[:, 3:].mean(0).tolist(),
        "matched_clocks_and_audio": True,
    }
    Path("checks.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
