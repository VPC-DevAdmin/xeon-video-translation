"""Build a local review page, native detail crops and measurements."""

import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from review import CONTROL, TESTS, header, packet, verify


def labeled(img, title):
    return np.vstack([header(img.shape[1], title), img])


def main():
    data = {}
    faces = []
    frames = {}
    sound = packet(CONTROL, "a")
    for name in ["V22Pier", *TESTS, "photo"]:
        frame = cv.imread(name + "-full.png")
        frames[name] = frame
        faces.append(
            labeled(
                frame[219:604, 1165:1505], name if name != "photo" else "AI reference"
            )
        )
        if name == "photo":
            continue
        path = CONTROL if name == "V22Pier" else Path(name + "-English.mp4")
        verify(path)
        assert packet(path, "a") == sound
        if name != "V22Pier":
            verify(name + "-comparison.mp4", (1536, 674))
            assert packet(name + "-comparison.mp4", "a") == sound
            assert Path(name + "-comparison.png").exists()
        v = json.loads(Path(name + "-measures.json").read_text())
        v["mbps"] = path.stat().st_size * 8 / 15e6
        data[name] = v
        print(
            name,
            *[
                round(x, 3)
                for x in (
                    v["gap"],
                    v["face"]["step"],
                    v["eyes"]["texture"],
                    v["mouth"]["texture"],
                    v["adjacent"],
                    v["wedge_std"],
                    v["sky_std"],
                    v["mbps"],
                )
            ],
        )
    faces.append(labeled(frames["V23Mix"][219:604, 440:780], "Mix   /   tower"))
    cv.imwrite("faces.png", np.vstack([np.hstack(faces[i : i + 4]) for i in (0, 4, 8)]))
    pair = []
    for name in ["V22Pier", "V23Mix"]:
        pair.append(
            labeled(
                np.vstack(
                    [frames[name][100:320, 204:746], cv.imread(name + "-sky.png")]
                ),
                name + "   /   sky motion",
            )
        )
    cv.imwrite("sky.png", np.hstack(pair))
    cv.imwrite(
        "compare.png",
        np.hstack(
            [
                labeled(
                    np.vstack(
                        [
                            cv.resize(
                                frames[n], (512, 288), interpolation=cv.INTER_AREA
                            ),
                            frames[n][206:620, 1073:1585],
                        ]
                    ),
                    label,
                )
                for n, label in [
                    ("V22Pier", "V22Pier   /   control"),
                    ("V23Mix", "V23Mix   /   locked"),
                    ("photo", "AI reference   /   still"),
                ]
            ]
        ),
    )
    Path("summary.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    shutil.copyfile(Path(__file__).with_name("review.html"), "index.html")


if __name__ == "__main__":
    main()
