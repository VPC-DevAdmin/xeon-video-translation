"""Compare the E5 reference and the decoded delivery at the original pose."""

import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np
from publish import BASE, FF, VARIANTS

PATCHES = {
    "forehead": (246, 153, 320, 181),
    "left": (231, 237, 256, 259),
    "right": (323, 236, 349, 257),
    "chin": (265, 311, 311, 328),
    "neck": (275, 345, 327, 364),
    "chest": (286, 447, 348, 540),
    "knit": (142, 417, 205, 495),
    "sleeve": (56, 464, 97, 519),
    "fold": (107, 536, 162, 590),
}
FILES = [BASE, *[Path(k + "-English.mp4") for k in VARIANTS]]
PHOTO = Path("../reference/London-E5-target.png")
LABELS = [
    "V18 A+B",
    "V19A   /   Light",
    "V19B   /   Texture",
    "V19C   /   Shadows",
    "V19Mix",
    "AI photo reference",
]


def frame(src, n=115):
    data = sp.check_output(
        FF
        + [
            "-i",
            src,
            "-vf",
            f"select=eq(n\\,{n}),scale=in_color_matrix=bt709:out_range=full",
            "-frames:v",
            "1",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return cv.resize(
        np.frombuffer(data, np.uint8).reshape(1080, 1920, 3),
        (1672, 941),
        interpolation=cv.INTER_AREA,
    )


def stats(img):
    y = (img[119:941, 870:1474] @ np.array([0.0722, 0.7152, 0.2126])).astype("f")
    hi = y - cv.GaussianBlur(y, (0, 0), 1.15)
    return {
        k: [
            round(float(np.median(y[t:b, l:r])), 1),
            round(float(hi[t:b, l:r].std()), 2),
        ]
        for k, (l, t, r, b) in PATCHES.items()
    }


def label(img, k):
    w = img.shape[1]
    header = np.full((42, w, 3), (41, 31, 22), np.uint8)
    cv.putText(header, LABELS[k], (14, 28), 0, 0.68, (245, 244, 239), 1, cv.LINE_AA)
    return np.vstack([header, img])


def grid(images):
    return np.vstack(
        [
            np.hstack([label(images[i], i) for i in indices])
            for indices in ((0, 4, 5), (1, 2, 3))
        ]
    )


if __name__ == "__main__":
    import json

    shots = [frame(src) for src in FILES] + [cv.imread(str(PHOTO))]
    scores = {name: stats(f) for name, f in zip(LABELS, shots)}
    Path("reference.json").write_text(json.dumps(scores, indent=2))
    for key in PATCHES:
        print(key, [score[key] for score in scores.values()])
    crops = [f[180:750, 924:1392] for f in shots]
    cv.imwrite("grid.png", grid(crops))
    for j, name in enumerate(VARIANTS, 1):

        def panel(i):
            img = shots[i]
            return label(
                np.vstack(
                    [
                        cv.resize(img, (604, 340), interpolation=cv.INTER_AREA),
                        img[171:941, 870:1474],
                    ]
                ),
                i,
            )

        cv.imwrite(name + "-comparison.png", np.hstack([panel(i) for i in [0, j, 5]]))
