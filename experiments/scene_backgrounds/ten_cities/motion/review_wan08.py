"""Build synchronized Budapest lighting comparisons from wan-b-08."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import audit
from review_line2 import label
from review_wan06 import writer
from review_wan07 import edge_checks, masters
from wan05_checks import registration

CONTROL = Path("../wan-b-07/Budapest-07Mix-English.mp4")
DIGEST = "94d7a6bd9e2f1f2feca9b7e1dda8de25ebc4b5adfede94e74551287f470db5b0"
KEYS = ["07Mix", "08A", "08B", "08C", "08Mix"]
TITLES = [
    "07Mix    Baseline",
    "08A    Bridge stone",
    "08B    Palace lights",
    "08C    Surface texture",
    "08Mix    Combined",
]
FILES = [CONTROL] + [Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]]


def column(img, title, still=False):
    shot = img if still else cv.resize(img, (1664, 936), interpolation=cv.INTER_AREA)
    board = np.full((1080, 640, 3), 23, np.uint8)
    label(board, title, 14, 30)
    board[44:404] = cv.resize(img, (640, 360), interpolation=cv.INTER_AREA)
    board[410:750] = shot[56:396, 1023:1663]
    board[756:] = shot[10:334, :640]
    return board


def detail(img, title):
    tile = np.full((540, 640, 3), 23, np.uint8)
    label(tile, title, 12, 31)
    tile[44:318] = img[96:370, :640]
    tile[322:] = img[216:434, 1280:1920]
    return tile


def samples(frame, ref):
    # Track motion in each crop rather than letting the camera move bright
    # surfaces through a static window. Only measure after tram clearance.
    boxes = [(100, 51, 419, 216), (1582, 170, 290, 207), (78, 288, 400, 112)]
    poses = [registration(frame, ref, *box) for box in boxes]

    def patch(box, n):
        x, y, w, h = box
        dx, dy, _ = poses[n]
        return cv.getRectSubPix(
            frame, (w, h), (x + dx + (w - 1) / 2, y + dy + (h - 1) / 2)
        ).astype("f")

    wall = patch((1651, 327, 61, 42), 1)
    rooms = patch((342, 189, 243, 49), 0)
    panes = patch((636, 125, 88, 25), 0)
    leaves = patch((117, 319, 96, 39), 2)
    # Column-wise variation across the light row, and weaker variations on foliage.
    profile = cv.GaussianBlur(rooms, (0, 0), 1.15).mean(0)
    texture = cv.GaussianBlur(leaves, (0, 0), 1.7) - cv.GaussianBlur(
        leaves, (0, 0), 6.0
    )
    return poses, [
        wall.mean(),
        profile.std(),
        np.partition(panes.ravel(), -150)[-150:].mean(),
        texture.std(),
    ]


WORKERS = {"08A": "08A2", "08Mix": "08Mix2"}


def review(
    *,
    keys=KEYS,
    titles=TITLES,
    files=FILES,
    digest=DIGEST,
    fields=("wan06", "wan07"),
    assets=("wan07_city.py",),
    workers=WORKERS,
    baseline_folder="Mix",
    column_fn=column,
    tile_fn=detail,
    layout=None,
):
    cv.setNumThreads(2)
    audio = masters(
        keys,
        files,
        digest,
        fields,
        assets,
        workers=workers,
        baseline_folder=baseline_folder,
    )
    ref = cv.imread("reference.png")
    assert ref.shape == (946, 1663, 3)
    still = column_fn(ref, "Reference    Still", True)
    reference = tile_fn(
        cv.resize(ref, (1920, 1080), interpolation=cv.INTER_CUBIC), "Reference    Still"
    )
    sample_ref = cv.cvtColor(
        cv.resize(ref, (1920, 1080), interpolation=cv.INTER_CUBIC), cv.COLOR_BGR2GRAY
    )
    reference_levels = np.array(samples(sample_ref, sample_ref)[1], dtype=float)
    captures = [
        cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for path in files
    ]
    movies = {
        name: writer(name, 1920, 1080, files[0])
        for name in [keys[0] + "-vs-" + k for k in keys[1:]] + ["Architecture"]
    }
    history, tracks, face = [], [], []
    widths = {"reference": edge_checks(ref, True)}
    for n in range(360):
        images = [c.read()[1] for c in captures]
        assert all(im is not None for im in images), n
        grays = [cv.cvtColor(im[:480], cv.COLOR_BGR2GRAY) for im in images]
        face.append([g[139:344, 845:985].mean() for g in grays])
        if n >= 84:
            if n == 84:
                origin = grays
            positions, values = zip(
                *(samples(g, r) for g, r in zip(grays, origin, strict=True)),
                strict=True,
            )
            tracks.append(positions)
            history.append(values)
        base = column_fn(images[0], titles[0])
        for key, title, img in zip(keys[1:], titles[1:], images[1:], strict=True):
            triple = np.hstack([still, base, column_fn(img, title)])
            movies[keys[0] + "-vs-" + key].stdin.write(triple.tobytes())
            if n == 192 or (key == keys[-1] and n in (20, 84, 332)):
                cv.imwrite(f"comparison-{key}-{n}.png", triple)
        tiles = [reference] + [
            tile_fn(img, title) for img, title in zip(images, titles, strict=True)
        ]
        mosaic = (
            layout(tiles)
            if layout
            else np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        )
        movies["Architecture"].stdin.write(mosaic.tobytes())
        if n == 192:
            cv.imwrite("Architecture.png", mosaic)
            for key, img in zip(keys, images, strict=True):
                widths[key] = edge_checks(img)
                cv.imwrite(key + "-8s.png", img)
        if n % 60 == 0:
            print("frame", n, flush=True)
    assert not any(c.read()[0] for c in captures)
    for name, p in movies.items():
        p.stdin.close()
        assert p.wait() == 0 and audit(name + ".mp4") == audio, name
    stats = {}
    for i, key in enumerate(keys):
        line = np.array(history, dtype=float)[:, i]
        pts = np.array(tracks)[:, i]
        movement = np.linalg.norm(np.diff(pts[:, :, :2], axis=0), axis=2)
        np.savetxt(
            key + ".csv",
            line,
            delimiter=",",
            fmt="%.4f",
            header="bridge wall,window row contrast,upper rooms,foliage detail",
        )
        stats[key] = {
            "mean": line.mean(0).round(3).tolist(),
            "max_change": np.abs(np.diff(line, axis=0)).max(0).round(3).tolist(),
            "max_step_px": movement.max(0).round(3).tolist(),
            "min_match": pts[:, :, 2].min(0).round(4).tolist(),
            "max_face_mean_delta": round(
                float(np.abs(np.array(face)[:, i] - np.array(face)[:, 0]).max()), 3
            ),
        }
    Path("stability.json").write_text(
        json.dumps(
            {
                "edges": widths,
                "reference_samples": reference_levels.round(3).tolist(),
                "stats": stats,
            },
            indent=2,
        )
    )
    print(stats)


if __name__ == "__main__":
    review()
