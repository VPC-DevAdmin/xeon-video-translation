"""B/C playback and eight-second silent motion comparison against the supplied clip."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from review_seine import FF, comparison, header, lum, packet, verify

B = "SeineB-English.mp4"
C = "SeineC-English.mp4"
TITLES = ["B   /   Baseline, 100%", "C   /   Revised lighting, boat and stone, 100%"]


def reference(ref, version="C"):
    title = np.hstack(
        [
            header(960, "Original   /   Supplied clip"),
            header(960, f"{version}   /   Seine, 100%"),
        ]
    )
    cv.imwrite("ref-c-header.png", title)
    # Different language and timecode in the original. Do not play mismatched dialogue.
    graph = (
        "[0:v]fps=24,scale=960:540,setsar=1[a];"
        "[1:v]scale=960:540,setsar=1[b];[a][b]hstack=shortest=1[p];"
        "[2:v]setsar=1[h];[h][p]vstack=shortest=1[out]"
    )
    out = f"Reference-Seine{version}.mp4"
    sp.run(
        FF
        + [
            "-i",
            str(ref),
            "-i",
            f"Seine{version}-English.mp4",
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            "ref-c-header.png",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-an",
            "-frames:v",
            "192",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-movflags",
            "+faststart",
            out,
        ],
        check=True,
    )
    (v,) = json.loads(
        sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", out])
    )["streams"]
    assert int(v["nb_frames"]) == 192 and float(v["duration"]) == 8


def metrics(ref):
    fields = ["lamp_band_p99.8", "lamp_pixels_above_220", "coping_luma_std"]
    labels = ["Supplied clip", "B   /   Baseline", "C   /   Revised"]
    frames = []
    stats = {}
    for k, path in enumerate([str(ref), B, C]):
        name = ["supplied", "B", "C"][k]
        image = f"review-{name}.png"
        sp.run(
            FF
            + [
                "-i",
                path,
                "-frames:v",
                "1",
                "-vf",
                "scale=in_color_matrix=bt709:out_range=full",
                image,
            ],
            check=True,
        )
        f = cv.imread(image)
        frames.append(f)
        bulb = lum(f[180:278, :760])
        y = 552 if k == 0 else 584
        rail = lum(f[y : y + 16, 20:398])
        stats[name] = dict(
            zip(
                fields,
                [
                    round(float(np.percentile(bulb, 99.8)), 1),
                    int((bulb > 220).sum()),
                    round(float(rail.std()), 2),
                ],
            )
        )
    still = np.hstack(
        [
            np.vstack(
                [
                    header(640, label),
                    cv.resize(f, (640, 360), interpolation=cv.INTER_AREA),
                ]
            )
            for label, f in zip(labels, frames)
        ]
    )
    cv.imwrite("Seine-Original-BC.png", still)
    close = np.hstack(
        [
            np.vstack([header(620, label), f[164:969, :620]])
            for label, f in zip(labels, frames)
        ]
    )
    cv.imwrite("Seine-detail.png", close)
    return stats


def review(ref):
    verify(C)
    assert packet(B, "a") == packet(C, "a")
    stats = metrics(ref)
    samples = []

    def observe(i, pair):
        a, b = pair
        change = np.abs(lum(a[165:408, 863:980]) - lum(b[165:408, 863:980]))
        row = [change.mean()]
        for f in pair:
            lamp = lum(f[222:260, 233:288])
            wood = lum(f[581:608, 26:386])
            boat = lum(f[447:513, :390])
            row.extend([lamp.mean(), wood.std(), boat.mean()])
        samples.append(row)

    comparison([B, C], "Seine-BC", TITLES, observe)
    vals = np.array(samples)
    stats["median_face_abs_delta"] = float(np.median(vals[:, 0]))
    stats["max_lamp_frame_step_BC"] = (
        np.abs(np.diff(vals[:, [1, 4]], axis=0)).max(0).tolist()
    )
    stats["mean_rail_spatial_std_BC"] = vals[:, [2, 5]].mean(0).tolist()
    stats["max_boat_region_step_BC"] = (
        np.abs(np.diff(vals[:160, [3, 6]], axis=0)).max(0).tolist()
    )
    print(stats, flush=True)
    Path("SeineC-review.json").write_text(json.dumps(stats, indent=2))
    reference(ref)


if __name__ == "__main__":
    cv.setNumThreads(2)
    review(Path(sys.argv[1]))
