"""Review the rail fix independently of the two presenter experiments."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from review_seine import FF, header, lum, packet, verify

LABELS = {
    "D": "D   /   Original",
    "DRail": "D   /   Repaired rail",
    "E": "E   /   Tinted shadows",
    "EFlare": "E   /   Flare only",
}
BASE = "SeineD-English.mp4"


def publish(key):
    name = "Seine" + key
    meta = json.loads(Path(name + ".scene.json").read_text())
    base = json.loads(Path("SeineD.scene.json").read_text())
    for k in ("analysis", "profile", "start", "windows", "restoration", "detail"):
        assert meta[k] == base[k], k
    assert meta["profile"]["scale"] == 1
    if key.startswith("E"):
        rail = json.loads(Path("SeineDRail.scene.json").read_text())
        for k in ("plate_sha256", "depth_sha256"):
            assert meta[k] == rail[k]
    out = name + "-English.mp4"
    sp.run(
        FF
        + [
            "-i",
            name + ".mp4",
            "-i",
            BASE,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            "comment=Original English presenter with generated scenery and layered motion",
            out,
        ],
        check=True,
    )
    verify(out)
    assert packet(out, "v") == packet(name + ".mp4", "v") and packet(
        out, "a"
    ) == packet(BASE, "a")
    return meta.get("presenter_test", {})


def side_by_side(keys, title, filters, shape):
    width, height = shape
    head = np.hstack([header(width // len(keys), LABELS[k]) for k in keys])
    cv.imwrite(title + "-labels.png", head)
    cmd = FF.copy()
    tracks = ""
    for i, key in enumerate(keys):
        cmd += ["-i", f"Seine{key}-English.mp4"]
        tracks += f"[{i}:v]{filters},setsar=1[p{i}];"
    n = len(keys)
    tracks += "".join(f"[p{i}]" for i in range(n)) + f"hstack=inputs={n}[strip];"
    tracks += f"[{n}:v]setsar=1[top];[top][strip]vstack=shortest=1[out]"
    out = title + ".mp4"
    sp.run(
        cmd
        + [
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            title + "-labels.png",
            "-filter_complex",
            tracks,
            "-map",
            "[out]",
            "-map",
            "0:a",
            "-frames:v",
            "360",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            out,
        ],
        check=True,
    )
    verify(out, (width, height + 42))


def sample(key, frame):
    sp.run(
        FF
        + [
            "-i",
            f"Seine{key}-English.mp4",
            "-vf",
            f"select=eq(n\\,{frame}),scale=in_color_matrix=bt709:out_range=full",
            "-frames:v",
            "1",
            f"{key}-{frame}.png",
        ],
        check=True,
    )
    return cv.imread(f"{key}-{frame}.png")


def railing():
    publish("DRail")
    panels = []
    for key in ("D", "DRail"):
        f = sample(key, 0)
        panels.append(
            np.vstack(
                [
                    header(920, LABELS[key]),
                    cv.resize(f[630:880, 1460:], (920, 500)),
                    cv.resize(f[630:880, :460], (920, 500)),
                ]
            )
        )
    cv.imwrite("Rail-repair.png", np.hstack(panels))
    side_by_side(
        ["D", "DRail"],
        "Rail-motion",
        "crop=460:260:1460:620,scale=920:520",
        (1840, 520),
    )


def presenter():
    results = {}
    keys = ["DRail", "E", "EFlare"]
    for k in keys[1:]:
        results[k] = publish(k)
    panels = []
    for k in keys:
        f = sample(k, 0)
        y = lum(f)
        wool = y[583:703, 695:785]
        results.setdefault(k, {}).update(
            sky=float(np.median(y[5:50, 560:660])),
            forehead=float(np.median(y[168:206, 874:962])),
            cheek=float(np.median(y[272:312, 962:1002])),
            sleeve_p05=float(np.percentile(y[717:790, 568:690], 5)),
            wool_detail=float((wool - cv.GaussianBlur(wool, (0, 0), 1)).std()),
        )
        panels.append(
            np.vstack(
                [
                    header(640, LABELS[k]),
                    cv.resize(f, (640, 360), interpolation=cv.INTER_AREA),
                    f[78:493, 610:1250],
                    f[495:832, 460:1100],
                ]
            )
        )
    cv.imwrite("Presenter.png", np.hstack(panels))
    Path("Presenter.json").write_text(json.dumps(results, indent=2))
    print(results, flush=True)
    side_by_side(keys, "Presenter", "crop=1080:1080:390:0,scale=640:640", (1920, 640))


if __name__ == "__main__":
    (railing if "--rail" in sys.argv else presenter)()
