"""Mux without another encode, compare and check each 24 Hz delivery."""

import json
import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "london_e5_v22"))
from inspect_clips import Audit, header, lum, reader, three
from publish import FF, REF, digest, packet, verify

CONTROL = Path("../v22/V22Pier-English.mp4")
TESTS = {
    "V23A": ("Lighting", 1080, 242),
    "V23B": ("Facial detail", 1075, 242),
    "V23C": ("Edges", 1080, 183),
    "V23D": ("Sky and street", 210, 131),
    "V23E": ("Grain", 1080, 110),
    "V23F": ("Shared motion", 970, 215),
    "V23G": ("Pigeons", 544, 736),
    "V23All": ("All + drift", 1070, 240),
    "V23Mix": ("Combined", 1070, 240),
}


def deliver(name):
    meta = json.loads(Path(name + ".scene.json").read_text())
    base = json.loads(Path("../v22/V22Pier.scene.json").read_text())
    trial = meta.pop("trial")
    base.pop("trial")
    assert trial["flags"] == (
        {
            "V23Mix": "ABCDEG",
            "V23All": "ABCDEFG",
            "V23H": "ABCDEFGH",
            "V23I": "ABCDEFGHI",
        }.get(name, name[-1])
    )
    assert trial["control"] == "V22Pier"
    key = (
        "H"
        if "H" in trial["flags"]
        else "".join(c for c in "DG" if c in trial["flags"])
    )
    plate = Path("V23" + key + "-plate.mp4" if key else "../v22/V22D-plate.mp4")
    assert trial["plate"] == plate.name and meta["plate_sha256"] == digest(plate)
    assert trial["coverage"] == digest(
        "sheltered.npy" if "G" in trial["flags"] else "../v22/coverage.npy"
    )
    assert meta == dict(base, scene=name, plate_sha256=digest(plate))
    assert base["profile"]["scale"] == 0.85 and base["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    out = Path(name + "-English.mp4")
    src = Path(name + ".mp4")
    sp.run(
        FF
        + [
            "-i",
            src,
            "-i",
            CONTROL,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            f"comment={name}. Original English, AI-assisted restoration and generated London setting.",
            out,
        ],
        check=True,
    )
    verify(out)
    assert packet(out, "a") == packet(CONTROL, "a") and packet(out, "v") == packet(
        src, "v"
    )
    return out


class Measures(Audit):
    def __init__(self):
        super().__init__()
        self.template = lum(cv.imread("../v22/V22Pier-full.png")[355:409, 1255:1399])
        self.light = []
        self.roofs = []
        self.wall = []
        self.locations = []
        self.road = []

    def push(self, f):
        n = len(self.light)
        super().push(f)
        crop = lum(f[260:545, 1160:1490])
        _, q, _, (u, v) = cv.minMaxLoc(
            cv.matchTemplate(crop, self.template, cv.TM_CCOEFF_NORMED)
        )
        assert q > 0.65
        dx, dy = u - 95, v - 95
        self.locations.append([dx, dy])
        l = cv.cvtColor(
            f[260 + dy : 610 + dy, 1150 + dx : 1500 + dx].astype("f") / 255,
            cv.COLOR_BGR2LAB,
        )[:, :, 0]
        self.light.append(
            [
                float(l[y - h : y + h, x - w : x + w].mean())
                for x, y, w, h in [
                    (172, 64, 28, 11),
                    (230, 156, 12, 10),
                    (235, 176, 11, 9),
                    (179, 293, 15, 9),
                ]
            ]
        )
        if n < 160 or n > 270:
            self.roofs.append(cv.GaussianBlur(lum(f[100:320, 204:746]), (0, 0), 1.7))
            self.road.append(lum(f[533:551, 357:568]))
        self.wall.append(lum(f[24:124, 1530:1674]))

    def result(self, key):
        data = self.finish()
        a = np.array(self.light)
        gap = a[:, 0] - a[:, 2]
        sky = np.std(self.roofs, axis=0)
        cv.imwrite(
            key + "-sky.png",
            cv.applyColorMap(
                np.clip(sky * 42, 0, 255).astype(np.uint8), cv.COLORMAP_INFERNO
            ),
        )
        dz = np.diff(self.wall, axis=0)
        dz -= dz.mean((1, 2), keepdims=True)
        rho = (dz[:, :, 1:] * dz[:, :, :-1]).mean((1, 2)) / dz.var((1, 2))
        data.update(
            lab=np.median(a, 0).tolist(),
            gap=float(np.median(gap)),
            gap_range=np.percentile(gap, [5, 95]).tolist(),
            adjacent=float(np.median(rho)),
            brick_noise=float(np.median(dz.std((1, 2))) / np.sqrt(2)),
            road_step=float(
                np.median(np.abs(np.diff(self.road[:160], axis=0)).mean((1, 2)))
            ),
            wedge_std=float(np.mean(sky[115:136, 70:79])),
            sky_std=float(np.mean(sky[115:136, 44:53])),
        )
        Path(key + "-measures.json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
        print(
            key,
            "gap, forehead detail, step, rho, noise, sky, road, branch",
            *[
                round(x, 3)
                for x in (
                    data["gap"],
                    data["face"]["texture"],
                    data["face"]["step"],
                    data["adjacent"],
                    data["brick_noise"],
                    data["wedge_std"],
                    data["road_step"],
                    *data["branch_range"],
                )
            ],
            flush=True,
        )


def still(a, label):
    return np.vstack(
        [
            header(640, label),
            cv.resize(a, (640, 360), interpolation=cv.INTER_AREA),
            a[190:620, 1000:1640],
            a[742:1030, 990:1630],
            a[110:364, 177:817],
        ]
    )


def run(name):
    path = deliver(name)
    desc, x, y = TESTS[name]
    ref = cv.resize(cv.imread(str(REF)), (1920, 1080), interpolation=cv.INTER_CUBIC)
    title = name + "   /   " + desc
    fixed = three(ref, "AI reference   /   still", (x, y))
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
    audit = Measures()
    base = Measures() if name == "V23A" else None
    with ExitStack() as stack:
        streams = [reader(stack, p) for p in (CONTROL, path)]
        proc = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            a, b = [
                np.frombuffer(p.stdout.read(1080 * 1920 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for p in streams
            ]
            row = np.hstack(
                [
                    three(a, "V22Pier   /   control", (x, y)),
                    three(b, title, (x, y)),
                    fixed,
                ]
            )
            proc.stdin.write(memoryview(row))
            audit.push(b)
            if base:
                base.push(a)
            if i == 101:
                cv.imwrite(
                    name + "-comparison.png",
                    np.hstack(
                        [
                            still(a, "V22Pier   /   control"),
                            still(b, title),
                            still(ref, "AI reference   /   still"),
                        ]
                    ),
                )
                cv.imwrite(name + "-full.png", b)
                if base:
                    cv.imwrite("V22Pier-full.png", a)
                    cv.imwrite("photo-full.png", ref)
            if i in [29, 77, 185, 191, 200, 238, 295, 353]:
                cv.imwrite(f"{name}-{i}.jpg", row, [1, 98])
        proc.stdin.close()
        assert proc.wait() == 0
        for p in streams:
            assert not p.stdout.read(1) and p.wait() == 0
    verify(out, (1536, 674))
    assert packet(out, "a") == packet(CONTROL, "a")
    audit.result(name)
    if base:
        base.result("V22Pier")


if __name__ == "__main__":
    cv.setNumThreads(1)
    for n in sys.argv[1:] or TESTS:
        run(n)
