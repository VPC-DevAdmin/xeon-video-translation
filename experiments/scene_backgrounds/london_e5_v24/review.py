"""Publish and verify V24 in the local review directory next to v23."""

import json
import shutil
import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "london_e5_v22"))
from inspect_clips import header, lum, reader
from publish import FF, REF, digest, packet, verify

BASE = Path("../v23/V23I-English.mp4")
SOUND = Path("../v22/exterior.m4a")
CUTS = {
    "A": "Hair and sleeves",
    "B": "Badge shadow",
    "C": "Skin texture",
    "D": "Masonry and arch",
    "E": "Leaves",
    "F": "Ambience",
    "Mix": "Combined",
}
FRAMES = [32, 47, 101, 129, 136, 143, 150, 185, 244, 287, 289, 350]
PHOTO = cv.resize(cv.imread(str(REF)), (1920, 1080), interpolation=cv.INTER_LANCZOS4)


def deliver(k):
    name = "V24" + k
    source = BASE if k == "F" else Path(name + ".mp4")
    audio = SOUND if k in ("F", "Mix") else BASE
    meta = json.loads(BASE.with_name("V23I.scene.json").read_text())
    assert meta["profile"]["scale"] == 0.85 and meta["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    assert meta["plate_sha256"] == digest("../v23/V23H-plate.mp4")
    audit = Path(name + ".scene.json")
    if k == "F":
        meta.update(
            scene=name,
            trial={
                "control": "V23I",
                "flags": k,
                "video": "copy",
                "audio": "exterior.m4a",
            },
        )
        audit.write_text(json.dumps(meta, indent=2))
    else:
        actual = json.loads(audit.read_text())
        trial = actual["trial"]
        assert trial["control"] == "V23I" and trial["flags"] == (
            "ABCDEF" if k == "Mix" else k
        )
        assert trial["coverage"] == meta["trial"]["coverage"]
        if "B" in trial["flags"]:
            assert trial["badge"] == digest("badge.npy")
        if "D" in trial["flags"]:
            assert trial["atlas"] == digest(HERE.parent / "london_e5_v22/warehouse.png")
        assert actual == dict(meta, scene=name, trial=trial)
    out = Path(name + "-English.mp4")
    sp.run(
        FF
        + [
            "-i",
            source,
            "-i",
            audio,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            "comment="
            + name
            + " | Original English | Generated London background and assisted restoration",
            out,
        ],
        check=True,
    )
    verify(out)
    assert packet(out, "v") == packet(source, "v") and packet(out, "a") == packet(
        audio, "a"
    )
    return out


def detail(a):
    return a - cv.GaussianBlur(a, (0, 0), 1.15)


def measure(file, name):
    verify(file)
    template = lum(cv.imread("../v22/V22Pier-full.png")[355:409, 1255:1399])
    data = []
    track = np.load("badge.npy")
    prev = None
    with ExitStack() as stack:
        video = reader(stack, file)
        for i in range(360):
            f = np.frombuffer(video.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                1080, 1920, 3
            )
            if i in FRAMES:
                cv.imwrite(f"{name}-{i}.png", f)
            l = lum(f[260:545, 1160:1490])
            _, q, _, (x, y) = cv.minMaxLoc(
                cv.matchTemplate(l, template, cv.TM_CCOEFF_NORMED)
            )
            assert q > 0.65
            x += 1160 - 95
            y += 260 - 95
            face = f[y : y + 285, x : x + 330]
            lab = cv.cvtColor(face.astype("f") / 255, cv.COLOR_BGR2LAB)
            cheek = lab[167:185, 214:236, 0]
            forehead = lab[53:75, 134:190]
            hair = face[26:54, 76:130].astype("f")
            b, g, _r = cv.split(hair)
            cool = np.maximum(b - g, 0)
            wall = lum(f[265:420, 868:963])
            arm = f[645:731, 1020:1110].astype("f")
            a = arm[:, :, 0] - arm[:, :, 1]
            u, v = np.rint(track[round(i * 25 / 24)]).astype(int)
            card = f[v + 6 : v + 54, u - 43 : u + 27].astype("f")
            shadow = card[:, :, 0] - card[:, :, 1]
            d = detail(cheek)
            data.append(
                [
                    forehead[:, :, 0].mean() - cheek.mean(),
                    np.hypot(*forehead[:, :, 1:].mean((0, 1))),
                    np.percentile(cool, 90),
                    np.percentile(a, 90),
                    d.std(),
                    np.abs(d - prev).mean() if prev is not None else 0.0,
                    wall.mean(),
                    np.percentile(shadow, 90),
                    q,
                ]
            )
            prev = d
        assert not video.stdout.read(1) and video.wait() == 0
    arr = np.array(data)
    aud = np.frombuffer(
        sp.check_output(FF + ["-i", file, "-map", "0:a", "-f", "f32le", "-"]), "<f4"
    )
    floor = 10 * np.log10(1e-12 + np.mean(aud[:1440000].reshape(-1, 4800) ** 2, 1))
    metrics = {
        "gap": np.median(arr[:, 0]),
        "forehead_chroma": np.median(arr[:, 1]),
        "hair_p90": np.median(arr[:, 2]),
        "sleeve_p90": np.median(arr[:, 3]),
        "cheek_detail_101": arr[101, 4],
        "cheek_detail": np.median(arr[:, 4]),
        "cheek_step": np.median(arr[1:, 5]),
        "cheek_step95": np.percentile(arr[1:, 5], 95),
        "wall_maxstep": np.abs(np.diff(arr[:, 6])).max(),
        "badge_136": arr[136, 7],
        "floor_db": np.percentile(floor, 5),
        "match_min": arr[:, 8].min(),
    }
    metrics = {key: round(float(value), 3) for key, value in metrics.items()}
    Path(name + "-metrics.json").write_text(json.dumps(metrics, indent=2))
    print(name, metrics, flush=True)


def sheet(k):
    name = "V24" + k

    def column(key):
        def get(i):
            return PHOTO if key == "Photo" else cv.imread(f"{key}-{i}.png")

        wide = get(101)
        rows = [
            header(512, key),
            cv.resize(wide, (512, 288), interpolation=cv.INTER_AREA),
        ]
        rows += [wide[212:564, 1060:1572], get(136)[768:1060, 1080:1592]]
        if k == "D" or k == "Mix":
            rows.append(wide[60:540, 735:1247])
        if k == "E" or k == "Mix":
            rows.extend([get(129)[240:570, 100:612], get(287)[740:1030, 655:1167]])
        return np.vstack(rows)

    cv.imwrite(
        name + "-comparison.png",
        np.hstack([column(key) for key in ["V23I", name, "Photo"]]),
    )


def movie(k, file):
    # One encoded stream keeps all three panes frame-locked through scrubbing.
    name = "V24" + k
    x, y = {
        "A": (1060, 220),
        "B": (1080, 736),
        "C": (1060, 220),
        "D": (736, 134),
        "E": (650, 736),
        "F": (1060, 220),
        "Mix": (1060, 220),
    }[k]

    def pane(f, key):
        return np.vstack(
            [
                header(512, key),
                cv.resize(f, (512, 288), interpolation=cv.INTER_AREA),
                f[y : y + 344, x : x + 512],
            ]
        )

    photo = pane(PHOTO, "Photo  /  still")
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1536x674",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        file,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:a",
        "copy",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        name + "-comparison.mp4",
    ]
    with ExitStack() as stack:
        videos = [reader(stack, p) for p in [BASE, file]]
        enc = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            pics = [
                np.frombuffer(v.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for v in videos
            ]
            enc.stdin.write(
                np.hstack([pane(pics[0], "V23I"), pane(pics[1], name), photo]).tobytes()
            )
        enc.stdin.close()
        assert enc.wait() == 0 and all(v.wait() == 0 for v in videos)
    verify(name + "-comparison.mp4", (1536, 674))


def quiet_mix():
    """Hold every video packet fixed to audition just the two sound beds."""
    mix = Path("V24Mix-English.mp4")
    out = Path("V24Mix-Quiet-English.mp4")
    sp.run(
        FF
        + [
            "-i",
            mix,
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
            "comment=V24Mix | Original English with V23I audio | Generated London background and assisted restoration",
            out,
        ],
        check=True,
    )
    verify(out)
    assert packet(out, "v") == packet(mix, "v") and packet(out, "a") == packet(
        BASE, "a"
    )
    proof = cv.imread("V24Mix-comparison.png")
    cv.imwrite("V24Mix-preview.png", proof[:1000])


if __name__ == "__main__":
    cv.setNumThreads(1)
    for key in sys.argv[1:] or ["base", *CUTS]:
        if key == "base":
            measure(BASE, "V23I")
        elif key == "report":
            quiet_mix()
            stats = {
                n: json.loads(Path(n + "-metrics.json").read_text())
                for n in ["V23I", *["V24" + k for k in CUTS]]
            }
            Path("summary.json").write_text(json.dumps(stats, indent=2))
            shutil.copyfile(HERE / "review.html", "index.html")
        else:
            path = deliver(key)
            measure(path, "V24" + key)
            sheet(key)
            movie(key, path)
