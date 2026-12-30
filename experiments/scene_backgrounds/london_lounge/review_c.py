"""Lounge C delivery and motion checks. Run beside the Lounge B control."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import FF, header, lum, packet, reader, verify
from integration import camera

BASE = "LoungeB-English.mp4"
OUT = "LoungeC-English.mp4"


def deliver():
    a, b = [
        json.loads(Path(k + ".scene.json").read_text()) for k in ("LoungeB", "LoungeC")
    ]
    for field in [
        "analysis",
        "windows",
        "restoration",
        "profile",
        "detail",
        "aligned_sha256",
        "badge_sha256",
        "plate_source",
    ]:
        assert a[field] == b[field], field
    assert b["profile"]["scale"] == 0.85 and b["integration"]["full_river"]
    sp.run(
        FF
        + [
            "-i",
            "LoungeC.mp4",
            "-i",
            BASE,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-metadata",
            "comment=Original English presenter in an AI-generated Tower Bridge lounge. Lounge C.",
            "-movflags",
            "+faststart",
            OUT,
        ],
        check=True,
    )
    verify(OUT)
    assert packet(OUT, "v") == packet("LoungeC.mp4", "v")
    assert packet(OUT, "a") == packet(BASE, "a")


def align(f, t):
    z, dx, dy = camera(t)
    matrix = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
    matrix[:, 2] += [dx, dy]
    return cv.warpAffine(
        f, matrix, (1920, 1080), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
    )


def compare():
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1728x528",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        OUT,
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
        "BC.mp4",
    ]
    stats = []
    labels = [
        header(864, k)
        for k in ["B   /   Control", "C   /   Wall shadow, sconce and camera"]
    ]
    with ExitStack() as stack:
        videos = [reader(stack, n) for n in [BASE, OUT]]
        enc = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            a, b = [
                np.frombuffer(p.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for p in videos
            ]
            c = align(b, round(i * 25 / 24) / 25)
            if i in (32, 101, 136, 185, 287, 350):
                cv.imwrite(f"LoungeC-{i}.png", b)
            if i == 101:

                def panel(f, label):
                    return np.vstack(
                        [
                            header(720, label),
                            cv.resize(f, (720, 405), interpolation=cv.INTER_AREA),
                            f[161:708, 982:1702],
                        ]
                    )

                cv.imwrite(
                    "BC.png",
                    np.hstack(
                        [panel(a, "B   /   Control"), panel(b, "C   /   Integrated")]
                    ),
                )
            enc.stdin.write(
                np.hstack(
                    [
                        np.vstack(
                            [
                                label,
                                cv.resize(f, (864, 486), interpolation=cv.INTER_AREA),
                            ]
                        )
                        for f, label in zip([a, b], labels)
                    ]
                ).tobytes()
            )
            if i == 0:
                template = lum(a[354:408, 1255:1399])
            _, score, _, (x, y) = cv.minMaxLoc(
                cv.matchTemplate(
                    lum(a[260:545, 1160:1490]), template, cv.TM_CCOEFF_NORMED
                )
            )
            assert score > 0.64
            x -= 95
            y -= 94
            data = []
            for f in (a, c):
                l = lum(f[200 + y : 660 + y, 1100 + x : 1600 + x])
                data.extend(
                    [
                        l[173:262, 72:111].mean(),
                        l[114:153, 301:314].mean(),
                        l[110:132, 198:250].mean(),
                        l[232:260, 282:300].mean(),
                    ]
                )
            stats.append(data)
        enc.stdin.close()
        assert enc.wait() == 0 and all(p.wait() == 0 for p in videos)
    verify("BC.mp4", (1728, 528))
    ranges = np.ptp(np.array([camera(i / 25) for i in range(375)]), axis=0)
    values = np.median(stats, axis=0).reshape(2, 4)
    result = {
        "zoom_dx_dy_range": ranges.tolist(),
        "tracked_luma_wall_hair_forehead_cheek_B_C": values.tolist(),
    }
    print(result)
    Path("lounge-c.json").write_text(json.dumps(result, indent=2))


def water_proof():
    from window import View

    src = cv.imread(str(Path(__file__).with_name("lounge.png")))
    panels = []
    for full in (False, True):
        view = View(src, full_river=full)
        motion = np.stack(
            [view.draw(i / 12)[585:871, :747, ::-1].copy() for i in range(48)]
        )
        std = np.std(motion, axis=0).mean(2)
        panel = cv.applyColorMap(
            np.uint8(np.clip(std * 46, 0, 255)), cv.COLORMAP_INFERNO
        )
        name = "C" if full else "B"
        panels.append(
            np.vstack(
                [header(747, name + "  /  River motion before camera movement"), panel]
            )
        )
        print(
            name,
            "water temporal SD under shade, far bank, main river",
            *[
                float(region.mean())
                for region in (
                    std[161:199, 171:201],
                    std[7:12, 589:715],
                    std[60:205, 361:654],
                )
            ],
        )
    cv.imwrite("water-BC.png", np.hstack(panels))


if __name__ == "__main__":
    cv.setNumThreads(1)
    deliver()
    compare()
    water_proof()
