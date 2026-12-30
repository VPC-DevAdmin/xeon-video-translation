"""Compare V4 to V5 with source and clock checks, without touching Budapest."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from comparisons import FONT
from plume import run
from review import BASE, FF, REF, camera, packet, probe, same_clock
from verify import digest


def verify(city):
    record = json.loads(Path(city + ".scene.json").read_text())
    old = json.loads(Path("../v4", city + ".scene.json").read_text())
    assert record["profile"] == old["profile"] and record["profile"]["scale"] == 1
    for key in ("start", "analysis", "windows", "detail", "restoration"):
        assert record[key] == REF[key]
    clips = []
    for k, sha in record["source_assets"].items():
        if k.endswith(".npy"):
            assert REF["source_assets"][k] == sha
        else:
            assert digest(Path("wan", k)) == sha, k
        if k.endswith("-a.mp4"):
            clips.append(k)
            info = probe(Path("wan", k))
            assert info["avg_frame_rate"] == "24/1"
            assert int(info["nb_frames"]) == (101 if city == "Trafalgar" else 81)
    assert len(clips) == (4 if city == "Trafalgar" else 2)
    assert same_clock(city + "-English.mp4")
    assert packet(city + "-English.mp4") == packet(BASE)
    print(city, clips, "verified")


def comparison(detail):
    cmd = FF.copy()
    filters = []
    for index, city in enumerate(("Trafalgar", "Prague")):
        for side, folder in enumerate(("../v4/", "./")):
            k = index * 2 + side
            cmd += ["-i", folder + city + "-English.mp4"]
            crop = ""
            if detail:
                crop = ["crop=448:252:0:434,", "crop=896:504:1024:416,"][index]
            label = f"V{side + 4}    /    {city}"
            filters.append(
                f"[{k}:v]{crop}scale=960:540:flags=lanczos,setsar=1,pad=960:580:0:40:color=0x101d2a,drawtext=fontfile='{FONT}':text='{label}':fontcolor=0xffdea0:fontsize=21:x=22:y=9[c{k}]"
            )
    filters.append(
        "[c0][c1][c2][c3]xstack=inputs=4:layout=0_0|960_0|0_580|960_580[grid]"
    )
    stem = "Details" if detail else "Compare"
    output = stem + ".mp4"
    sp.run(
        cmd
        + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[grid]",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )
    assert same_clock(output) and packet(output) == packet(BASE)
    sp.run(
        FF + ["-ss", "4.5", "-i", output, "-frames:v", "1", stem + ".png"], check=True
    )


def prague(version):
    # Exclude the boat, camera motion and presenter. Inspect the right-hand
    # water once the launch has passed out of this region.
    cap = cv.VideoCapture(f"../v{version}/Prague-English.mp4")
    stack = []
    for n in range(360):
        ok, img = cap.read()
        assert ok
        if n < 220:
            continue
        z, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy] + m[:, :2] @ np.float64([1380, 437])
        right = cv.warpAffine(
            cv.cvtColor(img, cv.COLOR_BGR2GRAY),
            m,
            (540, 500),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )
        stack.append(cv.GaussianBlur(right, (5, 5), 1))
    cap.release()
    a = np.float32(stack)
    sd = a.std(0)
    cv.imwrite(
        f"V{version}-right.png",
        cv.applyColorMap(np.clip(sd * 30, 0, 255).astype("uint8"), cv.COLORMAP_TURBO),
    )
    stats = {}
    for tag, x, y, w, h in [
        ("above", 50, 81, 330, 30),
        ("lip", 30, 136, 170, 20),
        ("slot", 60, 202, 142, 12),
        ("stone", 329, 296, 28, 95),
        ("diamond", 85, 290, 80, 77),
        ("far_right", 496, 278, 18, 88),
    ]:
        patch = a[:, y : y + h, x : x + w]
        stats[tag] = {
            "sd": float(patch.std(0).mean()),
            "change_8_frames": float(np.abs(patch[8:] - patch[:-8]).mean()),
        }
    return stats


if __name__ == "__main__":
    verify("Prague")
    verify("Trafalgar")
    stats = {
        i: {"Prague": prague(i), "plume": run(f"../v{i}/Trafalgar-English.mp4")}
        for i in (4, 5)
    }
    Path("checks.json").write_text(json.dumps(stats, indent=2))
    comparison(True)
    comparison(False)
