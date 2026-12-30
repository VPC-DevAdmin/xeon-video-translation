"""Prepare synchronized 4–9 s clips. Run in the wan-b-25 review directory."""
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import FF, read, sha, stream
from review_wan21 import check

BASE = Path("../wan-b-24/Mix")
OLD = BASE.parent / "Budapest-24Mix-English.mp4"
LABELS = {"Mix": "Window light correction"}
TRIALS = {k: Path(f"Budapest-25{k}-English.mp4") for k in LABELS}


def prepare():
    ref = read(BASE / "Budapest.scene.json")
    for key, out in TRIALS.items():
        job = Path(key)
        raw = job / "Budapest.mp4"
        assert sha(raw) == (job / "worker.sha256").read_text().split()[0]
        scene = read(job / "Budapest.scene.json")
        for fld in ("profile", "plate_sha256", "depth_sha256", "start", "plate_start",
                    "windows", "analysis", "restoration", "detail"):
            assert scene[fld] == ref[fld], (key, fld)
        t = scene["treatment"]
        assert t["baseline"] == "NearTram-B-wan24Mix" and t["wan25"]["trial"] == key and t["wan24"]["trial"] == "C" and t["wan23"]["trial"] == "A" and t["wan22"]["trial"] == "Control"
        assert t["wan19"] == {"contrast_reduction": 0, "sigma_native": 2.35}
        assert t["wan21"]["traffic"] == 1 and t["wan21"]["light"] == 0
        assert not t["wan20"]["windows"]
        assert scene["profile"]["scale"] == 1 and t["wan21"]["seconds"] == [4, 9]
        assert read(job / "pipeline.json") == {
            **read(BASE / "pipeline.json"), "worker": "NearTram-B-wan25" + key}
        seq = np.loadtxt(job / "frames24.csv", dtype=int)
        np.testing.assert_array_equal(seq, ((np.arange(100,225)+.5)*24/25).astype(int))
        for csv in ("window", "axles", "face", "integration", "interaction", "cars20",
                    "quay21", "bank20", "windows23"):
            observed = np.loadtxt(job / f"{csv}.csv", delimiter=",")
            expected = np.loadtxt(BASE / f"{csv}.csv", delimiter=",")
            if csv == "face":
                np.testing.assert_array_equal(observed[:, 3:], 0)
                print(key, "max face EV delta", np.abs(observed - expected).max(0))
            elif csv == "bank20":
                np.testing.assert_array_equal(observed[:, 2:], expected[:, 2:])
                np.testing.assert_array_equal(observed[:, 1], 0)
            else:
                np.testing.assert_array_equal(observed, expected)
        sp.run(FF + ["-i", raw, "-i", OLD, "-map", "0:v:0", "-map", "1:a:0",
                     "-map_metadata", "-1", "-c", "copy", "-movflags", "+faststart", out],
               check=True)
        assert stream(out, "v") == stream(raw, "v") and stream(out, "a") == stream(OLD, "a")
        check(out)


def compare():
    for key, candidate in TRIALS.items():
        label = "25"+key
        title = Image.new("RGB", (1920, 52), "#10161e")
        draw = ImageDraw.Draw(title)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
        for i, text in enumerate(("24Mix    Previous",
                                  label + "    " + LABELS[key])):
            draw.text((24+960*i, 11), text, fill="#e0ecec", font=font)
        title.save("title.png")
        filters = []
        for i in range(2):
            filters.extend([
                f"[{i}:v]split=4[f{i}][a{i}][b{i}][d{i}]",
                f"[f{i}]scale=960:540:flags=lanczos[w{i}]",
                f"[a{i}]crop=720:216:0:48,scale=960:288:flags=bilinear[p{i}]",
                f"[b{i}]crop=150:50:596:106,scale=600:200:flags=bilinear[u{i}]",
                f"[d{i}]crop=90:50:1380:326,scale=360:200:flags=bilinear[v{i}]",
                f"[u{i}][v{i}]hstack=2[r{i}]",
                f"[w{i}][p{i}][r{i}]vstack=3[c{i}]",
            ])
        filters.extend(["[c0][c1]hstack=2[rows]", "[2:v]format=yuv420p[h]",
                        "[h][rows]vstack=2:shortest=1,setsar=1[cmp]"])
        out = f"24Mix-vs-{label}.mp4"
        sp.run(FF + ["-i", OLD, "-i", candidate, "-framerate", "24", "-loop", "1", "-i",
                     "title.png", "-filter_complex", ";".join(filters), "-map", "[cmp]",
                     "-map", "0:a", "-t", "5", "-c:a", "copy", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "13", "-pix_fmt", "yuv420p",
                     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace",
                     "bt709", "-map_metadata", "-1", "-movflags", "+faststart", out],
               check=True)
        check(out)


def inspect():
    """Follow the last opening using the unmodulated video as a reference."""
    files = {"Steady": Path("../wan-b-22/Budapest-22Control-English.mp4"),
             "23A": Path("../wan-b-23/Budapest-23A-English.mp4"),
             **{f"24{k}": BASE.parent / f"Budapest-24{k}-English.mp4"
                for k in ("A", "B", "C", "Mix")}, "25Mix": TRIALS["Mix"]}
    caps = [cv.VideoCapture(str(f)) for f in files.values()]
    profiles = []
    still = Image.new("RGB", (1000, 74+6*141), "#10161e")
    draw = ImageDraw.Draw(still)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
    for i, label in enumerate(("Before dimming     2.50 s", "Dimmest point     4.67 s")):
        draw.text((145+425*i, 22), label, font=font, fill="#e9f6ff")
    for n in range(120):
        frames = [c.read()[1][:270, :745, ::-1].copy() for c in caps]
        # Fit the center of the unaltered light and sample across the same
        # row in every encoded clip. Compare core vs right rim and trough.
        grey = frames[0][120:143, 697:715].astype("f") @ np.float32([.2126,.7152,.0722])
        _, _, _, peak = cv.minMaxLoc(cv.GaussianBlur(grey, (7, 7), 1.6))
        x, y = 697+peak[0], 120+peak[1]
        profiles.append([f[y-3:y+3, x-14:x+15].mean(0) for f in frames])
        if n in (60, 112):
            for j,(name,f) in enumerate(zip(files,frames)):
                if not j:
                    continue
                top = 74+(j-1)*141
                draw.text((22, top+48),name,font=font,fill="#b0e8da" if j==6 else "#e9f6ff")
                crop = Image.fromarray(f[109:153,604:742]).resize((414,132),Image.Resampling.BILINEAR)
                still.paste(crop,(145+425*int(n==112),top))
    for c in caps:
        c.release()
    still.save("windows.png")
    data = np.array(profiles)
    lum = data @ [.2126,.7152,.0722]
    core = lum[:,:,12:17].mean(-1)
    edge = lum[:,:,22:25].mean(-1)
    # Is there a local dark contour, then a rebound on the outward slope?
    rebound = (lum[:,:,22:25].max(-1)-lum[:,:,16:21].min(-1)).clip(0)
    report = {}
    for k, name in enumerate(files):
        report[name] = dict(core_pre=core[60,k], core_late=core[112,k],
                            rim_late=edge[112,k], min_core_minus_rim=(core-edge)[:,k].min(),
                            max_edge_rebound=rebound[:,k].max(),
                            max_core_step=abs(np.diff(core[:,k])).max())
        report[name] = {a:round(float(b),1) for a,b in report[name].items()}
        print(name, report[name])
    Path("profile.json").write_text(json.dumps(report,indent=2))
    np.save("profiles.npy", data)
    assert (core-edge)[:,-1].min() > 0 and rebound[:,-1].max() < 5


if __name__ == "__main__":
    for action in sys.argv[1:] or ["prepare","compare","inspect"]:
        {"prepare": prepare, "compare": compare, "inspect": inspect}[action]()
