"""Prepare synchronized 4–9 s clips. Run in the wan-b-23 review directory."""
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import FF, read, sha, stream
from review_wan21 import check

BASE = Path("../wan-b-22/Mix")
OLD = BASE.parent / "Budapest-22Mix-English.mp4"
A = Path("Budapest-23A-English.mp4")
B = Path("Budapest-23B-English.mp4")
REF = BASE.parent / "Budapest-22Control-English.mp4"


def prepare():
    ref = read(BASE / "Budapest.scene.json")
    for key, out in [("A", A), ("B", B)]:
        job = Path(key)
        raw = job / "Budapest.mp4"
        assert sha(raw) == (job / "worker.sha256").read_text().split()[0]
        scene = read(job / "Budapest.scene.json")
        for fld in ("profile", "plate_sha256", "depth_sha256", "start", "plate_start",
                    "windows", "analysis", "restoration", "detail"):
            assert scene[fld] == ref[fld], (key, fld)
        t = scene["treatment"]
        assert t["baseline"] == "NearTram-B-wan22Mix" and t["wan23"]["trial"] == key and t["wan22"]["trial"] == "Control"
        assert t["wan19"] == {"contrast_reduction": 0, "sigma_native": 2.35}
        assert t["wan21"]["traffic"] == 1 and t["wan21"]["light"] == 0
        assert not t["wan20"]["windows"]
        assert scene["profile"]["scale"] == 1 and t["wan21"]["seconds"] == [4, 9]
        assert read(job / "pipeline.json") == {
            **read(BASE / "pipeline.json"), "worker": "NearTram-B-wan23" + key}
        for csv in ("window", "axles", "face", "integration", "interaction", "cars20",
                    "quay21", "bank20"):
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
    for candidate, label in [(A, "23A"), (B, "23B")]:
        title = Image.new("RGB", (1920, 52), "#10161e")
        draw = ImageDraw.Draw(title)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
        for i, text in enumerate(("22Mix    Previous",
                                  label + "    Stronger window variation")):
            draw.text((24+960*i, 11), text, fill="#e0ecec", font=font)
        title.save("title.png")
        filters = []
        for i in range(2):
            filters.extend([
                f"[{i}:v]split=3[f{i}][a{i}][b{i}]",
                f"[f{i}]scale=960:540:flags=lanczos[w{i}]",
                f"[a{i}]crop=720:216:0:48,scale=960:288:flags=lanczos[p{i}]",
                f"[b{i}]crop=672:140:0:416,scale=960:200:flags=lanczos[r{i}]",
                f"[w{i}][p{i}][r{i}]vstack=3[c{i}]",
            ])
        filters.extend(["[c0][c1]hstack=2[rows]", "[2:v]format=yuv420p[h]",
                        "[h][rows]vstack=2:shortest=1,setsar=1[cmp]"])
        out = f"22Mix-vs-{label}.mp4"
        sp.run(FF + ["-i", OLD, "-i", candidate, "-framerate", "24", "-loop", "1", "-i",
                     "title.png", "-filter_complex", ";".join(filters), "-map", "[cmp]",
                     "-map", "0:a", "-t", "5", "-c:a", "copy", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "13", "-pix_fmt", "yuv420p",
                     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace",
                     "bt709", "-map_metadata", "-1", "-movflags", "+faststart", out],
               check=True)
        check(out)


def measure():
    # Compare against the steady 22 control, which has identical traffic and camera.
    caps = [cv.VideoCapture(str(p)) for p in (REF, OLD, A, B)]
    windows = read(Path("B/Budapest.scene.json"))["treatment"]["wan23"]["anchors"]
    samples = []
    # Downsample to a phone-sized view and measure how much of the palace
    # changes visibly against the exact same frame with steady illumination.
    area = []
    for n in range(120):
        frames = [c.read()[1] for c in caps]
        small = [cv.resize(cv.cvtColor(f[72:264,:720], cv.COLOR_BGR2GRAY),
                           (270,72), interpolation=cv.INTER_AREA).astype("f") for f in frames]
        area.append([int((abs(f-small[0]) >= 10).sum()) for f in small[1:]])
        areas = [(186, 125, 262, 164), (380, 194, 507, 241), (47, 195, 150, 240),
                 (1660, 290, 1760, 386), (130, 493, 565, 524), (880, 190, 976, 321)]
        areas.extend((x-4, y-4, x+5, y+5) for x, y in windows)
        samples.append([[f[y:b, x:r, ::-1].mean((0, 1)) for f in frames]
                        for x, y, r, b in areas])
    for cap in caps:
        cap.release()
    rgb = np.array(samples)
    y = rgb @ [0.2126, 0.7152, 0.0722]
    rb = rgb[..., 0] / rgb[..., 2]
    summary = {}
    for j, name in enumerate(["dome", "east", "west", "bridge", "traffic", "face", *map(str, windows)]):
        dy = y[:, j, 1:] - y[:, j, :1]
        diff = rb[:, j, 1:] / rb[:, j, :1] - 1
        summary[name] = dict(peak_abs_y=abs(dy).max(0).round(2).tolist(),
                             peak_abs_rb_percent=(100*abs(diff).max(0)).round(2).tolist(),
                             span_y=np.ptp(dy, axis=0).round(2).tolist())
        if j < 6:
            print(name, summary[name])
    summary["median_pixels_above_10"] = np.median(area, axis=0).tolist()
    spans = np.array([summary[str(p)]["span_y"] for p in windows])
    summary["window_span_median"] = np.median(spans, axis=0).tolist()
    summary["window_span_max"] = spans.max(0).tolist()
    for k in ("median_pixels_above_10", "window_span_median", "window_span_max"):
        print(k, summary[k])
    Path("results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    for step in sys.argv[1:] or ("prepare", "compare", "measure"):
        {"prepare": prepare, "compare": compare, "measure": measure}[step]()
