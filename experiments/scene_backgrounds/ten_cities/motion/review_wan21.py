"""Assemble and verify the two registered 4–9s Budapest motion comparisons."""
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import FF, read, sha, stream

BASE = Path("../wan-b-20/Mix")
CONTROL = BASE.parent / "Budapest-20Mix-English.mp4"
CLEAN = Path("20Mix-4-9s.mp4")
TRIALS = {"Mix": Path("Budapest-21Mix-English.mp4"),
          "Plus": Path("Budapest-21Plus-English.mp4")}


def check(path):
    v, a = json.loads(sp.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
    ))["streams"]
    assert (v["width"], v["height"], v["r_frame_rate"], v["nb_frames"]) == (
        1920, 1080, "24/1", "120")
    assert float(v["duration"]) == float(a["duration"]) == 5
    print(path, v["codec_name"], a["codec_name"], v["nb_frames"], flush=True)


def cut():
    sp.run(FF + ["-ss", "4", "-i", CONTROL, "-t", "5", "-map_metadata", "-1",
                 "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-tune", "grain",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", CLEAN],
           check=True)
    check(CLEAN)


def prepare():
    ref = read(BASE / "Budapest.scene.json")
    sound = stream(CLEAN, "a")
    for key, out in TRIALS.items():
        job = Path(key)
        raw = job / "Budapest.mp4"
        assert sha(raw) == (job / "worker.sha256").read_text().split()[0]
        scene = read(job / "Budapest.scene.json")
        for fld in ("profile", "plate_sha256", "depth_sha256", "start", "plate_start",
                    "windows", "analysis", "restoration", "detail"):
            assert scene[fld] == ref[fld], (key, fld)
        t = scene["treatment"]
        assert t["baseline"] == "NearTram-B-wan20Mix" and t["wan21"]["trial"] == key
        assert t["wan19"] == {"contrast_reduction": 0, "sigma_native": 2.35}
        assert scene["profile"]["scale"] == 1 and t["wan21"]["seconds"] == [4, 9]
        assert read(job / "pipeline.json") == {
            **read(BASE / "pipeline.json"), "worker": "NearTram-B-wan21" + key}
        for csv in ("window", "axles", "face", "integration", "interaction", "cars20", "bank20"):
            observed = np.loadtxt(job / f"{csv}.csv", delimiter=",")
            expected = np.loadtxt(BASE / f"{csv}.csv", delimiter=",")
            if csv == "face":
                np.testing.assert_array_equal(observed[:, 3:], 0)
                print(key, "max face EV delta", np.abs(observed - expected).max(0))
            else:
                np.testing.assert_array_equal(observed, expected)
        sp.run(FF + ["-i", raw, "-i", CLEAN, "-map", "0:v:0", "-map", "1:a:0",
                     "-map_metadata", "-1", "-c", "copy", "-movflags", "+faststart", out],
               check=True)
        assert stream(out, "v") == stream(raw, "v") and stream(out, "a") == sound
        check(out)
    assert sha(Path("Mix/quay21.csv")) == sha(Path("Plus/quay21.csv"))


def compare():
    for key, file in TRIALS.items():
        title = Image.new("RGB", (1920, 52), "#10161e")
        draw = ImageDraw.Draw(title)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
        for i, label in enumerate(("20Mix    Original", "21" + key + "    Quay traffic and local lighting")):
            draw.text((24+960*i, 11), label, fill="#e0ecec", font=font)
        title.save("title.png")
        filters = []
        for i in range(2):
            filters.extend([
                f"[{i}:v]split=3[f{i}][a{i}][b{i}]",
                f"[f{i}]scale=960:540:flags=lanczos[w{i}]",
                f"[a{i}]crop=960:288:0:28[p{i}]",
                f"[b{i}]crop=672:140:0:416,scale=960:200:flags=lanczos[r{i}]",
                f"[w{i}][p{i}][r{i}]vstack=3[c{i}]",
            ])
        filters.extend(["[c0][c1]hstack=2[rows]", "[2:v]format=yuv420p[h]",
                        "[h][rows]vstack=2:shortest=1,setsar=1[cmp]"])
        out = f"20Mix-vs-21{key}.mp4"
        sp.run(FF + ["-i", CLEAN, "-i", file, "-framerate", "24", "-loop", "1", "-i",
                     "title.png", "-filter_complex", ";".join(filters), "-map", "[cmp]",
                     "-map", "0:a", "-t", "5", "-c:a", "copy", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "13", "-pix_fmt", "yuv420p",
                     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace",
                     "bt709", "-map_metadata", "-1", "-movflags", "+faststart", out],
               check=True)
        check(out)


def analyze():
    # Compare to original delivery, avoiding re-encode residuals in the baseline cut.
    regions = {"dome": (184, 124, 260, 164), "east_wing": (380, 194, 507, 241),
               "west_wing": (47, 195, 150, 240), "pier": (1660, 290, 1760, 386),
               "hillside": (635, 122, 669, 148), "quay": (130, 493, 565, 524),
               "face": (880, 190, 976, 321), "sky": (312, 28, 446, 71)}
    caps = [cv.VideoCapture(str(f)) for f in (CONTROL, *TRIALS.values())]
    caps[0].set(cv.CAP_PROP_POS_FRAMES, 96)
    samples = []
    for _ in range(120):
        images = [cv.cvtColor(c.read()[1], cv.COLOR_BGR2GRAY).astype("f") for c in caps]
        row = []
        for x0, y0, x1, y1 in regions.values():
            roi = [a[y0:y1, x0:x1] for a in images]
            row.append([(float(a.mean()), float(np.percentile(a-roi[0], 99.6))) for a in roi])
        samples.append(row)
    for c in caps:
        c.release()
    a = np.array(samples)
    report = {}
    for i, name in enumerate(regions):
        means = a[:, i, :, 0]
        d = means - means[:, :1]
        report[name] = dict(peak_to_peak=np.ptp(means, axis=0).round(2).tolist(),
                            range_vs_control=np.ptp(d, axis=0).round(2).tolist(),
                            max_step=np.abs(np.diff(means, axis=0)).max(0).round(2).tolist(),
                            bright_delta=np.median(a[:, i, :, 1], axis=0).round(2).tolist())
        print(name, report[name])
    Path("results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for step in sys.argv[1:] or ("cut", "prepare", "compare", "analyze"):
        {"cut": cut, "prepare": prepare, "compare": compare, "analyze": analyze}[step]()
