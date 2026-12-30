"""Matched Wan 18 stills and the inherited 160-patch register."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wan17_metrics import measure
from wan18_study import SAMPLES

TRIALS = ("18A", "18B", "18C", "18D", "18Mix")
NAMES = ("17Mix", *TRIALS, "SeineF", "Off")


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY)


def crop_metrics(im, shift):
    x, y = shift
    g = gray(im)
    y0, x0 = np.indices((302, 226))
    oval = ((x0 - 112) / 96) ** 2 + ((y0 - 150) / 135) ** 2 < 1
    f = g[142 + y : 444 + y, 798 + x : 1024 + x][oval].mean()
    sides = np.vstack([im[157 + y : 361 + y, z + x : z + x + 119] for z in [650, 1052]])
    head = im[171 + y : 205 + y, 868 + x : 942 + x]

    def br(block):
        return block[..., 0].mean() / block[..., 2].mean()

    bank = gray(sides).mean()
    hp = g.astype("f") - cv.GaussianBlur(g.astype("f"), (7, 7), 1)
    return {
        "face": f,
        "bank": bank,
        "ratio": f / bank,
        "bankBR": br(sides),
        "foreheadBR": br(head),
        "ledgeL": g[1005:1035, 565:605].mean(),
        "ledgeR": g[1005:1035, 1220:1280].mean(),
        "outer": g[1005:1035, 1460:1520].mean(),
        "roofHP": hp[68:94, 659:781].std(),
        "woolHP": hp[602:691, 664:735].std(),
        "foreheadHP": hp[171 + y : 205 + y, 868 + x : 942 + x].std(),
    }


def save_table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def board(images, labels, title, subtitle, region, width=620):
    x, y, w, h = region
    height = round(width * h / w)
    sheet = Image.new("RGB", ((width + 12) * len(labels) + 28, height + 139), "#101821")
    d = ImageDraw.Draw(sheet)

    def label(pos, string, size, fg="#e8f1f9"):
        d.text(
            pos,
            string,
            fill=fg,
            font=ImageFont.truetype(
                "/System/Library/Fonts/Supplemental/Arial.ttf", size
            ),
        )

    label((20, 14), title, 26)
    label((20, 50), subtitle, 17, "#98b5c8")
    for i, name in enumerate(labels):
        left = 20 + i * (width + 12)
        label(
            (left, 87),
            name.replace("SeineF", "Seine F"),
            20,
            "#ebbc85" if i == 1 else "#cde1f0",
        )
        im = images[name][y : y + h, x : x + w, ::-1]
        sheet.paste(
            Image.fromarray(im).resize((width, height), Image.Resampling.LANCZOS),
            (left, 118),
        )
    return sheet


def verify_sources(folder, out, master, ref):
    # Locate the exact pose in the archived MP4 using adjacent frames as controls.
    checks = {
        "source": master["analysis"]["source"],
        "scale": 1.0,
        "seine_manifest": ref["reference"],
        "shutters": {},
        "pipeline": {},
    }
    base = folder.parent / "wan-b-17/Mix"
    pipeline = json.loads((base / "pipeline.json").read_text())
    for name in ("Control", "A", "B", "C", "D", "Mix", "Off"):
        root = folder / name
        stages = json.loads((root / "pipeline.json").read_text())
        assert stages == {**pipeline, "worker": "NearTram-B-wan18" + name}
        for f in (
            "axles.csv",
            "window.csv",
            "integration.csv",
            "interaction.csv",
            "face.csv",
        ):
            a, b = [np.loadtxt(path / f, delimiter=",") for path in (base, root)]
            assert a.shape == b.shape and np.isfinite(b).all()
            if f in ("axles.csv", "window.csv"):
                np.testing.assert_allclose(a, b, atol=1e-6)
        checks["pipeline"][name] = stages
    for key, path in [
        ("SeineF", folder.parent / "wan-b-13/SeineF-English.mp4"),
        ("17Mix", folder.parent / "wan-b-17/Budapest-17Mix-English.mp4"),
    ]:
        cap = cv.VideoCapture(str(path))
        assert cap.get(5) == 24 and cap.get(7) == 360

        def detail(im):
            crop = gray(im)[135:460, 770:1060].astype("f")
            return cv.GaussianBlur(crop, (5, 5), 1)

        for n in SAMPLES:
            src = detail(cv.imread(str(out / f"{key}-{n}.png")))
            cap.set(1, n - 1)
            errors = []
            for _ in range(3):
                ok, im = cap.read()
                assert ok
                errors.append(round(float(np.abs(src - detail(im)).mean()), 4))
            checks["shutters"][f"{key}-{n}"] = errors
        cap.release()
    print(checks["shutters"])
    (out / "audit.json").write_text(json.dumps(checks, indent=2))


def review(folder, local):
    out = folder / ("study" if local else "native")
    out.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("wan18_review.html"), out / "index.html")
    if not local:
        # Never promote decoded previews to source renders by changing the CLI flag.

        master = json.loads(
            (folder.parent / "wan-b-17/Mix/Budapest.scene.json").read_text()
        )
        for name in ("Control", "A", "B", "C", "D", "Mix", "Off"):
            root = folder / name
            record = json.loads((root / "Budapest.scene.json").read_text())
            assert record["treatment"]["name"] == "NearTram-B-wan18" + name
            assert record["treatment"]["baseline"] == master["treatment"]["name"]
            assert tuple(record["stills"]) == SAMPLES
            for k in (
                "analysis",
                "profile",
                "plate_sha256",
                "depth_sha256",
                "start",
                "windows",
            ):
                assert record[k] == master[k]
            key = {"Control": "17Mix", "Off": "Off"}.get(name, "18" + name)
            for n in SAMPLES:
                shutil.copyfile(root / f"study-{n}.png", out / f"{key}-{n}.png")
        ref = json.loads((folder / "Seine/SeineF-source.json").read_text())
        for k in ("analysis", "start", "detail", "windows"):
            assert ref[k] == master[k], k
        assert ref["profile"]["scale"] == 1 and tuple(ref["stills"]) == SAMPLES
        for n in SAMPLES:
            shutil.copyfile(
                folder / "Seine" / f"study-{n}.png", out / f"SeineF-{n}.png"
            )
        verify_sources(folder, out, master, ref)
    (out / "plates").mkdir(exist_ok=True)
    rows = []
    scores = {}
    frames = {}
    tag = "Local approximation" if local else "Source render"
    for n in SAMPLES:
        images = {name: cv.imread(str(out / f"{name}-{n}.png")) for name in NAMES}
        if not local:
            (out / "changes").mkdir(exist_ok=True)
            for key in (*TRIALS, "Off"):
                delta = cv.absdiff(images[key], images["17Mix"])
                assert cv.imwrite(
                    str(out / "changes" / f"{key}-{n}.png"),
                    cv.convertScaleAbs(delta, alpha=12),
                )
        frames[n] = images
        scores[n] = {}
        for k, im in images.items():
            assert im.shape == (1080, 1920, 3)
            ref = "SeineF" if k == "SeineF" else "17Mix"
            tmpl = gray(cv.imread(str(out / f"{ref}-192.png")))[195:281, 812:999]
            _, peak, _, (i, j) = cv.minMaxLoc(
                cv.matchTemplate(
                    gray(images[ref])[145:331, 757:1054], tmpl, cv.TM_CCOEFF_NORMED
                )
            )
            assert peak > 0.48, (n, k, peak)
            v = crop_metrics(im, (i - 55, j - 50))
            rows.append(
                dict(
                    frame=n,
                    name=k,
                    **{key: round(float(val), 4) for key, val in v.items()},
                )
            )
            if k not in ("SeineF", "Off"):
                scores[n][k] = measure(n, im)
        for trial in TRIALS:
            sheet = board(
                images,
                ["17Mix", trial, "SeineF"],
                f"Budapest   /   {trial}     +     Seine F",
                f"{tag}     •     Original English at 100%     •     {n / 24:g} s     •     Frame {n} at 24 fps",
                (0, 0, 1920, 1080),
            )
            sheet.save(out / f"plates/{trial}-{n}.png")
        board(
            images,
            ["Off", "18C", "17Mix"],
            "Ledge   /   Shadow direction",
            f"{tag}     •     {n / 24:g} s     •     Image-right ledge, native pixels",
            (1080, 865, 600, 215),
            600,
        ).save(out / f"plates/ledge-{n}.png")
    for key, roi in [("face", (620, 46, 600, 475)), ("texture", (330, 14, 600, 440))]:
        trial = "18Mix" if key == "face" else "18D"
        board(
            frames[192],
            ["17Mix", trial, "SeineF"],
            f"Budapest   /   {key.capitalize()}",
            f"{tag}     •     8 s     •     Native pixels",
            roi,
            600,
        ).save(out / f"{key}.png")
    save_table(out / "samples.csv", rows)
    counts = {k: 0 for k in scores[192]}
    survey = []
    for row in csv.DictReader((folder.parent / "wan-b-17/study/targets.csv").open()):
        r = {k: row[k] for k in ["group", "patch", "metric", "frames", "low", "high"]}
        for key in counts:
            v = median(
                scores[int(n)][key][r["patch"]][r["metric"]]
                for n in r["frames"].split(",")
            )
            r[key] = round(v, 3)
            counts[key] += int(float(r["low"]) <= r[key] <= float(r["high"]))
            if key == "17Mix" and local:
                assert abs(r[key] - float(row[key])) < 0.002
        survey.append(r)
    assert len(survey) == 160
    save_table(out / "targets.csv", survey)
    if not local:
        from wan18_deltas import measure_changes

        measure_changes(out)
    print(counts)
    (out / "data.js").write_text(
        "window.study="
        + json.dumps({"rows": rows, "counts": counts, "local": local})
        + ";"
    )
    for k in NAMES:
        item = [r for r in rows if r["name"] == k and r["frame"] != 36]
        print(
            k,
            *[
                round(median(r[metric] for r in item), 3)
                for metric in list(item[0])[2:]
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    review(args.folder, args.local)
