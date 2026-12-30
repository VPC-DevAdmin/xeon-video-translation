"""Verify the matched English exposures and build a stable anonymous viewer."""

import json
import secrets
import shutil
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_wan18_focus import measure

FRAMES = (96, 192, 300)
NAMES = ("Control", "A", "B", "C")


def verify(root):
    ref = root.parent / "wan-b-18/Mix"
    parent = json.loads((ref / "Budapest.scene.json").read_text())
    for key in NAMES:
        path = root / key
        record = json.loads((path / "Budapest.scene.json").read_text())
        audit = json.loads((path / "pipeline.json").read_text())
        assert (
            audit["worker"] == "NearTram-B-wan19" + key == record["treatment"]["name"]
        )
        assert record["treatment"]["baseline"] == "NearTram-B-wan18Mix"
        assert record["profile"]["scale"] == 1 and record["start"] == 437
        assert tuple(record["stills"]) == FRAMES
        assert audit["ordered_once_per_input"] == [
            "light",
            "background",
            "camera",
            "grain",
        ]
        assert audit["checked_frames"] == 375 and audit["unique_motion_frames"] == 360
        for field in (
            "profile",
            "start",
            "analysis",
            "plate_sha256",
            "depth_sha256",
            "detail",
            "restoration",
            "windows",
        ):
            assert record[field] == parent[field], field
        for file in ("window.csv", "axles.csv", "interaction.csv"):
            assert (path / file).read_bytes() == (ref / file).read_bytes(), file
        for n in FRAMES:
            file = f"study-{n}.png"
            im = cv.imread(str(path / file))
            assert im.shape == (1080, 1920, 3)
            if key == "Control" and n in (192, 300):
                assert np.array_equal(im, cv.imread(str(ref / file))), n
            if key != "Control":
                diff = cv.absdiff(im, cv.imread(str(root / "Control" / file)))
                assert diff[:500].mean() > 0.01
                # The inherited 17E reflection samples actual city lights down to row 744 before the shared lens.
                assert diff[800:].max() == 0
                assert diff[190:315, 873:969].max() == 0


def board(root, n, detail):
    # Diagnostic grids preserve native pixels in the crops.
    w, h = (736, 430) if detail else (960, 540)
    grid = Image.new("RGB", (2 * w + 12, 2 * h + 72), "#111418")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    for j in range(4):
        x = 4 + (j % 2) * (w + 4)
        y = (j // 2) * (h + 36)
        img = Image.open(root / f"view-{1 + j}-{n}.png").convert("RGB")
        if detail:
            img = img.crop((536, 48, 536 + w, 48 + h))
        else:
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        grid.paste(img, (x, y + 32))
        draw.text(
            (x + 4, y + 5), f"{j + 1}     /     {n / 24:g} s", font=font, fill="#e4ecef"
        )
    name = "head" if detail else "grid"
    grid.save(root / f"{name}-{n}.png")


def main(root):
    verify(root)
    out = root / "blind"
    out.mkdir(exist_ok=True)
    order_path = root / "key.json"
    if not order_path.exists():
        order = list(NAMES)
        secrets.SystemRandom().shuffle(order)
        order_path.write_text(json.dumps(order))
    order = json.loads(order_path.read_text())
    assert sorted(order) == sorted(NAMES)
    results = {}
    for i, case in enumerate(order, 1):
        rows = []
        for n in FRAMES:
            dest = out / f"view-{i}-{n}.png"
            shutil.copyfile(root / case / f"study-{n}.png", dest)
            im = cv.imread(str(dest))
            info = measure(im, "19")
            data = {k: round(float(np.nanmedian(x)), 3) for k, x in info.items()}
            data["time"] = n / 24
            data["luma"] = round(
                float(cv.cvtColor(im[:460], cv.COLOR_BGR2GRAY).mean()), 3
            )
            rows.append(data)
        results[i] = rows
    for n in FRAMES:
        board(out, n, False)
        board(out, n, True)
    shutil.copyfile(Path(__file__).with_name("wan19_blind.html"), out / "index.html")
    (root / "measurements.json").write_text(json.dumps(results, indent=2))
    print("Verified four matched sets, 12 PNGs, keyed once.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
