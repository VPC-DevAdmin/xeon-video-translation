"""Build synchronized single-encode review copies from the three English masters."""

import subprocess as sp
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out = Path("motion")
out.mkdir(exist_ok=True)
sources = [
    "../wan-b-17/Budapest-17Mix-English.mp4",
    "Budapest-18Mix-English.mp4",
    "../wan-b-13/SeineF-English.mp4",
]
labels = ["Budapest  /  17Mix", "Budapest  /  18Mix", "Paris  /  Seine F"]
font = "/System/Library/Fonts/Supplemental/Arial"


def compare(name, count, mode):
    w = 1920 // count
    header = Image.new("RGB", (1920, 68), "#101a24")
    pen = ImageDraw.Draw(header)
    graphs = []
    for i in range(count):
        x = i * w
        accent = ["#bdd2e5", "#f4bd82", "#92d4cf"][i]
        pen.rectangle((x, 0, x + 5, 67), fill=accent)
        pen.text(
            (x + 22, 33),
            labels[i],
            font=ImageFont.truetype(font + " Bold.ttf", 25),
            fill=accent,
            anchor="lm",
        )
        pen.text(
            (x + w - 22, 33),
            ["BASELINE", "CANDIDATE", "BENCHMARK"][i],
            font=ImageFont.truetype(font + ".ttf", 16),
            fill=accent,
            anchor="rm",
        )
        if mode == "wide":
            graphs.append(f"[{i}:v]scale=960:540:flags=lanczos[p{i}]")
        elif mode == "detail":
            # Top and bottom diagnostics are native 1:1 crops kept fixed in frame.
            graphs.extend(
                [
                    f"[{i}:v]split=3[a{i}][b{i}][c{i}]",
                    f"[a{i}]scale=640:360:flags=lanczos[f{i}]",
                    f"[b{i}]crop=640:434:588:52[h{i}]",
                    f"[c{i}]crop=640:218:1030:862[l{i}]",
                    f"[f{i}][h{i}][l{i}]vstack=inputs=3[p{i}]",
                ]
            )
        else:
            graphs.extend(
                [
                    f"[{i}:v]split=3[a{i}][b{i}][c{i}]",
                    f"[a{i}]crop=960:384:446:440[f{i}]",
                    f"[b{i}]crop=960:318:0:454[h{i}]",
                    f"[c{i}]crop=960:310:960:456[l{i}]",
                    f"[f{i}][h{i}][l{i}]vstack=inputs=3[p{i}]",
                ]
            )
    header.save(out / f"{name}-title.png")
    graphs.extend(
        [
            "".join(f"[p{i}]" for i in range(count)) + f"hstack=inputs={count}[body]",
            f"[{count}:v]format=yuv420p[header]",
            "[header][body]vstack=inputs=2:shortest=1,setsar=1[v]",
        ]
    )
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    for path in sources[:count]:
        cmd.extend(["-i", path])
    sp.run(
        cmd
        + [
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            str(out / f"{name}-title.png"),
            "-filter_complex",
            ";".join(graphs),
            "-map",
            "[v]",
            "-map",
            "1:a:0",
            "-t",
            "15",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "13",
            "-threads",
            "7",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            str(out / f"{name}.mp4"),
        ],
        check=True,
    )
    print(name, flush=True)


if __name__ == "__main__":
    compare("Three-up", 3, "detail")
    compare("Side-by-side", 2, "wide")
    compare("Sweater-and-water", 2, "water")
