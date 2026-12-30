"""Matched video cuts. Run in wan-b-17 after muxing the approved English stream."""

import subprocess as sp
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

base = "../wan-b-16/Budapest-16Mix-English.mp4"
trial = "Budapest-17Mix-English.mp4"
out = Path("motion")
out.mkdir(exist_ok=True)


def banner(name, subtitle):
    image = Image.new("RGB", (1920, 64), "#12191f")
    draw = ImageDraw.Draw(image)
    fonts = "/System/Library/Fonts/Supplemental/Arial"
    for start, title, tint in [(0, "16Mix", "#ebf2f7"), (960, "17Mix", "#93dec8")]:
        draw.rectangle((start, 0, start + 5, 63), fill=tint)
        draw.text(
            (start + 25, 31),
            title,
            font=ImageFont.truetype(fonts + " Bold.ttf", 30),
            anchor="lm",
            fill=tint,
        )
        draw.text(
            (start + 148, 32),
            subtitle,
            font=ImageFont.truetype(fonts + ".ttf", 23),
            anchor="lm",
            fill="#c2cbd0",
        )
    image.save(out / (name + ".png"))


def encode(name, subtitle, graph):
    banner(name, subtitle)
    filters = (
        graph + ";[2:v]format=yuv420p[bar];[bar][pair]vstack=inputs=2:shortest=1[v]"
    )
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            base,
            "-i",
            trial,
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            str(out / (name + ".png")),
            "-filter_complex",
            filters,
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
            "fast",
            "-crf",
            "12",
            "-threads",
            "6",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(out / (name + ".mp4")),
        ],
        check=True,
    )


encode(
    "Side-by-side",
    "Budapest   /   100%   •   24 fps",
    "[0:v]scale=960:540:flags=lanczos[l];[1:v]scale=960:540:flags=lanczos[r];[l][r]hstack[pair]",
)


def crops(i):
    return (
        f"[{i}:v]split=5[t{i}][l{i}][r{i}][w{i}][e{i}];"
        f"[t{i}]crop=960:368:438:378[k{i}];"
        f"[l{i}]crop=480:356:306:518[left{i}];[r{i}]crop=480:356:1078:518[right{i}];"
        f"[w{i}]crop=480:292:46:456[west{i}];[e{i}]crop=480:292:1410:456[east{i}];"
        f"[left{i}][right{i}]hstack[edge{i}];[west{i}][east{i}]hstack[water{i}];"
        f"[k{i}][edge{i}][water{i}]vstack=inputs=3[side{i}];"
    )


encode(
    "Detail",
    "1:1 crops   /   Knit   •   Sleeve edges   •   River",
    crops(0) + crops(1) + "[side0][side1]hstack[pair]",
)


def magnify(i):
    return (
        f"[{i}:v]split=2[a{i}][b{i}];"
        f"[a{i}]crop=480:254:214:530,scale=960:508:flags=bicubic[c{i}];"
        f"[b{i}]crop=480:254:1160:530,scale=960:508:flags=bicubic[d{i}];"
        f"[c{i}][d{i}]vstack[zoom{i}];"
    )


encode(
    "Water-and-edges",
    "2× view   /   Image left above   •   Image right below",
    magnify(0) + magnify(1) + "[zoom0][zoom1]hstack[pair]",
)
