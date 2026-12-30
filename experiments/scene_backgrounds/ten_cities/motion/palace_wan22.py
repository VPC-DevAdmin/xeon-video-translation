"""Build a synchronized palace-only crop with no exposure or speed adjustments."""
import subprocess as sp

from PIL import Image, ImageDraw, ImageFont

from review_wan22 import FF, OLD, MIX

def closeup():
    # Identical 2x enlargement in both rows. The black gutter keeps the
    # two skies from appearing continuous.
    bg = Image.new("RGB", (1440, 960), "#0e151d")
    draw = ImageDraw.Draw(bg)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 23)
    for y, title in [(0, "21Mix    Previous palace lighting"), (480, "22Mix    Individual windows")]:
        draw.text((22, y + 10), title, fill="#edf4fa", font=font)
    bg.save("labels.png")
    graph = ";".join([
        "[0:v]crop=720:216:0:54,scale=1440:432:flags=lanczos[old]",
        "[1:v]crop=720:216:0:54,scale=1440:432:flags=lanczos[new]",
        "[2:v]format=yuv420p[bg]",
        "[bg][old]overlay=0:48:shortest=1[top]",
        "[top][new]overlay=0:528:shortest=1,setsar=1[pair]",
    ])
    sp.run(FF + ["-i", OLD, "-i", MIX, "-framerate", "24", "-loop", "1", "-i",
                 "labels.png", "-filter_complex", graph, "-map", "[pair]", "-map", "1:a",
                 "-t", "5", "-c:a", "copy", "-c:v", "libx264", "-preset", "fast",
                 "-crf", "13", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                 "-color_trc", "bt709", "-color_primaries", "bt709", "-movflags",
                 "+faststart", "Palace-21Mix-vs-22Mix.mp4"], check=True)


if __name__ == "__main__":
    closeup()
