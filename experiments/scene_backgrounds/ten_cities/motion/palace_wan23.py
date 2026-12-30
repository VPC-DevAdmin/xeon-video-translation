"""Stack the three matched palace crops for inspection."""
import subprocess as sp

from PIL import Image, ImageDraw, ImageFont

from review_wan23 import FF, OLD, A, B, check


def closeup():
    bg = Image.new("RGB", (1920, 1080), "#101823")
    drawer = ImageDraw.Draw(bg)
    tag = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
    info = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    for i, (key, detail) in enumerate([("22Mix", "Previous"), ("23A", "Moderate"),
                                       ("23B", "Stronger")]):
        drawer.text((26, 136+i*360), key, fill="#eef4f9", font=tag)
        drawer.text((26, 185+i*360), detail, fill="#a3b7c8", font=info)
    bg.save("closeup.png")
    graph = ["[3:v]format=yuv420p[base0]"]
    for i in range(3):
        graph.extend([
            f"[{i}:v]crop=720:144:0:114,scale=1740:348:flags=lanczos[p{i}]",
            f"[base{i}][p{i}]overlay=180:{6+i*360}:shortest=1[base{i+1}]",
        ])
    output = "Palace-22Mix-23A-23B.mp4"
    sp.run(FF + ["-i", OLD, "-i", A, "-i", B, "-framerate", "24", "-loop", "1", "-i",
                 "closeup.png", "-filter_complex", ";".join(graph), "-map", "[base3]",
                 "-map", "0:a", "-t", "5", "-c:a", "copy", "-c:v", "libx264", "-preset",
                 "fast", "-crf", "12", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                 "-color_trc", "bt709", "-color_primaries", "bt709", "-movflags",
                 "+faststart", output], check=True)
    check(output)


if __name__ == "__main__":
    closeup()
