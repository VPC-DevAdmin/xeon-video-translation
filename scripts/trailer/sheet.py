import subprocess, sys
from PIL import Image
names = sys.argv[2:]; sh = Image.new("RGB", (1920, 360 * len(names)))
for r, c in enumerate(names):
    for k, t in enumerate(["0.1", "2.5", "4.9"]):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", t, "-i", f"clips/{c}.mp4", "-frames:v", "1", "-vf", "scale=640:-1", "f.png"], check=True)
        sh.paste(Image.open("f.png"), (k * 640, r * 360))
sh.save(sys.argv[1], quality=88)
