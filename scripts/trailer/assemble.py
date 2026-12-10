# assemble.py NAME CLIPDIR WINDOWS.json OUT.mp4 (plan file from $PLAN, default plan3.json beside this script): 20 s trailer at 24 fps. Each clip is motion-interpolated 16->24 fps on its own
# (never across a cut); lead shots use the 3.5 s window where the mouth moved least.
import json, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
g, clips, mj, out = sys.argv[1:5]; here = os.path.dirname(os.path.abspath(__file__))
plan = json.load(open(os.environ.get("PLAN", here + "/plan3.json")))[g]; mouth = json.load(open(mj))
tmp = f"{os.path.dirname(os.path.abspath(out))}/.asm2-{g}"; os.makedirs(tmp, exist_ok=True)
sty = plan.get("style", g)   # title-card look: detective, hero, gladiator or western
FONT = {"gladiator": ("/System/Library/Fonts/Supplemental/Didot.ttc", 0), "hero": ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
        "western": ("/System/Library/Fonts/Supplemental/Copperplate.ttc", 2), "detective": ("/System/Library/Fonts/Supplemental/Bodoni 72.ttc", 0)}[sty]
COL = {"gladiator": (226, 190, 120), "hero": (120, 220, 215), "western": (232, 170, 96), "detective": (230, 230, 225)}[sty]
ENC = ["-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p", "-r", "24", "-an"]
MI = "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"
def run(a): subprocess.run(["ffmpeg", "-v", "error", "-y"] + a, check=True)
def card(text, name, dur, size, sub=None):
    im = Image.new("RGB", (1280, 720), (0, 0, 0)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT[0], size, index=FONT[1])
    while d.textlength(text, font=f) > 1120: size -= 4; f = ImageFont.truetype(FONT[0], size, index=FONT[1])
    w = d.textlength(text, font=f); d.text(((1280 - w) / 2, 360 - size * 0.62), text, font=f, fill=COL)
    if sub:
        f2 = ImageFont.truetype(FONT[0], 34, index=FONT[1]); w2 = d.textlength(sub, font=f2)
        d.text(((1280 - w2) / 2, 360 + size * 0.85), sub, font=f2, fill=(200, 200, 200))
    im.save(f"{tmp}/{name}.png")
    run(["-loop", "1", "-t", str(dur), "-i", f"{tmp}/{name}.png", "-vf", f"fade=in:st=0:d=0.35,fade=out:st={dur-0.35}:d=0.35"] + ENC + [f"{tmp}/{name}.mp4"])
    return f"{tmp}/{name}.mp4"
def shot(clip, name, ss, dur, fi=0.0, fo=0.0):
    vf = [MI, f"trim=start={ss}:duration={dur}", "setpts=PTS-STARTPTS"]
    if fi: vf.append(f"fade=in:st=0:d={fi}")
    if fo: vf.append(f"fade=out:st={dur-fo}:d={fo}")
    run(["-i", f"{clips}/{clip}.mp4", "-vf", ",".join(vf), "-t", str(dur)] + ENC + [f"{tmp}/{name}.mp4"]); return f"{tmp}/{name}.mp4"
L = [s["clip"] for s in plan["shots"]]; st = [mouth[c]["start"] / 16 for c in L]
seq = [shot(plan["scenery"], "scn", 0.75, 3.0, fi=0.5, fo=0.3), card(plan["cards"][0], "c1", 1.75, 60), shot(L[0], "a", st[0], 3.5, fi=0.3),
       shot(L[1], "b", st[1], 3.5, fo=0.3), card(plan["cards"][1], "c2", 1.75, 60), shot(L[2], "c", st[2], 3.5, fi=0.3, fo=0.5),
       card("DELL TECH WORLD 2027", "title", 3.0, 96)]
open(f"{tmp}/list.txt", "w").write("".join(f"file '{s}'\n" for s in seq))
run(["-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt", "-c", "copy", "-movflags", "+faststart", out]); print(out)
