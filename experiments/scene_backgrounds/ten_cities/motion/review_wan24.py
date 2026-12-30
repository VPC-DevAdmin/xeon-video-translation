"""Prepare synchronized 4–9 s clips. Run in the wan-b-24 review directory."""
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import FF, read, sha, stream
from review_wan21 import check

BASE = Path("../wan-b-23/A")
OLD = BASE.parent / "Budapest-23A-English.mp4"
LABELS = {"A": "Window colors", "B": "Window brightness", "C": "Stone and lamps", "Mix": "Combined"}
TRIALS = {k: Path(f"Budapest-24{k}-English.mp4") for k in LABELS}


def prepare():
    ref = read(BASE / "Budapest.scene.json")
    for key, out in TRIALS.items():
        job = Path(key)
        raw = job / "Budapest.mp4"
        assert sha(raw) == (job / "worker.sha256").read_text().split()[0]
        scene = read(job / "Budapest.scene.json")
        for fld in ("profile", "plate_sha256", "depth_sha256", "start", "plate_start",
                    "windows", "analysis", "restoration", "detail"):
            assert scene[fld] == ref[fld], (key, fld)
        t = scene["treatment"]
        assert t["baseline"] == "NearTram-B-wan23A" and t["wan24"]["trial"] == key and t["wan23"]["trial"] == "A" and t["wan22"]["trial"] == "Control"
        assert t["wan19"] == {"contrast_reduction": 0, "sigma_native": 2.35}
        assert t["wan21"]["traffic"] == 1 and t["wan21"]["light"] == 0
        assert not t["wan20"]["windows"]
        assert scene["profile"]["scale"] == 1 and t["wan21"]["seconds"] == [4, 9]
        assert read(job / "pipeline.json") == {
            **read(BASE / "pipeline.json"), "worker": "NearTram-B-wan24" + key}
        seq = np.loadtxt(job / "frames24.csv", dtype=int)
        np.testing.assert_array_equal(seq, ((np.arange(100,225)+.5)*24/25).astype(int))
        for csv in ("window", "axles", "face", "integration", "interaction", "cars20",
                    "quay21", "bank20", "windows23"):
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
    for key, candidate in TRIALS.items():
        label = "24"+key
        title = Image.new("RGB", (1920, 52), "#10161e")
        draw = ImageDraw.Draw(title)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
        for i, text in enumerate(("23A    Baseline",
                                  label + "    " + LABELS[key])):
            draw.text((24+960*i, 11), text, fill="#e0ecec", font=font)
        title.save("title.png")
        filters = []
        for i in range(2):
            filters.extend([
                f"[{i}:v]split=3[f{i}][a{i}][b{i}]",
                f"[f{i}]scale=960:540:flags=lanczos[w{i}]",
                f"[a{i}]crop=720:216:0:48,scale=960:288:flags=lanczos[p{i}]",
                f"[b{i}]crop=960:200:960:254[r{i}]",
                f"[w{i}][p{i}][r{i}]vstack=3[c{i}]",
            ])
        filters.extend(["[c0][c1]hstack=2[rows]", "[2:v]format=yuv420p[h]",
                        "[h][rows]vstack=2:shortest=1,setsar=1[cmp]"])
        out = f"23A-vs-{label}.mp4"
        sp.run(FF + ["-i", OLD, "-i", candidate, "-framerate", "24", "-loop", "1", "-i",
                     "title.png", "-filter_complex", ";".join(filters), "-map", "[cmp]",
                     "-map", "0:a", "-t", "5", "-c:a", "copy", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "13", "-pix_fmt", "yuv420p",
                     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace",
                     "bt709", "-map_metadata", "-1", "-movflags", "+faststart", out],
               check=True)
        check(out)


def palace():
    files = [OLD,*TRIALS.values()]
    labels = [("23A","Baseline"), *(("24"+k, v) for k,v in LABELS.items())]
    title = Image.new("RGB", (1080,1080), "#10161e")
    draw = ImageDraw.Draw(title)
    font = "/System/Library/Fonts/Supplemental/Arial"
    bold = ImageFont.truetype(font+" Bold.ttf", 25)
    small = ImageFont.truetype(font+".ttf",15)
    args = []
    graph = ["[5:v]format=yuv420p[z0]"]
    for i,(file,(name,desc)) in enumerate(zip(files,labels,strict=True)):
        draw.text((15, 216*i+78),name,font=bold,fill="#e9f6ff")
        draw.text((15, 216*i+113),desc,font=small,fill="#adc9de")
        args.extend(["-i",file])
        graph.append(f"[{i}:v]crop=720:160:0:96,scale=936:208:flags=lanczos[p{i}]")
        graph.append(f"[z{i}][p{i}]overlay=144:{216*i+4}:shortest=1[z{i+1}]")
    title.save("rows.png")
    out="Palace-23A-vs-24.mp4"
    sp.run(FF+args+["-framerate","24","-loop","1","-i","rows.png","-filter_complex",
                   ";".join(graph),"-map","[z5]","-map","0:a","-t","5","-c:a","copy",
                   "-c:v","libx264","-preset","fast","-crf","12","-colorspace","bt709",
                   "-color_trc","bt709","-color_primaries","bt709","-pix_fmt","yuv420p",
                   "-movflags","+faststart",out],check=True)
    video,audio=read_probe(out)
    assert (video["width"],video["height"],video["nb_frames"]) == (1080,1080,"120")
    assert float(audio["duration"])==5 and stream(out,"a")==stream(OLD,"a")


def read_probe(file):
    return json.loads(sp.check_output(["ffprobe","-v","error","-show_streams",
                                       "-of","json",file]))["streams"]


def measure():
    from wan24_scene import OPENINGS
    caps = [cv.VideoCapture(str(p)) for p in [OLD,*TRIALS.values()]]
    # Use the same projected aperture samples for all clips. Track the
    # registered plate's small drift by template matching on the control.
    samples = []
    for n in range(120):
        frames = [c.read()[1] for c in caps]
        ref = cv.cvtColor(frames[0][:270,:730],cv.COLOR_BGR2GRAY)
        if n==0:
            template=ref[60:245,40:602]
        ix,iy=cv.minMaxLoc(cv.matchTemplate(ref,template,cv.TM_CCOEFF_NORMED))[3]
        dx,dy = ix-40-3,iy-60-2
        areas = [(x+dx-4,y+dy-4,x+dx+5,y+dy+5) for x,y,*_ in OPENINGS]
        areas += [(1690,150,1848,164),(1630,267,1700,343),(130,493,565,524),
                  (880,190,976,321),(27,114,609,250)]
        samples.append([[f[y:b,x:r,::-1].mean((0,1)) for f in frames] for x,y,r,b in areas])
    for c in caps:
        c.release()
    rgb=np.array(samples)
    lum=rgb @ [0.2126,0.7152,0.0722]
    rb=rgb[...,0]/rgb[...,2]
    report={}
    for j,name in enumerate(["23A",*["24"+k for k in LABELS]]):
        dy=lum[:,:,j]-lum[:,:,0]
        panes=lum[:,:-5,j]
        ratio=np.median(rb[:,:-5,j],0)
        hillside = np.median(panes[:,20:24],0)
        data=dict(window_rb_p10_p90=np.percentile(ratio,[10,90]).round(2).tolist(),
                  hillside_luma=hillside.round(1).tolist(),
                  window_luma_p10_p90=np.percentile(np.median(panes,0),[10,90]).round(1).tolist(),
                  window_abs_luma_delta=float(np.median(abs(dy[:,:-5]))),
                  max_palace_delta=float(abs(dy[:,-1]).max()),
                  p99_palace_step=float(np.percentile(abs(np.diff(dy[:,-1])),99)),
                  crown_delta=float(np.median(dy[:,-5])),
                  absolute_quay_face=abs(dy[:,[-3,-2]]).max(0).round(2).tolist())
        report[name]={k:round(v,3) if isinstance(v,float) else v for k,v in data.items()}
        print(name, report[name], flush=True)
    Path("results.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    for task in sys.argv[1:] or ("prepare","measure","palace","compare"):
        {"prepare":prepare,"measure":measure,"palace":palace,"compare":compare}[task]()
