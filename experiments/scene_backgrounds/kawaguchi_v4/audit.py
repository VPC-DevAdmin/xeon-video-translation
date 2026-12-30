"""Run from the V4 output directory with V3 in the adjacent kawaguchi-wan-v3 folder."""
from pathlib import Path
import hashlib
import json
import subprocess as sp
import sys

import cv2
import numpy as np

CONTROL = "../kawaguchi-wan-v3/kawaguchi-v3.mp4"
SAMPLES = {0, 119, 255, 350, 624, 839, 990, 1217}
FACES = np.load("inputs/tfull85.npz")["face"]
SIZE = 1920 * 1080


def detail(img):
    y = img.astype(np.float32)
    return np.mean(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.5)))


def check(path, label):
    info = json.loads(sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))
    vid = info['streams'][0]
    assert (vid['width'], vid['height'], vid['r_frame_rate'], int(vid['nb_frames']),
            float(vid['start_time']), float(vid['duration'])) == (1920,1080,'25/1',1218,0.,48.72)
    audio = sp.check_output(["ffmpeg","-v","error","-i",path,"-vn","-c:a","copy","-f","adts","-"])
    assert audio
    scale = "scale=1632:918:flags=lanczos,pad=2146:1080:514:162:black,crop=1920:1080:0:0,"
    vf = (scale if label == 'matched' else '') + "format=yuv420p,extractplanes=y"
    params = ['ffmpeg','-v','error','-xerror','-i',path,'-an','-vf',vf,'-f','rawvideo','-']
    values = []
    with sp.Popen(params, stdout=sp.PIPE) as p:
        for i in range(1218):
            frame = np.frombuffer(p.stdout.read(SIZE),np.uint8).reshape(1080,1920)
            if i % 12 == 0:
                x,y = np.round(FACES[i,[33,263]].mean(0)).astype(int)
                values.append([detail(patch) for patch in (
                    frame[y-56:y+80,x-63:x+63], frame[y-17:y+15,x-62:x+62],
                    frame[y-107:y-84,x-36:x+36], frame[452:480,530:963],
                    frame[900:1000,500:750], frame[565:808,1720:1890])])
        assert not p.stdout.read() and p.wait() == 0
    for i in ([624] if label in ('matched', 'scaled') else sorted(SAMPLES)):
        # Use the same BT.709 conversion for every comparison still.
        vf = (scale + "format=yuv420p," if label == "matched" else "")
        vf += "scale=in_color_matrix=bt709:out_range=full,format=rgb24"
        sp.run(["ffmpeg", "-v", "error", "-y", "-ss", str(i/25), "-i", path,
                "-vf", vf, "-frames:v", "1", f"{label}-{i}.png"], check=True)
    return dict(frames=1218, audio=hashlib.sha256(audio).hexdigest(),
                detail=np.round(np.mean(values,axis=0),3).tolist())


def row(labels, boxes, source, scale=1.):
    tiles=[]
    for title,box,key in zip(labels,boxes,source):
        x,y,w,h=box
        im = cv2.imread(key)[y:y+h,x:x+w]
        if scale != 1:
            im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        im=cv2.copyMakeBorder(im,40,0,0,0,cv2.BORDER_CONSTANT,value=(42,32,21))
        cv2.putText(im,title,(15,27),cv2.FONT_HERSHEY_SIMPLEX,.61,(250,250,250),1,cv2.LINE_AA)
        tiles.append(im)
    return np.hstack(tiles)


if __name__ == '__main__':
    inputs = {'matched':'inputs/parth-gu.mp4','scaled':'inputs/parth-gu-85.mp4','V3':CONTROL}
    source = 'source' in sys.argv
    if not source:
        inputs = {'V4'+k:f'v4-{k}.mp4' for k in 'ABCD'}
    results={}
    for label,path in inputs.items():
        results[label]=check(path,label)
        print(label,results[label],flush=True)
    if source:
        board=row(['Translated source at 85%','Saved 85% input','V3 composite'],
                  [(1140,210,300,350)]*3,[k+'-624.png' for k in inputs],1.5)
        cv2.imwrite('source-check.png', board)
        Path('control.json').write_text(json.dumps(results,indent=2))
    else:
        base=json.loads(Path('control.json').read_text())['V3']
        assert all(v['audio']==base['audio'] for v in results.values())
        Path('renders.json').write_text(json.dumps(results,indent=2))
        labels=['V3','V4A','V4B','V4C','V4D']
        for i in (119,624,839):
            sources=[f'{k}-{i}.png' for k in labels]
            cv2.imwrite(f'faces-{i}.png',row(labels,[(1120,205,335,366)]*5,sources))
            cv2.imwrite(f'compare-{i}.jpg',np.vstack([
                row(['V3   Baseline',title],[(0,0,1920,1080)]*2,[sources[0],path],.45)
                for title,path in zip(['V4A   Focus','V4B   Light','V4C   Edges','V4D   Camera'],sources[1:])
            ]),[cv2.IMWRITE_JPEG_QUALITY,96])
