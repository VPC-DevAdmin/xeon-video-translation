"""Make four full side-by-sides, then a single continuous 4-way review reel."""
import subprocess as sp
import cv2
import numpy as np

from audit import CONTROL

names = dict(A='Focus', B='Focus + outdoor light', C='Light + hair and sleeve edges', D='Edges + camera response')
for key, name in names.items():
    caption = np.full((54,1920,3),(40,32,21),np.uint8)
    for x, title in [(20,'V3    /    Baseline'),(980,'V4'+key+'    /    '+name)]:
        cv2.putText(caption,title,(x,36),cv2.FONT_HERSHEY_DUPLEX,.8,(247,249,249),1,cv2.LINE_AA)
        cv2.putText(caption,'85%',(x+852,35),cv2.FONT_HERSHEY_SIMPLEX,.66,(207,218,157),1,cv2.LINE_AA)
    cv2.imwrite('title-'+key+'.png',caption)
    graph = ('[0:v]scale=960:540:flags=lanczos[a];[1:v]scale=960:540:flags=lanczos[b];'
             '[a][b]hstack=inputs=2,pad=1920:594:0:54[pair];[pair][2:v]overlay=0:0[out]')
    sp.run(['ffmpeg','-v','error','-y','-i',CONTROL,'-i',f'v4-{key}.mp4','-i',f'title-{key}.png',
            '-filter_complex',graph,'-map','[out]','-map','0:a','-c:a','copy','-c:v','libx264',
            '-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-colorspace','bt709',
            '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',
            f'vs-{key}.mp4'],check=True)
    print('Compared',key,flush=True)

args=['ffmpeg','-v','error','-y']
cuts=[0,300,600,900,1218]
chain=''
for i,key in enumerate(names):
    args += ['-i', f'vs-{key}.mp4']
    chain += f'[{i}:v]trim=start_frame={cuts[i]}:end_frame={cuts[i+1]},setpts=PTS-STARTPTS[s{i}];'
chain += '[s0][s1][s2][s3]concat=n=4:v=1:a=0[v]'
sp.run(args+['-filter_complex',chain,'-map','[v]','-map','0:a','-c:a','copy','-c:v','libx264',
             '-crf','16','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709',
             '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',
             'comparison.mp4'],check=True)
