"""Build synchronized full-duration pairs with a magnified detail below each shot."""
import subprocess as sp
import sys
import cv2
import numpy as np

baseline = '../kawaguchi-v4/v4-C.mp4'
# Source crops have the same aspect as the lower panel, with even chroma offsets.
passes = {
    'A': ('Distant focus', 'Fuji and far shore', (640,324,510,218)),
    'B': ('Focus + lighting', 'Face and shoulders', (800,406,884,218)),
    'C': ('Focus + lighting + sleeves', 'Viewer-left sleeve', (640,324,764,630)),
}
diagnostic = '--balance' in sys.argv
if diagnostic:
    passes = {'X': ('Whole-subject light test', 'Face and shoulders', (800,406,884,218))}
for key, (title, label, (w,h,x,y)) in passes.items():
    caption = np.full((54,1920,3),(40,32,21),np.uint8)
    for pos, text in [(20,'V4C    /    Baseline'), (980,'V5'+key+'    /    '+title)]:
        cv2.putText(caption,text,(pos,36),cv2.FONT_HERSHEY_DUPLEX,.76,(247,249,249),1,cv2.LINE_AA)
        cv2.putText(caption,label,(pos+610,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(207,218,157),1,cv2.LINE_AA)
    cv2.imwrite('title-'+key+'.png',caption)
    graph = ''
    for i in range(2):
        graph += (f'[{i}:v]split=2[f{i}][c{i}];'
                  f'[f{i}]scale=960:540:flags=lanczos,setsar=1[t{i}];'
                  f'[c{i}]crop={w}:{h}:{x}:{y}:exact=1,scale=960:486:flags=lanczos,setsar=1[d{i}];'
                  f'[t{i}][d{i}]vstack[p{i}];')
    graph += '[p0][p1]hstack,pad=1920:1080:0:54[pair];[pair][2:v]overlay=0:0[out]'
    sp.run(['ffmpeg','-v','error','-y','-i',baseline,'-i',f'v5-{key}.mp4','-i',f'title-{key}.png',
            '-filter_complex',graph,'-map','[out]','-map','0:a','-c:a','copy','-c:v','libx264',
            '-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-colorspace','bt709',
            '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',
            f'vs-{key}.mp4'],check=True)
    print('Compared',key,flush=True)

if diagnostic:
    sys.exit(0)
args=['ffmpeg','-v','error','-y']
cuts=[0,400,800,1218]
chain=''
for i,key in enumerate(passes):
    args += ['-i', f'vs-{key}.mp4']
    chain += f'[{i}:v]trim=start_frame={cuts[i]}:end_frame={cuts[i+1]},setpts=PTS-STARTPTS[s{i}];'
chain += '[s0][s1][s2]concat=n=3:v=1:a=0[v]'
sp.run(args+['-filter_complex',chain,'-map','[v]','-map','0:a','-c:a','copy','-c:v','libx264',
             '-crf','16','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709',
             '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',
             'comparison.mp4'],check=True)
