"""Continue the actual airborne frames and request a side-on walk between two feeding marks."""
import json
from pathlib import Path
import subprocess as sp
root=Path('v7/wan')
def stage(key,frame,x,y):
    path=root/f'p{key}-a.mp4'
    dst=root/f'air{key}.png'
    sp.run(['ffmpeg','-v','error','-y','-i',str(path),'-vf',f'select=eq(n\\,{frame}),crop=280:256:{x}:{y},pad=800:512:176:172:color=0x00ff00','-frames:v','1',str(dst)],check=True)
stage(0,31,272,74)
stage(1,43,208,64)
stage(3,53,214,180)
sp.run(['ffmpeg','-v','error','-y','-i',str(root/'start.png'),'-vf','crop=360:576:0:0,pad=864:576:380:0:color=0x00ff00','-frames:v','1',str(root/'end.png')],check=True)
for i,(key,seed) in enumerate([(0,87),(1,393),(3,530),(0,984),(1,476),(3,705),(6,239)],7):
    d=json.loads((root/f'p{key}.json').read_text())
    base=d['image'].rsplit('/',1)[0]+'/'
    d['seed']=seed
    if key!=6:
        d.update(image=base+f'air{key}.png',width=800,height=512)
        d['prompt']=('Side tracking shot of this rock pigeon flying vigorously to the right. The camera follows at exactly the speed of the pigeon, keeping the full pigeon centered. ' if i<10 else 'Flying rock pigeon in side profile climbing toward the right in a green studio wind tunnel. It stays centered, same distance from camera. ')+ 'Fast repeated powerful wingbeats, wings sweep all the way up and down many times. Short bill, small round head fixed forward, short pink feet tucked, two dark bars on grey wings, grey tail with black tip. Bright uniform chroma green everywhere, full bird in view. Real time wildlife photography.'
    else:
        d.update(end_image=base+'end.png',prompt='The same rock pigeon walks steadily to the right in a straight horizontal line, bobbing its head, taking six distinct steps and pecking again. Side profile. Constant size and distance. Both feet stay on the green floor. Locked camera. Real time. Uniform bright chroma green studio.')
    (root/f'p{i}.json').write_text(json.dumps(d))
