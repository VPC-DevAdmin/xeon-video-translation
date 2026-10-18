"""Export synchronized before/after acknowledgement + thinking-loop reviews."""
import argparse,json,subprocess,wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--bridges',required=True);p.add_argument('--thinking',required=True);a=p.parse_args()
root=Path(a.bridges);manifest=json.loads((root/'manifest.json').read_text());thinking=np.load(a.thinking)['idle']
for row in manifest['rows']:
    source=np.load(row['file']);candidate=np.load(root/Path(row['candidate']).name)
    before=np.concatenate([source['frames'],thinking]);after=np.concatenate([candidate['frames'],thinking])
    if before.shape!=after.shape or not np.array_equal(source['audio48'],candidate['audio48']):raise ValueError('Unmatched comparison')
    name=Path(row['candidate']).stem;audio=root/(name+'.wav')
    pcm=np.pad(source['audio48'],(0,max(0,len(before)*48000//25-len(source['audio48']))))
    with wave.open(str(audio),'wb') as w:w.setparams((1,2,48000,0,'NONE','not compressed'));w.writeframes(pcm.tobytes())
    h,width=before.shape[1:3]
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width*2}x{h}','-r','25','-i','-','-i',str(audio),'-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-shortest',str(root/(name+'-comparison.mp4'))],stdin=subprocess.PIPE)
    for left,right in zip(before,after):proc.stdin.write(np.concatenate([left,right],axis=1).tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError('Comparison encode failed')
    print(name,flush=True)
