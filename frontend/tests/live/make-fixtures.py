"""Deterministic PCM fixtures: no microphone, paid API, or GPU needed."""
import argparse, json, math, random, struct, wave
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--speech',required=True);p.add_argument('--text',required=True);p.add_argument('--out',required=True);p.add_argument('--timeout',type=float,default=60);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with wave.open(a.speech) as w:
    if (w.getnchannels(),w.getsampwidth(),w.getframerate()) != (1,2,16000): raise ValueError('Expected mono PCM16 16 kHz')
    speech=w.readframes(w.getnframes());duration=len(speech)/32000
rng=random.Random(17017);count=16000*65
noise=[int(180*math.sin(2*math.pi*60*i/16000)+rng.gauss(0,90)) for i in range(count)]
for i in range(5*16000,count,7*16000):
    for j in range(160):noise[i+j]+=int(1800*math.exp(-j/35)*math.sin(j*1.1))
fixtures={}
for name in ('voice','quiet','noise','noisy-voice'):
    samples=noise.copy() if 'noise' in name or name=='noisy-voice' else [0]*count
    if 'voice' in name:
        pcm=struct.unpack('<'+'h'*(len(speech)//2),speech)
        for i,v in enumerate(pcm,12*16000):samples[i]=max(-32768,min(32767,samples[i]+v))
    with wave.open(str(out/f'{name}.wav'),'wb') as w:
        w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(struct.pack('<'+'h'*len(samples),*samples))
    fixtures[name]={'wav':str((out/f'{name}.wav').resolve()),'text':a.text if 'voice' in name else '', 'speechStart':12 if 'voice' in name else None,'speechDuration':duration if 'voice' in name else 0,'timeout':a.timeout if 'voice' in name else 25}
# A/V sync markers over silence: the server flashes a corner and beeps on the same sample.
fixtures['sync-probe']={**fixtures['quiet'],'timeout':30,'syncProbe':{'count':12,'interval':1.2}}
(out/'manifest.json').write_text(json.dumps(fixtures,indent=2))
