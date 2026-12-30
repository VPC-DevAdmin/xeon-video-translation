"""Recorded-noise, actual speech barge-in, and multi-turn soak fixtures (offline)."""
import argparse, hashlib, json, wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--speech',required=True);p.add_argument('--text',required=True);p.add_argument('--noise-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--interruption-speech');p.add_argument('--soak-seconds',type=int,default=300);a=p.parse_args()
if a.soak_seconds<60:raise ValueError('--soak-seconds must be at least 60')
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
def read(path):
    with wave.open(str(path)) as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,16000):raise ValueError(f'Expected mono PCM16/16k: {path}')
        return np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(np.float32)
speech=read(a.speech);manifest={};sources=json.loads((Path(a.noise_dir)/'sources.json').read_text())
def save(name,seconds,starts,background=None,snr=10,**extra):
    samples=np.zeros(int(seconds*16000),np.float32)
    noise=None
    if background is not None:
        noise=np.resize(background,len(samples)).copy();noise-=noise.mean()
        target=float(np.sqrt(np.mean(speech**2)))/10**(snr/20)
        noise*=target/max(1,float(np.sqrt(np.mean(noise**2))))
        samples+=noise
    for start in starts:
        i=int(start*16000);samples[i:i+len(speech)]+=speech[:max(0,min(len(speech),len(samples)-i))]
    peak=float(np.max(np.abs(samples)));scale=min(1.,30000/max(1,peak));samples*=scale
    # Leave silence after the measured case so Chromium cannot reach EOF mid-test.
    samples=np.pad(samples,(0,15*16000))
    file=out/f'{name}.wav'
    with wave.open(str(file),'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(samples.astype('<i2').tobytes())
    manifest[name]={'wav':str(file.resolve()),'text':a.text if starts else '', 'speechStart':starts[0] if starts else None,'speechDuration':len(speech)/16000,'timeout':seconds-2,'expectedTurns':len(starts),'utterances':[{'start':s,'duration':len(speech)/16000,'text':a.text} for s in starts],'sustained':True,'fixture_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'mix_scale':scale,'snr_db':snr if noise is not None else None,**extra}
for file in sorted(Path(a.noise_dir).glob('*.wav')):
    name=file.stem.rsplit('-',1)[-1];noise=read(file)
    expected=next((v['sha256'] for v in sources['files'] if v['file']==file.name),None)
    if expected is None or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:raise ValueError('Unverified noise input: '+str(file))
    save('real-'+name,35,[],noise,10,noise_source=file.name)
    if name=='0232':
        for snr in (20,10,0):save(f'real-speech-{snr}',50,[12],noise,snr,noise_source=file.name,stress=snr==0)
save('interrupt',55,[12],interruptAt=0,expectedTurns=2,interruptAfterReplySeconds=.8,interruptionWav=str(Path(a.interruption_speech or a.speech).resolve()))
save('interrupt-noisy-lead',55,[12],interruptAt=0,expectedTurns=2,interruptAfterReplySeconds=.8,interruptionWav=str(Path(a.speech).resolve()),stress=True)
if a.interruption_speech:
    # Known non-speech prefix followed by a separate clean speech take. This
    # tests noise rejection without calling the prefix "speech latency".
    prefix=read(Path(a.noise_dir)/'noise-free-sound-0232.wav')[:14400].copy()
    prefix*=min(1.,500/max(1,float(np.sqrt(np.mean(prefix**2)))))
    controlled=np.concatenate([prefix,read(a.interruption_speech)]).astype('<i2')
    file=out/'controlled-noise-prefix.wav'
    with wave.open(str(file),'wb') as w:
        w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(controlled.tobytes())
    save('interrupt-known-noise-lead',55,[12],interruptAt=0,expectedTurns=2,
         interruptAfterReplySeconds=.8,interruptionWav=str(file.resolve()),
         interruptionSpeechOffsetSeconds=len(prefix)/16000,
         interruptionAnnotation='constructed-prefix-v1',stress=True)
save('soak',a.soak_seconds+10,list(range(12,a.soak_seconds-20,45)),soakSeconds=a.soak_seconds)
save('soak-noise',a.soak_seconds+10,list(range(12,a.soak_seconds-20,45)),read(Path(a.noise_dir)/'noise-free-sound-0232.wav'),10,soakSeconds=a.soak_seconds,noise_source='noise-free-sound-0232.wav')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'noise-sources.json').write_text(json.dumps(sources,indent=2))
print(json.dumps({name: {'turns':v['expectedTurns'],'seconds':v['timeout']} for name,v in manifest.items()}))
