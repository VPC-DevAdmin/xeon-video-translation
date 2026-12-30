import glob, os, re, numpy as np, soundfile as sf, librosa
W="/data/accent-dec20/sota"; names={"raw":"1-accent-voice","asspeaker-seed":"2-as-speaker-seedvc","asspeaker-cosy":"3-as-speaker-cosyvoice"}
meths=sorted({re.match(r"(.*)-L\d$",os.path.basename(p)[:-4]).group(1) for p in glob.glob(W+"/raw/*.wav")})
for m in meths:
    os.makedirs(f"{W}/listen/{m}",exist_ok=True)
    for st,nm in names.items():
        parts=[]
        for i in range(1,7):
            y,_=librosa.load(f"{W}/{st}/{m}-L{i}.wav",sr=24000,mono=True); y=y/max(1e-6,np.sqrt((y**2).mean()))*0.08
            parts+=[y,np.zeros(9600,dtype="float32")]
        sf.write(f"{W}/listen/{m}/{nm}.wav",np.clip(np.concatenate(parts),-1,1),24000,subtype="PCM_16")
print(meths)
