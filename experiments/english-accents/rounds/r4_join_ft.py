import glob, os, numpy as np, soundfile as sf, librosa
W="/data/accent-dec20/sota"; O=W+"/listen4ft"; os.makedirs(O,exist_ok=True)
for p in sorted(glob.glob(W+"/r4/ft/*-L1.wav")):
    k=os.path.basename(p)[:-7]; parts=[]
    for i in range(1,7):
        y,_=librosa.load(f"{W}/r4/ft/{k}-L{i}.wav",sr=24000,mono=True); y=y/max(1e-6,np.sqrt((y**2).mean()))*0.08; parts+=[y,np.zeros(9600,dtype="float32")]
    sf.write(f"{O}/ft-{k}.wav",np.clip(np.concatenate(parts),-1,1),24000,subtype="PCM_16")
print("ok")
