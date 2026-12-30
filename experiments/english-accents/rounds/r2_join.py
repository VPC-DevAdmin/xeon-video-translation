import glob, os, shutil, numpy as np, soundfile as sf, librosa
W="/data/accent-dec20/sota"; O=W+"/listen2"; os.makedirs(O,exist_ok=True)
for r in sorted(glob.glob(W+"/refs2/*.wav")):
    k=os.path.basename(r)[:-4]; os.makedirs(f"{O}/{k}",exist_ok=True); shutil.copy(r,f"{O}/{k}/0-source-recording.wav")
    for m in ("chatterbox","moss"):
        for st,nm in (("raw","accent-voice"),("asspeaker","as-speaker")):
            parts=[]
            for i in range(1,7):
                y,_=librosa.load(f"{W}/r2/{st}/{m}-{k}-L{i}.wav",sr=24000,mono=True); y=y/max(1e-6,np.sqrt((y**2).mean()))*0.08; parts+=[y,np.zeros(9600,dtype="float32")]
            sf.write(f"{O}/{k}/{m}-{nm}.wav",np.clip(np.concatenate(parts),-1,1),24000,subtype="PCM_16")
print("ok")
