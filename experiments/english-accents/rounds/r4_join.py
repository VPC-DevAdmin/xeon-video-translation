import glob, os, numpy as np, soundfile as sf, librosa
W="/data/accent-dec20/sota"; O=W+"/listen4"; os.makedirs(O,exist_ok=True)
def join(pat,out):
    parts=[]
    for i in range(1,7):
        y,_=librosa.load(pat%i,sr=24000,mono=True); y=y/max(1e-6,np.sqrt((y**2).mean()))*0.08; parts+=[y,np.zeros(9600,dtype="float32")]
    sf.write(out,np.clip(np.concatenate(parts),-1,1),24000,subtype="PCM_16")
join(W+"/in/src-L%d.wav",O+"/speaker-original.wav")
for k in ("plain","boston","southern"): join(f"{W}/r4/respell/{k}-L%d.wav",f"{O}/respell-{k}.wav")
for p in sorted(glob.glob(W+"/r4/knn/*-L1.wav")):
    k=os.path.basename(p)[:-7]
    for st in ("knn","knn-seed","knn-cosy"): join(f"{W}/r4/{st}/{k}-L%d.wav",f"{O}/{st}-{k}.wav")
print("ok")
