import glob, os, subprocess, numpy as np, soundfile as sf
W="/data/accent-dec20/sota"; FF=W+"/venv-seedvc/bin/ffmpeg"
for p in sorted(glob.glob(W+"/dl-sources3/*.ogg")+glob.glob(W+"/dl-sources3/*.flac")):
    k=os.path.basename(p).rsplit(".",1)[0]; wav=f"{W}/dl-sources3/{k}.wav"
    subprocess.run([FF,"-y","-loglevel","error","-i",p,"-ac","1","-ar","24000",wav])
    try: y,sr=sf.read(wav)
    except Exception as e: print(k,"ERR",e); continue
    n=int(0.05*sr); f=np.sqrt((y[:len(y)//n*n].reshape(-1,n)**2).mean(1)); voiced=(f>0.25*np.percentile(f,90)).astype(float)
    win=int(18/0.05); c=np.convolve(voiced,np.ones(win),"valid")/win; lo=int(12/0.05) if len(c)>int(40/0.05) else 0
    s=lo+int(np.argmax(c[lo:])); seg=y[s*n:(s+win)*n]; seg=seg/max(1e-6,np.abs(seg).max())*0.7
    sf.write(f"{W}/refs3/{k}.wav",seg,sr,subtype="PCM_16"); print(k,round(len(y)/sr),"s; excerpt at",round(s*0.05,1),"voiced",round(float(c[s]),2))
