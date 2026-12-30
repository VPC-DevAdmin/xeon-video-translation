import json, numpy as np, soundfile as sf
W="/data/accent-dec20/sota"
y,sr=sf.read(f"{W}/in/vocals.wav"); 
if y.ndim>1: y=y.mean(1)
for l in json.load(open(f"{W}/in/lines.json")):
    sf.write(f"{W}/in/src-L{l[chr(105)]}.wav", y[int(max(0,l["start"]-0.1)*sr):int((l["end"]+0.15)*sr)], sr)
d=f"{W}/src/hurston-1/demo/"; parts=[]
for f in ("south/traffic_285.wav","south/south_got_somethin_to_say.wav","Southern_American_accent_Male.wav"):
    a,s=sf.read(d+f); a=a if a.ndim==1 else a.mean(1); parts+=[a,np.zeros(int(0.3*s))]; print(f,s,round(len(a)/s,2))
sf.write(f"{W}/refs/hurston-male.wav", np.concatenate(parts), s)
a,s=sf.read(d+"south/traffic_285.wav"); sf.write(f"{W}/refs/hurston-285.wav", a, s)
