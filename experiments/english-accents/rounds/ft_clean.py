import glob, os, torch
from inworld import voice_isolation
W="/data/accent-dec20/sota"; iso=voice_isolation.VoiceIsolator(os.environ.get("VOICE_ISOLATOR_MODEL","inworld/voice-isolator"), device="cuda")
src=sorted(glob.glob(W+"/ft/data/*.wav"))+[W+"/refs/speaker-25s.wav"]; n=0
for p in src:
    o=W+"/ft/clean/"+os.path.basename(p)
    try:
        wav,rate=voice_isolation.load_audio(p); v=iso.isolate(wav,rate).cpu(); voice_isolation.save_audio(o,v,rate,subtype="PCM_16"); n+=1
        keep=float((v**2).mean()/max(1e-9,float((wav**2).mean()))); print(os.path.basename(p),round(keep,3),flush=True)
    except Exception as e: print("ERR",p,repr(e)[:200],flush=True)
print("cleaned",n)
