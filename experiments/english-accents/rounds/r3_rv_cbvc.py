import glob, os, torchaudio
from chatterbox.vc import ChatterboxVC
W="/data/accent-dec20/sota"; m=ChatterboxVC.from_pretrained(device="cuda")
for p in sorted(glob.glob(W+"/r3/raw/*.wav")):
    try: w=m.generate(p, target_voice_path=W+"/refs/speaker-12s.wav"); torchaudio.save(W+"/r3/chatterboxvc/"+os.path.basename(p), w.cpu(), m.sr)
    except Exception as e: print("ERR",p,repr(e)[:200],flush=True)
print("done")
