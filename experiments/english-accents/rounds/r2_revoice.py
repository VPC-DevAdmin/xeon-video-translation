import glob, os, sys, numpy as np, soundfile as sf
sys.path.insert(0, "/data/accent-dec20/sota/src/seed-vc"); os.chdir("/data/accent-dec20/sota/src/seed-vc")
from seed_vc_wrapper import SeedVCWrapper
W="/data/accent-dec20/sota"; vc=SeedVCWrapper()
for p in sorted(glob.glob(W+"/r2/raw/*.wav")):
    g=vc.convert_voice(p, W+"/refs/speaker-25s.wav", diffusion_steps=30, stream_output=False); out=None
    try:
        while True:
            r=next(g); out=r[1] if isinstance(r,tuple) and r[1] is not None else out
    except StopIteration as e:
        out=e.value if e.value is not None and not isinstance(e.value,tuple) else out
    if out is None: print("ERR", p, flush=True); continue
    sf.write(W+"/r2/asspeaker/"+os.path.basename(p), np.asarray(out).reshape(-1), 22050); print(os.path.basename(p), flush=True)
