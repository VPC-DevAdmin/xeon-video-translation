import glob, os, sys, numpy as np, soundfile as sf
sys.path.insert(0, "/data/accent-dec20/sota/src/seed-vc"); os.chdir("/data/accent-dec20/sota/src/seed-vc")
from seed_vc_wrapper import SeedVCWrapper
W="/data/accent-dec20/sota"; vc=SeedVCWrapper()
for name,kw,sr in (("seed",dict(f0_condition=False),22050),("seedf0",dict(f0_condition=True,auto_f0_adjust=True),44100)):
    for p in sorted(glob.glob(W+"/r3/raw/*.wav")):
        g=vc.convert_voice(p, W+"/refs/speaker-25s.wav", diffusion_steps=30, stream_output=False, **kw); out=None
        try:
            while True:
                r=next(g); out=r[1] if isinstance(r,tuple) and r[1] is not None else out
        except StopIteration as e:
            out=e.value if e.value is not None and not isinstance(e.value,tuple) else out
        except Exception as e: print("ERR",name,p,repr(e)[:200],flush=True); continue
        if out is None: print("ERR none",name,p,flush=True); continue
        sf.write(f"{W}/r3/{name}/"+os.path.basename(p), np.asarray(out).reshape(-1), sr)
    print(name,"done",flush=True)
