import glob, json, os, sys
from types import SimpleNamespace
sys.path.insert(0, "/app")
from app.engine import Engine
W="/data/accent-dec20/sota"; engine=Engine(); lines=json.load(open(W+"/in/lines.json"))
for r in sorted(glob.glob(W+"/refs2/*.wav")):
    k=os.path.basename(r)[:-4]
    for l in lines:
        out="%s/r2/raw/moss-%s-L%d.wav"%(W,k,l["i"])
        req=SimpleNamespace(text=l["text"], language="en", reference_path=r, output_path=out, target_seconds=None, style="neutral", seed=11)
        try: engine.render_many(req, [(11, out)])
        except Exception as e: print("ERR", k, l["i"], repr(e)[:200], flush=True)
    print(k, flush=True)
