import json, sys
from types import SimpleNamespace
sys.path.insert(0, "/app")
from app.engine import Engine
W="/data/accent-dec20/sota"; engine=Engine(); R=json.load(open(W+"/in/respell.json")); R["plain"]=[l["text"] for l in json.load(open(W+"/in/lines.json"))]
for k,ls in R.items():
    for i,t in enumerate(ls,1):
        out="%s/r4/respell/%s-L%d.wav"%(W,k,i)
        req=SimpleNamespace(text=t, language="en", reference_path=W+"/refs/speaker-25s.wav", output_path=out, target_seconds=None, style="neutral", seed=11)
        try: engine.render_many(req, [(11, out)])
        except Exception as e: print("ERR", k, i, repr(e)[:200], flush=True)
    print(k, flush=True)
