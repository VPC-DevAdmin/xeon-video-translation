import json, os, sys
from types import SimpleNamespace
sys.path.insert(0, "/app")
import app.engine as E
from app.engine import Engine
if os.environ.get("TAG","")!="base": E.validate=lambda *a,**k: None
W="/data/accent-dec20/sota"; tag=os.environ["TAG"]; engine=Engine(); build=engine.processor.build_user_message; cur={"i":None}
def patched(**kw):
    kw.pop("instruction",None)
    if cur["i"]: kw["instruction"]=cur["i"]
    return build(**kw)
engine.processor.build_user_message=patched
for acc in ("Southern","Texan","Boston",None):
    if tag=="base" and acc is None: continue
    cur["i"]="Speak with a strong %s accent."%acc if acc else None
    for l in json.load(open(W+"/in/lines.json")):
        out="%s/r4/ft/%s-%s-L%d.wav"%(W,tag,(acc or "notag").lower(),l["i"])
        req=SimpleNamespace(text=l["text"], language="en", reference_path=W+"/refs/speaker-25s.wav", output_path=out, target_seconds=None, style="neutral", seed=11)
        try: engine.render_many(req, [(11, out)])
        except Exception as e: print("ERR", tag, acc, l["i"], repr(e)[:300], flush=True)
    print(tag, acc, flush=True)
