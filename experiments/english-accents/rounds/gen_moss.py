import json, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, "/app")
from app.engine import Engine
W = "/data/accent-dec20/sota"; engine = Engine()
for ref in ("hurston-male", "hurston-285", "p310"):
    for l in json.load(open(W + "/in/lines.json")):
        out = W + "/out/moss/L%d-%s.wav" % (l["i"], ref)
        req = SimpleNamespace(text=l["text"], language="en", reference_path=W + "/refs/%s.wav" % ref, output_path=out, target_seconds=None, style="neutral", seed=11)
        try: engine.render_many(req, [(11, out)]); print(l["i"], ref, flush=True)
        except Exception as e: print("ERR", l["i"], ref, repr(e)[:300], flush=True)
