import json, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, '/app')
from app.engine import Engine
OUT = Path('/jobs/exp-accent-dec19/ref'); refs = json.load(open(OUT / 'refs.json')); LINES = json.load(open('/w/lines.json'))
engine = Engine(); rows = []
for sp, ref in refs.items():
    for li, plain in enumerate(LINES['plain']):
        variants = [('same', plain)] + ([('reworded', LINES[ref['wording']][li])] if ref.get('wording') in LINES else [])
        for wording, text in variants:
            takes = [(seed, str(OUT / f'moss-{ref["accent"]}-{sp}-{wording}-l{li}-s{seed}.wav')) for seed in (11, 22)]
            req = SimpleNamespace(text=text, language='en', reference_path=ref['path'], output_path=takes[0][1], target_seconds=None, style='neutral', seed=11)
            try:
                engine.render_many(req, takes)
                for seed, p in takes: rows.append(dict(file=Path(p).name, speaker=sp, accent=ref['accent'], wording=wording, line=li, seed=seed, text=text))
            except Exception as e: rows.append(dict(file=Path(takes[0][1]).name, error=repr(e)[:400]))
            print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(OUT / 'moss-rows.json', 'w'), indent=1)
