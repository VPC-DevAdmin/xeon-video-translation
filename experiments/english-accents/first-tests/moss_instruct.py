"""Accent by written instruction, MOSS-TTS v1.5, speaker's own English reference."""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, '/app')
from app.engine import Engine
OUT = Path('/jobs/exp-accent-dec19'); REF = '/jobs/exp-gu-dec18/ref-clip.wav'
LINES = json.load(open('/w/lines.json')); ACCENTS = json.load(open('/w/accents.json'))
engine = Engine()
build = engine.processor.build_user_message
current = {'instruction': None}
def patched(**kwargs):
    kwargs.pop('instruction', None)
    if current['instruction']: kwargs['instruction'] = current['instruction']
    return build(**kwargs)
engine.processor.build_user_message = patched
rows = []
for accent, spec in ACCENTS.items():
    current['instruction'] = spec.replace('Please speak', 'Speak') if spec else None
    for li, plain in enumerate(LINES['plain']):
        variants = [('same', plain)] + ([('reworded', LINES[accent][li])] if accent in LINES else [])
        for wording, text in variants:
            takes = [(seed, str(OUT / f'moss-{accent}-{wording}-l{li}-s{seed}.wav')) for seed in (11, 22)]
            req = SimpleNamespace(text=text, language='en', reference_path=REF, output_path=takes[0][1], target_seconds=None, style='neutral', seed=11)
            t = time.time()
            try:
                engine.render_many(req, takes)
                rows.append(dict(files=[Path(p).name for _, p in takes], accent=accent, wording=wording, line=li, text=text, made_in=round(time.time() - t, 2)))
            except Exception as e:
                rows.append(dict(files=[Path(p).name for _, p in takes], error=repr(e)[:400]))
            print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(OUT / 'moss-rows.json', 'w'), indent=1)
