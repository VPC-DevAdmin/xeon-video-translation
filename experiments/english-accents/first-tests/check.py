import json, glob, os, re, difflib, urllib.request
OUT = '/jobs/exp-accent-dec19'
texts = {}
for r in json.load(open(OUT + '/cosy-rows.json')): texts[r['file']] = r['text']
for r in json.load(open(OUT + '/moss-rows.json')):
    for f in r.get('files', []): texts[f] = r.get('text')
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
rows = []
for f, text in sorted(texts.items()):
    p = f'{OUT}/{f}'
    if not os.path.exists(p) or not text: continue
    req = urllib.request.Request('http://172.20.0.5:8000/recognize', json.dumps({'audio_path': p, 'language': 'en'}).encode(), {'Content-Type': 'application/json'})
    try: d = json.load(urllib.request.urlopen(req, timeout=120))
    except Exception as e: print(f, 'ERR', repr(e)[:200]); continue
    heard = d.get('text', '')
    rows.append(dict(file=f, close=round(difflib.SequenceMatcher(None, norm(text), norm(heard)).ratio(), 3), heard=heard))
json.dump(rows, open(OUT + '/check.json', 'w'), indent=1)
import collections
g = collections.defaultdict(list)
for r in rows:
    m, a, w = r['file'].split('-')[:3]; g[(m, a, w)].append(r['close'])
for k, v in sorted(g.items()): print(k, 'takes', len(v), 'mean word match %.2f min %.2f' % (sum(v) / len(v), min(v)))
for r in rows:
    if r['file'].endswith('l0-s11.wav'): print(r['file'], r['close'], '|', r['heard'][:110])
