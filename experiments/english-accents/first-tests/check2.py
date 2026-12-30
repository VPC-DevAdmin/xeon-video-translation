import json, os, re, difflib, urllib.request, collections
OUT = '/jobs/exp-accent-dec19/ref'
rows = json.load(open(OUT + '/cosy-rows.json')) + json.load(open(OUT + '/moss-rows.json'))
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
g = collections.defaultdict(list); out = []
for r in rows:
    if 'text' not in r: continue
    for pre in ('', 'asspeaker-'):
        p = f'{OUT}/{pre}{r["file"]}'
        req = urllib.request.Request('http://172.20.0.5:8000/recognize', json.dumps({'audio_path': p, 'language': 'en'}).encode(), {'Content-Type': 'application/json'})
        try: heard = json.load(urllib.request.urlopen(req, timeout=120)).get('text', '')
        except Exception as e: print(p, 'ERR', repr(e)[:150]); continue
        c = round(difflib.SequenceMatcher(None, norm(r['text']), norm(heard)).ratio(), 3)
        out.append(dict(file=pre + r['file'], close=c, heard=heard)); g[(r['file'].split('-')[0], r['accent'], r['speaker'], 'revoiced' if pre else 'raw')].append(c)
json.dump(out, open(OUT + '/check.json', 'w'), indent=1)
for k, v in sorted(g.items()): print(*k, 'takes', len(v), 'word match mean %.2f min %.2f' % (sum(v) / len(v), min(v)))
