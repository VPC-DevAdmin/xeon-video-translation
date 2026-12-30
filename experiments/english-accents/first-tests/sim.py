import sys, json, glob, os, collections, numpy as np
import maya3.api as api
from maya3 import hub
r = hub.resolve('maya-research/maya2-native'); E_ = api.Ecapa(r['ecapa_dir'], 'cuda')
def emb(p):
    e = E_(api.load_audio(p)); e = np.asarray(e.detach().cpu() if hasattr(e, 'detach') else e).reshape(-1); return e / np.linalg.norm(e)
speaker = emb('/jobs/exp-gu-dec18/voice_reference.wav')
g = collections.defaultdict(list)
for p in sorted(glob.glob('/jobs/exp-accent-dec19/ref/*-s*.wav')):
    b = os.path.basename(p); rev = b.startswith('asspeaker-'); parts = b.replace('asspeaker-', '').split('-')
    g[(parts[0], parts[1], parts[2], 'revoiced as Speaker' if rev else 'raw accent voice')].append(float(emb(p) @ speaker))
for p in sorted(glob.glob('/jobs/exp-accent-dec19/*-s*.wav')):
    parts = os.path.basename(p).split('-'); g[(parts[0], parts[1], 'instruction', 'cloned from Speaker')].append(float(emb(p) @ speaker))
for k, v in sorted(g.items()): print(*k, '| takes', len(v), '| voice match to Speaker %.2f' % (sum(v) / len(v)))
