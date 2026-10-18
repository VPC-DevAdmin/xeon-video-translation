"""Delivered motion diagnostics; high change is a review cue, not a jump verdict."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--video', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
# A constant 25 fps review grid exposes delivery holds as repeats. Use the same
# crop/grid on both versions; never use these proxies as a likeness score.
proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.video, '-an', '-vf',
    'fps=25,scale=128:128', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
previous = None
changes = []
count = 0
while True:
    data = proc.stdout.read(128 * 128)
    if not data:
        break
    if len(data) != 128 * 128:
        raise RuntimeError('Truncated decoded frame')
    frame = np.frombuffer(data, np.uint8).reshape(128, 128)[8:85, 24:104].astype(np.int16)
    if previous is not None:
        changes.append(float(np.abs(frame - previous).mean()))
    previous = frame
    count += 1
if proc.wait() or not changes:
    raise RuntimeError('Video decode failed or too short')
values = np.asarray(changes)
result = {'video':str(Path(a.video).resolve()), 'sha256':hashlib.sha256(Path(a.video).read_bytes()).hexdigest(),
    'policy':'head-crop-25fps-gray-v1', 'frames':count, 'change_p95':float(np.quantile(values,.95)),
    'change_p99':float(np.quantile(values,.99)), 'change_max':float(values.max()),
    'largest_changes':[{'seconds':round((int(i)+1)/25,3),'delta':float(values[i])} for i in np.argsort(values)[-12:][::-1]],
    'caveat':'Different generated replies and natural motion confound comparisons. Inspect peaks visually; not an automatic smoothness pass.'}
Path(a.out).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
