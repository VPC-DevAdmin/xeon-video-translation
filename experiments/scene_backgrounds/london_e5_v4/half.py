"""Build a matched full and half grain control pair from E5 V4C."""
from pathlib import Path
import shutil
job = Path('r4/half/job')
job.mkdir(parents=True, exist_ok=True)
def adapt(name, edits):
    code = (Path('r4/job') / name).read_text()
    for old, new in edits:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    (job / name).write_text(code)

adapt('render.py', [("for key in 'LABC'", "for key in 'CH'"),
                    ("ft, hsoft, wrap, grain, amp):", "ft, hsoft, wrap, grain, amp, fm):"),
                    ("        o8 = (output", "        if key not in W_: continue\n        o8 = (output")])
adapt('passes.py', [('hair, wrap, grain, amp):', 'hair, wrap, grain, amp, face):'),
                   ('nx, ny, nz, side, finish)', 'nx, ny, nz, side, finish, face)')])
shutil.copy(Path(__file__).with_name('variants.py'), job)
shutil.copy('r4/job/run.sh', job)
finish = Path(__file__).with_name('finish.py').read_text()
(job.parent / 'finish.py').write_text(finish.replace("['A','B','C']", "['H']").replace('r4/', 'r4/half/'))
