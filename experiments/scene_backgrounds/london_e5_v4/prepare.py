"""Run from the london-e5-05 scene directory. Retain the original L control."""
from pathlib import Path
import shutil
out = Path('r4/job')
out.mkdir(parents=True, exist_ok=True)
def adapt(name, edits):
    code = (Path('r3/job') / name).read_text()
    for before, after in edits:
        assert code.count(before) == 1, before
        code = code.replace(before, after)
    (out/name).write_text(code)

shutil.copy(Path(__file__).with_name('variants.py'), out)
adapt('render.py', [("for key in 'CL'", "for key in 'LABC'")])
adapt('passes.py', [("        yield 'C', finish(clean * gain, a)", ""),
    ("        yield 'L',finish(clean*shaped,a)", """        yield 'L',finish(clean*shaped,a)
        from variants import variants
        yield from variants(self, clean, shaped, a, skin, features, hair,
                            grain, amp, bg, nx, ny, nz, side, finish)""")])
shutil.copy('r3/job/run.sh', out)
