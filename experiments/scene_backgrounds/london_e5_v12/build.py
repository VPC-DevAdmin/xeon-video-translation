"""Derive a matched V11E control and four independent motion treatments."""
from pathlib import Path
import shutil
s,d=Path('v11/combo'),Path('v12')
d.mkdir(exist_ok=True)
for f in ('look.py','revised.py','passes.py','weather.csv','variants.py'):
    shutil.copyfile(s/f,d/f)
def edit(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
code=(s/'render.py').read_text()
code=edit(code,'    return wp, torch.exp','    passes.backgrid=grid\n    return wp, torch.exp')
code=edit(code,'passes.raw=fg0','''passes.raw=fg0
        passes.conf=conf if i else None
        passes.features=ft
        passes.face_xy=FACE[i].mean(0)''')
code=code.replace('V9E','V11E').replace('V11 motion','V12 motion').replace('V11 frames','V12 frames')
code=edit(code,'delta[passes.locked]', 'delta[passes.hardlock if key=="V12D" else passes.locked]')
(d/'render.py').write_text(code)
t=(s/'trials.py').read_text()
t=t[:t.index("    keys=p.outputs")]+'''    from treatments import trials
    options={"V11E":"ABD"}
'''+t[t.index("    enabled="):]
t=t[:t.index("        if p.index in (120,311,400,668)")]+'''        if key=="V9E":
            base_clean=out
        else:
            yield key,result
            clean_rgb=torch.lerp(base_clean,out,blend)
            yield from trials(p,result,clean_rgb,m,lock,f,s)
'''
(d/'trials.py').write_text(t)
sh=(s/'run.sh').read_text().replace('london-e5-v11/combo','london-e5-v12').replace(' -e COMBINE="${3:-AB}"','')
(d/'run.sh').write_text(sh)
