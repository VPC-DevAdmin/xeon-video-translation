from pathlib import Path
import shutil
src, dst = Path('v9'), Path('v10')
for name in ['passes.py','look.py','weather.csv']:
    shutil.copyfile(src/name,dst/name)
s=(src/'variants.py').read_text().replace('from look import stills','from treatments import render').replace('yield from stills(p,','yield from render(p,ny,')
(dst/'variants.py').write_text(s)
s=(src/'motion_render.py').read_text()
def edit(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
edit('("V9A", "V9E")','("V10A","V10B","V10C")')
edit('    return wp, torch.exp','    passes.velocity = fl\n    return wp, torch.exp')
edit('passes.raw=fg0','passes.raw=fg0\n        passes.index=i\n        passes.confidence=conf if i else None')
edit('        if key not in W_: continue','''        if key not in W_ and key!="V9E": continue''')
edit('        W_[key].stdin.write(o8.tobytes())','''        if key=="V9E":
            reference=o8
            continue
        delta=cv2.absdiff(reference,o8).max(axis=2)
        print("change",i,key,int(delta.max()),int((delta>0).sum()),int((delta>2).sum()),flush=True)
        W_[key].stdin.write(o8.tobytes())''')
(dst/'render.py').write_text(s.replace('V9 motion','V10 motion'))
(dst/'run.sh').write_text((src/'motion.sh').read_text().replace('london-e5-v9','london-e5-v10').replace('motion_render.py','render.py'))
