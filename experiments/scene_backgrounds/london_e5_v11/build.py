"""Generate the V11 renderer from the local, approved V9 inputs."""
from pathlib import Path
import shutil

src, dst = Path("v9"), Path("v11")
dst.mkdir(exist_ok=True)
for f in ("passes.py","weather.csv","look.py"):
    shutil.copyfile(src/f,dst/f)
def change(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

# Reuse the same spatial masks, optical transform and first opacity recovery.
s=(src/'look.py').read_text().split('def stills(')[0]
for old,new in [('g(b,2.16)','g(b,1.65)'),('g(b,1.7)','g(b,1.40)'),
                ('g(b,1.07)','g(b,.65)'),('g(b,.78)','g(b,.50)'),
                ('m=(a+trust*change*(.32+.48*hair)*(1-.8*skin)).clamp(0,1)','m=a'),
                ('motion*.44','motion*.22'),('bg,6),wrap)','bg,6),wrap*(.50+.50*left))')]:
    s=change(s,old,new)
s=s[:s.index('    outside=')]+'    band=4*a*(1-a)\n'+s[s.index('    m=a\n'):]
(dst/'revised.py').write_text(s)
s=(src/'variants.py').read_text().split('        if p.selected:')[0]
(dst/'variants.py').write_text(s+'''
        from trials import render
        yield from render(p,presenter,matte,skin,hair,guard,front,fx,grain,amp,face,clean,ny)
''')
s=(src/'motion_render.py').read_text()
s=change(s,'("V9A", "V9E")','os.environ["OUTPUTS"].split(",")')
s=change(s,'passes.raw=fg0','''passes.raw=fg0
        passes.index=i
        passes.outputs=list(W_)
        passes.initial=a_new
        passes.protect=torch.maximum(fm,feather)
        passes.first=al[i]''')
s=change(s,'        if key not in W_: continue','        if key not in W_ and key!="V9E": continue')
s=change(s,'        W_[key].stdin.write(o8.tobytes())','''        if key=="V9E":
            reference=o8
            if i in (120,200,320,560):
                assert cv2.imwrite(f"check/control-{passes.outputs[0]}-{i}.png",o8)
            continue
        if i in (120,200,320,560):
            assert cv2.imwrite(f"check/{key}-{i}.png",o8)
        delta=cv2.absdiff(reference,o8).max(axis=2)
        assert not delta[passes.locked].any(), (key,i)
        print("change",i,key,int(delta.max()),int((delta>0).sum()),int((delta>2).sum()),flush=True)
        W_[key].stdin.write(o8.tobytes())''')
s=change(s,'passes = Passes(gx, gy, blur, luma, enc)','passes = Passes(gx, gy, blur, luma, enc)\nprint("effective profile",PR,flush=True)')
(dst/'render.py').write_text(s.replace("V9 motion","V11 motion").replace("V9 frames","V11 frames"))
s=(src/'motion.sh').read_text().replace('london-e5-v9','london-e5-v11').replace('motion_render.py','render.py')
s=s.replace('mkdir -p motion','mkdir -p motion check').replace('device=1','device="$1" -e OUTPUTS="$2" -e COMBINE="${3:-AB}"').replace('motion/render.log','"motion/${2%%,*}.log"')
(dst/'run.sh').write_text(s)

# Generate an isolated combined run without modifying any active A-D job.
combo=dst/'combo'
combo.mkdir(exist_ok=True)
for name in ('look.py','render.py','passes.py','variants.py','weather.csv'):
    shutil.copyfile(dst/name,combo/name)
s=change((dst/'revised.py').read_text(),'mid=g(b,.65)','mid=g(b,.50)')
(combo/'revised.py').write_text(s)
s=change((dst/'trials.py').read_text(),'side=london(p,clean,light,fx,ny,skin)',
         'side=torch.lerp(light,london(p,clean,light,fx,ny,skin),.25)')
(combo/'trials.py').write_text(s)
s=change((dst/'run.sh').read_text(),'london-e5-v11','london-e5-v11/combo')
(combo/'run.sh').write_text(s)
