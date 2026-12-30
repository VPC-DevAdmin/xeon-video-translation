"""Second facial-light trial. Generate a separate renderer without touching A-D."""
from pathlib import Path
import shutil
d=Path('v12')
out=d/'refine'
out.mkdir(exist_ok=True)
for name in ['variants.py','look.py','revised.py','passes.py','weather.csv','trials.py']:
    shutil.copyfile(d/name,out/name)
(out/'run.sh').write_text((d/'run.sh').read_text().replace('london-e5-v12','london-e5-v12/refine'))
r=(d/'render.py').read_text().replace('key=="V12D"','key=="V12D2"')
(out/'render.py').write_text(r)
t=(d/'treatments.py').read_text().replace("k=='V12D'","k=='V12D2'").replace("k!='V12D'","k!='V12D2'")
t=t.replace('(.29-.22*x-.16*h).clamp(-.11,.59)','(.225-.23*x-.08*h).clamp(-.105,.44)')
t=t.replace('safe=(1-features)*(1-ramp(g(features,6)*1.32))','safe=(1-features)*(1-ramp(g(features,10)*1.45))')
t=t.replace('delta=relight(p,y,src,face,features,m,s)','''lift=relight(p,y,src,face,features,m,s)
            # Scale local RGB proportionally and temper the cool booth cast under
            # the daylight key. No chroma sampling from the generated reference.
            ratios=(p.blur(clean,3)/p.blur(y,3).clamp_min(.08)).clamp(.60,1.45)
            warm=clean.new_tensor([-.017,-.013,.041]).view(1,3,1,1)
            delta=lift*ratios+warm*ramp(lift/.055)*.82''')
(out/'treatments.py').write_text(t)
