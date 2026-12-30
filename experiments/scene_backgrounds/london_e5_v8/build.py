"""Adapt the validated V4C-H renderer, keeping the V7b lighting fit common."""
from pathlib import Path
import shutil
src=Path('v5/job')
dst=Path('v8')
shutil.copyfile(src/'passes.py',dst/'passes.py')
def change(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
s=(src/'render.py').read_text()
s=s.replace('812','1187').replace('0, 375, 0','0, 750, 0')
s=change(s,'for i in range(n_frames):\n    fg0','weather=np.loadtxt("weather.csv", delimiter=",")\nfor i in range(n_frames):\n    passes.ev=float(weather[i,2]) if os.environ["VERSION"]=="V8C" else 0.\n    fg0')
s=change(s,'o8 = (output[0]', 'output = output * float(weather[i,1]**(1/2.2))\n        o8 = (output[0]')
s=change(s,'"17", "-preset", "fast"','"18", "-preset", "medium"')
s=s.replace('V5 H','V8 H')
(dst/'render.py').write_text(s)
v=(src/'variants.py').read_text()
v=change(v,'    composite = torch.lerp(bg, original * key * bounce, matte)','''    presenter = original * key * bounce
    if p.ev:
        # Diffuse cloud cover. Open stone and sky-facing surfaces change most.
        # Protect bright clouds and attenuate the change under the overhang.
        open_sky = ((1240-p.x)/600).clamp(0,1)
        paving = ((p.y-720)/100).clamp(0,1)
        exposed = .49+.40*open_sky+.20*paving
        highlight = 1-.75*((p.luma(bg)-.58)/.37).clamp(0,1)
        bg = bg*torch.exp2(p.ev*exposed*highlight)
        # Same cloud timing for Parth. Keep colour, features and grain unchanged.
        receive = (.73-.12*fx+.065*front).clamp(.54,.91)
        presenter = presenter*torch.exp2(p.ev*receive)
    composite = torch.lerp(bg, presenter, matte)''')
(dst/'variants.py').write_text(v)
