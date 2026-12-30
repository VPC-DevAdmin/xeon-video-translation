from pathlib import Path
import shutil
src=Path('v8')
dst=Path('v9')
shutil.copyfile(src/'passes.py',dst/'passes.py')
shutil.copyfile(src/'weather.csv',dst/'weather.csv')
v=(src/'variants.py').read_text()
v+='''
        if p.selected:
            from look import stills
            yield from stills(p,presenter,matte,skin,hair,guard,front,fx,bg,grain,amp,face)
'''
(dst/'variants.py').write_text(v)
s=(src/'render.py').read_text()
s=s[:s.index('def writer(')]+s[s.index('import os\ndisplay'):].replace('W_ = {key: writer(key) for key in "H"}','picks={120,200,320,560}')
s=s.replace('    for key, output in passes.render', '''    passes.selected=i in picks
    if passes.selected:
        passes.raw=fg0
        passes.motion=(p-n).abs()
        passes.plate=show_bl
    for key, output in passes.render''')
s=s[:s.index('        if key not in W_')]+'''        if not passes.selected or key not in ('H','V9A','V9B','V9C','V9D','V9E'):continue
        name='V8C' if key=='H' else key
        output=output*float(weather[i,1]**(1/2.2))
        o8=(output[0].permute(1,2,0).clamp(0,1)*255).round().byte().cpu().numpy()
        assert cv2.imwrite(f"{outp}/{name}-{i}.png",o8,[cv2.IMWRITE_PNG_COMPRESSION,2])
    if i%50==0 or passes.selected:print("V9",i,flush=True)
    if i==max(picks):break
'''
(dst/'render.py').write_text(s)
