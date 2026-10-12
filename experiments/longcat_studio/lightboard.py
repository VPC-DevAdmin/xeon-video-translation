"""Crisp vector-style lightboard graphics, timed independently of diffusion."""
import argparse
import json
from pathlib import Path
import math


def opacity(t, first, last, fade=.28):
    if last <= first or fade <= 0: raise ValueError('Invalid fade interval')
    a=max(0.,min(1.,(t-first)/fade,(last-t)/fade))
    return a*a*(3-2*a)


def cues(timeline):
    turns={t['id']:t for t in timeline['turns']}
    explanation=turns['chris-explanation']
    words=[w for w in timeline['words'] if w['speaker']=='S1'
           and explanation['start']<=w['start']<=explanation['end']]
    def anchor(token, fallback):
        return next((w['start'] for w in words if w['text'].strip(',.?!').casefold()==token),fallback)
    gpu=anchor('gpu',explanation['start']+1.5)
    tools=anchor('tools',explanation['start']+5)
    summary=turns['chris-summary']['start']
    if not explanation['start']<=gpu<tools<summary<30:raise ValueError('Invalid narration anchors')
    return [dict(id='inference',first=max(0,gpu-.2),last=tools-.12,anchor='GPU',anchor_seconds=gpu),
            dict(id='agent-loop',first=tools+.12,last=summary-.12,anchor='tools',anchor_seconds=tools),
            dict(id='cpu-growth',first=summary+.12,last=29.85,anchor='final explanation',anchor_seconds=summary)]


def draw_graphics(output,font_path=None,bold_path=None):
    from PIL import Image,ImageDraw,ImageFont,ImageFilter
    output.mkdir(parents=True,exist_ok=True)
    W,H,S=1920,1080,2
    def available(explicit,candidates):
        if explicit:return str(explicit)
        return next(str(p) for p in map(Path,candidates) if p.is_file())
    font_path=available(font_path,['/System/Library/Fonts/Supplemental/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'])
    bold_path=available(bold_path,['/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'])
    def font(n,bold=False):return ImageFont.truetype(bold_path if bold else font_path,n*S)
    white=(220,247,255,255);blue=(113,220,255,255);green=(140,255,191,255)
    all_bounds={}
    for name in ('inference','agent-loop','cpu-growth'):
        im=Image.new('RGBA',(W*S,H*S));d=ImageDraw.Draw(im);vectors=[]
        def text(x,y,s,n=28,color=white,bold=False):
            d.text((x*S,y*S),s,font=font(n,bold),fill=color,anchor='mm')
            vectors.append(f'<text x="{x}" y="{y}" text-anchor="middle" dominant-baseline="middle" font-size="{n}" fill="rgb{color[:3]}" font-weight="{"bold" if bold else "normal"}">{s.replace("&","&amp;")}</text>')
        def line(points,color=white,width=3):
            d.line([(x*S,y*S) for x,y in points],fill=color,width=width*S,joint='curve')
            vectors.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+f'" fill="none" stroke="rgb{color[:3]}" stroke-width="{width}" stroke-linejoin="round"/>')
        def rect(x,y,w,h,color):
            d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=16*S,outline=color,width=3*S)
            vectors.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="none" stroke="rgb{color[:3]}" stroke-width="3"/>')
        def arrow(points,color):
            line(points,color);x,y=points[-1];px,py=points[-2];a=math.atan2(y-py,x-px)
            line([(x-15*math.cos(a-.5),y-15*math.sin(a-.5)),(x,y),(x-15*math.cos(a+.5),y-15*math.sin(a+.5))],color)
        if name=='inference':
            text(1030,270,'MODEL INFERENCE',30,bold=True)
            rect(845,355,370,180,blue);text(1030,408,'GPU',42,blue,True);text(1030,480,'Runs the model',29)
            for x in range(883,1200,46):line([(x,341),(x,355)],blue);line([(x,535),(x,549)],blue)
            text(1030,622,'Prompt  →  Model  →  Answer',27)
        elif name=='agent-loop':
            text(1030,260,'THE AGENT LOOP',30,bold=True)
            rect(768,335,225,190,green);text(880,385,'CPU',40,green,True)
            text(880,443,'Tools · Code',25);text(880,484,'Data · Coordination',21)
            rect(1080,335,225,190,blue);text(1192,385,'GPU',40,blue,True)
            text(1192,446,'Model',27);text(1192,485,'inference',27)
            arrow([(993,388),(1080,388)],blue);arrow([(1080,482),(993,482)],green)
            text(1030,606,'Think. Act. Check. Repeat.',27)
        else:
            text(1030,260,'MORE AGENTS',33,bold=True)
            arrow([(1030,303),(1030,342)],green)
            rect(770,357,535,145,green);text(1037,405,'MORE CPU WORK',34,green,True)
            text(1037,457,'Tools · Code · Coordination',26)
            rect(818,560,435,100,blue);text(1035,609,'GPU: model inference',28,blue,True)
            text(1035,738,'Workload determines the balance',24)
        # Low-opacity glow preserves crisp letter edges rather than softening them.
        glow=im.filter(ImageFilter.GaussianBlur(6*S));glow.putalpha(glow.getchannel('A').point(lambda p:int(p*.22)))
        final=Image.alpha_composite(glow,im).resize((W,H),Image.Resampling.LANCZOS)
        final.save(output/(name+'.png'));all_bounds[name]=final.getbbox()
        svg='<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080"><g font-family="Arial,sans-serif">'+''.join(vectors)+'</g></svg>'
        (output/(name+'.svg')).write_text(svg)
    (output/'graphic-bounds.json').write_text(json.dumps(all_bounds,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--timeline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--font',type=Path);p.add_argument('--bold-font',type=Path);args=p.parse_args()
    timing=json.loads(args.timeline.read_text());draw_graphics(args.output,args.font,args.bold_font)
    (args.output/'cues.json').write_text(json.dumps(cues(timing),indent=2))


if __name__=='__main__':main()
