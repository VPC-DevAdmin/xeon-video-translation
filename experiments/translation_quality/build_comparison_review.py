"""Build a portable local video comparison from the exported suite folder."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    result=json.loads((a.root/'suite/results.json').read_text())
    data=[]
    for case in result['cases']:
        rows={}
        for name,entry in case['variants'].items():
            report=json.loads((a.root/'suite'/case['id']/Path(entry['review']).name).read_text())
            window=report['windows'][0];sync=window['learned_diagnostics']['sync']
            master={'accepted':'../automatic-speech-qc-oct9/automatic-speech-two-minute.mp4',
                'head-exterior':'../head-matte-oct9/final.mp4','continuity':'continuity.mp4','matte-only':'matte-only.mp4'}
            rows[name]={'src':master.get(name,'suite/'+case['id']+'/'+Path(entry['video']).name),
                'offset':case['source_start'] if name in master else 0.,
                'flags':len(report['review_seconds']),'sync':sync,'sha':entry['sha256'],
                'texture_assessed':window['appearance_diagnostics']['chin_texture_assessed']}
        data.append({'id':case['id'],'start':case['source_start'],'seconds':case['frames']/25,'variants':rows})
    encoded=json.dumps(data).replace('<','\\u003c')
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Translation quality comparison</title><style>
*{box-sizing:border-box}body{margin:0;background:#0e1421;color:#e7edf7;font:16px system-ui}main{max-width:1500px;margin:auto;padding:24px}
h1{font-size:24px;margin:0 0 8px}p{color:#b3c0d4;line-height:1.5}button,select{font:inherit;color:inherit;background:#26334c;border:1px solid #536581;border-radius:8px;padding:9px 14px;cursor:pointer}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}video{width:100%;background:black;border-radius:12px}section{min-width:0}label{display:block;margin-bottom:10px}.stats{font-size:14px;min-height:42px;color:#b3c0d4;margin:10px 0}input[type=range]{width:100%;margin:18px 0}aside{padding:14px;background:#1a253a;border-radius:12px}a{color:#8ac8ff}.rating{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}.rating label{font-size:14px}.rating select{display:block;margin-top:6px}.note{color:#ffd896}@media(max-width:800px){.pair{grid-template-columns:1fr}main{padding:16px}}
</style><main><h1>Translation quality comparison</h1>
<p>Same accepted Spanish audio. Compare lip shape and sync, beard detail, head turns, and transitions. These six excerpts come from one video.</p>
<aside class="note">Experimental candidates. No model or setting has been promoted. The seed-42 matte excerpt differs from the previous selected seeds in two windows; use the frozen-seed master for a strict comparison. Diagnostic thresholds are provisional; a lower flag count does not certify realism.</aside>
<nav><select id="cases" aria-label="Excerpt"></select><button id="play">Play both</button><button id="pause">Pause</button><button id="restart">Restart excerpt</button></nav>
<div class="pair"><section><label>Left <select id="left"></select></label><video id="a" playsinline preload="metadata"></video><div class="stats" id="astats"></div></section>
<section><label>Right <select id="right"></select></label><video id="b" playsinline muted preload="metadata"></video><div class="stats" id="bstats"></div></section></div>
<input id="seek" type="range" min="0" step="0.04" value="0" aria-label="Synchronized playback position"><span id="clock"></span>
<p>Audio plays from the left video only. The right video is muted. Every variant was driven by the same accepted Spanish speech. Existing variants play directly from the full masters to preserve their pixels.</p>
<div class="rating" id="ratings"></div><button id="save">Save viewing notes</button><p id="saved"></p>
<p><a href="frozen-matte.mp4">Full two-minute comparison with the previous selected seeds</a> · <a href="matte-only.mp4">Full two-minute matte experiment (seed 42)</a> · <a href="continuity.mp4">Full continuity experiment</a> · <a href="results.json">Measured results and limitations</a></p>
</main><script>const cases=__DATA__;
const labels={'accepted':'Accepted master','head-exterior':'Broad head correction','continuity':'Motion continuity experiment','matte-only':'Exterior matte stabilization','lipforcing':'LipForcing 14B experiment'};
const get=id=>document.getElementById(id),a=get('a'),b=get('b');let selected=0;let offsets=[0,0];function position(){return Math.max(0,a.currentTime-offsets[0])}function seek(t){a.currentTime=t+offsets[0];b.currentTime=t+offsets[1]}
cases.forEach((c,i)=>get('cases').add(new Option(c.id+' · source '+c.start.toFixed(2)+'s',i)));
for(const id of ['left','right'])for(const key of Object.keys(labels))get(id).add(new Option(labels[key],key));get('left').value='head-exterior';get('right').value='lipforcing';
for(const topic of ['Lip sync','Lip anatomy','Beard/detail','Motion continuity','Naturalness']){const label=document.createElement('label');label.textContent=topic;const select=document.createElement('select');select.dataset.topic=topic;for(const value of ['Not rated','Left better','Similar','Right better'])select.add(new Option(value,value));label.append(select);get('ratings').append(label)}
function show(){a.pause();b.pause();const c=cases[selected];get('seek').max=c.seconds;
for(const [video,id,stats] of [[a,'left','astats'],[b,'right','bstats']]){const v=c.variants[get(id).value];offsets[video===a?0:1]=v.offset;video.src=v.src;video.onloadedmetadata=()=>{video.currentTime=v.offset};const s=v.sync;get(stats).textContent=v.flags+' advisory flagged timestamps · '+(s&&s.reliable?'sync estimate '+s.offset_frames+' frames':'sync estimate unreliable')+(v.texture_assessed?'':' · texture screening incomplete')}
get('seek').value=0;get('clock').textContent='0.00 / '+c.seconds.toFixed(2)+' s';}
get('cases').onchange=()=>{selected=Number(get('cases').value);show()};get('left').onchange=get('right').onchange=show;
get('play').onclick=async()=>{if(position()>=cases[selected].seconds)seek(0);b.currentTime=position()+offsets[1];try{await Promise.all([a.play(),b.play()])}catch(e){get('saved').textContent='Playback failed: '+e.message}};
get('pause').onclick=()=>{a.pause();b.pause()};get('restart').onclick=()=>{a.pause();b.pause();seek(0)};
get('seek').oninput=()=>{a.pause();b.pause();seek(Number(get('seek').value))};
a.ontimeupdate=()=>{const t=position();get('seek').value=t;get('clock').textContent=t.toFixed(2)+' / '+cases[selected].seconds.toFixed(2)+' s';if(t>=cases[selected].seconds){a.pause();b.pause()}else if(!a.paused&&Math.abs(t-(b.currentTime-offsets[1]))>.10)b.currentTime=t+offsets[1]};a.onended=()=>b.pause();
get('save').onclick=()=>{const note={case:cases[selected].id,left:get('left').value,right:get('right').value,ratings:Object.fromEntries([...get('ratings').querySelectorAll('select')].map(s=>[s.dataset.topic,s.value]))};
const blob=new Blob([JSON.stringify(note,null,2)],{type:'application/json'}),link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='viewing-notes-'+note.case+'.json';link.click();URL.revokeObjectURL(link.href);get('saved').textContent='Viewing notes downloaded.'};show();
</script></html>'''.replace('__DATA__',encoded)
    (a.root/'review.html').write_text(html)

if __name__=='__main__':main()
