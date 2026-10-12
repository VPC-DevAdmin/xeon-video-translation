"""Build a local review page only after both generated videos are validated."""
import argparse,html,json,subprocess
from pathlib import Path

def probe(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)]))
def main(root):
 reports={}
 for who,seconds in [('seamus',10),('chris',12)]:
  p=root/(who+'-tavr.mp4');meta=probe(p);v=next(s for s in meta['streams'] if s['codec_type']=='video');audio=next(s for s in meta['streams'] if s['codec_type']=='audio')
  assert abs(float(v['duration'])-seconds)<=.08,(who,v['duration'])
  assert v['width']==480 and v['height']==896
  assert int(v['nb_frames'])==seconds*25
  frames=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]))['frames']
  assert len(frames)==seconds*25
  assert all(abs(float(f['best_effort_timestamp_time'])-i/25)<1e-5 for i,f in enumerate(frames))
  subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
  subprocess.run(['ffmpeg','-v','error','-y','-ss','1','-i',str(p),'-frames:v','1',str(root/(who+'-poster.jpg'))],check=True)
  reports[who]=dict(video=v,audio=audio,format=meta['format'])
 (root/'media-validation.json').write_text(json.dumps(reports,indent=2))
 cards=''
 for who in ['seamus','chris']:
  cards+=f'''<article><h2>{who.title()}</h2><video controls playsinline preload="metadata" poster="{who}-poster.jpg" src="{who}-tavr.mp4"></video><p><a href="{who}-tavr.mp4" download>Download MP4</a></p></article>'''
 page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TAVR · Seamus and Chris</title><style>
 :root{color-scheme:dark;font:16px system-ui;background:#080f1a;color:#eaf2ff}body{max-width:1050px;margin:auto;padding:28px}h1{font-size:28px;margin:0 0 12px}p{color:#b4c3d6;line-height:1.6}a{color:#71d5ed}.clips{display:grid;grid-template-columns:1fr 1fr;gap:24px}article{background:#101c2c;padding:18px;border:1px solid #28384d;border-radius:16px}h2{margin:0 0 12px;font-size:19px}video{display:block;width:100%;max-height:66vh;background:#000;border-radius:8px}details{margin-top:28px;padding:18px;border:1px solid #28384d;border-radius:12px}summary{cursor:pointer}li{margin:10px 0;color:#b4c3d6}small{color:#99abc2}@media(max-width:640px){.clips{grid-template-columns:1fr}body{padding:16px}}</style>
 <h1>TAVR likeness comparison</h1><p>New generated motion, using the original footage as an identity reference and the existing cloned voice takes. Seamus: 10 seconds. Chris: 12 seconds. Experimental branch; human review pending.</p>
 <section class="clips">'''+cards+'''</section>
 <p>Review likeness, teeth, lip color, beard and skin detail, natural expression, and lip synchronization. Passing file checks does not establish realistic faces.</p>
 <details><summary>Initial visual observations and face samples</summary><p>Chris’s sampled expressions look more restrained than the prior LongCat trial. Seamus still shows pronounced skin softness and synthetic-looking teeth. Framing and clothing details have changed. These observations do not establish an overall quality win.</p><p><a href="seamus-faces.jpg">Seamus face samples</a> · <a href="chris-faces.jpg">Chris face samples</a></p></details>
 <details><summary>Original footage used as reference</summary><p>These are original performances with different words. They are appearance references, not synchronized ground truth for the new speech.</p><section class="clips"><article><h2>Original Seamus</h2><video controls muted preload="metadata" src="samples/seamus/ref.mp4"></video></article><article><h2>Original Chris</h2><video controls muted preload="metadata" src="samples/chris/ref.mp4"></video></article></section></details>
 <details><summary>Previous LongCat result</summary><p>The earlier 30-second, two-person render. Framing and face size differ from these individual TAVR tests.</p><video controls preload="none" src="../longcat-lightboard-oct12/seamus-chris-agents-lightboard.mp4"></video></details>
 <details><summary>Experiment details</summary><ul><li>Official TAVR BF16 weights; 24 denoising steps; native portrait output 480 × 896 at 25 fps.</li><li>Original video references are cropped by person. No face restoration, beautification, or person-specific training.</li><li>Existing 24 kHz, 24-bit voice samples copied exactly. Seamus's two questions have a 0.60-second gap. No speech stretching or regeneration.</li><li>CUDA flash SDPA adapter for Blackwell; reference-routing math checked against CUDA mathematical attention.</li><li>Reference-video conditioning is distinct from training a personal model. The released runtime selects a short latent window from the input reference.</li></ul><a href="samples/samples.json">Input manifest</a> · <a href="media-validation.json">Media validation</a></details></html>'''
 (root/'review.html').write_text(page)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
