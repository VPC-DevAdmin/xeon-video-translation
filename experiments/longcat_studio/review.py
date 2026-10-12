"""Build a local review page after the complete video and diagnostics exist."""
import argparse
import html
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output
    video=root/'seamus-chris-agents-lightboard.mp4'
    if not video.is_file():raise FileNotFoundError('The complete video must exist before publishing review')
    load=lambda name:json.loads((root/name).read_text())
    timing=load('results/aligned/audio-timeline.json');style=load('style-analysis.json')
    render=load('results/longcat-720p.report.json');qc=load('results/final-video-qc.json')
    script=[]
    for turn in timing['turns']:
        name=style['speakers'][turn['speaker']]['name']
        script.append(f'<button class="turn" data-time="{turn["start"]}"><span>{turn["start"]:.2f}s · {name}</span>{html.escape(turn["text"])}</button>')
    checks=[]
    for row in qc['syncnet']:
        if row.get('available'):
            checks.append(f'<tr><td>{html.escape(row["turn"])}</td><td>{row["crop_margin"]:.1f}</td><td>{row["offset_seconds"]*1000:.0f} ms</td><td>{row["confidence"]:.2f}</td></tr>')
    seconds=sum(row['seconds'] for row in render['segments'])
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Seamus &amp; Chris · Agents and the hardware mix</title>
<style>:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#090e17;color:#f0f5fb;font:16px/1.6 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:32px 24px 80px}header{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:20px}h1{font-size:clamp(20px,3vw,30px);line-height:1.25;margin:6px 0}small,.muted{color:#aabacf}video{display:block;width:100%;background:black;border-radius:18px;border:1px solid #233248}a{color:#94d4ff}a.button{display:inline-block;border:1px solid #37536d;border-radius:12px;padding:10px 16px;text-decoration:none;white-space:nowrap}.meta{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}.meta span{padding:5px 12px;background:#142233;border-radius:24px;color:#c3dcec}.turns{display:grid;grid-template-columns:1fr 1fr;gap:12px}.turn{font:inherit;text-align:left;color:inherit;background:#121d2b;border:1px solid #27384c;padding:16px;border-radius:12px;cursor:pointer}.turn:hover,.turn.active{border-color:#74ccfa;background:#172a3e}.turn span{display:block;color:#91d5fb;font-size:13px;margin-bottom:7px}details{border-top:1px solid #2a3a4c;margin-top:24px;padding-top:16px}summary{cursor:pointer;color:#d2e3f5}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;text-align:left;border-bottom:1px solid #27384c}.scroll{overflow:auto}figure{margin:20px 0}figure img{width:100%;border-radius:12px}figcaption{font-size:13px;color:#aabacf}code{overflow-wrap:anywhere}.note{color:#b5c4d7;font-size:14px}audio{width:100%;margin:6px 0 14px}@media(max-width:650px){header{align-items:flex-start;flex-direction:column}.turns{grid-template-columns:1fr}main{padding:20px 14px}}</style>
<main><header><div><small>NEW GENERATED CONVERSATION · LONGCAT AVATAR 1.5</small><h1>Agents and the hardware mix</h1></div><a class="button" href="seamus-chris-agents-lightboard.mp4" download>Download MP4</a></header>
<video id="video" controls playsinline preload="metadata" poster="final-poster.jpg" src="seamus-chris-agents-lightboard.mp4"></video>
<div class="meta"><span>30 seconds · English</span><span>Seamus + Chris</span><span>48 kHz dialogue master</span><span>Timed lightboard graphics</span></div>
<p class="note">New motion generated from the original studio reference image and cloned voices. Graphics are drawn separately for legible labels. Some mouth shapes and eye expressions are exaggerated in sampled frames. This is an experimental creation workflow; it has not replaced the translation pipeline.</p>
<div class="turns">SCRIPT</div>
<details><summary>What shaped the conversation</summary><p>Seamus introduces the concept with a question, then checks his understanding. Chris acknowledges the question, explains the mechanism with concrete examples, and states its infrastructure consequence. These choices come from the existing two-minute transcript; they describe that sample.</p><p>Agents can add CPU work through tools, code, data movement and orchestration. GPUs still run model inference; the balance depends on the workload. We make no fixed CPU:GPU ratio claim.</p><p><a href="style-analysis.json">Source-style evidence</a> · <a href="script.txt">Script</a> · <a href="conversation.json">Model pins, references and factual sources</a></p></details>
<details><summary>Voice review</summary><p>All four selected takes matched the intended words in independent speech recognition. Speaker embeddings favored the intended person over the other presenter. These diagnostics do not certify a natural voice or perfect likeness.</p><label>Uncompressed 48 kHz dialogue master</label><audio controls preload="none" src="results/conversation-master.wav"></audio><p><a href="results/selected-voices.json">All voice attempts and checks</a> · <a href="results/speaker-identity.json">Speaker similarity diagnostics</a> · <a href="results/audio-timeline.json">Native timing and word anchors</a></p></details>
<details><summary>Measured video checks and limits</summary><p>Native WIDTH × HEIGHT · 750 frames at 25 fps · eight diffusion steps per chunk · BF16 weights · CUDA inference with no neural CPU offload. Chunk generation totaled MINUTES minutes on one RTX PRO 6000 Blackwell GPU; setup, downloads and failed trials are excluded.</p><div class="scroll"><table><tr><th>Turn</th><th>Crop margin</th><th>Estimated sync offset</th><th>Confidence</th></tr>CHECKS</table></div><p class="note">SyncNet uses fixed reference-derived face crops, not face tracking. Head movement can bias estimates. Confidence thresholds are uncalibrated; multiple crop margins reveal sensitivity. Newly generated motion has no paired source performance for source-relative quality scores. Inspect the video for facial detail, listening behavior, hand motion and continuity.</p><p><a href="results/final-video-qc.json">Encoded-video diagnostics</a> · <a href="results/longcat-720p.report.json">Generation provenance</a> · <a href="results/seamus-chris-agents-lightboard.composition.json">Graphics, audio and decoder audit</a> · <a href="results/local-validation.json">Local media validation</a> · <a href="results/aligned/alignment.json">Measured timing correction</a> · <a href="join-contact-sheet.jpg">Frames around all nine chunk joins</a></p><figure><img src="final-contact-sheet.jpg" alt="Sampled frames across the 30-second conversation"><figcaption>Sampled final frames. Watch the full video to assess motion and audio.</figcaption></figure></details>
<script>const video=document.querySelector('#video');const turns=[...document.querySelectorAll('.turn')];turns.forEach(b=>b.addEventListener('click',()=>{video.currentTime=Number(b.dataset.time);video.play().catch(()=>{})}));video.addEventListener('timeupdate',()=>turns.forEach((b,i)=>b.classList.toggle('active',video.currentTime>=Number(b.dataset.time)&&video.currentTime<(turns[i+1]?Number(turns[i+1].dataset.time):30))));</script></main></html>'''
    page=page.replace('SCRIPT',''.join(script)).replace('CHECKS',''.join(checks))
    page=page.replace('WIDTH',str(render['width'])).replace('HEIGHT',str(render['height'])).replace('MINUTES',f'{seconds/60:.1f}')
    (root/'review.html').write_text(page)
    print(root/'review.html')


if __name__=='__main__':main()
