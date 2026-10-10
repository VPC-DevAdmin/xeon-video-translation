#!/usr/bin/env python3
"""Build a local listening/video review without promoting experimental output."""
import argparse
from html import escape
import json
from pathlib import Path


def build(root):
    manifest = json.loads((root/'manifest.json').read_text())
    records = [json.loads(p.read_text()) for p in sorted(root.glob('*.evaluation.json'))]
    identity_path = root/'speaker-identity.json'
    identity = {r['case']:r for r in json.loads(identity_path.read_text())['results']} if identity_path.exists() else {}
    references = '<details><summary>Compare the original English voices</summary><div class="cards">'
    for speaker, name in [('S0','Seamus'), ('S1','Chris')]:
        if (root/f'{speaker}-reference.wav').exists():
            references += f'<div><h3>{name} · original voice reference</h3><audio controls preload="none" src="{speaker}-reference.wav"></audio></div>'
    references += '</div></details>'
    sections, navigation = [], []
    for code, language in manifest['languages'].items():
        navigation.append(f'<button type="button" data-language="{escape(code)}">{escape(language)}</button>')
        videos = []
        for case, label in [('seamus-context-natural','Seamus · natural timing'), ('chris-technical-timed','Chris · source duration')]:
            path = root/'video'/f'{code}-{case}.mp4'
            if path.exists():
                videos.append(f'<div><h3>{escape(label)}</h3><video controls preload="metadata" src="video/{escape(path.name)}"></video><a href="video/{escape(path.name)}" download>Download sample</a></div>')
        cards = []
        for row in [r for r in records if r['language']==code]:
            name = Path(row['request']['output_path']).stem
            synthesis = row.get('synthesis',{}).get('report',{})
            recognized = row.get('recognition',{})
            voice = identity.get(name,{})
            intervals = row.get('activity',{}).get('intervals',[])
            speech_span = intervals[-1]['end'] - intervals[0]['start'] if intervals else None
            def number(value, digits=2): return f'{value:.{digits}f}' if isinstance(value,(int,float)) else 'unavailable'
            cer = row.get('character_error_rate')
            flag = 'Review text/names' if row.get('asr_review_needed') else 'Listening review pending'
            alignment = 'word timestamps available' if recognized.get('alignment_available') else 'word alignment unavailable'
            cards.append(f'''<article><header><h3>{escape(name.split('-',1)[1].replace('-', ' '))}</h3><span>{flag}</span></header>
                <audio controls preload="none" src="{escape(name)}.wav"></audio>
                <p class="target">{escape(row['request']['text'])}</p><details><summary>Recognition and measurements</summary>
                <p><strong>Recognized:</strong> {escape(recognized.get('text','unavailable'))}</p>
                <dl><dt>Source speech slot</dt><dd>{number(row['source_end']-row['source_start'])} s</dd>
                <dt>Generated file</dt><dd>{number(synthesis.get('audio_seconds'))} s</dd>
                <dt>Detected speech span</dt><dd>{number(speech_span)} s</dd>
                <dt>ASR character difference</dt><dd>{number(cer*100 if cer is not None else None,1)}%</dd>
                <dt>Voice similarity to source</dt><dd>{number(voice.get('cosine_similarity'),3)}</dd>
                <dt>Own versus other voice margin</dt><dd>{number(voice.get('identity_margin'),3)}</dd>
                <dt>Generation time</dt><dd>{number(synthesis.get('generation_seconds'))} s</dd></dl><p>{alignment}</p>
                <p class="note">ASR and voice embeddings are diagnostic cues. Alternate scripts and proper names can inflate text differences. They do not rate naturalness.</p></details></article>''')
        sections.append(f'<section id="{escape(code)}" class="language"><h2>{escape(language)}</h2><div class="videos">'+''.join(videos)+'</div><div class="cards">'+''.join(cards)+'</div></section>')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Language evaluation review</title>
    <style>*{box-sizing:border-box}body{margin:0;background:#08101e;color:#ecf2ff;font:16px/1.5 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:32px 24px}h1{font-size:30px;margin:0 0 10px}h2{font-size:23px}h3{font-size:16px;margin:0 0 12px}.intro,.note{color:#aabbd2}.intro{max-width:850px}nav{display:flex;flex-wrap:wrap;gap:8px;position:sticky;top:0;background:#08101eea;backdrop-filter:blur(16px);padding:16px 0;z-index:2}button{font:inherit;cursor:pointer;border:1px solid #304866;color:#d9e7ff;border-radius:24px;padding:8px 16px;background:#122139}button[aria-pressed=true]{background:#c3f1fa;color:#092132;border-color:#c3f1fa}button:focus-visible,a:focus-visible{outline:3px solid #54d1f5;outline-offset:4px}.videos,.cards{display:grid;grid-template-columns:1fr 1fr;gap:20px}.videos{margin-bottom:24px}video{width:100%;border-radius:14px;background:#020408}a{color:#8cdcf3;display:inline-block;margin:8px 0}article{border:1px solid #29415d;background:linear-gradient(130deg,#182d44aa,#101c30cc);border-radius:18px;padding:20px}article header{display:flex;justify-content:space-between;gap:12px;align-items:baseline}article header span{font-size:12px;color:#b2c8df;white-space:nowrap}audio{width:100%}.target{font-size:18px;min-height:50px}summary{cursor:pointer;color:#90d9f0}dl{display:grid;grid-template-columns:1fr auto;font-size:14px;gap:6px 12px}dd{margin:0;color:#bde4ef}.note{font-size:13px}.banner{border-left:3px solid #61cee9;padding:12px 18px;background:#13263a;border-radius:0 12px 12px 0;margin:20px 0}.language[hidden]{display:none}@media(max-width:750px){main{padding:24px 16px}.videos,.cards{grid-template-columns:1fr}article header{display:block}.target{min-height:0}}</style>
    <main><h1>Language trials. Two voices.</h1><p class="intro">Individual speech and TBDub video trials using the same source and separate Seamus/Chris references. These are short diagnostic samples. The combined player and full translation pipeline remain staged.</p>
    <div class="banner">Compare speech timing, names, conversational delivery and mouth alignment. No language is promoted yet; native-language review is needed. Word alignment availability is shown per sample.</div>
    '''+references+'''<nav aria-label="Language samples">'''+''.join(navigation)+'</nav>'+''.join(sections)+'''
    <p class="note">Seamus samples expose duration differences and can extend beyond the original sentence slot. Chris timed samples use native duration control. IndicF5 requires an estimated flow duration; its estimates have a source-slot minimum for comparison coverage. Video preparation uses a common 25 fps source timeline; no video looping or audio stretching. DistillMOS is omitted because its English calibration cannot rank these languages.</p>
    </main><script>const buttons=[...document.querySelectorAll('[data-language]')];const sections=[...document.querySelectorAll('.language')];function select(code){document.querySelectorAll('video,audio').forEach(m=>m.pause());buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.language===code)));sections.forEach(s=>s.hidden=s.id!==code)}buttons.forEach(b=>b.addEventListener('click',()=>select(b.dataset.language)));select(buttons[0].dataset.language);document.addEventListener('play',e=>{if(e.target.matches('audio,video'))document.querySelectorAll('audio,video').forEach(m=>{if(m!==e.target)m.pause()})},true);</script></html>'''
    (root/'review.html').write_text(html)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    build(parser.parse_args().results)
