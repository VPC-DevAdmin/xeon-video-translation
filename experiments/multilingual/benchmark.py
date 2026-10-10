"""Benchmark all exported language samples without changing production media.

Reuse the pinned video_benchmark adapter and weights. Comparisons use identical
source-frame windows; full-clip measurements also retain duration overhangs.
"""
from __future__ import annotations
import argparse
import csv
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ADAPTER = Path(__file__).resolve().parents[1] / 'video_benchmark'
sys.path.insert(0, str(ADAPTER))
from metrics import NAMES, POLICY, THEVAL_REVISION, FACEX_REVISION, digest
from run import Evaluator, evaluate_video, load_decoder, probe, require_revision, write_json

BASELINE_SHA = '2521f18f9cc8e821ed518042a8e67c2e891cc555fa78bed275eb42b83b2b2c06'
SOURCE_SHA = 'daa5c97b5b3ed5756ac9d6823469c5abe02ce3cbe1455586cd95ba230c20641f'
AUDIO_SHA = 'ae0194168fcea44fd2bd86ee54db9c4ab1c4eab1ea14e9d4c0ba3d36db62c18d'
LANGUAGES = {'es':'Spanish','fr':'French','de':'German','pt':'Portuguese',
             'ja':'Japanese','zh':'Mandarin','hi':'Hindi','ko':'Korean',
             'gu':'Gujarati','ta':'Tamil','pa':'Punjabi (Gurmukhi)'}
ANCHOR_SHA = '76910fac5bb839909276b48c00e6a0812a3cf87f56e6b280b58cfcd0758ceb30'
MATCHED = {'S0': (94, 216), 'S1': (992, 1180)}
LIMITS = [
    'Raw scores are not realism percentages or a calibrated acceptance gate.',
    'Baseline is the accepted V8 Spanish export. New texts and phonemes differ; compare image quality, not translation accuracy.',
    'Matched windows: Seamus source frames 94–215 (3.76–8.64s); Chris 992–1179 (39.68–47.20s). Every language uses identical crops and source frames.',
    'Full-clip scores include lead/tail and natural-duration overhang. Seamus speech is not duration fitted; this is not a full-video timing test.',
    'Motion and amplitude/mouth differences depend on language. More movement is not necessarily better.',
    'SyncNet values are imported from checksum-verified encoded-media reports; thresholds remain uncalibrated.',
    'Landmarks use the existing CPU MediaPipe offline reference adapter; neural quality, pose, detection, VAD and video decode use CUDA.',
    'Native listening, meaning, pronunciation, identity and full-length continuity remain review gates. No language is promoted by this benchmark.',
]


def plan(reports, anchor_reports=None, languages=None):
    languages = set(languages) if languages is not None else {r['language'] for r in reports}
    if not languages or not languages <= LANGUAGES.keys():
        raise ValueError('Unknown or empty language sample set')
    expected = {f'{lang}-{case}' for lang in languages
                for case in ('seamus-context-natural','chris-technical-timed')}
    if len(reports) != len(expected) or {r['case'] for r in reports} != expected:
        raise ValueError('Require exactly two distinct exported samples per selected language')
    # Duration-dependent tracker smoothing can change exported ROIs slightly.
    # Use the Spanish sample's audited crop as a common measurement crop on
    # every language and the original/baseline frames, preserving paired IQA.
    anchors = anchor_reports if anchor_reports is not None else reports
    crops = {}
    for r in anchors:
        if r['language'] != 'es': continue
        speaker=r['speaker']; start,end=MATCHED[speaker]
        if speaker in crops or r['source_start_frame'] != start:
            raise ValueError('Invalid or duplicated Spanish crop anchor')
        crop=r['render']['report']['frame_rois'][:end-start]
        if len(crop) != end-start:
            raise ValueError('Incomplete Spanish crop anchor')
        for x,y,size in crop:
            if any(type(v) is not int for v in (x,y,size)) or min(x,y)<0 or size<50 or x+size>1920 or y+size>1080:
                raise ValueError('Invalid Spanish crop anchor')
        crops[speaker]=crop
    if set(crops) != {'S0','S1'}:
        raise ValueError('Both verified Spanish crop anchors are required')
    result = {}
    for row in reports:
        case, speaker, frames = row['case'], row['speaker'], row['frames']
        if row['language'] != case.split('-')[0] or speaker != ('S0' if '-seamus-' in case else 'S1'):
            raise ValueError('Speaker or language does not match sample identity')
        start, end = MATCHED[speaker]
        audit = row['render']['report']
        rois = audit['frame_rois']
        count = end-start
        if row['source_start_frame'] != start or frames < count or len(rois) != frames:
            raise ValueError('Sample and matched source frame grid differ')
        if audit['frames'] != frames or audit['output_start_frame'] != 0 or audit['output_end_frame'] != frames:
            raise ValueError('Renderer output frame grid differs')
        for roi in rois:
            if len(roi) != 3 or any(type(v) is not int for v in roi):
                raise ValueError('Invalid crop metadata')
            x,y,size = roi
            if min(x,y)<0 or size<50 or x+size>1920 or y+size>1080:
                raise ValueError('Crop exceeds source scene')
        windows = [{'id':'matched','start_frame':0,'end_frame':count,'rois':crops[speaker]}]
        if frames > count:
            windows.append({'id':'overhang','start_frame':count,'end_frame':frames,'rois':rois[count:]})
        result[case] = windows
    refs = [{'id':s,'start_frame':MATCHED[s][0],'end_frame':MATCHED[s][1],
             'rois':crops[s]} for s in ('S0','S1')]
    return result, refs


def verified(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Checksum mismatch: {path}')
    return sha


def isolated_commands(args, reports):
    names=(['source','baseline'] if args.references else [])
    names += [r['case'] for r in reports if r['language'] in args.languages.split(',')]
    commands=[]
    for name in names:
        command=[sys.executable,str(Path(__file__).resolve()),'--media',str(args.media),
            '--output',str(args.output),'--cache',str(args.cache),'--languages',args.languages,
            '--worker',args.worker,'--baseline',str(args.baseline),'--source-audio',str(args.source_audio),
            '--dataset',name]
        if args.references: command.append('--references')
        if args.anchor_report: command += ['--anchor-report',str(args.anchor_report)]
        commands.append(command)
    return commands


def finalize(output, media, anchor_reports=None):
    reports = json.loads((media/'video/reports.json').read_text())
    manifest=json.loads((media/'manifest.json').read_text())
    windows, _ = plan(reports,anchor_reports,manifest['languages'])
    source = json.loads((output/'source.json').read_text())
    baseline = json.loads((output/'baseline.json').read_text())
    for ref in (source,baseline):
        if ref['status'] != 'complete' or len(ref['rows']) != 2:
            raise ValueError('Reference benchmark incomplete')
    datasets = {'source':source,'baseline':baseline}
    comparisons = []
    for row in reports:
        case = row['case']
        data = json.loads((output/(case+'.json')).read_text())
        if data['status'] != 'complete' or data['assessed_timeline_frames'] != row['frames']:
            raise ValueError('Candidate benchmark incomplete')
        if data['identity']['video_sha256'] != row['output_sha256']:
            raise ValueError('Benchmark does not belong to exported candidate')
        if data['identity']['reports_sha256'] != digest(media/'video/reports.json'):
            raise ValueError('Benchmark report provenance changed')
        for reference in (source,baseline):
            if data['identity']['model_sha256'] != reference['identity']['model_sha256']:
                raise ValueError('Benchmark weights differ between devices')
            if data['identity']['adapter_sha256'] != reference['identity']['adapter_sha256']:
                raise ValueError('Benchmark code differs between devices')
        if len(data['rows']) != len(windows[case]) or data['rows'][0]['frames'] != windows[case][0]['end_frame']:
            raise ValueError('Matched benchmark windows differ')
        datasets[case] = data
        ref = next(r for r in baseline['rows'] if r['id'] == row['speaker'])
        matched = data['rows'][0]
        diffs = {}
        for metric in NAMES:
            a,b = ref['metrics'][metric],matched['metrics'][metric]
            paired = a['value'] is not None and b['value'] is not None and a['coverage']==1 and b['coverage']==1
            diffs[metric] = {'baseline':a['value'],'candidate':b['value'],
                'difference':b['value']-a['value'] if paired else None,
                'fully_assessed_pair':paired,'baseline_coverage':a['coverage'],'candidate_coverage':b['coverage']}
        encoded = row['render']['report']['encoded_diagnostics']
        comparisons.append({'case':case,'language':row['language'],'speaker':row['speaker'],
            'matched_frames':matched['frames'],'full_frames':row['frames'],'metrics':diffs,
            'syncnet':encoded['learned_diagnostics']['sync'],
            'appearance':encoded.get('appearance_diagnostics'),
            'temporal':encoded.get('temporal_diagnostics'),
            'renderer_seconds':row['render']['report']['wall_seconds']})
    result = {'policy':POLICY,'datasets':datasets,'comparisons':comparisons,'limitations':LIMITS,
              'overall_score':None,'perceptual_quality_certified':False,'languages_promoted':[],
              'complete_samples':len(reports),'matched_frame_grid_verified':True}
    write_json(output/'benchmark.json',result)
    with (output/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['dataset','window','metric','value','coverage','assessed_frames','eligible_frames','p05','minimum'])
        for name,data in datasets.items():
            for window in data['rows']:
                for metric,m in window['metrics'].items():
                    writer.writerow([name,window['id'],metric,m['value'],m['coverage'],m['assessed_frames'],m['eligible_frames'],m.get('p05'),m.get('minimum')])
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['case','scope',*NAMES,'syncnet_offset_ms','syncnet_confidence'])
        for c in comparisons:
            for scope in ('matched','full'):
                values = ([c['metrics'][k]['candidate'] for k in NAMES] if scope=='matched'
                          else [datasets[c['case']]['aggregate'][k]['value'] for k in NAMES])
                writer.writerow([c['case'],scope,*values,c['syncnet'].get('offset_seconds',0)*1000,c['syncnet']['confidence']])
    def fmt(n): return 'Unassessed' if n is None else f'{n:.3f}'
    rows=[]
    for c in comparisons:
        cells=[]
        for k in ('mouth_quality','face_quality'):
            m=c['metrics'][k]
            delta=fmt(m['difference'])
            cells.append(f"<td>{fmt(m['candidate'])}<small>V8 {fmt(m['baseline'])} · Δ {delta} · coverage {m['candidate_coverage']:.0%}</small></td>")
        sync=c['syncnet']
        rows.append(f"<tr><th>{LANGUAGES[c['language']]} · {'Seamus' if c['speaker']=='S0' else 'Chris'}</th>{''.join(cells)}<td>{sync.get('offset_seconds',0)*1000:.0f} ms<small>confidence {sync['confidence']:.2f}; provisional</small></td><td><a href='../results/video/{html.escape(c['case'])}.mp4'>Watch clip</a></td></tr>")
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Language video benchmark</title><style>body{background:#101925;color:#eef4fb;font:16px/1.5 system-ui;margin:0}main{max-width:1200px;margin:auto;padding:32px}table{width:100%;border-collapse:collapse;background:#172638}td,th{padding:12px;text-align:left;border-bottom:1px solid #344759}small{display:block;color:#b7c9da}a{color:#8ecfff}.scroll{overflow:auto}li{margin:8px 0}</style><main><h1>Language video benchmark</h1><p>COMPLETE_SAMPLE_COUNT complete clips · matched source frames and active-face crops · accepted Spanish V8 comparison</p><p>Higher mouth and face scores indicate predicted image quality. Values are raw model scales, not percentages. A small delta does not establish a visible improvement.</p><div class="scroll"><table><tr><th>Sample</th><th>Mouth quality ↑</th><th>Face quality ↑</th><th>SyncNet offset</th><th>Review</th></tr>'''+''.join(rows)+'''</table></div><h2>Limits and remaining checks</h2><ul>'''+''.join('<li>'+html.escape(s)+'</li>' for s in LIMITS)+'''</ul><p><a href="benchmark.json">All eight metrics and provenance</a> · <a href="summary.csv">Matched and full-clip summary CSV</a> · <a href="metrics.csv">Coverage and per-window CSV</a> · <a href="../results/review.html">Audio and video review</a></p></main></html>'''
    (output/'review.html').write_text(page.replace('COMPLETE_SAMPLE_COUNT',str(len(reports))))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--media',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('/cache'))
    p.add_argument('--languages',default=','.join(LANGUAGES))
    p.add_argument('--references',action='store_true')
    p.add_argument('--isolated',action='store_true',help='Use a fresh CUDA decoder process per dataset')
    p.add_argument('--dataset',help=argparse.SUPPRESS)
    p.add_argument('--anchor-report',type=Path,help='Verified original Spanish crop reports for incremental language batches')
    p.add_argument('--finalize',action='store_true')
    p.add_argument('--worker',default='7')
    p.add_argument('--baseline',type=Path,default=Path('/jobs/quality-enhancements-oct9/visual-v8-aligned-handoff/final.mp4'))
    p.add_argument('--source-audio',type=Path,default=Path('/jobs/570c7924398c41a8bb026821e50e7848/input.mp4'))
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    anchors=None
    if args.anchor_report:
        verified(args.anchor_report,ANCHOR_SHA)
        anchors=json.loads(args.anchor_report.read_text())
    if args.finalize:
        finalize(args.output,args.media,anchors); return
    languages=set(args.languages.split(','))
    if not languages or not languages <= LANGUAGES.keys(): p.error('Unknown language')
    reports=json.loads((args.media/'video/reports.json').read_text())
    manifest=json.loads((args.media/'manifest.json').read_text())
    windows,refs=plan(reports,anchors,manifest['languages'])
    if args.isolated:
        if args.dataset: p.error('Cannot combine --isolated and --dataset')
        for command in isolated_commands(args,reports):
            subprocess.run(command,check=True)
        return
    source=args.media/'video/source-25fps.mp4'
    verified(source,SOURCE_SHA); verified(args.baseline,BASELINE_SHA); verified(args.source_audio,AUDIO_SHA)
    # V8 has one terminal padding frame; comparisons only cover shared frames.
    for ref in (source,args.baseline):
        frames,width,height=probe(ref)
        if (width,height)!=(1920,1080) or frames < max(end for _,end in MATCHED.values()):
            raise ValueError('Reference does not cover the matched source frame grid')
    for row in reports:
        case=row['case']; video=args.media/'video'/(case+'.mp4')
        verified(video,row['output_sha256'])
        if row['source_sha256'] != AUDIO_SHA:
            raise ValueError('Renderer used a different original source')
        verified(args.media/(case+'.wav'),row['speech_sha256'])
        if probe(video) != (row['frames'],1920,1080): raise ValueError('Candidate frame grid differs')
    os.environ.update(TORCH_HOME=str(args.cache/'torch'),HF_HOME=str(args.cache/'huggingface'),
        XDG_CACHE_HOME=str(args.cache/'xdg'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_XET='1')
    require_revision(Path('/opt/THEval'),THEVAL_REVISION)
    require_revision(Path('/opt/facexformer'),FACEX_REVISION)
    # Concurrent GPU workers share a manifest. Serialize initialization, not
    # scoring, to avoid racing the adapter's atomic manifest temporary file.
    import fcntl
    with (args.cache/'multilingual-initialization.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluator=Evaluator(args.cache)
    decoder=load_decoder(Path('/app/app/decoder.py'))
    identity={'policy':POLICY,'model_sha256':evaluator.assets,'reports_sha256':digest(args.media/'video/reports.json'),
        'anchor_reports_sha256':digest(args.anchor_report) if args.anchor_report else None,
        'adapter_sha256':{p.name:digest(p) for p in ADAPTER.glob('*.py')},
        'runner_sha256':digest(Path(__file__)),'decoder_sha256':digest(Path('/app/app/decoder.py')),
        'gpu':str(evaluator.torch.cuda.get_device_properties(0)), 'physical_gpu':args.worker,
        'cuda_runtime':evaluator.torch.version.cuda,'torch_version':evaluator.torch.__version__,
        'fps':25,'crop_size':512,'limitations':LIMITS}
    write_json(args.output/('initialized-'+args.worker+'.json'),identity)
    specs=[]
    if args.references: specs=[('source',source,args.source_audio,refs),('baseline',args.baseline,args.baseline,refs)]
    specs += [(r['case'],args.media/'video'/(r['case']+'.mp4'),args.media/'video'/(r['case']+'.mp4'),windows[r['case']])
              for r in reports if r['language'] in languages]
    if args.dataset:
        specs=[s for s in specs if s[0]==args.dataset]
        if not specs: p.error('Dataset is not selected by this worker')
    began=time.perf_counter()
    for name,path,audio,selected in specs:
        out=args.output/(name+'.json')
        own={**identity,'video_sha256':digest(path),'audio_input_sha256':digest(audio),'windows':selected}
        if out.exists():
            previous=json.loads(out.read_text())
            if previous['status']=='complete' and previous['identity']==own:
                print('Verified resume',name,flush=True); continue
        print('Evaluating',name,flush=True)
        evaluate_video(evaluator,decoder,path,audio,selected,out,own)
    suffix='-'+args.dataset if args.dataset else ''
    write_json(args.output/('completed-'+args.worker+suffix+'.json'),{'seconds':time.perf_counter()-began,'datasets':[s[0] for s in specs]})


if __name__=='__main__': main()
