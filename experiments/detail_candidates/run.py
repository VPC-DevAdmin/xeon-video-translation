"""Dispatch complete candidates to explicitly assigned, serialized GPU workers.

Never starts/stops services, downloads weights, changes the default renderer,
or blends independently generated faces. Failed candidates stay failed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import queue
import subprocess
import time
import urllib.request
import urllib.error
import unicodedata

try:
    from .plan import load,validate,digest,path_inside,POLICY
except ImportError:
    from plan import load,validate,digest,path_inside,POLICY

TBDUB_SOURCE='19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3'
TBDUB_CHECKPOINT='4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6'
INDEX_SOURCE='d9e41aac89fd00b3d71497fddb287b7f24613712'
INDEX_REVISION='c39ce5ba981572cb187443877ff559dfb246ce63'
MOSS_REVISION='cdd3b911b1585e3f2dbc7775ef10f9926f58850a'


def request(url,payload=None,timeout=1200):
    req=urllib.request.Request(url,data=None if payload is None else json.dumps(payload,allow_nan=False).encode(),
                               headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
    except urllib.error.HTTPError as exc:
        # Internal model APIs return the failing stage in their JSON error body.
        # Keep a bounded diagnostic rather than losing it behind "HTTP 500".
        detail=exc.read(4096).decode('utf-8',errors='replace')
        raise RuntimeError(f'Worker HTTP {exc.code}: {detail}') from exc


def workers_valid(workers,kind):
    if not 1<=len(workers)<=8:raise ValueError('Choose 1–8 worker GPUs explicitly')
    if len({w['url'].rstrip('/') for w in workers})!=len(workers):raise ValueError('Duplicate worker endpoints')
    if len({w['gpu_uuid'] for w in workers})!=len(workers):raise ValueError('One worker per GPU UUID')
    for w in workers:
        engine=w.get('engine',kind)
        if kind=='voice' and engine not in ('index','moss'):raise ValueError('Assign a voice engine to each worker')
        if kind!='voice' and engine!=kind:raise ValueError('Worker engine differs from suite')
        if type(w.get('gpu_index'))!=int or not 0<=w['gpu_index']<=7 or w['gpu_index']==2:
            raise ValueError('GPU 2 is reserved; choose another physical GPU')
        if not w.get('gpu_uuid') or w.get('lease_confirmed') is not True:
            raise ValueError('Confirm an available GPU lease and expected UUID')
        ready=request(w['url'].rstrip('/')+'/ready',timeout=15)
        # Torch exposes the UUID without nvidia-smi's "GPU-" display prefix on
        # this Blackwell runtime. Compare the UUID itself; physical index and
        # reserved-GPU checks still use the canonical host inventory below.
        actual_uuid=ready.get('gpu_uuid')
        same_uuid=(isinstance(actual_uuid,str) and
                   actual_uuid.removeprefix('GPU-')==w['gpu_uuid'].removeprefix('GPU-'))
        if ready.get('status')!='ok' or ready.get('cpu_offload') is not False or not same_uuid:
            raise ValueError('Worker CUDA readiness/UUID differs from its assignment')
        if engine=='visual':
            if (ready.get('source_revision')!=TBDUB_SOURCE or ready.get('checkpoint_sha256')!=TBDUB_CHECKPOINT
                or ready.get('steps')!=2 or ready.get('variant')!='student'
                or ready.get('compositing_policy')!='head-union-exterior-cuda-v2'
                or not {'aligned-source-texture-v1','source-detail-ablation-v1'}<=set(ready.get('quality_capabilities',[]))):
                raise ValueError('Visual worker differs from frozen renderer contract')
        elif engine=='index':
            if (ready.get('source_revision')!=INDEX_SOURCE or ready.get('model_revision')!=INDEX_REVISION
                or ready.get('devices')!={n:'cuda' for n in ('gpt','semantic_model','semantic_codec','s2mel','campplus_model','bigvgan')}):
                raise ValueError('Unexpected Index worker release')
        elif ready.get('model_revision')!=MOSS_REVISION or ready.get('devices')!={'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}:
            raise ValueError('Unexpected MOSS release or non-CUDA models')


def inventory_valid(workers,inventory):
    if not isinstance(inventory,dict) or not 0<=time.time()-inventory.get('captured_unix',0)<=300:
        raise ValueError('Capture a fresh physical GPU inventory on the host')
    devices=inventory.get('gpus',{})
    if not devices.get('2'):raise ValueError('Inventory must identify the reserved physical GPU 2')
    for worker in workers:
        if worker.get('gpu_uuid')==devices['2'] or devices.get(str(worker.get('gpu_index')))!=worker.get('gpu_uuid'):
            raise ValueError('GPU UUID/index mismatch or reserved GPU 2 assignment')


def media_frames(path):
    report=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(path)],text=True))
    video=next(s for s in report['streams'] if s['codec_type']=='video')
    from fractions import Fraction
    if Fraction(video['avg_frame_rate'])!=25:raise ValueError('Candidate frame grid changed')
    return int(video['nb_read_frames'])


def mux(video,audio,first,frames,output):
    # Copy the rendered video stream; audio trimming follows its exact core.
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(video),'-i',str(audio),
        '-filter_complex',f'[1:a]atrim=start={first/25}:end={(first+frames)/25},asetpts=PTS-STARTPTS[a]',
        '-map','0:v:0','-map','[a]','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(output)],check=True)
    if media_frames(output)!=frames:raise ValueError('Review mux changed video timeline')


def execute(worker,case,variant,plan,out):
    started=time.perf_counter();kind=variant.get('engine',plan['kind']);url=worker['url'].rstrip('/')
    folder=out/case['id']/variant['id'];folder.mkdir(parents=True)
    output=folder/('render.mp4' if kind=='visual' else 'speech.wav')
    row={'case':case['id'],'variant':variant['id'],'worker':worker,'status':'failed'}
    try:
        # Recheck immediately before dispatch, and after inference too.
        for k,checksum in case['sha256'].items():
            if digest(case['payload'][k])!=checksum:raise ValueError('Input changed before dispatch')
        payload={**case['payload'],**variant.get('controls',{}),'output_path':str(output)}
        if kind=='visual':payload.update(learned_video_checks=True,encoded_video_checks=True,verify_pixels=True)
        result=request(url+('/lipsync' if kind=='visual' else '/synthesize'),payload)
        report=result.get('report',{})
        if result.get('status')!='ok' or result.get('output_path')!=str(output) or not output.is_file():
            raise ValueError('Worker did not publish the requested complete output')
        if report.get('cpu_offload') is not False:raise ValueError('Candidate used CPU model offload')
        if kind=='visual':
            frames=payload['output_end_frame']-payload.get('output_start_frame',0)
            if (report.get('checkpoint_sha256')!=TBDUB_CHECKPOINT or report.get('source_revision')!=TBDUB_SOURCE
                or report.get('frames')!=frames or media_frames(output)!=frames or report.get('seed')!=payload.get('seed',42)):
                raise ValueError('Visual output changed model, seed or timeline')
            strength=payload.get('source_detail_strength',0)
            if strength and (report.get('source_detail',{}).get('strength')!=strength
                or any(r['protected_pixels_changed'] for r in report['source_detail']['rows'])):
                raise ValueError('Detail candidate changed protected mouth pixels')
            encoded=report.get('encoded_diagnostics') or {}
            if encoded.get('video_sha256')!=digest(output):raise ValueError('Decoded review has the wrong video hash')
            playable=folder/'review.mp4'
            mux(output,Path(payload['audio_path']),payload.get('output_start_frame',0),frames,playable)
            row['fixed_audio_sha256']=case['sha256']['audio_path']
        else:
            expected=INDEX_REVISION if kind=='index' else MOSS_REVISION
            if report.get('model_revision')!=expected or report.get('sha256')!=digest(output):
                raise ValueError('Speech model or output checksum differs')
            if report.get('text')!=payload['text'] or report.get('language')!=payload['language']:
                raise ValueError('Speech candidate changed expected text/language')
            playable=output
            row['content_recognition_match']=None
            if plan.get('speech_qc_url'):
                qc=request(plan['speech_qc_url'].rstrip('/')+'/recognize',{'audio_path':str(output),'language':payload['language']})
                if (qc.get('audio_sha256')!=digest(output) or qc.get('cpu_offload') is not False
                    or qc.get('policy')!='qwen3-speech-qc-v1'
                    or qc.get('asr_revision')!='7278e1e70fe206f11671096ffdd38061171dd6e5'
                    or qc.get('align_revision')!='c7cbfc2048c462b0d63a45797104fc9db3ad62b7'
                    or qc.get('devices')!={'asr':'cuda','aligner':'cuda','log_mel':'cuda','resampler':'cuda'}):
                    raise ValueError('Speech recognition belongs to different audio or devices')
                row['speech_qc']=qc
                normalize=lambda s:''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
                row['content_recognition_match']=normalize(qc['text'])==normalize(payload['text'])
        for k,checksum in case['sha256'].items():
            if digest(case['payload'][k])!=checksum:raise ValueError('Input changed during inference')
        row.update(status='complete',output_path=str(output),output_sha256=digest(output),
            playable_path=str(playable),playable_sha256=digest(playable),report=report)
    except Exception as exc:row['error']=f'{type(exc).__name__}: {exc}'
    row['wall_seconds']=time.perf_counter()-started
    (folder/'result.json').write_text(json.dumps(row,indent=2,allow_nan=False))
    return row


def run(plan,workers,*,inventory,output=None):
    validate(plan);inventory_valid(workers,inventory);workers_valid(workers,plan['kind'])
    out=path_inside(output or plan['output_dir'],plan['jobs_root'],False)
    if out.exists():raise ValueError('Use a fresh suite output directory; no accepted assets are overwritten')
    pending={k:queue.Queue() for k in {v.get('engine',plan['kind']) for v in plan['variants']}}
    if set(pending)!={w.get('engine',plan['kind']) for w in workers}:
        raise ValueError('Assign workers for exactly the candidate engines')
    out.mkdir(parents=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False))
    (out/'gpu-inventory.json').write_text(json.dumps(inventory,indent=2,allow_nan=False))
    for case in plan['cases']:
        for variant in plan['variants']:pending[variant.get('engine',plan['kind'])].put((case,variant))
    def consume(worker):
        rows=[]
        tasks=pending[worker.get('engine',plan['kind'])]
        while True:
            try:case,variant=tasks.get_nowait()
            except queue.Empty:return rows
            rows.append(execute(worker,case,variant,plan,out))
    rows=[]
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        for future in as_completed([pool.submit(consume,w) for w in workers]):rows.extend(future.result())
    result={'policy':POLICY,'kind':plan['kind'],'plan_sha256':digest(out/'plan.json'),'rows':rows,
            'production_defaults_changed':False,'quality_floor_passed':None,
            'selection':'Blinded human review required; no automatic quality certification'}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    try:from .review import render
    except ImportError:from review import render
    render(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path);parser.add_argument('--workers',type=Path)
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args();plan=load(args.plan)
    if args.validate_only:
        print(json.dumps({'status':'validated','cases':len(plan['cases']),'variants':len(plan['variants']),
            'network_requests':0,'generation_started':False}));return
    if args.workers is None or args.inventory is None:parser.error('--workers and --inventory are required for GPU execution')
    result=run(plan,json.loads(args.workers.read_text()),inventory=json.loads(args.inventory.read_text()))
    print(json.dumps({'completed':sum(r['status']=='complete' for r in result['rows']),
                      'failed':sum(r['status']!='complete' for r in result['rows'])}))
    if any(r['status']!='complete' for r in result['rows']):raise SystemExit(1)


if __name__=='__main__':main()
