"""Full visual comparison using the accepted speech without regenerating it."""
import argparse
import json
from pathlib import Path
import shutil
import time
from app.config import settings
from app.pipeline import streaming,watermark
from app.pipeline.delivery_review import review


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='visual-v1')
    parser.add_argument('--crop-mode',choices=['fixed','tracked'],default='tracked')
    parser.add_argument('--stabilize-matte',action='store_true')
    parser.add_argument('--motion-continuity',action='store_true')
    parser.add_argument('--encoded-video-checks',action='store_true')
    parser.add_argument('--final-video-checks',action='store_true')
    parser.add_argument('--retake-trials',type=int,choices=range(4),default=1)
    parser.add_argument('--freeze-seeds-from',type=Path)
    args=parser.parse_args();source=Path('/jobs/570c7924398c41a8bb026821e50e7848')
    out=Path('/jobs/quality-enhancements-oct9')/args.name;out.mkdir(parents=True,exist_ok=True)
    settings.tbdub_service_urls=','.join('http://polyglot-quality-oct9-'+s+':8000' for s in ['render','render3','render4'])
    settings.tbdub_max_parallel_windows=3
    settings.tbdub_render_revision+='-quality-color-v2-head-exterior-v2'
    from app.pipeline._lipsync.tbdub_client import wait_for_workers
    wait_for_workers(90)
    for filename in ['input.mp4','audio.wav','voice_reference.wav','transcript.json','translation.json']:
        shutil.copyfile(source/filename,out/filename)
    translation=json.loads((out/'translation.json').read_text());transcript=json.loads((out/'transcript.json').read_text())
    def speech(span,*unused,**kwargs):
        target=out/'stream-pieces'/f'span-{span.index:03d}.wav'
        shutil.copyfile(source/'stream-pieces'/target.name,target)
        timing=f'span-{span.index:03d}-raw.timing.json'
        shutil.copyfile(source/'stream-pieces'/timing,target.parent/timing)
        return target
    streaming.synthesize_span=speech
    began=time.perf_counter()
    quality_overrides={'seed':42,'verify_pixels':True}
    if args.freeze_seeds_from:
        from app.pipeline.speech_candidates import sha256
        baseline=json.loads(args.freeze_seeds_from.read_text())
        if sha256(args.freeze_seeds_from.parent/'input.mp4')!=sha256(out/'input.mp4'):
            raise RuntimeError('Frozen seed plan source differs')
        plan={}
        for row in baseline['windows']:
            audit=row['audit'];left=round(row['start']*25)-audit['output_start_frame']
            key=f"{audit['face_identity']}:{left}"
            if key in plan and plan[key]!=audit['seed']:raise RuntimeError('Ambiguous frozen seed plan')
            plan[key]=audit['seed']
        quality_overrides['frozen_window_seeds']=plan
        (out/'frozen-seed-plan.json').write_text(json.dumps(plan,indent=2))
    job=streaming.StreamJob(out,out/'input.mp4',translation,transcript,backend='tbdub',steps=None,tts_backend='moss',
        options={'translation_profile':'quality','pronunciations':{'VectorPath':'Vector Path'},
            'quality_enhancements':{'color_mode':'stable_skin','crop_mode':args.crop_mode,'boundary_planning':True,
                'stabilize_matte':args.stabilize_matte,'motion_continuity':args.motion_continuity,
                'encoded_video_checks':args.encoded_video_checks,'final_video_checks':args.final_video_checks,
                'retake_trials':args.retake_trials}},
        quality_overrides=quality_overrides,
        emit=lambda kind,data:print(kind,json.dumps({k:v for k,v in data.items() if k in ['span','index','workers','wall_seconds','ready_seconds']}),flush=True))
    result=job.run(out/'voice_reference.wav',out/'audio.wav')
    watermark.mux_and_watermark(out/'lipsynced.mp4',out/'translated_audio.wav',out/'final.mp4')
    delivery=review(out,out/'final.mp4')
    summary={'name':args.name,'seconds':time.perf_counter()-began,'scope':'fixed accepted speech; new crop/color/window-plan render',
        'streaming':{k:v for k,v in result.items() if k!='quality_report'},'delivery':{k:v for k,v in delivery.items() if k!='lines'}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',summary['seconds'],flush=True)


if __name__=='__main__':main()
