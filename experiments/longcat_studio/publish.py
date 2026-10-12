"""Host-side publication after the named experiment's render exits successfully."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control',type=Path,required=True);p.add_argument('--qc-assets',type=Path,required=True)
    p.add_argument('--render-container',required=True);p.add_argument('--job',default='longcat-lightboard-oct12')
    p.add_argument('--image',default='polyglot-quality/longcat-studio:oct12')
    p.add_argument('--qc-gpu',default='0');p.add_argument('--publish-gpu',default='7');args=p.parse_args()
    if not args.render_container.startswith('polyglot-longcat-'):raise ValueError('Only the LongCat experiment may be awaited')
    if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.job):raise ValueError('Invalid job directory name')
    root=Path('/jobs')/args.job;stages=[];started=time.perf_counter()
    result=subprocess.check_output(['docker','wait',args.render_container],text=True).strip()
    if result!='0':raise RuntimeError('LongCat render failed: '+result)
    def run(stage,command,gpu=None,qc=False):
        print(json.dumps(dict(stage=stage,status='starting')),flush=True);begin=time.perf_counter()
        cmd=['docker','run','--rm','--name','polyglot-longcat-'+stage+'-oct12']
        if gpu is None:cmd+=['--runtime=runc']
        else:cmd+=['--runtime=nvidia','-e','NVIDIA_VISIBLE_DEVICES='+gpu,
                   '-e','NVIDIA_DRIVER_CAPABILITIES=compute,utility,video']
        cmd+=['-e','PYTHONPATH=/evaluation','-v','xeon-video-translation_jobs:/jobs',
              '-v',str(args.control)+':/evaluation:ro']
        if qc:cmd+=['-v',str(args.qc_assets)+':/qc-assets:ro']
        subprocess.run(cmd+[args.image]+command,check=True)
        stages.append(dict(stage=stage,seconds=time.perf_counter()-begin,gpu=gpu))
        print(json.dumps(dict(stage=stage,status='complete',seconds=stages[-1]['seconds'])),flush=True)
    run('native-mux',['ffmpeg','-nostdin','-v','error','-y','-i',str(root/'longcat-720p.silent.mp4'),
        '-i',str(root/'conversation-master.wav'),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',
        '-b:a','320k','-ar','48000','-movflags','+faststart',str(root/'longcat-720p.mp4')])
    def qc(video,output,timeline=None):
        cmd=['python','/evaluation/qc.py','--video',str(root/video),'--results',str(root),
            '--assets','/qc-assets','--helper','/evaluation/learned_diagnostics.py','--output',str(root/output)]
        if timeline:cmd+=['--timeline',str(root/timeline)]
        return cmd
    run('original-sync',qc('longcat-720p.mp4','original-timing-video-qc.json'),args.qc_gpu,True)
    run('alignment',['python','/evaluation/alignment.py','--qc',str(root/'original-timing-video-qc.json'),
        '--timeline',str(root/'audio-timeline.json'),'--audio',str(root/'conversation-master.wav'),
        '--cues','/evaluation/graphics/cues.json','--output',str(root/'aligned')],args.publish_gpu)
    run('lightboard',['python','/evaluation/composite.py','--video',str(root/'longcat-720p.silent.mp4'),
        '--audio',str(root/'aligned/aligned-master.wav'),'--graphics','/evaluation/graphics',
        '--cues',str(root/'aligned/cues.json'),'--output',str(root/'seamus-chris-agents-lightboard.mp4')],args.publish_gpu)
    run('final-sync',qc('seamus-chris-agents-lightboard.mp4','final-video-qc.json','aligned/audio-timeline.json'),args.qc_gpu,True)
    report=dict(policy='longcat-trial-publication-v1',stages=stages,elapsed_seconds=time.perf_counter()-started,
        render_container=args.render_container,qualified_runtime_image=args.image,
        human_review_required=True)
    (args.control/'publication.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(status='publication complete',output=str(root/'seamus-chris-agents-lightboard.mp4'))),flush=True)


if __name__=='__main__':main()
