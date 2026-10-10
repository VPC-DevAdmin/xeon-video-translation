"""Pinned LTX-2.3 Dub-It joint AV trial. Provider access must be obtained first.

This is deliberately separate from fixed-waveform lip sync comparisons. Upstream
media I/O remains a research dependency; promotion requires a CUDA I/O port.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

try:from .plan import digest,path_inside
except ImportError:from plan import digest,path_inside

SOURCE_REVISION='9ec55f9f22798a3198d9c923856824821bc3317e'
DUBIT_REVISION='1456334c3d69924de5083e553733b108ed1147f2'


def command(config):
    mode=config.get('mode','joint-av')
    if mode not in ('joint-av','fixed-audio'):raise ValueError('Unknown LTX trial mode')
    required=('checkpoint','gemma_root','spatial_upsampler','dubit_lora')
    if config.get('model_family')!='LTX-2.3' or config.get('dubit_revision')!=DUBIT_REVISION:
        raise ValueError('Use the validated LTX-2.3 Dub-It family and pinned adapter')
    if config.get('single_speaker_confirmed') is not True:raise ValueError('Dub-It beta requires one visible speaker')
    if config.get('gpu_index')==2 or type(config.get('gpu_index'))!=int or not 0<=config['gpu_index']<=7:
        raise ValueError('GPU 2 remains reserved')
    if not config.get('gpu_uuid') or config.get('lease_confirmed') is not True:raise ValueError('Explicit GPU lease/UUID required')
    frames=config['frames']
    if type(frames)!=int or not 9<=frames<=449 or frames%8!=1:
        raise ValueError('Use a real 8k+1-frame source; upstream would otherwise silently drop frames')
    for key in ('width','height'):
        if type(config[key])!=int or config[key]<512 or config[key]%64:raise ValueError('LTX dimensions must be multiples of 64, at least 512')
    if not config.get('dialogue','').strip() or config.get('language') not in ('English','Spanish'):
        raise ValueError('Provide exact target dialogue and a validated language')
    if len(config['dialogue'])>1500 or any(c in config['dialogue'] for c in '\n\r"'):
        raise ValueError('Provide bounded dialogue without prompt delimiters')
    if type(config.get('seed',42))!=int or not 0<=config.get('seed',42)<2**31:raise ValueError('Invalid seed')
    models=config['models']
    for key in required:
        if not Path(models[key]).is_absolute():raise ValueError('Use absolute local model paths')
    source=path_inside(config['source_video'],config['jobs_root'],False)
    output=path_inside(config['output_video'],config['jobs_root'],False)
    if source==output or output.suffix!='.mp4':raise ValueError('Use a separate MP4 output')
    prompt=f'A person is speaking {config["language"]}, saying: "{config["dialogue"]}"'
    argv=[sys.executable,'-m','ltx_pipelines.dubit','--distilled-checkpoint-path',models['checkpoint'],
        '--gemma-root',models['gemma_root'],'--spatial-upsampler-path',models['spatial_upsampler'],
        '--lora',models['dubit_lora'],'1.0','--reference-video',str(source),'--reference-strength','1.0',
        '--height',str(config['height']),'--width',str(config['width']),'--seed',str(config.get('seed',42)),
        '--prompt',prompt,'--offload','none','--output-path',str(output)]
    if mode=='fixed-audio':
        audio=path_inside(config['target_audio'],config['jobs_root'],False)
        checksum=config.get('target_audio_sha256','')
        if (audio in (source,output) or not isinstance(checksum,str)
            or len(checksum)!=64 or any(c not in '0123456789abcdef' for c in checksum)):
            raise ValueError('Seal separate accepted target audio with SHA256')
        try:from .ltx_fixed_audio import output_window
        except ImportError:from ltx_fixed_audio import output_window
        start,count=output_window(frames,config.get('output_start_frame',0),config.get('output_frames'),
                                  config.get('conditioning_offset_frames',0))
        if (start or count!=frames) and not config.get('conditioning_audio'):
            raise ValueError('Cropped trials require separate full-context conditioning audio')
        reference=config.get('audio_reference_mode','target')
        if reference not in ('source','target'):raise ValueError('Unknown audio reference mode')
        argv=[sys.executable,str(Path(__file__).with_name('ltx_fixed_audio.py')),*argv[3:],
              '--target-audio',str(audio),'--audio-reference-mode',reference,
              '--output-start-frame',str(start),'--output-frames',str(count),
              '--conditioning-offset-frames',str(config.get('conditioning_offset_frames',0))]
        if config.get('conditioning_audio') is not None:
            conditioning=path_inside(config['conditioning_audio'],config['jobs_root'],False)
            seal=config.get('conditioning_audio_sha256','')
            if (conditioning in (source,output) or not isinstance(seal,str) or len(seal)!=64
                or any(c not in '0123456789abcdef' for c in seal)):
                raise ValueError('Seal separate conditioning audio with SHA256')
            argv.extend(['--conditioning-audio',str(conditioning)])
    return argv


def visible_gpu_index(config,inventory,visible):
    """Verify physical ownership on the host, then resolve container remapping."""
    if (not isinstance(inventory,dict)
        or type(inventory.get('captured_unix')) not in (int,float)
        or not 0<=time.time()-inventory['captured_unix']<=300):
        raise ValueError('Capture a fresh physical GPU inventory on the host')
    devices=inventory.get('gpus',{})
    if (not isinstance(devices,dict) or set(devices)!=set(map(str,range(8)))
        or any(not isinstance(u,str) or not u for u in devices.values())
        or len(set(devices.values()))!=8):
        raise ValueError('Host inventory must identify all eight physical GPUs')
    if (type(config.get('gpu_index'))!=int or config['gpu_index']==2
        or config.get('gpu_uuid')==devices['2']
        or devices.get(str(config['gpu_index']))!=config.get('gpu_uuid')):
        raise ValueError('Physical GPU UUID/index mismatch or reserved GPU 2 assignment')
    matches=[i for i,u in visible.items() if u==config['gpu_uuid']]
    if len(matches)!=1:
        raise ValueError('Assigned GPU UUID is not uniquely visible in the trial runtime')
    return matches[0]


def run(config,source_root,*,inventory):
    argv=command(config);source_root=Path(source_root).resolve()
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source_root,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain'],cwd=source_root,text=True).strip()
    if actual!=SOURCE_REVISION or dirty:raise ValueError('Use an untouched, pinned LTX source checkout')
    manifest=config.get('model_files',{})
    if not manifest:raise ValueError('Seal all model files with SHA256 before trial')
    expected=set()
    for path in config['models'].values():
        p=Path(path).resolve()
        if p.is_dir():expected.update(str(f.resolve()) for f in p.rglob('*') if f.is_file() and '.cache' not in f.parts)
        else:expected.add(str(p))
    if expected!=set(manifest):raise ValueError('Every local model file must be sealed')
    for path,checksum in manifest.items():
        if digest(path)!=checksum:raise ValueError('LTX asset checksum mismatch')
    if digest(config['source_video'])!=config['source_sha256']:raise ValueError('LTX source changed')
    fixed=config.get('mode')=='fixed-audio'
    if fixed and digest(config['target_audio'])!=config['target_audio_sha256']:
        raise ValueError('Accepted target audio changed')
    conditioning=config.get('conditioning_audio') if fixed else None
    if conditioning and digest(conditioning)!=config['conditioning_audio_sha256']:
        raise ValueError('Accepted conditioning audio changed')
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',config['source_video']],text=True))
    video=next(s for s in info['streams'] if s['codec_type']=='video')
    from fractions import Fraction
    if int(video['nb_read_frames'])!=config['frames'] or Fraction(video['avg_frame_rate'])!=25:
        raise ValueError('LTX reference frame grid differs')
    if not any(s['codec_type']=='audio' for s in info['streams']):raise ValueError('LTX requires original voice audio in the source')
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    assignment={int(i.strip()):u.strip() for i,u in (line.split(',',1) for line in devices.strip().splitlines())}
    runtime_index=visible_gpu_index(config,inventory,assignment)
    out=Path(config['output_video'])
    if out.exists():raise ValueError('LTX output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':config['gpu_uuid'],'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    # Check CUDA in this isolated environment before upstream's device selector.
    subprocess.run([sys.executable,'-c','import torch; assert torch.cuda.is_available(), "CUDA is required"'],env=env,check=True)
    with out.with_suffix('.log').open('wb') as log:
        subprocess.run(argv,cwd=source_root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(out)],text=True))
    stream=next(s for s in result['streams'] if s['codec_type']=='video')
    output_frames=config['frames'] if not fixed or config.get('output_frames') is None else config['output_frames']
    if int(stream['nb_read_frames'])!=output_frames or Fraction(stream['avg_frame_rate'])!=25:
        raise ValueError('LTX generated a different frame grid; do not publish')
    if not any(s['codec_type']=='audio' for s in result['streams']):raise ValueError('LTX produced no audio')
    if digest(config['source_video'])!=config['source_sha256']:raise ValueError('LTX source changed during rendering')
    audio_audit=None
    if fixed:
        if digest(config['target_audio'])!=config['target_audio_sha256']:raise ValueError('Accepted target audio changed during rendering')
        if conditioning and digest(conditioning)!=config['conditioning_audio_sha256']:
            raise ValueError('Accepted conditioning audio changed during rendering')
        audio_audit=json.loads(out.with_suffix('.fixed-audio.json').read_text())
        if (audio_audit['input_pcm_sha256']!=audio_audit['output_pcm_sha256']
            or len(audio_audit['stages'])!=2
            or any(not s['latent_unchanged'] for s in audio_audit['stages'])
            or audio_audit['conditioning_offset_frames']!=config.get('conditioning_offset_frames',0)
            or audio_audit['output_start_frame']!=config.get('output_start_frame',0)
            or audio_audit['output_frames']!=output_frames
            or audio_audit['inference_frames']!=config['frames']):
            raise ValueError('Fixed target audio was not preserved')
    report={'source_revision':SOURCE_REVISION,'dubit_revision':DUBIT_REVISION,'source_sha256':config['source_sha256'],
        'output_sha256':digest(out),'joint_audio_video':not fixed,'fixed_audio_comparable':fixed,
        'audio_audit':audio_audit,
        'weight_offload':'none','cuda_media_io_validated':False,'production_promotion':False,
        'frames':output_frames,'inference_frames':config['frames'],'gpu_uuid':config['gpu_uuid'],'config':config,
        'physical_gpu_index':config['gpu_index'],'runtime_gpu_index':runtime_index,'host_gpu_inventory':inventory,
        'required_reviews':['Spanish content and pronunciation','speaker identity','timing','naturalness','head turns']}
    out.with_suffix('.trial.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path)
    p.add_argument('--source-root',type=Path);p.add_argument('--plan-only',action='store_true')
    p.add_argument('--inventory',type=Path,help='Fresh inventory captured on the host with all eight GPUs visible')
    args=p.parse_args();config=json.loads(args.config.read_text())
    if args.plan_only:print(json.dumps({'command':command(config),'generation_started':False},indent=2));return
    if args.source_root is None or args.inventory is None:p.error('--source-root and --inventory are required')
    run(config,args.source_root,inventory=json.loads(args.inventory.read_text()))


if __name__=='__main__':main()
