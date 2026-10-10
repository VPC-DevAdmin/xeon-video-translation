import copy
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.detail_candidates import ltx_trial,ltx_fixed_audio


@pytest.fixture
def config(tmp_path):
    return {'mode':'fixed-audio','model_family':'LTX-2.3','dubit_revision':ltx_trial.DUBIT_REVISION,
        'single_speaker_confirmed':True,'gpu_index':7,'gpu_uuid':'GPU-7','lease_confirmed':True,
        'frames':121,'width':640,'height':640,'dialogue':'Hoy invité a Chris.','language':'Spanish',
        'jobs_root':str(tmp_path),'source_video':str(tmp_path/'source.mp4'),
        'output_video':str(tmp_path/'fixed.mp4'),'target_audio':str(tmp_path/'accepted.mp4'),
        'target_audio_sha256':'a'*64,
        'models':{k:'/models/'+k for k in ('checkpoint','gemma_root','spatial_upsampler','dubit_lora')}}


def test_fixed_audio_command_keeps_gpu_guards_and_requires_immutable_target(config):
    argv=ltx_trial.command(config)
    assert argv[1].endswith('ltx_fixed_audio.py')
    assert argv[argv.index('--target-audio')+1]==config['target_audio']
    assert argv[argv.index('--audio-reference-mode')+1]=='target'
    for mutation in ({'target_audio_sha256':''},{'target_audio_sha256':None},{'target_audio':config['source_video']},
                     {'target_audio':config['output_video']},{'audio_reference_mode':'generated'},
                     {'gpu_index':2},{'mode':'unrecognized'}):
        changed=copy.deepcopy(config);changed.update(mutation)
        with pytest.raises(ValueError):ltx_trial.command(changed)


def test_mux_preserves_real_pcm_samples_and_refuses_overwrite(tmp_path):
    if not shutil.which('ffmpeg'):pytest.skip('FFmpeg required')
    video=tmp_path/'video.mp4';audio=tmp_path/'accepted.m4a';out=tmp_path/'fixed.mp4'
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i','testsrc2=size=128x128:rate=25:duration=1',
        '-c:v','libx264',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i','sine=frequency=220:sample_rate=24000:duration=1',
        '-c:a','alac',str(audio)],check=True)
    before,after=ltx_fixed_audio.mux_audio(video,audio,out)
    assert before==after and before['bytes']==24000*4
    with pytest.raises(ValueError,match='existing output'):ltx_fixed_audio.mux_audio(video,audio,out)
