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


def test_conditioning_delay_has_correct_sign_and_no_wrap_or_input_mutation():
    torch=pytest.importorskip('torch')
    original=torch.arange(100,dtype=torch.float32).reshape(1,1,100)
    saved=original.clone()
    delayed=ltx_fixed_audio.shift_conditioning(original,250,3)
    advanced=ltx_fixed_audio.shift_conditioning(original,250,-3)
    assert torch.equal(delayed[...,:30],torch.zeros(1,1,30))
    assert torch.equal(delayed[...,30:],original[...,:70])
    assert torch.equal(advanced[...,:70],original[...,30:])
    assert torch.equal(advanced[...,70:],torch.zeros(1,1,30))
    assert torch.equal(original,saved)
    zero=ltx_fixed_audio.shift_conditioning(original,250,0)
    zero.zero_()
    assert torch.equal(original,saved)


def test_contiguous_core_crop_handles_decoder_chunk_boundaries():
    torch=pytest.importorskip('torch')
    frames=torch.arange(137).reshape(137,1,1,1)
    chunks=[frames[:5],frames[5:100],frames[100:]]
    result=torch.cat(list(ltx_fixed_audio.crop_video_chunks(iter(chunks),137,8,121)))
    assert torch.equal(result,frames[8:129])
    with pytest.raises(ValueError,match='coverage'):
        list(ltx_fixed_audio.crop_video_chunks(iter(chunks[:-1]),137,8,121))


def test_shifts_require_real_context_and_sealed_conditioning(config):
    for changed in ({'conditioning_offset_frames':3}, {'output_start_frame':-1},
                    {'output_frames':122}, {'conditioning_offset_frames':True}):
        with pytest.raises(ValueError):ltx_trial.command({**config,**changed})
    context={**config,'frames':137,'output_start_frame':8,'output_frames':121,
             'conditioning_offset_frames':3,'conditioning_audio':str(Path(config['jobs_root'])/'context.m4a'),
             'conditioning_audio_sha256':'b'*64}
    argv=ltx_trial.command(context)
    assert argv[argv.index('--conditioning-offset-frames')+1]=='3'
    assert argv[argv.index('--output-start-frame')+1]=='8'
    for delta in ({'conditioning_audio_sha256':None},{'conditioning_audio':config['output_video']},
                  {'output_frames':130},{'conditioning_offset_frames':7}):
        with pytest.raises(ValueError):ltx_trial.command({**context,**delta})
