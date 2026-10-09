"""Signal behavior controls. CPU tests exercise math; production requires CUDA."""
import importlib.util
from pathlib import Path
import pytest

torch=pytest.importorskip('torch')
spec=importlib.util.spec_from_file_location('speech_quality_signal',Path(__file__).parents[1]/'app/quality.py')
quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality)


def test_rising_question_vs_held_pitch_and_missing_voicing():
    voiced=torch.ones(200,dtype=torch.bool)
    assert quality.pitch_statistics(torch.linspace(110,220,200),voiced)['flat_pitch_seconds']<.35
    assert quality.pitch_statistics(torch.full((200,),180.),voiced)['flat_pitch_seconds']>=1.4
    missing=quality.pitch_statistics(torch.full((200,),180.),~voiced)
    assert missing['median_hz']==missing['voiced_seconds']==missing['flat_pitch_seconds']==0


def test_repeat_detection_requires_matching_waveforms_not_random_audio():
    generator=torch.Generator().manual_seed(20261009)
    block=torch.randn(3200,generator=generator)*.08
    repeated=quality.repetition_statistics(block.repeat(20))
    random=quality.repetition_statistics(torch.randn(64000,generator=generator)*.08)
    assert repeated['repeat_fraction']>.06
    assert random['repeat_fraction']==0
    assert quality.repetition_statistics(block)['repeat_fraction']==0  # too short for three blocks


def test_checkpoint_mismatch_fails_closed(tmp_path):
    path=tmp_path/'weights.pt';path.write_bytes(b'incorrect weights')
    with pytest.raises(RuntimeError,match='Unexpected'):quality.checkpoint(path,'0'*64)
