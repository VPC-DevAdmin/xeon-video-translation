from types import SimpleNamespace
import pytest
from app.controls import conditioned_text,messages
from app.main import Request


def test_controls_preserve_plain_text_and_simultaneous_name_hints():
    assert conditioned_text('Soy Chris Branch de Vector Path.',{},[])=='Soy Chris Branch de Vector Path.'
    assert conditioned_text('Soy Chris Branch de Vector Path.',{'Vector Path':'vɛktər pæθ'},
        [SimpleNamespace(after_word=3,seconds=.2)])=='Soy Chris Branch [pause 0.20s] de /vɛktər pæθ/.'


def test_phoneme_hint_for_pause_word_cannot_change_reserved_control():
    assert conditioned_text('Please pause here',{'pause':'pɔːz'},
        [SimpleNamespace(after_word=2,seconds=.2)])=='Please /pɔːz/ [pause 0.20s] here'


@pytest.mark.parametrize('change',[{'text':' '},{'text':'Hi [pause 99s]'},
    {'mode':'continuation'},{'phonemes':{'a':'<|evil|>'}},{'phonemes':{'[pause':'pɔːz'}},
    {'pauses':[{'after_word':2,'seconds':.2}]},
    {'pauses':[{'after_word':1,'seconds':.2},{'after_word':1,'seconds':.3}]},
    {'pauses':[{'after_word':1,'seconds':float('nan')}]}])
def test_invalid_conditioning_rejected_before_inference(change):
    with pytest.raises(ValueError):Request(**{**dict(text='Hi there',language='en',reference_path='/jobs/r.wav',output_path='/jobs/o.wav'),**change})


def test_continuation_adds_prefix_context_and_tokens_but_not_a_second_voice():
    processor=SimpleNamespace(build_user_message=lambda **kwargs:kwargs,build_assistant_message=lambda **kwargs:kwargs)
    result=messages(processor,'Hola.',[1]*40,'Spanish',style='conversational',tokens=25,
        mode='continuation',reference_text='Good morning.')
    assert result[0]['text']=='Good morning. Hola.'
    assert result[0]['tokens']==65 and result[0]['language']=='Spanish'
    assert result[1]['audio_codes_list']==[[1]*40]
