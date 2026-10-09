import numpy as np
import pytest
import soundfile as sf
from app.options import JobOptions, speech_review
from app.pipeline import speech_candidates as bank, streaming
from app.config import settings


def wav(path, value):
    sf.write(path, np.sin(np.arange(2400)*.05)*value,24000,subtype='PCM_24')


def setup_bank(tmp_path, monkeypatch):
    ref=tmp_path/'ref.wav';wav(ref,.1)
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':True,'review_required':False})
    calls=[]
    def generate(text,path,seed,**kw):
        calls.append(seed);wav(path,.1+kw['index']*.02);return {'seed':seed}
    return (tmp_path/'bank','key',tmp_path/'out.wav','A full sentence.','en',ref,generate,lambda p:0.),calls


def test_reject_waveform_reranks_existing_candidates_without_regeneration(tmp_path,monkeypatch):
    args,calls=setup_bank(tmp_path,monkeypatch)
    first=bank.select(*args,quality=True)
    second=bank.select(*args,quality=True,review={'rejected_sha256':[first['sha256']]})
    assert len(calls)==settings.tts_quality_candidates
    assert second['selected']==1 and second['sha256']!=first['sha256']
    assert second['listening_review']['rejected_sha256']==[first['sha256']]
    assert first['sha256'] in [r['sha256'] for r in second['candidates']]


def test_preferred_take_must_be_a_verified_bank_waveform(tmp_path,monkeypatch):
    args,calls=setup_bank(tmp_path,monkeypatch)
    first=bank.select(*args,quality=True)
    preferred=first['candidates'][2]['sha256']
    second=bank.select(*args,quality=True,review={'preferred_sha256':preferred})
    assert second['selected']==2 and len(calls)==3
    with pytest.raises(RuntimeError):
        bank.select(*args,quality=True,review={'preferred_sha256':'a'*64})
    assert len(calls)==settings.tts_quality_candidates+settings.tts_candidate_retry_budget


def test_rejected_all_takes_uses_bounded_retries_then_fails(tmp_path,monkeypatch):
    args,calls=setup_bank(tmp_path,monkeypatch)
    monkeypatch.setattr(settings,'tts_candidate_retry_budget',0)
    first=bank.select(*args,quality=True)
    with pytest.raises(RuntimeError):
        bank.select(*args,quality=True,review={'rejected_sha256':[r['sha256'] for r in first['candidates']]})
    assert len(calls)==3


def test_review_guard_uses_absolute_source_clock_and_exact_words():
    review={'source_start':37.49,'text':'What is a model?','style':'conversational'}
    options={'speech_reviews':[review]}
    assert speech_review(options,'What is a model?',37.491)==review
    assert not speech_review(options,'What is another model?',37.49)
    assert not speech_review(options,'What is a model?',38.)
    with pytest.raises(ValueError):speech_review({'speech_reviews':[review,review]},review['text'],37.49)


def test_feedback_preserves_unaffected_span_options_and_fingerprint():
    review={'source_start':37.49,'text':'What is a model?','style':'conversational'}
    translation={'segments':[{'start':2.,'text':'Introduction.'},{'start':37.49,'text':review['text']}]}
    before={'speech_style':'neutral'}
    after={**before,'speech_reviews':[review]}
    assert streaming.span_speech_options(streaming.Span(0,0,3,[0]),translation,after)==before
    assert streaming.span_speech_options(streaming.Span(1,37,40,[1]),translation,after)==after
    assert streaming.span_speech_options(streaming.Span(0,0,3,[0]),translation,{**before,'speech_reviews':[]})==before


@pytest.mark.parametrize('review',[{'source_start':float('nan'),'text':'Hello'}, {'source_start':-1,'text':'Hello'},
    {'source_start':1,'text':'Hello','rejected_sha256':['wrong']}, {'source_start':1,'text':'Hello','preferred_sha256':'no'}])
def test_invalid_feedback_fails_validation(review):
    with pytest.raises(ValueError):JobOptions(speech_reviews=[review])


def test_only_review_changes_allow_preserving_other_approved_speech():
    from types import SimpleNamespace
    from app.api.studio import Revision,listening_only_revision
    parent=SimpleNamespace(options={'translation_profile':'quality'},tts_backend='moss',lipsync_backend='tbdub')
    opts=JobOptions(translation_profile='quality',speech_reviews=[{'source_start':37.49,'text':'Question?','style':'conversational'}])
    assert listening_only_revision(parent,Revision(from_stage='tts',options=opts))
    assert not listening_only_revision(parent,Revision(from_stage='tts',options=opts,translation=['New wording']))
    assert not listening_only_revision(parent,Revision(from_stage='tts',options=opts,tts_backend='xtts'))
    opts.speech_style='conversational'
    assert not listening_only_revision(parent,Revision(from_stage='tts',options=opts))


def test_review_rejects_blank_duplicate_or_contradictory_feedback():
    for reviews in [
        [{'source_start':1,'text':'   '}],
        [{'source_start':1,'text':'Hi'},{'source_start':1.001,'text':'Hi'}],
        [{'source_start':1,'text':'Hi','preferred_sha256':'a'*64,'rejected_sha256':['a'*64]}],
    ]:
        with pytest.raises(ValueError):JobOptions(speech_reviews=reviews)


def test_feedback_cannot_silently_change_other_lines_in_a_shared_span():
    before=[{'start':1.,'text':'Approved.','final_audio_sha256':'a'*64,'placed_start':1.,'speech_seconds':2.},
            {'start':4.,'text':'Question?','final_audio_sha256':'b'*64,'placed_start':4.,'speech_seconds':1.}]
    after=[dict(r) for r in before];after[1]['final_audio_sha256']='c'*64
    span=streaming.Span(0,30.,36.,[0,1])
    options={'speech_reviews':[{'source_start':34.,'text':'Question?'}]}
    streaming.protect_unreviewed_lines(before,after,span,options)
    for key,value in [('final_audio_sha256','d'*64),('placed_start',1.1),('speech_seconds',2.1)]:
        changed=[dict(r) for r in after];changed[0][key]=value
        with pytest.raises(RuntimeError,match='unreviewed utterance'):
            streaming.protect_unreviewed_lines(before,changed,span,options)


def test_feedback_requires_verified_candidate_backend(tmp_path):
    from app.pipeline import tts
    with pytest.raises(tts.TTSError,match='verified MOSS'):
        tts._synthesize_per_segment([{'start':0,'end':1,'text':'Hi'}],[],tmp_path/'ref.wav','en',tmp_path/'out.wav',
            backend='xtts',options={'speech_reviews':[{'source_start':0,'text':'Hi'}]})
