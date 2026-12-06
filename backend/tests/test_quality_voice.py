"""Quality voice contracts and unsafe adaptation regressions."""
import hashlib
import io
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.config import settings
from app.pipeline import tts, tts_cosyvoice, tts_moss


def response_for(path, **updates):
    report = {'policy':tts_cosyvoice.POLICY, 'model_revision':tts_cosyvoice.REVISION,
              'cpu_offload':False, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    report.update(updates)
    return io.BytesIO(json.dumps({'status':'ok', 'output_path':str(path), 'report':report}).encode())


def test_quality_voice_checks_file_and_model_revision(tmp_path, monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'wave')
    calls=[]
    def request(req, **kw):
        calls.append(json.loads(req.data));return response_for(path)
    monkeypatch.setattr(tts_cosyvoice.urllib.request,'urlopen',request)
    result=tts_cosyvoice.synthesize('Palabras completas.','es',tmp_path/'ref.wav',path,seed=12)
    assert result['cpu_offload'] is False
    assert calls[0]['seed']==12 and calls[0]['text']=='Palabras completas.'


@pytest.mark.parametrize('changes',[{'cpu_offload':True},{'sha256':'corrupt'},{'model_revision':'new-unreviewed'},{'policy':'old'}])
def test_incompatible_service_or_corrupt_file_fails(tmp_path,monkeypatch,changes):
    path=tmp_path/'take.wav';path.write_bytes(b'wave')
    monkeypatch.setattr(tts_cosyvoice.urllib.request,'urlopen',lambda *a,**kw:response_for(path,**changes))
    with pytest.raises(RuntimeError,match='Unverified'):
        tts_cosyvoice.synthesize('Text','es',tmp_path/'ref.wav',path)


def test_unavailable_service_never_falls_back(monkeypatch,tmp_path):
    def unavailable(*a,**kw):raise OSError('offline')
    monkeypatch.setattr(tts_cosyvoice.urllib.request,'urlopen',unavailable)
    with pytest.raises(RuntimeError,match='unavailable'):
        tts_cosyvoice.synthesize('Text','es',tmp_path/'ref.wav',tmp_path/'out.wav')


def test_unsupported_language_fails_before_model_or_reference_io(tmp_path):
    with pytest.raises(tts.TTSError,match='does not support'):
        tts.synthesize({'target_language':'hi','text':'text'},tmp_path/'missing.wav',tmp_path/'out.wav',backend='cosyvoice3')


def test_new_engine_never_receives_xtts_native_pace(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'original')
    monkeypatch.setattr(settings,'tts_duration_retries',0)
    def forbidden(*a):pytest.fail('XTTS pace cannot apply to another model')
    result=tts._match_short_take(path,'words','source','es',5,4.2,forbidden,{},lambda *a:0,7,allow_native_pace=False)
    assert result==('words',4.2,None,[])


def test_quality_voice_uses_separate_speaker_references_and_verifies_all_takes(tmp_path,monkeypatch):
    import shutil
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(settings,'tts_segment_retries',0)
    monkeypatch.setattr(tts,'_probe_duration',lambda p:3.)
    monkeypatch.setattr(tts,'_trim_to_speech',lambda *a:None)
    monkeypatch.setattr(tts,'_compress_pauses',lambda *a:None)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    monkeypatch.setattr(tts,'take_score',lambda *a:0)
    checked=[]
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',lambda p,*a:checked.append(p) or True)
    def pick(ref,segments,work):
        p=work/'ref.wav';p.write_text(segments[0]['speaker']);return p,'reference transcript'
    monkeypatch.setattr(tts,'_select_f5_reference',pick)
    seen=[]
    def generate(text,lang,ref,out,**kw):
        seen.append(ref.read_text());out.write_bytes(b'wave')
    monkeypatch.setattr(tts_cosyvoice,'synthesize',generate)
    ref=tmp_path/'source.wav';ref.write_bytes(b'original')
    segments=[dict(start=0,end=3,speaker='S0',text='Texto uno.'),dict(start=3,end=6,speaker='S1',text='Texto dos.')]
    out=tmp_path/'out.wav'
    assert tts._synthesize_per_segment(segments,segments,ref,'es',out,backend='cosyvoice3',options={'translation_profile':'quality'})==2
    assert seen==['S0','S0','S1','S1'] and len(checked)==4
    audit=json.loads(out.with_suffix('.timing.json').read_text())
    assert all(r['tts_backend']=='cosyvoice3' and r['tts_model_revision']==tts_cosyvoice.REVISION for r in audit)


def test_moss_native_duration_preserves_speaker_reference_and_slot(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(settings,'tts_segment_retries',0)
    monkeypatch.setattr(tts,'_probe_duration',lambda p:3.)
    monkeypatch.setattr(tts,'_trim_to_speech',lambda *a:None)
    def preserve_pacing(*a):pytest.fail('Native duration-controlled speech must preserve internal pauses')
    monkeypatch.setattr(tts,'_compress_pauses',preserve_pacing)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    monkeypatch.setattr(tts,'take_score',lambda *a:0)
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',lambda *a:True)
    def pick(ref,segments,work):
        p=work/'ref.wav';p.write_text(segments[0]['speaker']);return p,'reference transcript'
    monkeypatch.setattr(tts,'_select_f5_reference',pick)
    seen=[]
    def generate(text,lang,ref,out,**kw):
        seen.append((ref.read_text(),kw['target_seconds']));out.write_bytes(b'wave')
    monkeypatch.setattr(tts_moss,'synthesize',generate)
    ref=tmp_path/'source.wav';ref.write_bytes(b'original')
    segments=[dict(start=0,end=3,speaker='S0',text='Texto uno.',source_text='First sentence.'),dict(start=5,end=8,speaker='S1',text='Texto dos.',source_text='Second sentence.')]
    out=tmp_path/'out.wav'
    tts._synthesize_per_segment(segments,segments,ref,'es',out,backend='moss',options={'translation_profile':'quality'})
    assert seen==[('S0',3),('S0',3),('S1',3),('S1',3)]
    report=json.loads(out.with_suffix('.timing.json').read_text())
    assert all(row['tts_backend']=='moss' and row['content_verification']=='verified' for row in report)
    assert report[1]['start']==5 # the source pause remains intact


def test_moss_does_not_stretch_a_retained_name_to_a_longer_introduction():
    segment=dict(start=1.92,end=3.7,source_text="And I'm Chris Branch with VectorPath.")
    assert tts._moss_duration_target(segment,'Chris Branch, VectorPath',True) is None
    assert tts._moss_duration_target(segment,'Y soy Chris Branch, de VectorPath.',True)==pytest.approx(1.78)
    assert tts._moss_duration_target(segment,'Y soy Chris Branch, de VectorPath.',False) is None
    unchanged=dict(start=0,end=4,source_text='VectorPath.')
    assert tts._moss_duration_target(unchanged,'VectorPath.',True) is None


def test_moss_short_translation_keeps_duration_control_for_complete_content():
    segment=dict(start=0,end=2,source_text='What is a model?')
    assert tts._moss_duration_target(segment,'¿Qué es un modelo?',True)==2


def test_moss_does_not_slow_a_short_line_to_fill_a_long_slot():
    # 24 syllables in 7.84 s dragged "vendedores" over 1.7 s; the pace floor is 4 syllables/s.
    segment=dict(start=3.38,end=11.22,source_text='We want to bring together some core concepts that are oftentimes causing questions for customers and salespersons.')
    text='Queremos unir conceptos clave que generan dudas en clientes y vendedores.'
    assert tts._moss_duration_target(segment,text,True)==pytest.approx(6.0)
    fuller='Queremos reunir algunos conceptos fundamentales que a menudo generan dudas entre los clientes y los vendedores.'
    assert tts._moss_duration_target(segment,fuller,True)==pytest.approx(7.84)
    assert tts._syllable_estimate('你好，世界') is None


def test_moss_rejects_unapproved_codec_and_cannot_fall_back(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'wave')
    def response(*a,**kw):
        report={'policy':tts_moss.POLICY,'model_revision':tts_moss.REVISION,'codec_revision':'unapproved',
                'cpu_offload':False,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        return io.BytesIO(json.dumps({'status':'ok','output_path':str(path),'report':report}).encode())
    monkeypatch.setattr(tts_moss.urllib.request,'urlopen',response)
    with pytest.raises(RuntimeError,match='Unverified'):
        tts_moss.synthesize('Text','es',tmp_path/'ref.wav',path,target_seconds=3)
