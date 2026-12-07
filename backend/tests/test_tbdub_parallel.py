"""Concurrency must preserve exact window requests, retry affinity and ordering."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
import pytest
from app.pipeline import streaming
from app.pipeline._lipsync import tbdub_client as client


def test_renderer_lease_reuses_worker_for_retake_and_releases_on_failure(monkeypatch):
    monkeypatch.setattr(client.settings, 'tbdub_service_urls', 'http://one,http://two')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self):
            return json.dumps({'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINTS['student'],
                'variant':'student','steps':2,'cpu_offload':False}).encode()
    monkeypatch.setattr(client.urllib.request, 'urlopen', lambda *a,**kw:Response())
    client._workers.cache_clear()
    with client.renderer_session() as first:
        with client.renderer_session() as retry:
            assert retry == first
        assert client._workers(client.endpoints()).qsize() == 1
    with pytest.raises(RuntimeError):
        with client.renderer_session(): raise RuntimeError('failed render')
    assert client._workers(client.endpoints()).qsize() == 2


def test_second_takes_leave_a_replica_for_every_window_yet_to_start(monkeypatch):
    monkeypatch.setattr(client.settings, 'tbdub_service_urls', 'http://one,http://two,http://three')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self):
            variant,steps,checkpoint=client.expected_model()
            return json.dumps({'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':checkpoint,
                'variant':variant,'steps':steps,'cpu_offload':False}).encode()
    monkeypatch.setattr(client.urllib.request, 'urlopen', lambda *a,**kw:Response())
    client._workers.cache_clear()
    def spare():
        # A second take runs in its own thread, as in render_review.
        got=[]
        def take():
            with client.spare_renderer_session() as url: got.append(url)
        thread=threading.Thread(target=take);thread.start();thread.join();return got[0]
    with client.first_takes([0,1]) as settle:
        with client.renderer_session(leased=lambda:settle(0)):
            # Two replicas are free, but window 1 has not started: one is its own.
            assert spare() is not None
            held=[]
            def hold():
                with client.spare_renderer_session() as url:
                    held.append(url);release.wait(2)
            release=threading.Event();thread=threading.Thread(target=hold);thread.start()
            while not held: time.sleep(.01)
            assert held[0] is not None and spare() is None
            release.set();thread.join()
        # Window 1 never ran (a failure, say): leaving the block frees its claim.
    assert client._owed==0 and spare() is not None
    assert client._workers(client.endpoints()).qsize()==3


def test_incompatible_worker_is_rejected_before_render(monkeypatch):
    monkeypatch.setattr(client.settings,'tbdub_service_urls','http://wrong')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return b'{"variant":"teacher","steps":1}'
    monkeypatch.setattr(client.urllib.request,'urlopen',lambda *a,**kw:Response())
    with pytest.raises(client.LipsyncError,match='frozen quality'):
        with client.renderer_session(): pytest.fail('incompatible worker accepted')
    assert client._workers(client.endpoints()).qsize()==1


def test_deployment_readiness_waits_for_loading_replicas(monkeypatch):
    monkeypatch.setattr(client.settings,'tbdub_service_urls','http://loading')
    calls=[]
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self):
            return json.dumps({'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINTS['student'],
                'variant':'student','steps':2,'cpu_offload':False}).encode()
    def ready(*args,**kwargs):
        calls.append(1)
        if len(calls)==1: raise client.urllib.error.URLError('warming')
        return Response()
    monkeypatch.setattr(client.urllib.request,'urlopen',ready)
    monkeypatch.setattr(client.time,'sleep',lambda seconds:None)
    assert set(client.wait_for_workers(timeout=1))=={'http://loading'} and len(calls)==2


def make_job(tmp_path, monkeypatch, failing=False):
    job=streaming.StreamJob.__new__(streaming.StreamJob)
    job.root=tmp_path;job.cancel=None;job.options={'translation_profile':'quality'}
    job.audit_windows=[];job.timings=[];job.rendered_media=job.render_wall=0
    job.emit=lambda *a:None
    calls=[];published=[];active=0;peak=0;lock=threading.Lock()
    @contextmanager
    def session(leased=None): yield 'fake-worker'
    monkeypatch.setattr(client,'renderer_session',session)
    monkeypatch.setattr(client,'worker_count',lambda:2)
    def cut(i):
        source=tmp_path/f'source-000-{i:03d}.mp4';sound=tmp_path/f'audio-000-{i:03d}.wav'
        source.write_bytes(str(i).encode());sound.write_bytes(b'audio');return source,sound
    def render(backend,source,sound,output,quality_overrides):
        nonlocal active,peak
        i=int(source.stem.split('-')[-1])
        with lock: active+=1;peak=max(peak,active);calls.append((i,quality_overrides))
        try:
            # The later request finishes first, but cannot be published first.
            time.sleep(.04 if i==0 else .005)
            if failing and i==1: raise RuntimeError('quality failure')
            output.write_bytes(str(i).encode())
            output.with_suffix('.quality.json').write_text(json.dumps({'frames':200,'audit_available':True,'roi':[1,2,3]}))
        finally:
            with lock: active-=1
    monkeypatch.setattr(streaming.lipsync,'run',render)
    monkeypatch.setattr(streaming,'run_ffmpeg',lambda args:Path(args[-1]).write_bytes(Path(args[1]).read_bytes()))
    monkeypatch.setattr(streaming,'duration',lambda p:8.)
    monkeypatch.setattr(streaming,'_cut_audio',lambda a,b,c,p,**kw:p.write_bytes(b'audio'))
    job._layer_tail=lambda path,s,e,roi: {'ordered':len(published)}
    job._publish=lambda p:published.append((p.index,p.path.read_bytes()))
    return job,cut,calls,published,lambda:peak


def test_parallel_windows_publish_in_order_with_unchanged_context(tmp_path,monkeypatch):
    job,cut,calls,published,peak=make_job(tmp_path,monkeypatch)
    windows=[(0,8,0,8.4),(8,16,7.6,16.4),(16,24,15.6,24)]
    parts=[tmp_path/f'part-000-{i:03d}.mp4' for i in range(3)]
    result=job._parallel_tbdub_windows(streaming.Span(0,0,24,[0],'S0'),tmp_path/'span.wav',0,
        windows,parts,[None]*3,['a','b','c'],cut,lambda left:{'seed':42,'face_track_offset_frames':round(left*25)})
    assert result==3 and peak()==2
    assert published==[(0,b'0'),(1,b'1'),(2,b'2')]
    assert sorted((i,o['output_start_frame'],o['output_end_frame'],o['seed']) for i,o in calls)==[(0,0,200,42),(1,10,210,42),(2,10,210,42)]
    assert all(p.with_suffix('.cache.json').exists() for p in parts)
    assert len(job.audit_windows)==3


def test_failed_window_never_publishes_later_window(tmp_path,monkeypatch):
    job,cut,calls,published,peak=make_job(tmp_path,monkeypatch,failing=True)
    parts=[tmp_path/f'part-000-{i:03d}.mp4' for i in range(3)]
    with pytest.raises(RuntimeError,match='quality failure'):
        job._parallel_tbdub_windows(streaming.Span(0,0,24,[0],'S0'),tmp_path/'span.wav',0,
            [(i*8,(i+1)*8,i*8,(i+1)*8) for i in range(3)],parts,[None]*3,['a','b','c'],cut,lambda left:{'seed':42})
    assert published==[(0,b'0')]
    assert not parts[1].with_suffix('.cache.json').exists()
    assert not parts[2].with_suffix('.cache.json').exists()


def test_settling_tail_is_the_last_windows_continuation_and_commits_after_the_windows(tmp_path,monkeypatch):
    job=streaming.StreamJob.__new__(streaming.StreamJob)
    job.root=tmp_path;job.input=tmp_path/'input.mp4';job.input.write_bytes(b'source')
    audio=tmp_path/'span.wav';audio.write_bytes(b'speech')
    job.input_hash='input';job.backend='tbdub';job.faces={'S0':0};job.steps=None
    job.quality_overrides={};job.options={'translation_profile':'quality'}
    job.window=8.;job.overlap=.4;job.cancel=None;job.render_elapsed=job.render_wall=0.
    job.face_tails=[]
    incoming={'path':'incoming.mp4','start':0.,'end':.36,'sha256':'hash','roi':[1,2,3]}
    job.pending_tail=incoming
    seen=[]
    def render(span,audio,index,windows,*rest):
        assert job.pending_tail is incoming            # the incoming tail is still there for the windows to consume
        seen.append(windows[-1])
        (tmp_path/'rendered-000-000.trail.mp4').write_bytes(b'trail')
        job.last_window_roi=[4,5,6]
        return 1
    job._parallel_tbdub_windows=render
    job._prepare_settle_tail=lambda *a: pytest.fail('a separate tail render is only the fallback')
    monkeypatch.setattr(streaming,'duration',lambda path:.36)
    assert job._render_span(streaming.Span(0,0.,8.,[0],'S0'),audio,0,8.36)==1
    assert seen==[(0.,8.,0.,8.36)]                      # the last window is rendered through the settling frames
    assert job.pending_tail['roi']==[4,5,6] and (job.pending_tail['start'],job.pending_tail['end'])==(8.,8.36)
    assert (tmp_path/'tail-000.mp4').read_bytes()==b'trail' and len(job.face_tails)==1
    # Without the continuation (for example a cached last window) the separate render is used.
    (tmp_path/'rendered-000-000.trail.mp4').unlink()
    fallback={'tail':{'path':'outgoing.mp4','start':8.,'end':8.36},'entry':{'render_seconds':0.}}
    job._prepare_settle_tail=lambda *a: fallback
    job._parallel_tbdub_windows=lambda *a: 1
    assert job._render_span(streaming.Span(0,0.,8.,[0],'S0'),audio,0,8.36)==1
    assert job.pending_tail==fallback['tail']


def test_teacher_variant_changes_the_expected_worker_and_cache_revision(monkeypatch):
    monkeypatch.setattr(client.settings,'tbdub_variant','teacher')
    monkeypatch.setattr(client.settings,'tbdub_teacher_steps',16)
    ready={'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINTS['teacher'],
           'variant':'teacher','steps':16,'cpu_offload':False}
    assert client._valid_worker(ready)
    assert not client._valid_worker({**ready,'variant':'student','steps':2,'checkpoint_sha256':client.CHECKPOINTS['student']})
    assert client.settings.tbdub_revision=='tbdub-teacher16-gpu-v3'
    monkeypatch.setattr(client.settings,'tbdub_variant','student')
    assert client.settings.tbdub_revision==client.settings.tbdub_render_revision
