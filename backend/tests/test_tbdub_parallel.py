"""Concurrency must preserve exact window requests, retry affinity and ordering."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
import pytest
from app.pipeline import streaming
from app.pipeline._lipsync import tbdub_client as client


def test_worker_without_foreground_fix_is_rejected():
    old={'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINT_SHA256,
         'variant':'student','steps':2,'cpu_offload':False}
    assert not client._valid_worker(old)
    fixed={**old,'compositing_policy':client.COMPOSITING_POLICY,'face_parser':{'device':'cuda'}}
    assert client._valid_worker(fixed)
    assert not client._valid_worker({**fixed,'face_parser':{'device':'cpu'}})


def test_requested_detail_transfer_cannot_silently_fall_back(tmp_path,monkeypatch):
    video=tmp_path/'input.mp4';audio=tmp_path/'input.wav';output=tmp_path/'output.mp4'
    video.write_bytes(b'input');audio.write_bytes(b'audio');captured=[]
    report={'checkpoint_sha256':client.CHECKPOINT_SHA256,'source_revision':client.SOURCE_REVISION,
        'steps':2,'cpu_offload':False,'compositing_policy':client.COMPOSITING_POLICY,'face_parser':{'device':'cuda'}}
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps({'status':'ok','report':report}).encode()
    def serve(req,**kwargs):
        captured.append(json.loads(req.data));output.write_bytes(b'complete-video');return Response()
    monkeypatch.setattr(client.urllib.request,'urlopen',serve);client._local.queue_seconds=0
    with pytest.raises(client.LipsyncError,match='mouth protection'):
        client._run('http://worker',video,audio,output,None,{'source_detail_strength':.35})
    assert captured[0]['source_detail_strength']==.35
    report['source_detail']={'policy':'aligned-source-texture-v1','strength':.35,'device':'cuda',
        'cpu_offload':False,'baseline_color_fit_frozen':True,'rows':[{'protected_pixels_changed':0}]}
    assert client._run('http://worker',video,audio,output,None,{'source_detail_strength':.35}).backend=='tbdub'


def test_renderer_lease_reuses_worker_for_retake_and_releases_on_failure(monkeypatch):
    monkeypatch.setattr(client.settings, 'tbdub_service_urls', 'http://one,http://two')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self):
            return json.dumps({'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINT_SHA256,
                'variant':'student','steps':2,'cpu_offload':False,
                'compositing_policy':client.COMPOSITING_POLICY,'face_parser':{'device':'cuda'}}).encode()
    monkeypatch.setattr(client.urllib.request, 'urlopen', lambda *a,**kw:Response())
    client._workers.cache_clear()
    with client.renderer_session() as first:
        with client.renderer_session() as retry:
            assert retry == first
        assert client._workers(client.endpoints()).qsize() == 1
    with pytest.raises(RuntimeError):
        with client.renderer_session(): raise RuntimeError('failed render')
    assert client._workers(client.endpoints()).qsize() == 2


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
            return json.dumps({'source_revision':client.SOURCE_REVISION,'checkpoint_sha256':client.CHECKPOINT_SHA256,
                'variant':'student','steps':2,'cpu_offload':False,
                'compositing_policy':client.COMPOSITING_POLICY,'face_parser':{'device':'cuda'}}).encode()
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
    def session(): yield 'fake-worker'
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


def test_continuity_waits_for_committed_previous_core(tmp_path,monkeypatch):
    job,cut,calls,published,peak=make_job(tmp_path,monkeypatch)
    job.enhancements={'motion_continuity':True,'retake_trials':0}
    job.faces={'S0':0};job.input_hash='source';job.shot_cuts=[]
    windows=[(0,8,0,8.4),(8,16,7.6,16.4),(16,24,15.6,24)]
    parts=[tmp_path/f'part-000-{i:03d}.mp4' for i in range(3)]
    original=streaming.lipsync.run
    def render(*args,**kwargs):
        i=int(args[1].stem.split('-')[-1])
        if i:
            assert parts[i-1].with_suffix('.cache.json').exists()
            assert kwargs['quality_overrides']['motion_context_sha256']==streaming.digest(parts[i-1])
            assert len(published)==i
        return original(*args,**kwargs)
    monkeypatch.setattr(streaming.lipsync,'run',render)
    job._parallel_tbdub_windows(streaming.Span(0,0,24,[0],'S0'),tmp_path/'span.wav',0,
        windows,parts,[None]*3,['a','b','c'],cut,lambda left:{'seed':42})
    assert peak()==1 and published==[(0,b'0'),(1,b'1'),(2,b'2')]
    assert calls[1][1]['motion_context_start_frame']==185


def test_tail_runs_concurrently_but_commits_after_incoming_tail_is_consumed(tmp_path,monkeypatch):
    job=streaming.StreamJob.__new__(streaming.StreamJob)
    job.root=tmp_path;job.input=tmp_path/'input.mp4';job.input.write_bytes(b'source')
    audio=tmp_path/'span.wav';audio.write_bytes(b'speech')
    job.input_hash='input';job.backend='tbdub';job.faces={'S0':0};job.steps=None
    job.quality_overrides={};job.options={'translation_profile':'quality'}
    job.window=8.;job.overlap=.4;job.cancel=None;job.render_elapsed=job.render_wall=0.
    job.face_tails=[]
    incoming={'path':'incoming.mp4','start':0.,'end':.36,'sha256':'hash','roi':[1,2,3]}
    job.pending_tail=incoming
    started=threading.Event();consumed=threading.Event()
    outgoing={'tail':{'path':'outgoing.mp4','start':8.,'end':8.36},'entry':{'render_seconds':0.}}
    def prepare(*args):
        started.set()
        assert consumed.wait(2)
        return outgoing
    def render(*args):
        assert started.wait(2)
        assert job.pending_tail is incoming
        consumed.set()
        return 1
    monkeypatch.setattr(client,'worker_count',lambda:3)
    job._prepare_settle_tail=prepare;job._parallel_tbdub_windows=render
    assert job._render_span(streaming.Span(0,0.,8.,[0],'S0'),audio,0,8.36)==1
    assert job.pending_tail==outgoing['tail'] and len(job.face_tails)==1
