"""Streaming translation: span planning, the head-start rule and the growing playlist."""

from pathlib import Path
import pytest

from app.pipeline.streaming import Playlist, Span, head_start_ready, speech_spans, render_windows


def test_speech_spans_merge_short_pauses_pad_and_snap_to_frames():
    segments = [{"start": 1.0, "end": 2.5}, {"start": 2.9, "end": 4.0}, {"start": 6.0, "end": 7.0}, {"start": 9.9, "end": 10.3}]
    spans = speech_spans(segments, total_seconds=10.0, gap=0.6, pad=0.25)
    assert [(s.start, s.end, s.segments) for s in spans] == [(0.72, 4.28, [0, 1]), (5.72, 7.28, [2]), (9.64, 10.0, [3])]
    assert all(round(s.start * 25, 6) == int(round(s.start * 25)) for s in spans)        # on the 25 fps grid
    assert speech_spans([{"start": 0.0, "end": 1.0}, {"start": 1.2, "end": 2.0}], 2.0, gap=0.1, pad=0.5)[0].segments == [0, 1]


def test_head_start_rule_matches_the_assistant():
    assert head_start_ready(ready=5.0, remaining=20.0, rate=1.2)            # faster than real time: only the margin matters
    # At half speed the last 20 s take 40 s to make: 20 s must be in hand, plus the margin.
    assert not head_start_ready(ready=12.5, remaining=20.0, rate=0.5)
    assert head_start_ready(ready=22.0, remaining=20.0, rate=0.5)
    assert not head_start_ready(ready=30.0, remaining=20.0, rate=0.0)
    assert head_start_ready(ready=0.0, remaining=0.0, rate=0.0)


def test_playlist_grows_and_ends(tmp_path: Path):
    playlist = Playlist(tmp_path)
    playlist.add("stream-00000.ts", 3.2)
    text = (tmp_path / "stream.m3u8").read_text()
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in text and "#EXTINF:3.200," in text and "#EXT-X-ENDLIST" not in text
    assert "#EXT-X-TARGETDURATION:4" in text
    playlist.add("stream-00001.ts", 8.0)
    playlist.write(ended=True)
    text = (tmp_path / "stream.m3u8").read_text()
    assert text.count("#EXTINF") == 2 and text.rstrip().endswith("#EXT-X-ENDLIST") and "#EXT-X-TARGETDURATION:8" in text


def test_tbdub_tail_keeps_motion_history_through_chris_head_turn():
    windows=render_windows(Span(3,39.52,105.2,[0],'S1'),8,.4,'tbdub')
    assert len(windows)==8
    assert windows[-1]==pytest.approx((95.52,105.2,95.12,105.2))
    assert all(a[1]==b[0] for a,b in zip(windows,windows[1:]))
    assert sum(round((e-s)*25) for s,e,_,_ in windows)==1642
    assert len(render_windows(Span(3,39.52,105.2,[0],'S1'),8,.4,'latentsync'))==9


def test_tbdub_tail_join_respects_service_frame_limit_with_context():
    for size in (8.,14.,16.):
        windows=render_windows(Span(0,0,2*size+2.8,[0],'S0'),size,.4,'tbdub')
        assert all(round((right-left)*25)<=450 for _,_,left,right in windows)
        assert windows[0][0]==0 and windows[-1][1]==2*size+2.8


def test_face_tail_layering_uses_global_time_and_protects_next_presenter(tmp_path,monkeypatch):
    from app.pipeline.streaming import StreamJob
    from app.pipeline._lipsync import tbdub_client
    job=StreamJob.__new__(StreamJob)
    tail=tmp_path/'tail.mp4';tail.write_bytes(b'tail')
    job.pending_tail={'path':str(tail),'start':3.76,'end':4.12,'roi':[1370,133,462]}
    source=tmp_path/'part.mp4';source.write_bytes(b'incoming-speaker')
    calls=[]
    def apply(video,patch,output,roi,start_frame,patch_start_frame,frames,primary_roi):
        calls.append((video,patch,roi,start_frame,patch_start_frame,frames,primary_roi))
        output.write_bytes(b'both-faces');return {'patched_frames':frames}
    monkeypatch.setattr(tbdub_client,'apply_face_tail',apply)
    assert job._layer_tail(source,3.84,5.0,[80,130,460])=={'patched_frames':7}
    assert calls[0][3:]==(0,2,7,[80,130,460])
    assert source.read_bytes()==b'both-faces'
    assert job._layer_tail(source,4.12,5.0) is None
    assert len(calls)==1


def test_settling_tail_exports_only_silence_preserving_existing_speech_core(tmp_path,monkeypatch):
    import json
    from app.pipeline import streaming
    from app.pipeline.streaming import StreamJob
    job=StreamJob.__new__(StreamJob)
    job.root=tmp_path;job.input=tmp_path/'input.mp4';job.input.write_bytes(b'source')
    job.input_hash='source-hash';job.faces={'S1':1};job.quality_overrides={'seed':42}
    job.total=120.;job.face_tails=[];job.render_wall=0.
    audio=tmp_path/'span.wav';audio.write_bytes(b'reviewed-speech')
    calls=[]
    monkeypatch.setattr(streaming,'_cut_frames',lambda *a,**kw:None)
    monkeypatch.setattr(streaming,'_cut_audio',lambda *a,**kw:None)
    monkeypatch.setattr(streaming,'duration',lambda *a:.36)
    def render(backend,source,sound,output,quality_overrides):
        calls.append(quality_overrides)
        output.write_bytes(b'nine-silent-frames')
        output.with_suffix('.quality.json').write_text(json.dumps({'roi':[1370,133,462]}))
    monkeypatch.setattr(streaming.lipsync,'run',render)
    job._settle_tail(Span(1,1.8,3.76,[1],'S1'),audio,1.8,4.12)
    assert calls[0]['output_start_frame']==49 and calls[0]['output_end_frame']==58
    assert job.pending_tail['start']==3.76 and job.pending_tail['end']==4.12
    assert audio.read_bytes()==b'reviewed-speech'
    job._settle_tail(Span(1,1.8,3.76,[1],'S1'),audio,1.8,4.12)
    assert len(calls)==1 and job.face_tails[-1]['reused']
    job.pending_tail=None
    (tmp_path/'tail-001.mp4').write_bytes(b'corrupt')
    job._settle_tail(Span(1,1.8,3.76,[1],'S1'),audio,1.8,4.12)
    assert len(calls)==2


def test_failed_speech_does_not_start_the_next_span(tmp_path,monkeypatch):
    from app.pipeline import streaming
    job=streaming.StreamJob.__new__(streaming.StreamJob)
    job.transcript={'segments':[]};job.total=2.;job.backend='tbdub';job.faces={};job.window=16.
    job.root=tmp_path;job.translation={};job.tts_backend='moss';job.options={};job.reuse_reviewed_speech=False
    job.cancel=None;job.emit=lambda *a:None
    source=tmp_path/'ref.wav';source.write_bytes(b'wave')
    spans=[Span(0,0.,1.,[0],'A'),Span(1,1.,2.,[1],'B')]
    monkeypatch.setattr(streaming,'speech_spans',lambda *a:spans)
    called=[]
    def fail(span,*a,**kw):
        called.append(span.index);raise RuntimeError('failed content')
    monkeypatch.setattr(streaming,'synthesize_span',fail)
    with pytest.raises(RuntimeError,match='failed content'):job.run(source,source)
    assert called==[0]


def test_outgoing_tail_preparation_cannot_replace_incoming_tail(tmp_path,monkeypatch):
    from app.pipeline import streaming
    job=streaming.StreamJob.__new__(streaming.StreamJob)
    job.root=tmp_path;job.input=tmp_path/'input.mp4';job.input.write_bytes(b'source')
    job.input_hash='hash';job.faces={'S1':1};job.quality_overrides={'seed':42}
    job.total=120.;job.face_tails=[];job.render_wall=0.
    incoming={'path':'previous-speaker.mp4','start':1.8,'end':2.16,'roi':[1,2,3]}
    job.pending_tail=incoming
    audio=tmp_path/'span.wav';audio.write_bytes(b'speech')
    monkeypatch.setattr(streaming,'_cut_frames',lambda *a,**kw:None)
    monkeypatch.setattr(streaming,'_cut_audio',lambda *a,**kw:None)
    monkeypatch.setattr(streaming,'duration',lambda p:.36)
    def render(backend,source,sound,output,**kw):
        output.write_bytes(b'tail')
        output.with_suffix('.quality.json').write_text('{"roi":[10,20,30]}')
    monkeypatch.setattr(streaming.lipsync,'run',render)
    result=job._prepare_settle_tail(Span(1,1.8,3.76,[1],'S1'),audio,1.8,4.12)
    assert job.pending_tail is incoming and job.face_tails==[] and job.render_wall==0
    job._commit_settle_tail(result)
    assert job.pending_tail['start']==3.76 and len(job.face_tails)==1


def test_tail_that_ends_the_video_is_layered_without_a_fade(tmp_path,monkeypatch):
    from app.pipeline.streaming import StreamJob
    from app.pipeline._lipsync import tbdub_client
    job=StreamJob.__new__(StreamJob)
    tail=tmp_path/'tail.mp4';tail.write_bytes(b'tail')
    job.face_tails=[];job.render_wall=0.;job.hold_tail=True
    job._commit_settle_tail({'tail':{'path':str(tail),'start':24.,'end':24.72,'roi':[1,2,3]},'entry':{'render_seconds':0.}})
    assert job.pending_tail['hold'] is True and job.face_tails[0]['hold'] is True
    gap=tmp_path/'gap.mp4';gap.write_bytes(b'original')
    seen={}
    def apply(video,patch,output,roi,start_frame,patch_start_frame,frames,primary_roi,fade=True):
        seen.update(frames=frames,fade=fade);output.write_bytes(b'held');return {'patched_frames':frames}
    monkeypatch.setattr(tbdub_client,'apply_face_tail',apply)
    job._layer_tail(gap,24.,24.705)
    assert seen=={'frames':18,'fade':False}


def test_windows_fit_the_renderers_in_the_fewest_passes_and_joins(monkeypatch):
    from types import SimpleNamespace
    from app.pipeline import streaming
    from app.pipeline._lipsync import tbdub_client
    monkeypatch.setattr(tbdub_client, "worker_count", lambda: 7)
    monkeypatch.setattr(streaming.settings, "stream_window_floor_seconds", 3.0)
    job = SimpleNamespace(backend="tbdub", window=8.0, overlap=0.4)
    span = Span(0, 0.36, 24.0, [0])
    monkeypatch.setattr(streaming.settings, "stream_window_fit_renderers", False)
    assert streaming.StreamJob._window(job, span) == 8.0
    monkeypatch.setattr(streaming.settings, "stream_window_fit_renderers", True)
    window = streaming.StreamJob._window(job, span, 24.6)
    windows = render_windows(span, window, 0.4, "tbdub")
    windows[-1] = (*windows[-1][:3], 24.6)
    # Two passes (149 frames) per window, and no more windows than that needs.
    assert len(windows) == 5 and max(round((right - left) * 25) for _, _, left, right in windows) <= 149
    assert streaming.StreamJob._window(job, Span(1, 0.0, 2.8, [0])) == 2.8       # one pass renders it whole
    assert streaming.StreamJob._window(job, Span(2, 0.0, 60.0, [0])) == 8.0      # too long to fit: unchanged


def test_joins_move_into_pauses_within_the_frame_limit():
    from app.pipeline.streaming import pause_cuts
    pauses = (100, 215, 330, 445, 540)
    levels = [3000.0] * 600
    for pause in pauses:
        for frame in range(pause, pause + 12):
            levels[frame] = 50.0
    cuts = pause_cuts(levels, 600, workers=7, limit=144, pad=10, settle=15, blend=8)
    edges = [0, *cuts, 600]
    # A sixth window is worth it when it puts every change-over (the middle of the fade) in a pause.
    assert len(cuts) == 5 and all(any(p < cut + 4 < p + 11 for p in pauses) for cut in cuts)
    assert all(b - a + (10 if a else 0) + (10 if b < 600 else 15) <= 144 for a, b in zip(edges, edges[1:]))
    # With no pause anywhere the span is covered in the fewest windows.
    flat = pause_cuts([3000.0] * 600, 600, workers=7, limit=144, pad=10, settle=15, blend=8)
    assert flat is not None and len(flat) == 4
    assert pause_cuts([3000.0] * 2000, 2000, workers=7, limit=144, pad=10, settle=15, blend=8) is None


def test_joins_avoid_the_inside_of_a_held_pause():
    from app.pipeline.streaming import join_cover, pause_cuts
    levels = [3000.0] * 400
    for frame in range(200, 240):      # a held pause: the face is still and nothing hides a change
        levels[frame] = 0.0
    for frame in range(150, 153):      # a brief dip between words
        levels[frame] = 100.0
    cover = join_cover(levels, 400)
    assert cover[151] < .1 and cover[220] >= 1 and cover[100] >= 1 and cover[237] < .3
    # One join in the middle would do for length, but it would sit inside the held pause.
    cuts = pause_cuts(levels, 400, workers=7, limit=216, pad=10, settle=15, blend=8)
    assert cuts and all(not 203 <= cut + 4 <= 235 for cut in cuts)
    assert any(150 <= cut + 4 <= 152 for cut in cuts)
    # Given frames to search, a join only needs one well hidden frame within them.
    searched = pause_cuts(levels, 400, workers=7, limit=216, pad=10, settle=15, blend=8, search=24)
    assert searched and all(any(cover[c] < .25 for c in range(cut + 4, cut + 21)) for cut in searched)
