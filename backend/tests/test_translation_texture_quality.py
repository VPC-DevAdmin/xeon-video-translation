"""Real audio signal tests for translation quality safeguards."""
import numpy as np
import pytest
import soundfile as sf
from app.pipeline import streaming, tts


def tone(tmp_path, name, seconds=1, amplitude=.85):
    rate = 24000
    data = amplitude * np.sin(2*np.pi*440*np.arange(round(seconds*rate))/rate)
    path = tmp_path / name
    sf.write(path, data, rate, subtype="FLOAT")
    return path


def test_overlap_mixing_preserves_signal_before_peak_control(tmp_path):
    a = tone(tmp_path, "a.wav")
    b = tone(tmp_path, "b.wav")
    out = tmp_path / "mix.wav"
    report = streaming.assemble_audio([(0,a),(0,b)], 1, out)
    data, sr = sf.read(out)
    assert sr == 24000 and len(data) == 24000
    assert report["pre_normalization_peak"] > 1.6
    assert np.abs(data).max() < .96  # peak controlled below full scale
    assert np.mean(np.abs(data) >= .999) == 0
    # Clipping would leave a flattened crest; normalized sine keeps its shape.
    ideal = np.sin(2*np.pi*440*np.arange(len(data))/sr)
    assert np.corrcoef(data, ideal)[0,1] > .999


def test_missing_speech_span_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing translated speech"):
        streaming.assemble_audio([(0,tmp_path/"missing.wav")], 1, tmp_path/"out.wav")


def test_take_ranking_does_not_reward_shorter_speech_once_it_fits(tmp_path):
    a = tone(tmp_path, "a.wav", .6)
    b = tone(tmp_path, "b.wav", .9)
    assert tts.take_score(a,.6,1) == pytest.approx(tts.take_score(b,.9,1))
    assert tts.take_score(b,2,1) > tts.take_score(a,.6,1)
    assert tts.take_score(a,.6,1,1.4) > tts.take_score(a,.6,1)


def test_take_ranking_penalizes_clipped_audio(tmp_path):
    good = tone(tmp_path, "good.wav", amplitude=.85)
    clipped = tone(tmp_path, "bad.wav", amplitude=1.5)
    data, sr = sf.read(clipped)
    sf.write(clipped, np.clip(data,-1,1), sr, subtype="FLOAT")
    assert tts.take_score(clipped,1,1) > tts.take_score(good,1,1)


def test_timeline_preserves_float_headroom_and_fades_splices(tmp_path):
    a = tone(tmp_path,"a.wav")
    out = tmp_path/"timeline.wav"
    tts._assemble_timeline([a,a],[{"start":0,"end":1},{"start":0,"end":1}],out)
    data, sr = sf.read(out)
    assert sr == 24000 and np.abs(data).max() > 1.6
    assert sf.info(out).subtype == "FLOAT"
    assert abs(data[-1]) < .001


def test_alignment_padding_keeps_float_overlap_headroom(tmp_path):
    path = tone(tmp_path,"overlap.wav",amplitude=1.7)
    original, rate = sf.read(path,dtype="float32")
    tts._prepend_silence(path,.25)
    padded,sr = sf.read(path,dtype="float32")
    assert sr == rate and sf.info(path).subtype == "FLOAT"
    assert np.array_equal(padded[6000:],original)
    assert np.abs(padded).max() > 1.6


@pytest.mark.parametrize("voice_backend", ["xtts", "moss"])
def test_stream_retry_reuses_verified_spans_and_only_rebuilds_corrupt_windows(tmp_path, monkeypatch, voice_backend):
    from app.config import settings
    from app.pipeline import windowed
    import json
    monkeypatch.setattr(settings,"device","cpu")
    monkeypatch.setattr(settings,"video_encoder","libx264")
    video = tmp_path/"input.mp4"
    windowed.run_ffmpeg(["-f","lavfi","-i","testsrc2=size=160x120:rate=25:duration=2.4","-c:v","libx264",video])
    audio = tone(tmp_path,"reference.wav",seconds=2.4)
    document = {"source_language":"en","target_language":"es","segments":[{"start":0,"end":2.4,"text":"Hola"}]}
    speech_calls, render_calls = [], []

    def synthesize(**kwargs):
        import shutil
        speech_calls.append(kwargs)
        shutil.copyfile(audio,kwargs["output_path"])
        kwargs["output_path"].with_suffix(".timing.json").write_text(json.dumps([{"speed":1}]))

    def renderer(backend, source, sound, output, quality_overrides):
        render_calls.append(quality_overrides)
        first,last=quality_overrides["output_start_frame"],quality_overrides["output_end_frame"]
        assert quality_overrides["guidance_scale"] == 1.2 and quality_overrides["seed"] == 0
        windowed.run_ffmpeg(["-i",source,"-an","-vf",f"trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS","-c:v","libx264",output])
        output.with_suffix(".quality.json").write_text(json.dumps({"audit_available":True,"fallback_ranges":[[first,first+1]]}))

    monkeypatch.setattr(tts,"synthesize",synthesize)
    monkeypatch.setattr(streaming.lipsync,"run",renderer)
    monkeypatch.setattr(streaming.lipsync,"prepare",lambda *a,**kw:None)

    def run(root=tmp_path,media=video):
        return streaming.StreamJob(root,media,document,document,backend="latentsync",steps=40,
            tts_backend=voice_backend,options={"translation_profile":"quality"},quality_overrides={"guidance_scale":1.2,"seed":0},
            emit=lambda *a:None,window_seconds=1.2).run(audio,audio)

    first=run()
    assert len(speech_calls)==1 and len(render_calls)==2
    assert first["quality_report"]["source_mouth_frames"]==4
    second=run()
    assert len(speech_calls)==1 and len(render_calls)==2
    assert all(w["reused"] for w in second["windows"])
    assert second["quality_report"]["speech_lines"]==1
    (tmp_path/"stream-pieces/part-000-000.mp4").write_bytes(b"corrupt")
    third=run()
    assert len(speech_calls)==1 and len(render_calls)==3
    assert [w["reused"] for w in third["windows"]] == [False,True]
    assert abs(windowed.duration(tmp_path/"lipsynced.mp4")-2.4)<.001
    import shutil
    revision=tmp_path/"revision";revision.mkdir()
    shutil.copy2(video,revision/"input.mp4")
    shutil.copytree(tmp_path/"stream-pieces",revision/"stream-pieces")
    fourth=run(revision,revision/"input.mp4")
    assert len(speech_calls)==1 and len(render_calls)==3
    assert all(w["reused"] for w in fourth["windows"])


def test_speech_cache_invalidates_when_voice_settings_change(tmp_path):
    path = tone(tmp_path,"speech.wav")
    fingerprint = streaming._fingerprint({"voice":"speaker-1","profile":"quality"})
    streaming._record_output(path,fingerprint,{"timings":[]})
    assert streaming._cached_output(path,fingerprint)=={"timings":[]}
    changed = streaming._fingerprint({"voice":"speaker-2","profile":"quality"})
    assert streaming._cached_output(path,changed) is None
    path.write_bytes(b"corrupt")
    assert streaming._cached_output(path,fingerprint) is None


def test_pause_cleanup_preserves_a_recognized_quiet_word(tmp_path):
    rate=24000
    data=np.zeros(rate*2,dtype=np.float32)
    data[:6000]=.2;data[rate+12000:]=.2
    data[16800:21600]=.002  # quiet word inside what energy VAD calls silence
    path=tmp_path/'quiet-word.wav';sf.write(path,data,rate,subtype='FLOAT')
    tts._protect_speech(path,[(.7,.9)])
    removed=tts._compress_pauses(path,max_gap=.2)
    cleaned,_=sf.read(path,dtype='float32')
    assert removed>0
    assert ((cleaned>.0015)&(cleaned<.0025)).sum()>=4700


def test_word_protection_cannot_apply_to_different_audio(tmp_path):
    path=tone(tmp_path,'protected.wav')
    tts._protect_speech(path,[(0,.3)])
    assert tts._protected_speech(path)==[(0,.3)]
    tone(tmp_path,'protected.wav',amplitude=.1)
    assert tts._protected_speech(path)==[]
