import pytest
from app.pipeline import streaming


@pytest.fixture
def reviewed(tmp_path):
    out = tmp_path / 'span-001.wav'
    out.write_bytes(b'reviewed voice')
    translation = {'segments': [{'start': 1.92, 'end': 3.7,
        'text': 'Y soy Chris Branch, de VectorPath.', 'spoken_start': 1.92, 'spoken_end': 3.731}]}
    timing = {'text': translation['segments'][0]['text'], 'start': .12,
              'placed_start': .12, 'speech_seconds': 1.811}
    streaming._record_output(out, 'old fingerprint with timing annotations', {'timings': [timing]})
    return out, translation


def reuse(out, translation):
    return streaming.synthesize_span(streaming.Span(1, 1.8, 3.76, [0]),
        translation, {}, out, out, 'moss', {}, reuse_reviewed_speech=True)


def test_render_retry_preserves_voice_bytes_without_synthesis(reviewed, monkeypatch):
    out, translation = reviewed
    def forbidden(**kwargs):
        pytest.fail('A render-only retry must keep its reviewed audio')
    monkeypatch.setattr(streaming.tts, 'synthesize', forbidden)
    assert reuse(out, translation).read_bytes() == b'reviewed voice'
    assert translation['segments'][0]['spoken_end'] == 3.731
    assert (out.parent / 'span-001-raw.timing.json').exists()


@pytest.mark.parametrize('mutation', ['audio', 'text', 'timing'])
def test_modified_reviewed_speech_fails_without_regenerating(reviewed, mutation):
    out, translation = reviewed
    if mutation == 'audio': out.write_bytes(b'corrupt voice')
    elif mutation == 'text': translation['segments'][0]['text'] = 'Changed words'
    else: translation['segments'][0]['start'] += .04
    with pytest.raises(RuntimeError, match='retry from TTS explicitly'):
        reuse(out, translation)
