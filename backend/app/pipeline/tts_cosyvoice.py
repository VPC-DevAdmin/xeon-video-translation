"""Client for the independent CUDA-only quality voice service."""
import hashlib
import json
from pathlib import Path
import secrets
import urllib.error
import urllib.request
from ..config import settings

LANGUAGES = {'en', 'zh', 'ja', 'ko', 'de', 'es', 'fr', 'it', 'ru'}
POLICY = 'cosyvoice3-rl-cuda-v1'
REVISION = '29e01c4e8d000f4bcd70751be16fa94bf3d85a18'


def synthesize(text, language, reference, output, *, style='neutral', conditioning='cross_lingual', reference_text='', speed=1., seed=None):
    payload = {'text':text, 'language':language, 'reference_path':str(reference),
               'output_path':str(output), 'style':style, 'speed':speed,
               'conditioning':conditioning, 'reference_text':reference_text,
               'seed':secrets.randbelow(2**31) if seed is None else seed}
    request = urllib.request.Request(settings.tts_cosyvoice_url.rstrip('/')+'/synthesize',
        data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=settings.tts_cosyvoice_timeout_seconds) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'CosyVoice CUDA service rejected speech: {exc.read().decode()[:1000]}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'CosyVoice CUDA service unavailable: {exc}') from exc
    report = result.get('report') or {}
    path = Path(output)
    if (result.get('status') != 'ok' or result.get('output_path') != str(path)
        or report.get('policy') != POLICY or report.get('model_revision') != REVISION
        or report.get('cpu_offload') is not False or not path.is_file()
        or report.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise RuntimeError('Unverified CosyVoice output or incompatible GPU service')
    return report
