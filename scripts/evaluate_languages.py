#!/usr/bin/env python3
"""Resumable, isolated GPU-service trials. No production jobs or model fallback.

Run inside a CPU control container with the jobs volume mounted. Inference is
performed by explicitly selected CUDA services. Each output keeps its request,
reference checksum, model report, independent recognition and acoustic review.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import unicodedata
import urllib.request

MODEL_REVISION = 'cdd3b911b1585e3f2dbc7775ef10f9926f58850a'
CODEC_REVISION = '3cd226ba2947efa357ef453bcad111b6eafba782'


def verified_synthesis(report, path, reference_sha):
    if (report.get('policy') != 'moss-tts-v1.5-cuda-v1'
            or report.get('model_revision') != MODEL_REVISION
            or report.get('codec_revision') != CODEC_REVISION
            or report.get('cpu_offload') is not False
            or report.get('devices') != {'language_model':'cuda', 'codec_encoder':'cuda', 'codec_decoder':'cuda'}
            or report.get('reference_sha256') != reference_sha
            or digest(path) != report.get('sha256')):
        raise ValueError('Unverified synthesis provenance')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    # Keep Devanagari vowel signs and combining marks; whitespace tokenization
    # and ASCII-only matching cannot fairly compare Japanese/Mandarin/Hindi.
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold()
                   if unicodedata.category(c)[0] in 'LNM')


def character_error_rate(expected, actual):
    expected, actual = normalized(expected), normalized(actual)
    if not expected:
        raise ValueError('Expected transcript is empty')
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j-1] + (left != right)))
        previous = current
    return previous[-1] / len(expected)


def post(base, endpoint, payload):
    request = urllib.request.Request(base.rstrip('/') + endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def save(path, value):
    pending = path.with_suffix('.pending.json')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def validate_manifest(manifest):
    languages = set(manifest['languages'])
    if not languages or not languages <= {'es', 'fr', 'de', 'pt', 'ja', 'zh', 'hi', 'ko'}:
        raise ValueError('Use a nonempty subset of explicitly supported MOSS trial languages')
    seen = set()
    for case in manifest['cases']:
        if case['id'] in seen or case['speaker'] not in manifest['references']:
            raise ValueError('Duplicate case or missing speaker reference')
        seen.add(case['id'])
        if set(case['texts']) != languages or not all(normalized(t) for t in case['texts'].values()):
            raise ValueError('Missing language text')
        if not 0 < case['end'] - case['start'] <= 35:
            raise ValueError('Invalid source duration')
    if set(manifest['timed_cases']) - seen:
        raise ValueError('Unknown timing case')


def trials(manifest, root):
    for language in manifest['languages']:
        for case in manifest['cases']:
            for mode in (['natural', 'timed'] if case['id'] in manifest['timed_cases'] else ['natural']):
                name = f"{language}-{case['id']}-{mode}"
                request = dict(text=case['texts'][language], language=language,
                    reference_path=manifest['references'][case['speaker']]['path'],
                    output_path=str(root / (name + '.wav')), seed=manifest['seed'],
                    style='neutral', decoding_profile='baseline')
                if mode == 'timed':
                    request['target_seconds'] = round(case['end'] - case['start'], 3)
                yield name, case, request


def review(qc_url, record):
    path = Path(record['request']['output_path'])
    expected_sha = record['synthesis']['report']['sha256']
    if digest(path) != expected_sha:
        raise ValueError('Generated audio checksum mismatch')
    recognized = post(qc_url, '/recognize', {'audio_path':str(path), 'language':record['language']})
    if recognized['audio_sha256'] != expected_sha or recognized.get('cpu_offload') is not False:
        raise ValueError('Invalid recognition provenance')
    record['recognition'] = recognized
    record['activity'] = post(qc_url, '/activity', {'audio_path':str(path)})
    record['acoustic_review'] = post(qc_url, '/quality', {'audio_path':str(path)})
    for analysis in (record['activity'], record['acoustic_review']):
        if analysis.get('audio_sha256') != expected_sha or analysis.get('cpu_offload') is not False:
            raise ValueError('Invalid acoustic review provenance')
    record['character_error_rate'] = character_error_rate(record['request']['text'], recognized['text'])
    record['status'] = 'measured; human review pending'
    record['human_review_required'] = ['meaning', 'native pronunciation', 'voice identity', 'prosody']
    # ASR is evidence, not an automatic language-independent pronunciation score.
    record['asr_review_needed'] = record['character_error_rate'] > .10
    return record


def run(args):
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    for reference in manifest['references'].values():
        if digest(reference['path']) != reference['sha256']:
            raise ValueError('Reference checksum mismatch')
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'manifest.json', manifest)
    ready = json.load(urllib.request.urlopen(args.moss_url.rstrip('/')+'/ready', timeout=30))
    if (ready.get('cpu_offload') is not False or ready.get('model_revision') != MODEL_REVISION
            or not set(manifest['languages']) <= set(ready.get('languages', []))):
        raise ValueError('CUDA service or experimental language opt-in unavailable')
    save(args.output / 'service.json', ready)
    started, jobs = time.time(), []
    # Serialize each GPU independently; recognition overlaps the next synthesis.
    with ThreadPoolExecutor(max_workers=1) as reviewers:
        for name, case, request in trials(manifest, args.output):
            result_path = args.output / (name + '.evaluation.json')
            record = json.loads(result_path.read_text()) if result_path.exists() else {}
            if (record.get('request') != request or record.get('source_start') != case['start']
                    or record.get('source_end') != case['end'] or record.get('speaker') != case['speaker']):
                record = {}
            if record.get('synthesis') and Path(request['output_path']).is_file():
                try:
                    verified_synthesis(record['synthesis']['report'], request['output_path'],
                        manifest['references'][case['speaker']]['sha256'])
                except ValueError:
                    record = {}
            else:
                record = {}
            if record.get('recognition') and record.get('status') == 'measured; human review pending':
                print(json.dumps({'case':name, 'status':'verified cached'}), flush=True)
                continue
            try:
                if not record:
                    print(json.dumps({'case':name, 'status':'synthesizing'}), flush=True)
                    record = {'request':request, 'language':request['language'], 'speaker':case['speaker'],
                        'source_start':case['start'], 'source_end':case['end'], 'english':case['english']}
                    record['synthesis'] = post(args.moss_url, '/synthesize', request)
                    report = record['synthesis']['report']
                    verified_synthesis(report, request['output_path'], manifest['references'][case['speaker']]['sha256'])
                    record['duration_ratio'] = report['audio_seconds'] / (case['end'] - case['start'])
                    record['status'] = 'synthesized; recognition pending'
                    save(result_path, record)
                jobs.append((name, result_path, record, reviewers.submit(review, args.qc_url, record.copy())))
            except Exception as exc:
                record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                save(result_path, record)
                print(json.dumps({'case':name, 'status':'failed', 'error':record['error']}), flush=True)
        for name, path, record, future in jobs:
            try:
                record = future.result()
            except Exception as exc:
                record.update(status='quality check failed', error=f'{type(exc).__name__}: {exc}')
            save(path, record)
            print(json.dumps({'case':name, 'status':record['status'], 'cer':record.get('character_error_rate'),
                'duration_ratio':record.get('duration_ratio')}), flush=True)
    records = [json.loads(p.read_text()) for p in sorted(args.output.glob('*.evaluation.json'))]
    save(args.output / 'summary.json', {'elapsed_seconds':time.time()-started, 'results':records,
        'accepted':False, 'next_gate':'Human listening, then individually rendered lip-sync trials; no combined stream yet.'})
    if any(r['status'] != 'measured; human review pending' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--moss-url', default='http://127.0.0.1:8110')
    parser.add_argument('--qc-url', default='http://127.0.0.1:8111')
    run(parser.parse_args())
