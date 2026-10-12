"""Generate and verify four voice-cloned turns before creating new motion."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from evaluate_languages import post, save, character_error_rate, verified_synthesis, digest
from experiments.longcat_studio.prepare import timeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--voice-url', default='http://127.0.0.1:8120')
    p.add_argument('--qc-url', default='http://127.0.0.1:8121')
    args = p.parse_args()
    plan = json.loads(args.plan.read_text()); args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'manifest.json', plan)
    ready = json.load(urllib.request.urlopen(args.voice_url + '/ready', timeout=30))
    if ready['cpu_offload'] or ready['devices']['language_model'] != 'cuda':
        raise RuntimeError('CUDA voice service required')
    for reference in plan['references'].values():
        if digest(reference['path']) != reference['sha256']:
            raise ValueError('Original voice reference changed')
    selected = []
    for turn in plan['turns']:
        attempts = []
        for seed in (42, 1051, 2089):
            audio = args.output / f"{turn['id']}-seed-{seed}.wav"
            record_path = audio.with_suffix('.evaluation.json')
            request = dict(text=turn['text'], language='en', reference_path=plan['references'][turn['speaker']]['path'],
                output_path=str(audio), target_seconds=turn['target_seconds'], seed=seed,
                style=plan['voice_style'], decoding_profile=plan['decoding_profile'])
            record = json.loads(record_path.read_text()) if record_path.exists() else {}
            if record.get('request') != request: record = {}
            if record.get('synthesis'):
                verified_synthesis(record['synthesis']['report'], audio, plan['references'][turn['speaker']]['sha256'])
            else:
                print(json.dumps(dict(turn=turn['id'], seed=seed, status='synthesizing')), flush=True)
                record = dict(request=request, language='en', speaker=turn['speaker'],
                    source_start=0, source_end=turn['target_seconds'], english=turn['text'])
                record['synthesis'] = post(args.voice_url, '/synthesize', request)
                verified_synthesis(record['synthesis']['report'], audio, plan['references'][turn['speaker']]['sha256'])
                save(record_path, record)
            if not record.get('recognition'):
                record['recognition'] = post(args.qc_url, '/recognize', dict(audio_path=str(audio), language='en'))
                record['activity'] = post(args.qc_url, '/activity', dict(audio_path=str(audio)))
                record['acoustic_review'] = post(args.qc_url, '/quality', dict(audio_path=str(audio)))
            for qc in (record['recognition'], record['activity'], record['acoustic_review']):
                if qc.get('audio_sha256') != record['synthesis']['report']['sha256'] or qc.get('cpu_offload') is not False:
                    raise ValueError('Unverified speech check')
            record['character_error_rate'] = character_error_rate(turn['text'], record['recognition']['text'])
            record['duration_error_seconds'] = record['synthesis']['report']['audio_seconds'] - turn['target_seconds']
            record['status'] = 'measured; listening pending'
            save(record_path, record); attempts.append(record)
            print(json.dumps(dict(turn=turn['id'], seed=seed, cer=record['character_error_rate'],
                duration_error=record['duration_error_seconds'], recognized=record['recognition']['text'])), flush=True)
            if record['character_error_rate'] <= .02 and abs(record['duration_error_seconds']) <= .1:
                break
        best = min(attempts, key=lambda q:(q['character_error_rate'], abs(q['duration_error_seconds'])))
        if best['character_error_rate'] > .08 or abs(best['duration_error_seconds']) > .15:
            raise RuntimeError('Speech failed content/duration gate; retain attempts and revise before animating')
        selected.append(best)
    actual = [r['synthesis']['report']['audio_seconds'] for r in selected]
    timings = timeline(plan['turns'], actual, plan['duration_seconds'], plan['lead_seconds'], plan['turn_gap_seconds'])
    save(args.output / 'selected-voices.json', dict(turns=timings, records=selected, audio_time_stretch=False,
        policy='native-english-conversation-v1', human_listening_pending=True))
    # File I/O is host-side; all resampling and channel composition are CUDA.
    import torch
    import soundfile as sf
    import torchaudio
    rate = 48000; length = rate * plan['duration_seconds']
    channels = {s:torch.zeros(length, device='cuda') for s in plan['references']}
    global_words = []
    for turn, record in zip(timings, selected):
        data, sr = sf.read(record['request']['output_path'], dtype='float32', always_2d=True)
        wave = torch.as_tensor(data, device='cuda').mean(1)
        if sr != rate: wave = torchaudio.functional.resample(wave, sr, rate)
        start = round(turn['start'] * rate)
        if start + wave.numel() > length: raise ValueError('Speech truncation is forbidden')
        channels[turn['speaker']][start:start + wave.numel()] += wave
        global_words += [dict(w, start=w['start'] + turn['start'], end=w['end'] + turn['start'],
                             speaker=turn['speaker']) for w in record['recognition']['words']]
    master = sum(channels.values())
    if master.abs().max() >= .999: raise ValueError('Master clips; do not silently alter voice gain')
    for speaker, wave in channels.items():
        sf.write(args.output / f'{speaker}-full.wav', wave.cpu().numpy(), rate, subtype='PCM_24')
    sf.write(args.output / 'conversation-master.wav', master.cpu().numpy(), rate, subtype='PCM_24')
    save(args.output / 'audio-timeline.json', dict(seconds=30, sample_rate=rate, samples=length,
        turns=timings, words=global_words, master_sha256=digest(args.output / 'conversation-master.wav'),
        channels={s:digest(args.output / f'{s}-full.wav') for s in channels}, composition_device='cuda'))


if __name__ == '__main__':
    main()
