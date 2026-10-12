"""Evidence-based dialogue preparation; never fabricates training or style data."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze_style(transcript):
    result = {}
    for speaker, name in [('S0', 'Seamus'), ('S1', 'Chris')]:
        turns = [s for s in transcript['segments'] if s['speaker'] == speaker]
        words = [re.findall(r"\b[\w']+\b", t['text']) for t in turns]
        seconds = sum(t['end'] - t['start'] for t in turns)
        text = ' '.join(t['text'] for t in turns).casefold()
        result[speaker] = dict(name=name, segments=len(turns), words=sum(map(len, words)),
            speaking_seconds=round(seconds, 3), words_per_minute=round(sum(map(len, words)) * 60 / seconds, 1),
            questions=sum('?' in t['text'] for t in turns),
            phrase_counts={p:len(re.findall(r'\b' + re.escape(p) + r'\b', text))
                           for p in ['great question', 'overall', 'right', 'okay', 'exactly', 'want to']},
            examples=[dict(start=t['start'], end=t['end'], text=t['text']) for t in turns])
    return dict(policy='source-transcript-style-evidence-v1', speakers=result,
        limitations=['One two-minute recording; observations describe this sample, not a comprehensive personal style model.',
                     'Diarization and word timestamps are estimates; fillers and transcription errors are not deliberately reproduced.'],
        writing_choices={'S0':'Frame the topic with a practical question; briefly paraphrase the answer to check understanding.',
                         'S1':'Acknowledge the question, explain the mechanism with concrete examples, then state its infrastructure consequence.'})


def timeline(turns, durations, duration=30, lead=.24, gap=.22, tail=.3):
    if len(turns) != len(durations) or not turns or min(durations) <= 0:
        raise ValueError('A measured duration is required for each turn')
    cursor = lead
    result = []
    for turn, seconds in zip(turns, durations):
        if turn['speaker'] not in {'S0', 'S1'} or not turn['text'].strip():
            raise ValueError('Invalid speaker or dialogue')
        result.append(dict(**turn, start=round(cursor, 6), end=round(cursor + seconds, 6)))
        cursor += seconds + gap
    if cursor - gap + tail > duration:
        raise ValueError('Native speech exceeds the delivery clock; regenerate rather than stretch or truncate it')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transcript', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads((Path(__file__).parent / 'conversation.json').read_text())
    if digest(args.source) != plan['source_sha256']:
        raise ValueError('Use the checksum-verified original recording')
    args.output.mkdir(parents=True, exist_ok=True)
    style = analyze_style(json.loads(args.transcript.read_text()))
    style.update(transcript_sha256=digest(args.transcript), source_sha256=plan['source_sha256'])
    (args.output / 'style-analysis.json').write_text(json.dumps(style, indent=2))
    (args.output / 'conversation.json').write_text(json.dumps(plan, indent=2))
    (args.output / 'script.txt').write_text('\n\n'.join(
        style['speakers'][t['speaker']]['name'] + ': ' + t['text'] for t in plan['turns']) + '\n')
    print(json.dumps({s:{k:v for k,v in q.items() if k != 'examples'} for s,q in style['speakers'].items()}))


if __name__ == '__main__':
    main()
