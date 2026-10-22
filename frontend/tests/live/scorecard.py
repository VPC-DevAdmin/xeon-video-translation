"""Compare benchmark runs: baseline vs candidate, per case, metric by metric.

    python3 scorecard.py --baseline A/results --candidate B/results --out report-dir

Each directory is an assistant-e2e.cjs --out directory (summary.json). For every case
present in both, each metric's median across repeats is compared in its "better"
direction. --baseline may be given more than once (repeat runs of the same build):
the runs are pooled, and the spread between their medians is that metric's measured
drift. A change smaller than max(noise floor, drift) is reported as "same".
Small samples: the report shows n and every value, not a significance claim."""
import argparse, html, json, statistics
from pathlib import Path

# name: (better direction, noise floor in metric units, unit, what it measures)
METRICS = {
    'avOffsetAbsMs':        ('lower', 10, 'ms', 'Lip-sync error from server markers: |audio onset - flash presentation|'),
    'avOffsetSpreadMs':     ('lower', 10, 'ms', 'Marker offset spread p90-p10 (sync stability)'),
    'playoutSkewAbsMs':     ('lower', 10, 'ms', "Chrome's estimated audio/video playout skew"),
    'jitterBufferGapAbsMs': ('lower', 15, 'ms', 'Video minus audio jitter-buffer delay'),
    'presentationGapP99Ms': ('lower', 10, 'ms', 'p99 interval between presented frames (40 = perfect)'),
    'presentationGapMaxMs': ('lower', 20, 'ms', 'Longest visible hold'),
    'stutterPerMin':        ('lower', 0.5, '/min', 'Presented-frame gaps over 60 ms per minute'),
    'frameIntervalStdMs':   ('lower', 1, 'ms', 'Frame interval standard deviation'),
    'presentedFrameSkips':  ('lower', 1, 'frames', 'Frames decoded but never presented'),
    'freezes':              ('lower', 1, 'count', 'WebRTC freeze count'),
    'freezeSeconds':        ('lower', 0.05, 's', 'Total freeze duration'),
    'dropped':              ('lower', 1, 'frames', 'Dropped frames'),
    'fps':                  ('higher', 0.2, 'fps', 'Decoded frame rate'),
    'keyFrames':            ('lower', 2, 'count', 'Keyframes decoded (each is a several-times-larger burst)'),
    'qpMean':               ('lower', 1, 'QP', 'Mean H.264 quantizer (lower = more picture detail)'),
    'receivedKbps':         ('higher', 100, 'kbps', 'Received video bitrate'),
    'videoJitterBufferMs':  ('lower', 15, 'ms', 'Video jitter-buffer delay (latency cost)'),
    'audioConcealedPct':    ('lower', 0.1, '%', 'Audio concealed by packet-loss concealment'),
    'audioRateAdjustPct':   ('lower', 0.2, '%', 'Audio time-stretched by the jitter buffer'),
    'ackAudioMs':           ('lower', 50, 'ms', 'Speech end -> acknowledgement audio'),
    'replyEventMs':         ('lower', 150, 'ms', 'Speech end -> reply starts'),
    'replyAudioOnsetProxyMs': ('lower', 150, 'ms', 'Speech end -> reply audio heard'),
    'stalls':               ('lower', 1, 'frames', 'Server renderer stalls in a promised reply'),
    'serverFramesSkipped':  ('lower', 1, 'frames', 'Video ticks the server skipped (event-loop lateness)'),
    'loopLagP99Ms':         ('lower', 2, 'ms', 'Server event-loop wake-up lateness p99'),
    'loopLagMaxMs':         ('lower', 10, 'ms', 'Server event-loop worst lateness'),
    'renderRatio':          ('higher', 0.05, 'x', 'Renderer seconds of video per wall second'),
    'rendererOverheadMs':   ('lower', 5, 'ms', 'Renderer HTTP/transfer overhead per chunk'),
    'joinDeltaMax':         ('lower', 1, 'px', 'Largest sampled pixel change at a clip/idle join'),
    'replyEndingCutMax':    ('lower', 1, 'px', 'Largest reply-ending cut distance'),
}


def derived(m):
    m = dict(m)
    for source, target in (('avOffsetMs', 'avOffsetAbsMs'), ('playoutSkewMs', 'playoutSkewAbsMs'), ('jitterBufferGapMs', 'jitterBufferGapAbsMs')):
        if isinstance(m.get(source), (int, float)):
            m[target] = abs(m[source])
    return m


def load(directory):
    runs = json.loads((Path(directory) / 'summary.json').read_text())
    cases = {}
    for run in runs:
        cases.setdefault(run['name'], []).append({**run, 'metrics': derived(run['metrics'])})
    return cases


def med(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(values) if values else None


def drift(groups, case, name):
    """Largest difference between the medians of repeated baseline runs (0 with one)."""
    medians = [med([r['metrics'].get(name) for r in g.get(case, [])]) for g in groups]
    medians = [m for m in medians if m is not None]
    return max(medians) - min(medians) if len(medians) > 1 else 0.0


def compare(base, cand, groups=()):
    rows = []
    for case in sorted(set(base) & set(cand)):
        for name, (direction, floor, unit, meaning) in METRICS.items():
            a = [r['metrics'].get(name) for r in base[case]]
            b = [r['metrics'].get(name) for r in cand[case]]
            ma, mb = med(a), med(b)
            if ma is None or mb is None:
                continue
            delta = mb - ma
            observed = drift(groups, case, name)
            if abs(delta) < max(floor, observed):
                verdict = 'same'
            else:
                verdict = 'better' if (delta < 0) == (direction == 'lower') else 'worse'
            rows.append({'case': case, 'metric': name, 'unit': unit, 'meaning': meaning, 'better': direction,
                         'baseline': ma, 'candidate': mb, 'delta': delta,
                         'change_pct': (100 * delta / abs(ma)) if ma else None, 'verdict': verdict, 'drift': observed,
                         'baseline_values': a, 'candidate_values': b})
        rows.append({'case': case, 'metric': 'passed', 'baseline': sum(r['passed'] for r in base[case]),
                     'candidate': sum(r['passed'] for r in cand[case]), 'n_baseline': len(base[case]),
                     'n_candidate': len(cand[case]), 'verdict': 'info'})
    return rows


def fmt(v):
    return '—' if v is None else (f'{v:.1f}' if isinstance(v, float) else str(v))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True, action='append'); p.add_argument('--candidate', required=True); p.add_argument('--out', required=True)
    p.add_argument('--labels', default='baseline,candidate')
    a = p.parse_args()
    labels = a.labels.split(',')
    groups = [load(b) for b in a.baseline]
    pooled = {}
    for group in groups:
        for case, runs in group.items():
            pooled.setdefault(case, []).extend(runs)
    rows = compare(pooled, load(a.candidate), groups)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tally = {k: sum(r['verdict'] == k for r in rows) for k in ('better', 'worse', 'same')}
    (out / 'scorecard.json').write_text(json.dumps({'labels': labels, 'tally': tally, 'rows': rows}, indent=2))
    lines = [f'# Assistant benchmark: {labels[1]} vs {labels[0]}', '',
             f"better {tally['better']} · worse {tally['worse']} · same {tally['same']} (medians across repeats; small n, not significance)", '',
             f'| case | metric | {labels[0]} | {labels[1]} | change | baseline drift | verdict |', '|---|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['verdict'] == 'info':
            lines.append(f"| {r['case']} | passed | {r['baseline']}/{r['n_baseline']} | {r['candidate']}/{r['n_candidate']} | | | |")
            continue
        change = f"{r['delta']:+.1f} {r['unit']}" + (f" ({r['change_pct']:+.0f}%)" if r['change_pct'] is not None else '')
        mark = {'better': '✅ better', 'worse': '❌ worse', 'same': '· same'}[r['verdict']]
        lines.append(f"| {r['case']} | {r['metric']} | {fmt(r['baseline'])} | {fmt(r['candidate'])} | {change} | {fmt(r['drift'])} | {mark} |")
    (out / 'scorecard.md').write_text('\n'.join(lines) + '\n')
    body = ''.join(f"<tr class='{html.escape(r['verdict'])}'><td>{html.escape(r['case'])}</td><td title='{html.escape(r.get('meaning',''))}'>{html.escape(r['metric'])}</td>"
                   f"<td>{fmt(r['baseline'])}</td><td>{fmt(r['candidate'])}</td><td>{html.escape(r['verdict'])}</td></tr>" for r in rows)
    (out / 'scorecard.html').write_text("<!doctype html><meta charset='utf-8'><title>Assistant benchmark</title><style>body{font:15px system-ui;margin:32px}"
        "td,th{padding:4px 10px;border-bottom:1px solid #ddd}.better td:last-child{color:#0a7a32}.worse td:last-child{color:#b3261e}</style>"
        f"<h1>{html.escape(labels[1])} vs {html.escape(labels[0])}</h1><p>{tally}</p><table><tr><th>case</th><th>metric</th><th>{html.escape(labels[0])}</th>"
        f"<th>{html.escape(labels[1])}</th><th>verdict</th></tr>{body}</table>")
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
