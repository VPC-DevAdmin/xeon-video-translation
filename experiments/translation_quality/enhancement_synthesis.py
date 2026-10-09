"""Exercise the actual post-change synthesis pipeline on an intact speech span."""
import argparse,json,shutil,time
from pathlib import Path
from app.config import settings
from app.pipeline import streaming


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--span',type=int,default=1)
    parser.add_argument('--line',type=int)
    parser.add_argument('--name',default='pipeline-voice-v1');parser.add_argument('--clauses',action='store_true')
    args=parser.parse_args();source=Path('/jobs/570c7924398c41a8bb026821e50e7848');out=Path('/jobs/quality-enhancements-oct9')/args.name
    out.mkdir(parents=True,exist_ok=True)
    transcription=json.loads((source/'transcript.json').read_text());translation=json.loads((source/'translation.json').read_text())
    spans=streaming.speech_spans(transcription['segments'],streaming.duration(source/'input.mp4'),
        max(settings.stream_span_gap_seconds,settings.tbdub_continuity_gap_seconds),settings.stream_span_pad_seconds)
    span=spans[args.span]
    if args.line is not None:
        row=transcription['segments'][args.line]
        span=streaming.Span(args.line,max(0.,round((row['start']-.12)*25)/25),
            round((row['end']+.2)*25)/25,[args.line],row.get('speaker'))
    target=out/f'span-{span.index:03d}.wav'
    began=time.perf_counter()
    streaming.synthesize_span(span,translation,transcription,source/'voice_reference.wav',target,'moss',
        {'translation_profile':'quality','pronunciations':{'VectorPath':'Vector Path'},
         'quality_enhancements':{'reference_selection':True,'speech_control':'controlled','clause_timing':args.clauses}})
    (out/'summary.json').write_text(json.dumps({'span':args.span,'seconds':time.perf_counter()-began,
        'source_start':span.start,'source_end':span.end,'output':str(target),'status':'completed'},indent=2))
    print('PIPELINE_COMPLETE',str(target),flush=True)


if __name__=='__main__':main()
