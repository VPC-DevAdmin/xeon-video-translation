"""Isolated A/B excerpt renders. Run inside the branch trial backend container."""
import argparse
import json
from pathlib import Path
import time
from app.pipeline._lipsync import tbdub_client


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-job',default='570c7924398c41a8bb026821e50e7848')
    parser.add_argument('--output',type=Path,default=Path('/jobs/quality-enhancements-oct9/excerpts'))
    parser.add_argument('--cases',nargs='+',default=['001-000','003-007'])
    args=parser.parse_args();source=Path('/jobs')/args.source_job;args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case in args.cases:
        evidence=json.loads((source/'stream-pieces'/f'rendered-{case}.quality.json').read_text())
        from app.pipeline.streaming import speech_spans,render_windows,_cut_frames,_cut_audio
        from app.config import settings
        from app.pipeline.windowed import duration
        transcript=json.loads((source/'transcript.json').read_text())
        total=duration(source/'input.mp4')
        span_index,window_index=map(int,case.split('-'))
        spans=speech_spans(transcript['segments'],total,max(settings.stream_span_gap_seconds,settings.tbdub_continuity_gap_seconds),settings.stream_span_pad_seconds)
        windows=render_windows(spans[span_index],settings.stream_window_seconds,settings.window_overlap_seconds,'tbdub')
        s,e,left,right=windows[window_index]
        video=args.output/f'source-{case}.mp4';audio=args.output/f'audio-{case}.wav'
        _cut_frames(source/'input.mp4',left,right,total,video,lossless=True)
        _cut_audio(source/'stream-pieces'/f'span-{span_index:03d}.wav',left-spans[span_index].start,right-left,audio)
        for variant,controls in [('baseline',{}),('color',{'color_mode':'stable_skin'}),('tracked',{'crop_mode':'tracked','color_mode':'stable_skin'})]:
            output=args.output/f'{case}-{variant}.mp4';began=time.perf_counter()
            opts={k:evidence[k] for k in ('face_identity','output_start_frame','output_end_frame','seed')}
            opts['face_track_identity']=opts.pop('face_identity')
            opts.update(face_track_source=str(source/'input.mp4'),face_track_offset_frames=0,learned_video_checks=True,verify_pixels=True,**controls)
            # Track offset belongs to the input window, not its exported core.
            opts['face_track_offset_frames']=round(left*25)
            opts['output_start_frame']=round((s-left)*25)
            opts['output_end_frame']=round((e-left)*25)
            try:
                tbdub_client.run(video,audio,output,quality_overrides=opts)
                report=json.loads(output.with_suffix('.quality.json').read_text())
                rows.append({'case':case,'variant':variant,'status':'ok','seconds':time.perf_counter()-began,'report':report})
            except Exception as exc:
                rows.append({'case':case,'variant':variant,'status':'failed','error':str(exc)})
            (args.output/'results.json').write_text(json.dumps(rows,indent=2))
            print(case,variant,rows[-1]['status'],rows[-1].get('error',''),flush=True)


if __name__=='__main__':main()
