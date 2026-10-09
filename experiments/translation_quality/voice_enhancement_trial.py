"""Whole-utterance voice A/B with independent content and timing evidence."""
import argparse
import json
from pathlib import Path
import tempfile
from app.config import settings
from app.pipeline import tts,tts_moss,reference_bank,clause_timing,speech_candidates,duration_gate,speech_quality


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source-job',default='570c7924398c41a8bb026821e50e7848')
    parser.add_argument('--output',type=Path,default=Path('/jobs/quality-enhancements-oct9/voices'))
    args=parser.parse_args();root=Path('/jobs')/args.source_job;out=args.output;out.mkdir(parents=True,exist_ok=True)
    translation=json.loads((root/'translation.json').read_text());transcript=json.loads((root/'transcript.json').read_text())
    source=root/'voice_reference.wav';refs={};rows=[]
    cases=[1]
    question=next((i for i,s in enumerate(translation['segments']) if '¿Qué es un modelo' in s['text']),None)
    if question is not None:cases.append(question)
    multi=next((i for i,s in enumerate(translation['segments']) if 2<=len(clause_timing.source_clauses(transcript['segments'],s['start'],s['end']))<=8 and s['end']-s['start']<=16),None)
    if multi is not None and multi not in cases:cases.append(multi)
    for index in cases:
        segment=translation['segments'][index];speaker=segment['speaker']
        groups=[s for s in transcript['segments'] if s.get('speaker')==speaker]
        if speaker not in refs:
            baseline=out/('baseline-'+speaker);baseline.mkdir(exist_ok=True)
            refs[speaker]={'baseline':tts._select_f5_reference(source,groups,baseline),
                'clean':reference_bank.select(source,transcript['segments'],speaker,out/('clean-'+speaker))}
        text=speech_candidates.spoken_text(segment['text'],{'VectorPath':'Vector Path'})
        source_activity=duration_gate.activity(out/'activity',source,segment['start'],segment['end'])
        source_quality=speech_quality.measure(out/'quality',source,segment['start'],segment['end'])
        plan=clause_timing.plan(out/'clauses',groups,segment['start'],segment['end'],text)
        for variant,reference_name,mode in [('baseline','baseline','baseline'),('clean-reference','clean','baseline'),
                                           ('controlled','clean','controlled'),('continuation','clean','continuation')]:
            reference,reference_text=refs[speaker][reference_name]
            for seed in [42,19,123]:
                path=out/f'line-{index:03d}-{variant}-{seed}.wav'
                row={'segment':index,'variant':variant,'seed':seed,'text':text,'file':path.name}
                try:
                    controls={} if mode=='baseline' else dict(decoding_profile='controlled',
                        mode='continuation' if mode=='continuation' else 'generation',reference_text=reference_text,
                        pauses=clause_timing.controls(text,plan))
                    delivery=speech_candidates.articulated_text(text) if seed!=42 else text
                    report=tts_moss.synthesize(delivery,'es',reference,path,style='neutral',
                        target_seconds=tts._moss_duration_target(segment,text,True) if seed==42 else None,seed=seed,controls=controls)
                    verification=speech_candidates.verify(path,'es',text)
                    target=duration_gate.activity(out/'activity',path)
                    quality=speech_quality.measure(out/'quality',path)
                    row.update(status='ok',model=report,verification=verification,
                        duration=duration_gate.assess(source_activity,target),
                        quality=speech_quality.assess(source_quality,quality,source_activity,target,'es'),
                        clauses=clause_timing.assess(plan,verification['qwen']['words']))
                except Exception as exc:row.update(status='failed',error=str(exc))
                rows.append(row);(out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
                print(index,variant,seed,row['status'],row.get('verification',{}).get('passed'),row.get('error',''),flush=True)
                # This pilot is bounded, not a new default candidate policy.
                if row.get('verification',{}).get('passed') and row.get('duration',{}).get('passed') and row.get('quality',{}).get('passed'):break


if __name__=='__main__':main()
