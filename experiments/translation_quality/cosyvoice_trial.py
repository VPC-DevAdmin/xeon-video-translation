"""Comparable CUDA speech trial via the shared-volume service.

The service stays warm. Fixed references, scripted lines and seeds are recorded.
Run from a container on the application network; paths must live under /jobs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--url',default='http://tts-cosyvoice:8000')
    parser.add_argument('--takes',type=int,default=1)
    parser.add_argument('--conditioning',choices=['cross_lingual','in_context'],default='cross_lingual')
    parser.add_argument('--style',choices=['neutral','conversational'],default='neutral')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for index,line in enumerate(manifest['lines']):
        for take in range(args.takes):
            output=args.output/f'line-{index:02d}-take-{take}.wav'
            payload={'text':line['text'],'language':manifest.get('language','es').lower(),
                     'reference_path':manifest['references'][line['speaker']]['audio'],
                     'output_path':str(output),'style':args.style,'conditioning':args.conditioning,
                     'reference_text':manifest['references'][line['speaker']].get('text',''),'seed':42+index*100+take}
            request=urllib.request.Request(args.url.rstrip('/')+'/synthesize',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(request,timeout=600) as response:
                    result=json.load(response)
                report=result['report']
                if report['sha256'] != hashlib.sha256(output.read_bytes()).hexdigest():
                    raise RuntimeError('Output hash mismatch')
                rows.append({**line,**report,'index':index,'take':take,'path':str(output),
                             'required_speed':report['audio_seconds']/line['slot_seconds'],
                             'rtf':report['generation_seconds']/report['audio_seconds']})
            except Exception as exc:
                rows.append({**line,'index':index,'take':take,'error':str(exc)})
            evidence={'manifest':manifest,'service':args.url,'style':args.style,'lines':rows,
                      'production_approved':False,'remaining_review':['complete content','voice identity','blind listening','duration fitting','full video']}
            (args.output/'report.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False))
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
