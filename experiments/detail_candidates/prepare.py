"""Seal prepared source/audio windows and create a bounded visual trial plan.

Input is a list of exact renderer requests from the existing pipeline. Keep its
tracked source, offsets, core range and frozen color/matte controls unchanged.
"""
import argparse
import json
from pathlib import Path

try:from .plan import POLICY,digest,validate,safe_name,path_inside
except ImportError:from plan import POLICY,digest,validate,safe_name,path_inside


def prepare(requests,root,output,kind='visual',speech_qc_url=None):
    cases=[]
    allowed={'video_path','audio_path','face_track_source','face_track_offset_frames','face_track_identity',
        'output_start_frame','output_end_frame','color_mode','crop_mode','stabilize_matte'}
    if kind=='voice':allowed={'text','language','reference_path'}
    for row in requests:
        if set(row)!={'id','payload'} or set(row['payload'])-allowed:raise ValueError('Use exact bounded renderer inputs')
        payload=dict(row['payload'])
        hashes={k:digest(path_inside(v,root)) for k,v in payload.items() if k.endswith('_path') or k=='face_track_source'}
        cases.append({'id':safe_name(row['id']),'payload':payload,'sha256':hashes})
    variants=[{'id':'baseline','controls':{'seed':42,'source_detail_strength':0}},
              {'id':'detail','controls':{'seed':42,'source_detail_strength':.35}},
              {'id':'alternate-seed','controls':{'seed':1051,'source_detail_strength':0}}]
    if kind=='voice':
        variants=[{'id':'baseline','engine':'moss','controls':{'seed':42,'style':'conversational'}},
                  {'id':'index-neutral','engine':'index','controls':{'seed':42,'duration_factor':1}},
                  {'id':'index-friendly','engine':'index','controls':{'seed':42,'duration_factor':1,
                    'emotion_strength':.6,'emotion_vector':[.15,0,0,0,0,0,0,.3]}}]
    result={'policy':POLICY,'kind':kind,'jobs_root':str(Path(root).resolve()),
        'output_dir':str(Path(output).resolve()),'baseline_variant':'baseline','cases':cases,
        'variants':variants}
    if speech_qc_url:result['speech_qc_url']=speech_qc_url
    return validate(result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('requests',type=Path)
    p.add_argument('--jobs-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--kind',choices=['visual','voice'],default='visual');p.add_argument('--speech-qc-url')
    p.add_argument('--plan',type=Path,required=True);args=p.parse_args()
    if args.plan.exists():raise ValueError('Use a new plan file')
    plan=prepare(json.loads(args.requests.read_text()),args.jobs_root,args.output_dir,args.kind,args.speech_qc_url)
    args.plan.parent.mkdir(parents=True,exist_ok=True);args.plan.write_text(json.dumps(plan,indent=2))
    print(args.plan)


if __name__=='__main__':main()
