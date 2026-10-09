"""Decode only handoff crops for a before/after comparison on the source grid."""
import argparse
import json
from pathlib import Path
from app.config import settings
from app.pipeline.delivery_visual import handoffs_for
from app.pipeline._lipsync.tbdub_client import review_video
from app.pipeline.delivery_review import video_packets

parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args()
root=args.root;report=json.loads((root/'quality_report.json').read_text())
first=report['windows'][0]['audit']['roi']
result=review_video(root/'final.mp4',root/'delivery_source.mp4',root/'delivery_audio.wav',
    [{'start_frame':0,'end_frame':1,'roi':first}],cut_frames=report.get('source_cut_frames',[]),
    handoffs=handoffs_for(report,video_packets(root/'final.mp4')['frames']))
(root/'handoff_boundary_review.json').write_text(json.dumps(result,indent=2))
print(json.dumps([{'start_frame':r['start_frame'],'detail_pop_frames':r['appearance_transition']['review_frames'],
    'maximum_ratio_step':r['appearance_transition']['maximum_ratio_step']} for r in result['handoffs']],indent=2))
