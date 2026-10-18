"""Compare diagnostic scores without pretending to certify perceptual quality."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',required=True);a=p.parse_args()
b=json.loads(Path(a.baseline).read_text());c=json.loads(Path(a.candidate).read_text())
for key in ('policy','syncnet_sha256','arcface_sha256','reference_sha256'):
    if b.get(key)!=c.get(key):raise ValueError('Incomparable benchmark: '+key)
base=b['rows'][0];rows=[]
for row in c['rows']:
    warnings=[];identity=row.get('identity',{});sync=row.get('sync',{})
    if row.get('error'):warnings.append(row['error'])
    if identity.get('coverage',0)<.95:warnings.append('Face coverage below 95%; inspect missed frames')
    if not sync.get('control_recovered'):warnings.append('Shift control failed or sync unassessed; do not correct alignment from this score')
    delta=lambda x,y: x-y if x is not None and y is not None else None
    rows.append({'label':row['label'],'identity_mean_delta':delta(identity.get('mean'),base.get('identity',{}).get('mean')),'identity_p05_delta':delta(identity.get('p05'),base.get('identity',{}).get('p05')),'best_offset_ms':sync.get('best_offset_ms'),'offset_change_ms':delta(sync.get('best_offset_ms'),base.get('sync',{}).get('best_offset_ms')),'warnings':warnings})
Path(a.out).write_text(json.dumps({'human_review_required':True,'absolute_sync_calibrated':False,'note':'Compare equivalent speaking content. Shift recovery validates sensitivity, not absolute offset calibration. No universal identity/naturalness threshold.','rows':rows},indent=2))
