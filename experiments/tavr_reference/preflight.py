"""Verify pose runs on CUDA and sample audio bytes match the approved voice takes."""
import json,wave
from pathlib import Path
import torch
import onnxruntime as ort
from blackwell import install
install()
from tavr.preprocess.masks import PersonBoxes,DWPose
from tavr.preprocess.media import read_still,fit_still,bucket_for
models=Path('/tavr-models/pretrained/Wan2.1-T2V-14B')
ort.preload_dlls()
boxes=PersonBoxes(str(models/'yolo11x.pt'),'cuda:0')
pose=DWPose(str(models/'dw-ll_ucoco_384.onnx'),boxes,'cuda:0')
assert 'CUDAExecutionProvider' in pose.session.get_providers()
root=Path('/evaluation/samples')
for item in json.loads((root/'samples.json').read_text()):
 p=root/item['name'];a=fit_still(read_still(str(p/'target.png')),bucket_for(read_still(str(p/'target.png'))))
 x=torch.from_numpy(a.copy()).permute(2,0,1).float().div(255)[None]
 keypoints=pose.keypoints(x)
 assert keypoints.shape==(1,133,3)
 assert int((keypoints[0,23:91,2]>.3).sum())>=10
 with wave.open(str(p/'target.wav')) as w:rate=w.getframerate();width=w.getsampwidth();actual=w.readframes(w.getnframes())
 for take in item['audio_takes']:
  with wave.open('/jobs/longcat-lightboard-oct12/'+take['take']+'-seed-42.wav') as w:expected=w.readframes(w.getnframes())
  offset=round(take['start']*rate)*width
  assert actual[offset:offset+len(expected)]==expected
 print(json.dumps(dict(name=item['name'],face_points=int((keypoints[0,23:91,2]>.3).sum()),audio_bytes_equal=True,pose_providers=pose.session.get_providers())),flush=True)
