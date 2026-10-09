"""Offline, CUDA-first THEval adapter for multi-speaker translated exports.

Run --help for required delivery artifacts. No serving configuration is changed.
CPU MediaPipe is deliberately isolated here to preserve FaceMesh definitions.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from metrics import (POLICY,THEVAL_REVISION,FACEX_REVISION,FACEX_WEIGHTS_REVISION,
                     LIPS,NAMES,digest,windows_for,distribution,landmark_metrics,head_metric,aggregate)


def probe(path):
    raw = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,nb_frames','-of','json',str(path)])
    s = json.loads(raw)['streams'][0]
    from fractions import Fraction
    if Fraction(s['avg_frame_rate']) != 25 or not s.get('nb_frames'):
        raise ValueError('Benchmark requires an explicit 25 FPS delivery frame grid')
    return int(s['nb_frames']),int(s['width']),int(s['height'])


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)


def load_decoder(path):
    spec = importlib.util.spec_from_file_location('benchmark_cuda_decoder',path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.SequentialCudaDecoder


def require_revision(path, expected):
    actual = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(path),'diff','--name-only'],text=True).strip()
    if actual != expected or dirty:
        raise ValueError(f'Unexpected or modified evaluation source: {path}')


class Evaluator:
    def __init__(self, cache):
        import torch
        import torch.nn.functional as F
        import pyiqa
        import mediapipe as mp
        from facexlib.detection import init_detection_model
        from huggingface_hub import hf_hub_download
        from silero_vad import load_silero_vad
        from network import FaceXFormer
        import torchvision
        from unittest.mock import patch
        self.torch,self.F,self.mp = torch,F,mp
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; neural scoring does not fall back to CPU')
        self.quality = {}
        for key,model in [('global_aesthetic','topiq_iaa'),('mouth_quality','musiq'),('face_quality','topiq_nr-face')]:
            print('Loading CUDA',model,flush=True)
            self.quality[key] = pyiqa.create_metric(model,device='cuda').eval()
        print('Loading CUDA face detector and head pose',flush=True)
        self.detector = init_detection_model('retinaface_resnet50',half=False,device='cuda',model_rootpath=str(cache/'torch/hub/pyiqa'))
        checkpoint = hf_hub_download('kartiknarayan/facexformer','ckpts/model.pt',
                                    revision=FACEX_WEIGHTS_REVISION)
        # Every backbone tensor is loaded strictly from the released checkpoint.
        # Avoid downloading an unrelated ImageNet initialization that is overwritten.
        with patch('network.models.facexformer.swin_b',lambda weights=None: torchvision.models.swin_b(weights=None)):
            self.pose_model = FaceXFormer().cuda().eval()
        self.pose_model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict_backbone'],strict=True)
        self.vad = load_silero_vad().to('cuda').eval()
        modules = [*self.quality.values(),self.pose_model,self.detector,self.vad,
                   self.quality['face_quality'].net.face_helper.face_det,
                   self.quality['face_quality'].net.face_helper.face_parse]
        for module in modules:
            if any(p.device.type != 'cuda' for p in module.parameters()):
                raise RuntimeError('A neural scoring model was loaded outside CUDA')
        files = {str(p.relative_to(cache)):digest(p) for p in cache.rglob('*')
                 if p.is_file() and p.suffix in ('.pth','.pt','.bin','.safetensors')}
        import silero_vad
        vad_weights = Path(silero_vad.__file__).parent/'data/silero_vad.jit'
        files['silero_vad/data/silero_vad.jit'] = digest(vad_weights)
        manifest = cache/'weights-sha256.json'
        if manifest.exists():
            old = json.loads(manifest.read_text())
            for name,sha in old.items():
                if files.get(name) != sha:
                    raise ValueError(f'Evaluation checkpoint changed or disappeared: {name}')
        write_json(manifest,files)
        self.assets = files

    def audio(self,path,frames):
        from silero_vad import get_speech_timestamps
        torch,F = self.torch,self.F
        raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vn','-ac','1','-ar','16000',
                                       '-f','f32le','pipe:1'])
        wave = np.frombuffer(raw,dtype='<f4').copy()
        # A few samples of codec padding are allowed; missing timeline audio is not.
        if len(wave)/16000 < frames/25-.05:
            raise ValueError('Audio does not cover the delivery timeline')
        tensor = torch.from_numpy(wave).cuda()
        with torch.inference_mode():
            segments = get_speech_timestamps(tensor,self.vad,sampling_rate=16000,return_seconds=True)
            rms = F.pad(tensor,(400,400)).unfold(0,800,800).square().mean(-1).sqrt().cpu().numpy()
        speech = np.zeros(frames,dtype=bool)
        for seg in segments:
            speech[int(seg['start']*25):min(frames,int(seg['end']*25)+1)] = True
        volume = np.interp(np.arange(frames)/25,np.arange(len(rms))*.05,rms)
        return speech,volume

    def poses(self,images):
        torch,F = self.torch,self.F
        batches=[];indices=[];centers=[]
        for i,rgb in enumerate(images):
            bgr = np.ascontiguousarray(rgb[:,:,::-1])
            with torch.inference_mode():
                faces = self.detector.detect_faces(bgr,conf_threshold=.8)
            if len(faces) == 0:
                continue
            # Select the largest detection inside the exact active-speaker ROI.
            face = max(faces,key=lambda f:(f[2]-f[0])*(f[3]-f[1]))
            x1,y1,x2,y2 = map(int,face[:4]);h,w = rgb.shape[:2]
            x1,y1,x2,y2 = max(0,x1),max(0,y1),min(w,x2),min(h,y2)
            if x2<=x1 or y2<=y1:
                continue
            img = torch.from_numpy(np.ascontiguousarray(rgb[y1:y2,x1:x2])).cuda().permute(2,0,1)[None].float()/255
            img = F.interpolate(img,(224,224),mode='bicubic',align_corners=False,antialias=True)
            mean = img.new_tensor([.485,.456,.406])[None,:,None,None]
            std = img.new_tensor([.229,.224,.225])[None,:,None,None]
            batches.append((img-mean)/std);indices.append(i);centers.append([(x1+x2)/2,(y1+y2)/2])
        result = np.full((len(images),5),np.nan)
        if batches:
            with torch.inference_mode():
                x = torch.cat(batches)
                task = torch.full((len(x),),2,device='cuda',dtype=torch.long)
                labels = {'headpose':torch.zeros(len(x),3,device='cuda')}
                pose = self.pose_model(x,labels,task)[1].cpu().numpy()*180/np.pi
            result[indices,:3] = pose;result[indices,3:] = centers
        return result

    def quality_scores(self,key,images):
        torch = self.torch
        result=[]
        # Single-frame quality inference preserves native mouth crop sizes and
        # avoids upstream's batch-dependent black padding and memory growth.
        with torch.inference_mode():
            for image in images:
                if image is None:
                    result.append(None);continue
                tensor = torch.from_numpy(np.ascontiguousarray(image)).cuda().permute(2,0,1)[None].float()/255
                try:
                    score = self.quality[key](tensor).detach().cpu().reshape(-1)
                except AssertionError as exc:
                    if key=='face_quality' and 'No face detected' in str(exc):
                        result.append(None);continue
                    raise
                result.append(float(score[0]) if len(score) else None)
        return result

    def window(self,scene,crops,speech,volume,window_id):
        # Scene quality is computed while scene batches are still on CUDA.
        # The bounded crop buffer is the only image copy used by CPU FaceMesh.
        n = len(crops);points=[];mouths=[]
        with self.mp.solutions.face_mesh.FaceMesh(static_image_mode=False,max_num_faces=1,
                    refine_landmarks=True,min_detection_confidence=.5,min_tracking_confidence=.5) as mesh:
            for rgb in crops:
                result = mesh.process(rgb)
                if not result.multi_face_landmarks:
                    points.append(np.full((478,3),np.nan));mouths.append(None);continue
                a = np.array([[p.x,p.y,p.z] for p in result.multi_face_landmarks[0].landmark])
                points.append(a)
                h,w = rgb.shape[:2];xy = a[LIPS,:2]*[w,h]
                x1,y1 = np.maximum(xy.min(axis=0).astype(int)-10,0)
                x2,y2 = np.minimum(xy.max(axis=0).astype(int)+10,[w,h])
                mouths.append(rgb[y1:y2,x1:x2] if x2>x1 and y2>y1 else None)
        points = np.array(points)
        metrics = landmark_metrics(points,speech,volume)
        metrics['global_aesthetic'] = distribution(scene,n)
        for key,imgs in [('face_quality',crops),('mouth_quality',mouths)]:
            print('window',window_id,key,flush=True)
            scores = self.quality_scores(key,imgs)
            metrics[key] = distribution(scores,n)
        # Head inference uses groups of four to keep CUDA/host allocations bounded.
        poses = np.concatenate([self.poses(crops[i:i+4]) for i in range(0,n,4)])
        metrics['head_motion_dynamics'] = head_metric(poses)
        return metrics


def evaluate_video(evaluator,decoder_type,path,audio_path,windows,out,identity,limit=None):
    torch,F = evaluator.torch,evaluator.F
    decoder = decoder_type(path);frames=len(decoder)
    speech,volume = evaluator.audio(audio_path,frames)
    rows=[];cursor=0;wi=0;buffer=[];scene=[];began=time.perf_counter()
    selected = windows[:limit] if limit else windows
    while cursor<frames and wi<len(selected):
        batch = decoder.read(min(4,frames-cursor))
        for frame in batch:
            if wi >= len(selected):
                break
            w = selected[wi];index=cursor;cursor+=1
            if not w['start_frame']<=index<w['end_frame']:
                continue
            x,y,size = w['rois'][index-w['start_frame']]
            cropped = F.interpolate(frame[None,:,y:y+size,x:x+size].float(),(512,512),
                                     mode='bilinear',align_corners=False,antialias=True).round().byte()
            buffer.append(cropped[0].permute(1,2,0).cpu().numpy())
            with torch.inference_mode():
                score = evaluator.quality['global_aesthetic'](frame[None].float()/255)
            scene.append(float(score.detach().cpu().reshape(-1)[0]))
            if cursor == w['end_frame']:
                metrics = evaluator.window(scene,buffer,speech[w['start_frame']:w['end_frame']],
                                           volume[w['start_frame']:w['end_frame']],w['id'])
                row = {'id':w['id'],'start_seconds':w['start_frame']/25,'end_seconds':w['end_frame']/25,
                       'frames':len(buffer),'metrics':metrics}
                rows.append(row)
                write_json(out,{'identity':identity,'rows':rows,'aggregate':aggregate(rows),
                    'status':'running','seconds':time.perf_counter()-began})
                print(path.name,'completed window',w['id'],flush=True)
                wi+=1;buffer=[];scene=[]
        del batch
    if len(rows)!=len(selected):
        raise RuntimeError('Decoder did not cover every planned window')
    result = {'identity':identity,'rows':rows,'aggregate':aggregate(rows),'status':'complete',
              'seconds':time.perf_counter()-began,'decoder_audit':decoder.audit(),
              'assessed_timeline_frames':sum(r['frames'] for r in rows),'total_video_frames':frames,
              'partial_run':bool(limit and limit<len(windows))}
    write_json(out,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True,help='Exact delivery_source.mp4 frame grid')
    parser.add_argument('--source-audio',type=Path,required=True,help='Original English input on the same seconds timeline')
    parser.add_argument('--baseline',type=Path,help='Earlier translated export on the identical frame grid')
    parser.add_argument('--quality-report',type=Path,required=True)
    parser.add_argument('--visual-review',type=Path,required=True)
    parser.add_argument('--delivery-review',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=Path('/cache'))
    parser.add_argument('--decoder-module',type=Path,default=Path('/app/app/decoder.py'))
    parser.add_argument('--theval-root',type=Path,default=Path('/opt/THEval'))
    parser.add_argument('--facex-root',type=Path,default=Path('/opt/facexformer'))
    parser.add_argument('--max-windows',type=int,help='Explicitly partial smoke run')
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows<1:
        parser.error('--max-windows must be positive')
    args.output.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True)
    # No private production model volume is mounted or modified.
    os.environ['TORCH_HOME'] = str(args.cache/'torch')
    os.environ['HF_HOME'] = str(args.cache/'huggingface')
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['XDG_CACHE_HOME'] = str(args.cache/'xdg')
    require_revision(args.theval_root,THEVAL_REVISION);require_revision(args.facex_root,FACEX_REVISION)
    quality = json.loads(args.quality_report.read_text())
    visual = json.loads(args.visual_review.read_text())
    delivery = json.loads(args.delivery_review.read_text())
    target_hash,source_hash = digest(args.video),digest(args.source)
    if visual.get('video_sha256')!=target_hash or visual.get('source_sha256')!=source_hash or delivery.get('final_sha256')!=target_hash:
        raise ValueError('Reports do not belong to these exact candidate/source files')
    shape = probe(args.video)
    for path in [args.source,*([args.baseline] if args.baseline else [])]:
        if probe(path)!=shape:
            raise ValueError('Candidate, reference and baseline frame grids differ')
    frames,width,height = shape
    windows = windows_for(quality,frames,width,height)
    evaluator = Evaluator(args.cache)
    decoder_type = load_decoder(args.decoder_module)
    identity = {'policy':POLICY,'theval_revision':THEVAL_REVISION,'facex_revision':FACEX_REVISION,
        'facex_weights_revision':FACEX_WEIGHTS_REVISION,'decoder_sha256':digest(args.decoder_module),
        'quality_report_sha256':digest(args.quality_report),'model_sha256':evaluator.assets,
        'devices':{'decode':'cuda','quality_models':'cuda','head_pose':'cuda','face_detector':'cuda',
                   'vad':'cuda','landmarks':'cpu (offline MediaPipe reference adapter)'},
        'adapter_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
        'runtime_freeze':subprocess.check_output(['python','-m','pip','freeze'],text=True).splitlines(),
        'gpu':str(evaluator.torch.cuda.get_device_properties(0)),
        'cuda_runtime':evaluator.torch.version.cuda,'torch_version':evaluator.torch.__version__,
        'crop_size':512,'fps':25,'partial_run':bool(args.max_windows and args.max_windows<len(windows))}
    datasets={}
    specs = [('source',args.source,args.source_audio)]
    if args.baseline:specs.append(('baseline',args.baseline,args.baseline))
    specs.append(('candidate',args.video,args.video))
    for name,path,audio in specs:
        print('Evaluating',name,path,flush=True)
        datasets[name] = evaluate_video(evaluator,decoder_type,path,audio,windows,args.output/(name+'.json'),
            {**identity,'video_sha256':digest(path),'audio_input_sha256':digest(audio)},args.max_windows)
    result = {'policy':POLICY,'datasets':datasets,'perceptual_quality_certified':False,
        'official_theval_leaderboard_comparable':False,'overall_score':None,
        'overall_score_reason':'No calibrated matched Spanish ground truth; translation changes phonemes and prosody.',
        'adaptations':['Active-speaker tracked crops resized to 512px; global aesthetics uses full scene.',
            'Shared refined FaceMesh tracking instead of four inconsistent upstream mesh passes.',
            'PyTorch CUDA RetinaFace replaces TensorFlow RetinaFace for head crops.',
            'Sequential audited NVDEC replaces whole-video CPU/random-access decoding.',
            'Correct RGB input replaces upstream lip_sync.py RGB/BGR swap.',
            'Single native-sized mouth scoring removes upstream batch-dependent black padding.',
            'No missing-detection zero scores or transitions across missed landmark frames.',
            'CUDA Silero and RMS replace CPU audio neural/DSP passes.'],
        'delivery_checks':{'provenance_verified':True,'summary':{k:delivery[k] for k in delivery if k.endswith('_lines')},
            'syncnet':[{'start_seconds':w['start_frame']/25,'end_seconds':w['end_frame']/25,
                        **w['learned_diagnostics']['sync']} for w in visual['windows']],
            'handoffs':visual.get('handoffs',[]),'review_seconds':visual.get('review_seconds',[])}}
    write_json(args.output/'benchmark.json',result)
    from report import render
    render(result,args.output/'review.html',args.video)
    print('Report:',args.output/'review.html',flush=True)


if __name__=='__main__':
    main()
