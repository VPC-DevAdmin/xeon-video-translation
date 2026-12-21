"""Warm, CUDA-only TBDub Student serving, with pre-encode full-scene compositing."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from functools import lru_cache
from fractions import Fraction

from .geometry import select_roi
from .tensors import match_color, composite, preprocess_video

SOURCE_REVISION = '19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3'
POLICY = 'tbdub-student-gpu-v3'
WEIGHTS_REVISION = 'b1ac43698859d35bca475301834be9d6133472e2'
STUDENT_SHA256 = '4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6'


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],text=True))


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''): h.update(data)
    return h.hexdigest()


def checksum_tensor(tensor):
    """Opt-in parity evidence; host transfer is excluded from normal serving."""
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


@lru_cache(maxsize=128)
def _media_checksum(path, signature):
    value = checksum(path)
    if media_signature(Path(path)) != signature:
        raise RuntimeError('Input changed while computing its content checksum')
    return value


def media_signature(path):
    stat = path.stat()
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)


def media_checksum(path):
    return _media_checksum(str(path.resolve()), media_signature(path))


def validate_weights(root):
    manifest=json.loads((root/'download-manifest.json').read_text())
    published = next((item for item in manifest if item['repo'] == 'TaoLiveAIGC/TBDub'), None)
    if published is None or published['revision'] != WEIGHTS_REVISION or published['files']['tbdub_student.safetensors']['sha256'] != STUDENT_SHA256:
        raise RuntimeError('TBDub manifest does not describe the validated Student release')
    for item in manifest:
        if len(item['revision'])!=40: raise RuntimeError('Unpinned model revision')
        directory=root/'hubert-large-ll60k' if item['repo']=='facebook/hubert-large-ll60k' else root
        for name,evidence in item['files'].items():
            if name=='tbdub_teacher.safetensors': continue
            if checksum(directory/name)!=evidence['sha256']: raise RuntimeError(f'Model checksum mismatch: {name}')
    return manifest


@lru_cache(maxsize=4)
def tracks_for(path, size, modified):
    from .track_cache import read
    cached=read(os.environ.get('MODEL_CACHE_DIR','/models'),media_checksum(Path(path)),
        int(os.environ.get('LATENTSYNC_LANDMARK_SMOOTH_WINDOW','5')))
    if cached is not None:return cached
    url=os.environ.get('FACE_TRACK_SERVICE_URL','http://lipsync-latentsync:8000')
    req=urllib.request.Request(url+'/faces/identities',data=json.dumps({'video_path':path}).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=3600) as response: return json.load(response)


class Engine:
    def __init__(self):
        import torch
        import inference
        from diffsynth.models import tbdub_dit
        if not torch.cuda.is_available(): raise RuntimeError('TBDub requires CUDA; CPU fallback is disabled')
        if os.environ.get('TBDUB_ENCODER','legacy') not in ('legacy','cuda'):
            raise ValueError('TBDUB_ENCODER must be legacy or cuda')
        torch.cuda.set_device(0)
        from .foreground import FaceParser
        self.face_parser=FaceParser()
        tbdub_dit.FLASH_ATTN_3_AVAILABLE=False
        tbdub_dit.FLASH_ATTN_2_AVAILABLE=False
        tbdub_dit.SAGE_ATTN_AVAILABLE=False
        root=Path(os.environ.get('TBDUB_CHECKPOINT_DIR','/models/tbdub-oct8'))
        started=time.perf_counter()
        self.weights=validate_weights(root)
        revision=Path('/opt/TBDub/SOURCE_REVISION').read_text().strip()
        if revision!=SOURCE_REVISION: raise RuntimeError('TBDub source revision mismatch')
        self.args=inference.parse_args(['--video','/jobs/placeholder.mp4','--audio','/jobs/placeholder.wav',
            '--checkpoint-dir',str(root),'--inference-mode','student','--cropped-input','--no-cpu-offload','--motion-from-latents','--seed','42'])
        self.pipeline,self.embedding=inference.build_pipeline(self.args)
        self.pipeline.preprocess_video = preprocess_video
        from .cache import ConditioningCache, install_conditioning_cache
        self.conditioning = ConditioningCache(int(os.environ.get('TBDUB_CACHE_MB','512')) * 1024**2)
        self.source_key = None
        self.chunk_index = 0
        install_conditioning_cache(self)
        self.audit_devices()
        torch.cuda.synchronize()
        self.load_seconds=time.perf_counter()-started
        self.gpu=torch.cuda.get_device_name(0)
        self.gpu_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','')) or None

    def audit_devices(self):
        from collections import Counter
        report={}
        for name in ('dit','vae','hubert_processor'):
            devices=Counter(str(p.device) for p in getattr(self.pipeline,name).parameters())
            if not devices or any(not d.startswith('cuda') for d in devices): raise RuntimeError(f'{name} moved to CPU: {devices}')
            report[name]=dict(devices)
        return report

    def render(self, req):
        import torch
        import torch.nn.functional as F
        from .decoder import SequentialCudaDecoder
        started=time.perf_counter()
        source=Path(req.video_path)
        audio=Path(req.audio_path)
        output=Path(req.output_path)
        info=probe(source)
        video=next(s for s in info['streams'] if s['codec_type']=='video')
        if Fraction(video['avg_frame_rate'])!=25: raise ValueError('Prepare source at 25 fps')
        if any(float(s.get('rotation',0))!=0 for s in video.get('side_data_list',[])) or float(video.get('tags',{}).get('rotate',0)):
            raise ValueError('Normalize display rotation before rendering')
        audio_seconds=float(probe(audio)['format']['duration'])
        count=round(audio_seconds*25)
        if not 1<=count<=450 or abs(count/25-audio_seconds)>.002: raise ValueError('Render windows must fit the 25 fps grid and be at most 18 seconds')
        first,last=req.output_start_frame, req.output_end_frame if req.output_end_frame is not None else count
        if not 0<=first<last<=count: raise ValueError('Invalid output core frame range')
        track_source=Path(req.face_track_source or source)
        stat=track_source.stat()
        tracks=tracks_for(str(track_source),stat.st_size,(stat.st_mtime_ns,stat.st_ctime_ns))
        roi,identity,presence=select_roi(tracks,req.face_track_identity,req.face_track_offset_frames,count,video['width'],video['height'])
        frame_rois=None
        if getattr(req,'crop_mode','fixed')=='tracked':
            from .geometry import tracked_rois
            frame_rois=tracked_rois(tracks,identity,req.face_track_offset_frames,count,video['width'],video['height'],roi)
        self.source_key = (SOURCE_REVISION, STUDENT_SHA256, str(self.pipeline.torch_dtype),
                           media_checksum(source), media_checksum(track_source), tuple(roi), count)
        if frame_rois is not None:self.source_key+=('tracked-v1',tuple(map(tuple,frame_rois)))
        audio_key = ('hubert', media_checksum(audio))
        cached_inputs = self.conditioning.get(('crops', self.source_key))
        cache_before = self.conditioning.audit()
        def decoder():
            return SequentialCudaDecoder(source)
        x,y,size=roi
        with torch.inference_mode():
            if cached_inputs is None:
                dec=decoder()
                if len(dec)<count: raise ValueError('Source is shorter than driving audio; source looping is prohibited')
                crop_batches=[]
                prepared_count=0
                while prepared_count<count:
                    tensor=dec.read(min(4,count-prepared_count))
                    if tensor.device.type!='cuda' or tensor.shape[1]!=3: raise RuntimeError('NVDEC did not return CUDA planar RGB')
                    if frame_rois is None:
                        crop=F.interpolate(tensor[:,:,y:y+size,x:x+size].float(),size=(512,512),mode='bilinear',align_corners=False,antialias=True)
                    else:
                        crop=torch.cat([F.interpolate(tensor[i:i+1,:,b:b+s,a:a+s].float(),(512,512),
                            mode='bilinear',align_corners=False,antialias=True) for i,(a,b,s) in enumerate(frame_rois[prepared_count:prepared_count+len(tensor)])])
                    crop_batches.append(crop.round().clamp(0,255).byte())
                    prepared_count+=len(tensor)
                crops=torch.cat(crop_batches,dim=0)
                del crop_batches
                preprocessing_decode=dec.audit()
                del dec
                self.conditioning.put(('crops', self.source_key), {'crops': crops, 'audit': preprocessing_decode})
            else:
                crops = cached_inputs['crops']
                preprocessing_decode = {**cached_inputs['audit'], 'reused_exact_source': True}
        prepared=time.perf_counter()
        # Follow the upstream Student V1.1 latent carry and first-clip preroll.
        # Padding repeats the last real frame for conditioning only; it never
        # invents source motion or changes the exported timeline.
        stride, motion=72,5
        chunks=max(1,(count+stride-1)//stride)
        references=torch.cat([crops[:1].expand(motion,-1,-1,-1),crops,crops[-1:].expand(chunks*stride-count,-1,-1,-1)],dim=0)
        motion_video=preprocess_video(references[:motion],self.pipeline.torch_dtype,self.pipeline.device)[0]
        motion_latents=None
        motion_context=None
        if getattr(req,'motion_context_path',None):
            context=Path(req.motion_context_path)
            if (req.motion_context_sha256!=checksum(context)
                or req.motion_source_sha256!=media_checksum(track_source)
                or req.motion_face_identity!=identity):
                raise ValueError('Generated motion context differs from source or speaker identity')
            context_decoder=SequentialCudaDecoder(context)
            start=req.motion_context_start_frame
            if start+motion>len(context_decoder):raise ValueError('Generated motion context lacks five real frames')
            index=0;values=[]
            while index<start+motion:
                n=min(4,start+motion-index);batch=context_decoder.read(n)
                lo=max(0,start-index)
                if lo<n:values.append(batch[lo:])
                index+=n
            x0,y0,s0=frame_rois[0] if frame_rois is not None else roi
            carried=torch.cat(values)[:,:,y0:y0+s0,x0:x0+s0]
            carried=F.interpolate(carried.float(),(512,512),mode='bilinear',align_corners=False,antialias=True).round().byte()
            motion_video=preprocess_video(carried,self.pipeline.torch_dtype,self.pipeline.device)[0]
            motion_context={'policy':'generated-pixel-motion-context-v1','context_sha256':req.motion_context_sha256,
                'source_sha256':req.motion_source_sha256,'identity':identity,'frames':motion,
                'start_frame':start,'device':'cuda','decoder_audit':context_decoder.audit()}
            del context_decoder,carried,values,batch
        hubert=self.conditioning.get(audio_key)
        segments=[]
        torch.cuda.reset_peak_memory_stats()
        progress_path=output.with_suffix('.progress.json')
        output.parent.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode():
            for i in range(chunks):
                self.chunk_index = i
                _,result=self.pipeline(ref_video=references[i*stride:i*stride+77],start_idx=i*stride-motion,
                    audio_npy_path=None,audio_wav_path=str(audio),hubert_feat=hubert,per_chunk_audio=False,
                    prompt='',prompt_emb=self.embedding,motion_video=motion_video,motion_latents=motion_latents,
                    height=512,width=512,num_frames=77,motion_latents_num_frames=2,ref_cfg_scale=2.,audio_cfg_scale=6.,
                    num_inference_steps=2,sigma_shift=1.,seed=req.seed+i,use_dynamic_cfg=False,cfg_merge=False,
                    replace_border_latents=True,replace_border_latents_width=1,replace_border_each_step=False,decode_output=False)
                if hubert is None:
                    hubert=result.get('hubert_feat')
                    if hubert is not None:
                        self.conditioning.put(audio_key, hubert)
                latents=result['latents']
                motion_video=None
                motion_latents=latents[:,:,-2:].clone()
                segments.append(latents if i==0 else latents[:,:,2:])
                progress_path.write_text(json.dumps({'phase':'denoise','progress':.8*(i+1)/chunks,'chunks':chunks,'completed_chunks':i+1}))
            latents=torch.cat(segments,dim=2)
            del segments,result,motion_latents
            self.pipeline.load_models_to_device(['vae'])
            decoded=self.pipeline.vae.decode(latents,device=self.pipeline.device,tiled=False,tile_size=(32,32),tile_stride=(16,16))
            # Quantize exactly where the upstream PIL conversion quantizes.
            generated=((decoded[0].permute(1,0,2,3)[motion:motion+count].float()+1)/2*255).clamp(0,255).byte()
            del decoded,latents
            if len(generated)!=count: raise RuntimeError('Model decoded an incomplete timeline')
            from .diagnostics import temporal_audit, appearance_audit
            temporal = temporal_audit(generated, crops, first, last)
            appearance = appearance_audit(generated, crops, first, last)
            learned=None
            if getattr(req,'learned_video_checks',False):
                from .learned_diagnostics import evaluate
                learned=evaluate(generated,crops,audio,first,last)
            from .foreground import masks, POLICY as compositing_policy, WEIGHTS_SHA256 as parser_sha
            cached_parsing=self.conditioning.get(('face-parsing',parser_sha,self.source_key))
            source_parse_seconds=0.
            if cached_parsing is None:
                source_parsing,source_parse_seconds=self.face_parser.parse(crops)
                self.conditioning.put(('face-parsing',parser_sha,self.source_key),source_parsing)
            else:source_parsing=cached_parsing
            generated_parsing,generated_parse_seconds=self.face_parser.parse(generated)
            source_detail=None
            face_masks,source_support=masks(source_parsing,generated_parsing)
            if getattr(req,'stabilize_matte',False):
                from .foreground import stabilize_masks
                face_masks,source_support=stabilize_masks(face_masks,frame_rois or [roi]*count)
            from .foreground import FACE_CLASSES, LIP_CLASSES
            lip_pixels=torch.isin(source_parsing,source_parsing.new_tensor(LIP_CLASSES)) | torch.isin(generated_parsing,generated_parsing.new_tensor(LIP_CLASSES))
            core_lips=lip_pixels[first:last]
            core_alpha=face_masks[first:last,0]
            partial_lips=int(((core_alpha < 1) & core_lips).sum())
            if partial_lips:
                raise ValueError('Head matte cuts through rendered lips; review this shot before rendering')
            mouth_compositing={'lip_pixels':int(core_lips.sum()),
                'partially_blended_lip_pixels':partial_lips,
                'minimum_lip_alpha':float(core_alpha[core_lips].min()) if bool(core_lips.any()) else None,
                'internal_beard_feather':False,'exterior_only_feather':True}
            face_coverage=torch.isin(source_parsing,source_parsing.new_tensor(FACE_CLASSES)).float().mean((1,2))
            if bool((face_coverage[first:last]<.02).any()):
                raise ValueError('Source face segmentation is unreliable; review this shot before rendering')
            color_parameters=None
            if getattr(req,'color_mode','baseline')=='stable_skin':
                from .tensors import stable_color_parameters
                color_parameters=stable_color_parameters(generated,crops)
            if getattr(req,'source_detail_strength',0)>0:
                # Freeze baseline color matching before transferring texture.
                # Re-fitting its global statistics afterward would also change
                # the protected mouth's colors, despite an opaque mouth mask.
                from .detail import preserve
                from .tensors import apply_color_parameters
                corrected=[]
                for i in range(0,count,4):
                    batch=generated[i:i+4].float()/255
                    if color_parameters is None:values=match_color(batch,crops[i:i+4].float()/255)
                    else:values=apply_color_parameters(batch,tuple(p[i:i+4] for p in color_parameters))
                    corrected.append((values*255).byte())
                generated,source_detail=preserve(crops,torch.cat(corrected),source_parsing,generated_parsing,req.source_detail_strength)
                del corrected
                color_parameters={'already_matched':True}
                source_detail['baseline_color_fit_frozen']=True
                temporal=temporal_audit(generated,crops,first,last)
                appearance=appearance_audit(generated,crops,first,last,source_labels=source_parsing)
                if getattr(req,'learned_video_checks',False):learned=evaluate(generated,crops,audio,first,last)
            speech = None
            if getattr(req, 'export_speech_patch', False):
                from .speech import export
                # Freeze the same color fit for the patch and the QC preview.
                generated = torch.cat([self._corrected(generated,crops,j,min(4,count-j),color_parameters)
                                       for j in range(0,count,4)])
                color_parameters = {'already_matched': True}
                path = output.with_suffix('.speech.npz')
                start = req.face_track_offset_frames + first
                export(path, generated[first:last], core_lips, source_parsing[first:last],
                       (frame_rois or [roi]*count)[first:last], start)
                speech = {'start':start, 'frames':last-first, 'sha256':checksum(path)}
            inferred=time.perf_counter()
            generated_sha256 = checksum_tensor(generated) if getattr(req,'verify_pixels',False) or os.environ.get('TBDUB_VERIFY_PIXELS','0') == '1' else None
            compositing_decode=self._encode(decoder(),generated,crops,roi,first,last,output,video['width'],video['height'],frame_rois,color_parameters,face_masks,source_support)
            devices=self.audit_devices()
            torch.cuda.synchronize()
        report={'decoder_audit':{'preprocessing':preprocessing_decode,'compositing':compositing_decode},'temporal_diagnostics':temporal,'appearance_diagnostics':appearance,'seed':req.seed,'audit_available':True,'renderer':'tbdub','variant':'student','steps':2,'experimental':True,
            'policy':POLICY,'source_revision':SOURCE_REVISION,'weights_revision':WEIGHTS_REVISION,'checkpoint_sha256':STUDENT_SHA256,'face_identity':identity,'face_presence':presence,'roi':roi,
            'tracking_tail_padding_frames':max(0,req.face_track_offset_frames+count-tracks['frames']),
            'frames':last-first,'input_frames':count,'output_start_frame':first,'output_end_frame':last,'fallback_ranges':[],
            'preprocessing':'NVDEC + batched CUDA crop, resize and model normalization; no PIL round trip','color_matching':'CUDA Lab; upstream statistical match','encoding':'full-scene NVENC; no intermediate face encode',
            'attention':'PyTorch CUDA SDPA','cpu_offload':False,'devices':devices,'gpu':self.gpu,
            'prepare_seconds':prepared-started,'inference_seconds':inferred-prepared,'wall_seconds':time.perf_counter()-started,
            'encode_seconds':time.perf_counter()-inferred,
            'generated_sha256':generated_sha256,'conditioning_cache':self.conditioning.audit(),
            'cache_hits_this_render':self.conditioning.hits-cache_before['hits'],
            'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved()}
        report.update({'crop_mode':getattr(req,'crop_mode','fixed'),'color_mode':getattr(req,'color_mode','baseline'),
            'frame_rois':frame_rois,'learned_diagnostics':learned,'compositing_policy':compositing_policy,
            'mouth_compositing':mouth_compositing,'motion_context':motion_context,
            'source_detail':source_detail,
            'matte_stabilization':bool(getattr(req,'stabilize_matte',False)),
            'face_parser':{**self.face_parser.audit(),'source_seconds':source_parse_seconds,
                'generated_seconds':generated_parse_seconds,'source_parse_reused':cached_parsing is not None,
                'minimum_source_face_coverage':float(face_coverage[first:last].min())}})
        if speech is not None:report['speech_patch']=speech
        if getattr(req,'encoded_video_checks',False):
            from types import SimpleNamespace
            from .export_review import review
            checked=review(SimpleNamespace(video_path=str(output),source_path=str(source),audio_path=str(audio),
                source_first_frame=first,audio_offset_frames=first,cut_frames=[],
                windows=[{'start_frame':0,'end_frame':last-first,'roi':roi,
                    'frame_rois':None if frame_rois is None else frame_rois[first:last]}]),self.face_parser)
            report['encoded_diagnostics']={**checked['windows'][0],
                'policy':checked['policy'],'scope':checked['scope'],'device':checked['device'],
                'cpu_offload':False,'video_sha256':checked['video_sha256'],
                'seconds':checked['seconds'],'perceptual_quality_certified':False}
        output.with_suffix('.quality.json').write_text(json.dumps(report,indent=2))
        progress_path.write_text(json.dumps({'phase':'completed','progress':1.0}))
        return report


    def _encode(self, decoder, generated, crops, roi, first,last,output,width,height,frame_rois=None,color_parameters=None,face_masks=None,source_support=None):
        if os.environ.get('TBDUB_ENCODER','legacy') == 'cuda':
            return self._encode_cuda(decoder,generated,crops,roi,first,last,output,width,height,frame_rois,color_parameters,face_masks,source_support)
        import torch
        command=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
            '-r','25','-i','pipe:0','-an','-c:v','h264_nvenc','-preset','p7','-tune','hq','-rc','vbr','-cq','16','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart']
        tmp=output.with_name(output.stem+'.encoding.mp4')
        command.append(str(tmp))
        count=0
        with output.with_suffix('.encode.log').open('wb') as errors:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=errors)
            try:
                while count<last:
                    n=min(4,last-count)
                    source=decoder.read(n)
                    full=self._composite_batch(source,generated,crops,roi,count,n,frame_rois,color_parameters,face_masks,source_support)
                    lo=max(0,first-count)
                    if lo<n: process.stdin.write(full[lo:].permute(0,2,3,1).contiguous().cpu().numpy().tobytes())
                    count+=n
                process.stdin.close()
                if process.wait(timeout=120): raise RuntimeError('NVENC encoding failed; see encode log')
                actual=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(tmp)],text=True).strip())
                if actual!=last-first: raise RuntimeError('Encoded core has the wrong frame count')
                os.replace(tmp,output)
                return decoder.audit()
            finally:
                if process.poll() is None: process.kill(); process.wait(timeout=10)
                tmp.unlink(missing_ok=True)

    @staticmethod
    def _corrected(generated,crops,count,n,color_parameters):
        refs=crops[count:count+n].float()/255
        batch=generated[count:count+n].float()/255
        if isinstance(color_parameters,dict) and color_parameters.get('already_matched'):
            corrected=generated[count:count+n]
        elif color_parameters is None:corrected=(match_color(batch,refs)*255).byte()
        else:
            from .tensors import apply_color_parameters
            corrected=(apply_color_parameters(batch,tuple(p[count:count+n] for p in color_parameters))*255).byte()
        return corrected

    def _composite_batch(self,source,generated,crops,roi,count,n,frame_rois,color_parameters,face_masks=None,source_support=None):
        corrected=self._corrected(generated,crops,count,n,color_parameters)
        alpha=None if face_masks is None else face_masks[count:count+n]
        support=None if source_support is None else source_support[count:count+n]
        if frame_rois is None:return composite(source,corrected,roi,face_mask=alpha,source_support=support)
        from .tensors import composite_tracked
        return composite_tracked(source,corrected,frame_rois[count:count+n],alpha,support)

    def _encode_cuda(self, decoder, generated, crops, roi, first,last,output,width,height,frame_rois=None,color_parameters=None,face_masks=None,source_support=None):
        from .encoder import GpuEncoder
        writer = GpuEncoder(output,width,height)
        count = 0
        try:
            while count < last:
                n = min(4,last-count)
                source = decoder.read(n)
                full = self._composite_batch(source,generated,crops,roi,count,n,frame_rois,color_parameters,face_masks,source_support)
                lo = max(0,first-count)
                if lo < n:
                    writer.write(full[lo:])
                count += n
            writer.finish(last-first)
            return {**decoder.audit(),'encoder':'PyNvVideoCodec CUDA input',
                    'raw_frame_host_transfer_bytes':0,'packets':writer.packets}
        finally:
            writer.abort()
