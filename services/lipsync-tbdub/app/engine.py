"""Warm, CUDA-only TBDub Student serving, with pre-encode full-scene compositing."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
from functools import lru_cache
from fractions import Fraction

from .geometry import select_roi, lower_face, upper_limit
from .tensors import match_color, match_face_color, fade_weights, blend_weights, composite, preprocess_video, crop_square

SOURCE_REVISION = '19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3'
# The Student is the fast 2-step distillation; the Teacher is the full model (guided, many steps).
# The Teacher keeps the speaker's own lip colour and shape and invents fewer teeth, at ~8x the time.
VARIANT = os.environ.get('TBDUB_VARIANT', 'student')
if VARIANT not in ('student', 'teacher'):
    raise ValueError('TBDUB_VARIANT must be student or teacher')
COMPILED = os.environ.get('TBDUB_COMPILE', '0') == '1'
STEPS = 2 if VARIANT == 'student' else int(os.environ.get('TBDUB_TEACHER_STEPS', '16'))
if not 1 <= STEPS <= 60:
    raise ValueError('TBDUB_TEACHER_STEPS must be between 1 and 60')
POLICY = f'tbdub-{VARIANT}-gpu-v3'
WEIGHTS_REVISION = 'b1ac43698859d35bca475301834be9d6133472e2'
STUDENT_SHA256 = '4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6'
TEACHER_SHA256 = 'e73483dfde3b960d3d22f85e356c378067ccd3cff81f3b668d92167b8de605d0'
CHECKPOINT_SHA256 = STUDENT_SHA256 if VARIANT == 'student' else TEACHER_SHA256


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
    if published is None or published['revision'] != WEIGHTS_REVISION or published['files']['tbdub_student.safetensors']['sha256'] != STUDENT_SHA256 or published['files']['tbdub_teacher.safetensors']['sha256'] != TEACHER_SHA256:
        raise RuntimeError('TBDub manifest does not describe the validated release')
    for item in manifest:
        if len(item['revision'])!=40: raise RuntimeError('Unpinned model revision')
        directory=root/'hubert-large-ll60k' if item['repo']=='facebook/hubert-large-ll60k' else root
        for name,evidence in item['files'].items():
            # Only the checkpoint this worker loads is hashed.
            if name==('tbdub_teacher.safetensors' if VARIANT=='student' else 'tbdub_student.safetensors'): continue
            if checksum(directory/name)!=evidence['sha256']: raise RuntimeError(f'Model checksum mismatch: {name}')
    return manifest


@lru_cache(maxsize=4)
def tracks_for(path, size, modified):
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
        tbdub_dit.FLASH_ATTN_3_AVAILABLE=False
        tbdub_dit.FLASH_ATTN_2_AVAILABLE=False
        tbdub_dit.SAGE_ATTN_AVAILABLE=False
        root=Path(os.environ.get('TBDUB_CHECKPOINT_DIR','/models/tbdub-oct8'))
        started=time.perf_counter()
        self.weights=validate_weights(root)
        revision=Path('/opt/TBDub/SOURCE_REVISION').read_text().strip()
        if revision!=SOURCE_REVISION: raise RuntimeError('TBDub source revision mismatch')
        self.args=inference.parse_args(['--video','/jobs/placeholder.mp4','--audio','/jobs/placeholder.wav',
            '--checkpoint-dir',str(root),'--inference-mode',VARIANT,'--cropped-input','--no-cpu-offload','--motion-from-latents','--seed','42'])
        self.pipeline,self.embedding=inference.build_pipeline(self.args)
        if COMPILED:
            # Each transformer block as one compiled graph: the same weights and sampling, about 15% less model time.
            # The arithmetic is fused differently, so pixels differ from the plain model by rounding (under 1 level of 255 on average).
            if not (shutil.which('cc') or shutil.which('gcc')): raise RuntimeError('TBDUB_COMPILE=1 needs a C compiler in the image')
            for block in self.pipeline.dit.blocks: block.module=torch.compile(block.module)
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
        self.fade_in=int(getattr(req,'fade_in_frames',0) or 0)
        if not 0<=first<last<=count: raise ValueError('Invalid output core frame range')
        track_source=Path(req.face_track_source or source)
        stat=track_source.stat()
        tracks=tracks_for(str(track_source),stat.st_size,(stat.st_mtime_ns,stat.st_ctime_ns))
        roi,identity,presence=select_roi(tracks,req.face_track_identity,req.face_track_offset_frames,count,video['width'],video['height'])
        # Close-ups (crop larger than the 512 px render) take only mouth and jaw from the model.
        self.mouth_discs=lower_face(tracks,identity,req.face_track_offset_frames,count)  # where the mouth is, for blends
        decision=roi
        if getattr(req,'paste_decision_frames',None):
            # Decided on the whole span, so its windows do not switch between the two ways of pasting.
            try: decision=select_roi(tracks,identity,req.paste_decision_offset_frames or 0,req.paste_decision_frames,video['width'],video['height'])[0]
            except ValueError: decision=roi
        # Only mouth and jaw are taken from the render at every face size: a whole pasted square
        # is a shade off the footage around it (4% darker on a plain wall, 10 Dec 2026) and shows
        # as a box. TBDUB_LOWER_FACE_ABOVE=512 restores the whole square for crops up to 512 px.
        self.lower_face=self.mouth_discs if max(roi[2],decision[2])>int(os.environ.get('TBDUB_LOWER_FACE_ABOVE','0')) and os.environ.get('TBDUB_LOWER_FACE','1')=='1' else None
        # Above the nose tip the source's own skin texture is kept (the restorer speckles it).
        self.upper_limit=upper_limit(tracks,identity,req.face_track_offset_frames,count) if self.lower_face is not None and os.environ.get('TBDUB_UPPER_LIMIT','1')=='1' else None
        self.source_key = (SOURCE_REVISION, CHECKPOINT_SHA256, STEPS, str(self.pipeline.torch_dtype),
                           media_checksum(source), media_checksum(track_source), tuple(roi), count)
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
                    crop=F.interpolate(crop_square(tensor,roi).float(),size=(512,512),mode='bilinear',align_corners=False,antialias=True)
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
        student=VARIANT=='student'
        stride, motion=72,(5 if student else 0)
        # The Teacher has no preroll: its first clip is 77 frames and each later clip adds 72.
        chunks=max(1,(count+stride-1)//stride) if student else 1+max(0,-(-(count-77)//stride))
        covered=chunks*stride if student else 77+stride*(chunks-1)
        references=torch.cat([crops[:1].expand(motion,-1,-1,-1),crops,crops[-1:].expand(max(0,covered-count),-1,-1,-1)],dim=0)
        motion_video=preprocess_video(references[:motion],self.pipeline.torch_dtype,self.pipeline.device)[0] if student else None
        motion_latents=None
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
                    height=512,width=512,num_frames=77,motion_latents_num_frames=2,ref_cfg_scale=2.,audio_cfg_scale=float(os.environ.get('TBDUB_AUDIO_CFG','6.')),
                    num_inference_steps=STEPS,sigma_shift=1. if student else 5.,seed=req.seed+i if student else req.seed,use_dynamic_cfg=not student,cfg_merge=not student,
                    replace_border_latents=True,replace_border_latents_width=1,replace_border_each_step=not student,decode_output=False)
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
            inferred=time.perf_counter()
            generated_sha256 = checksum_tensor(generated) if getattr(req,'verify_pixels',False) or os.environ.get('TBDUB_VERIFY_PIXELS','0') == '1' else None
            restoration=None
            painted=generated
            # Close-ups enlarge the 512 px render; a restoration pass supplies the missing fine detail.
            if self.lower_face is not None and os.environ.get('FACE_RESTORE_URL'):
                painted,restoration=self._restore(generated,output,roi)
            # The first frames of the core as a file of their own: the join with the window
            # before is blended into those alone, and the rest is never encoded a second time.
            head=int(getattr(req,'head_frames',0) or 0)
            head_path=output.with_name(output.stem+'.head.mp4')
            head_path.unlink(missing_ok=True)
            if not (0<head<last-first and self.fade_in==0): head=0
            if head:
                self._encode(decoder(),painted,crops,roi,first,first+head,head_path,video['width'],video['height'])
            compositing_decode=self._encode(decoder(),painted,crops,roi,first+head,last,output,video['width'],video['height'])
            # Frames just past the core, rendered with this window's look: the next window
            # cross-fades from them so the join is not a one-frame switch.
            trail=min(int(getattr(req,'trail_frames',0) or 0),count-last)
            trail_path=output.with_name(output.stem+'.trail.mp4')
            trail_path.unlink(missing_ok=True)
            if trail>0:
                fade,self.fade_in=self.fade_in,0
                self._encode(decoder(),painted,crops,roi,last,last+trail,trail_path,video['width'],video['height'])
                trail_path.with_suffix('.discs.json').write_text(json.dumps([[float(v) for v in d] for d in self.mouth_discs[last:last+trail]]))
                self.fade_in=fade
            del painted
            devices=self.audit_devices()
            torch.cuda.synchronize()
        report={'decoder_audit':{'preprocessing':preprocessing_decode,'compositing':compositing_decode},'temporal_diagnostics':temporal,'appearance_diagnostics':appearance,'seed':req.seed,'audit_available':True,'renderer':'tbdub','variant':VARIANT,'steps':STEPS,'experimental':True,
            'policy':POLICY,'source_revision':SOURCE_REVISION,'weights_revision':WEIGHTS_REVISION,'checkpoint_sha256':CHECKPOINT_SHA256,'face_identity':identity,'face_restoration':restoration,'paste_region':'whole crop' if self.lower_face is None else 'mouth and jaw disc' if self.upper_limit is None else 'mouth and jaw disc; above the nose tip the fine skin texture is the source\'s','face_presence':presence,'roi':roi,
            'tracking_tail_padding_frames':max(0,req.face_track_offset_frames+count-tracks['frames']),
            'frames':last-first,'head_frames':head,'fade_in_frames':self.fade_in,'trail_frames':max(0,trail),'input_frames':count,'output_start_frame':first,'output_end_frame':last,'fallback_ranges':[],
            'preprocessing':'NVDEC + batched CUDA crop, resize and model normalization; no PIL round trip','color_matching':'CUDA Lab; upstream statistical match' if self.lower_face is None or os.environ.get('TBDUB_FACE_TONE','1')!='1' else 'CUDA Lab; jaw and cheek region matched to the source frame','encoding':'full-scene NVENC; no intermediate face encode',
            'attention':'PyTorch CUDA SDPA','compiled':COMPILED,'cpu_offload':False,'devices':devices,'gpu':self.gpu,
            'prepare_seconds':prepared-started,'inference_seconds':inferred-prepared,'wall_seconds':time.perf_counter()-started,
            'encode_seconds':time.perf_counter()-inferred,
            'generated_sha256':generated_sha256,'conditioning_cache':self.conditioning.audit(),
            'cache_hits_this_render':self.conditioning.hits-cache_before['hits'],
            'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved()}
        output.with_suffix('.quality.json').write_text(json.dumps(report,indent=2))
        progress_path.write_text(json.dumps({'phase':'completed','progress':1.0}))
        return report


    def _restore(self, generated, output, roi):
        """Ask the restoration service for a detailed 1024 px version of the render.

        Never fails the render: if the service is down or slow the plain render is used
        and the report says so.
        """
        import numpy as np
        import torch
        from .tensors import add_restored_detail, mouth_interior_mask
        started=time.perf_counter()
        source=output.with_suffix('.restore-in.npy'); target=output.with_suffix('.restore-out.npy')
        url=os.environ['FACE_RESTORE_URL'].rstrip('/'); size=int(os.environ.get('FACE_RESTORE_SIZE','1024'))
        timeout=float(os.environ.get('FACE_RESTORE_TIMEOUT','300'))
        try:
            restored=None
            if os.environ.get('FACE_RESTORE_TRANSFER','direct')=='direct' and os.environ.get('FACE_RESTORE_KEEP')!='1':
                # The frames travel in the request and response: the same bytes as the
                # files on the job volume, without the time it takes to write and read them.
                count,_,height,width=generated.shape
                request=urllib.request.Request(f'{url}/restore-frames?frames={count}&height={height}&width={width}&size={size}',
                    data=generated.cpu().numpy().tobytes(),headers={'Content-Type':'application/octet-stream'})
                try:
                    with urllib.request.urlopen(request,timeout=timeout) as response:
                        service=json.loads(response.headers['X-Restore-Report'])
                        # Straight into one buffer: reading the 600 MB reply in pieces and
                        # joining them copied it twice more.
                        if int(response.headers.get('Content-Length') or -1)!=count*3*size*size: raise RuntimeError('restoration returned a different timeline')
                        body=bytearray(count*3*size*size); view=memoryview(body); got=0
                        while got<len(body):
                            read=response.readinto(view[got:])
                            if not read: break
                            got+=read
                    if got!=len(body): raise RuntimeError('restoration returned a different timeline')
                    restored=torch.frombuffer(body,dtype=torch.uint8).view(count,3,size,size).to(generated.device)
                    service['transfer']='direct'
                except urllib.error.HTTPError as error:
                    if error.code not in (404,405): raise  # an older restorer: use the files
            if restored is None:
                np.save(source,generated.cpu().numpy())
                request=urllib.request.Request(url+'/restore',
                    data=json.dumps({'input_path':str(source),'output_path':str(target),'size':size}).encode(),
                    headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=timeout) as response:
                    service=json.load(response)
                restored=torch.from_numpy(np.load(target)).to(generated.device)
                service['transfer']='files'
            if restored.shape[0]!=generated.shape[0] or restored.shape[1]!=3:
                raise RuntimeError('restoration returned a different timeline')
            strength=float(os.environ.get('FACE_RESTORE_STRENGTH','1.0'))
            protect=lambda i: mouth_interior_mask(generated[i:i+8],self.lower_face[i:i+8],roi) if os.environ.get('FACE_RESTORE_PROTECT_MOUTH','0')=='1' else None
            painted=torch.cat([add_restored_detail(generated[i:i+8],restored[i:i+8],strength,protect=protect(i)) for i in range(0,len(generated),8)])
            inside=float(os.environ.get('FACE_RESTORE_MOUTH_STRENGTH','1.0'))
            if inside<1 and os.environ.get('FACE_RESTORE_PROTECT_MOUTH','0')!='1':
                kept=torch.cat([add_restored_detail(generated[i:i+8],restored[i:i+8],strength,protect=mouth_interior_mask(generated[i:i+8],self.lower_face[i:i+8],roi)) for i in range(0,len(generated),8)])
                painted=(painted.float()*inside+kept.float()*(1-inside)).round().clamp(0,255).to(painted.dtype)
            return painted,{'applied':True,'strength':strength,'detail_only':True,'mouth_interior':'kept as rendered' if os.environ.get('FACE_RESTORE_PROTECT_MOUTH','0')=='1' else 'restored',**service,'restorer_seconds':service.get('seconds'),'seconds':time.perf_counter()-started}
        except Exception as error:
            return generated,{'applied':False,'error':f'{type(error).__name__}: {error}','seconds':time.perf_counter()-started}
        finally:
            if os.environ.get('FACE_RESTORE_KEEP')!='1':  # kept only for inspecting a render
                source.unlink(missing_ok=True); target.unlink(missing_ok=True)

    def _ease_in(self, source, full, start, first):
        """Blend the first exported frames from the original face into the render."""
        fade=self.fade_in
        if not fade or start+len(full)<=first or start>=first+fade:
            return full
        w=blend_weights(fade_weights(start-first,len(full),fade,rising=True),self.mouth_discs[start:start+len(full)],full.shape[-2],full.shape[-1],full.device)
        own=source.float()
        return (own+w*(full.float()-own)).round().clamp(0,255).to(full.dtype)

    def _tone(self, generated, refs, start, roi):
        """Match a batch of render frames to the source's tone; `refs` is 0..1."""
        frames=generated.float()/255
        if start==0:
            from .tensors import hold_reset
            hold_reset()
        if self.lower_face is not None and os.environ.get('TBDUB_FACE_TONE','1')=='1':
            matched=match_face_color(frames,refs,self.lower_face[start:start+len(frames)],roi)
        else:
            matched=match_color(frames,refs)
        return (matched*255).round().clamp(0,255).byte()

    def _encode(self, decoder, generated, crops, roi, first,last,output,width,height):
        if os.environ.get('TBDUB_ENCODER','legacy') == 'cuda':
            return self._encode_cuda(decoder,generated,crops,roi,first,last,output,width,height)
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
                    if count+n<=first:  # wholly before the export: decoded, never composited
                        count+=n
                        continue
                    refs=crops[count:count+n].float()/255
                    corrected=self._tone(generated[count:count+n],refs,count,roi)
                    full=composite(source,corrected,roi,lower_face=None if self.lower_face is None else self.lower_face[count:count+n],limit=None if self.upper_limit is None else self.upper_limit[count:count+n])
                    full=self._ease_in(source,full,count,first)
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

    def _encode_cuda(self, decoder, generated, crops, roi, first,last,output,width,height):
        from .encoder import GpuEncoder
        writer = GpuEncoder(output,width,height)
        count = 0
        try:
            while count < last:
                n = min(4,last-count)
                source = decoder.read(n)
                if count+n <= first:
                    # Wholly before the export (the seam frames follow the core):
                    # decoded to keep the decoder in step, never composited.
                    count += n
                    continue
                refs = crops[count:count+n].float()/255
                corrected = self._tone(generated[count:count+n],refs,count,roi)
                full = composite(source,corrected,roi,lower_face=None if self.lower_face is None else self.lower_face[count:count+n],limit=None if self.upper_limit is None else self.upper_limit[count:count+n])
                full = self._ease_in(source,full,count,first)
                lo = max(0,first-count)
                if lo < n:
                    writer.write(full[lo:])
                count += n
            writer.finish(last-first)
            return {**decoder.audit(),'encoder':'PyNvVideoCodec CUDA input',
                    'raw_frame_host_transfer_bytes':0,'packets':writer.packets}
        finally:
            writer.abort()
