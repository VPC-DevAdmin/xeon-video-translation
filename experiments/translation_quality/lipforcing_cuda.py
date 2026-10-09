"""Isolated LipForcing 14B quality adapter using the full Wan VAE on CUDA.

Run in services/lipsync-lipforcing/Dockerfile.gpu with the repo at /trial and
services/lipsync-tbdub mounted at /gpu. Existing GPU tracking supplies the ROI;
upstream CPU video preprocessing, tiny decode and ping-pong extension are unused.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

SOURCE_REVISION='fc864771eb347ca3ccaaef9c0b583ff6ccc9f184'
STUDENT_SHA='ea9f111f374a208a80b6604e2c698639f03ad666bb7cda72c727a93cd43e4307'


def generation_grid(frames):
    if type(frames)!=int or frames<1:raise ValueError('Need a positive real frame count')
    latents=3*math.ceil((1+math.ceil((frames-1)/4))/3)
    return latents,1+4*(latents-1)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def validate_assets(root):
    manifest=json.loads((root/'download-manifest.json').read_text())
    expected={'JinhyukJang/lipforcing':'49f1f15bdc0d266e6e6ef64ccaa1ee86367a8799',
        'Wan-AI/Wan2.1-T2V-14B':'a064a6c71f5be440641209c07bf2a5ce7a2ff5e4',
        'facebook/wav2vec2-base-960h':'22aad52d435eb6dbaf354bdad9b0da84ce7d6156'}
    if {r['repo']:r['revision'] for r in manifest}!=expected:raise RuntimeError('Unpinned LipForcing assets')
    for row in manifest:
        for name,evidence in row['files'].items():
            path=root/row['folder']/name
            if path.stat().st_size!=evidence['bytes'] or sha(path)!=evidence['sha256']:
                raise RuntimeError('Asset differs from recorded checksum: '+name)
    if sha(root/'lipforcing_14b.pth')!=STUDENT_SHA:raise RuntimeError('Unexpected Student checkpoint')


class Renderer:
    def __init__(self,root,mask_path):
        import torch
        from PIL import Image
        import numpy as np
        import torch.nn.functional as F
        if not torch.cuda.is_available():raise RuntimeError('LipForcing quality trials require CUDA')
        if Path('/opt/LipForcing/SOURCE_REVISION').read_text().strip()!=SOURCE_REVISION:
            raise RuntimeError('Unpinned LipForcing source')
        validate_assets(root)
        if sha(mask_path)!='aa233251b9ff5691a1565a4108f0910ab1e5e7ad79a7bb2b741ab4d92c81053c':raise RuntimeError('Unexpected conditioning mask')
        os.environ['LIPFORCING_DISABLE_FLEX_ATTENTION']='1'
        os.environ['LIPFORCING_COMPILE']='false'
        from lipforcing.networks.OmniAvatar import network_causal
        network_causal.FLASH_ATTN_2_AVAILABLE=False;network_causal.FLASH_ATTN_3_AVAILABLE=False
        from _common import load_vae,load_wav2vec,load_or_encode_text
        from _loader import load_diffusion_model
        args=SimpleNamespace(model_size='14B',chunk_size=3,base_model_paths=None,omniavatar_ckpt_path=None,
            dtype='bf16',local_attn_size=7,sink_size=1,use_dynamic_rope=True,
            ckpt_path=str(root/'lipforcing_14b.pth'),merge_lora_post_load=True)
        # The upstream loader is permissive. Audit its final model load so a
        # partial checkpoint cannot become an apparently successful comparison.
        original=torch.nn.Module.load_state_dict;loads=[]
        def checked(module,*a,**kwargs):
            result=original(module,*a,**kwargs)
            if type(module).__name__=='CausalOmniAvatarWan':loads.append(result)
            return result
        torch.nn.Module.load_state_dict=checked
        try:self.model=load_diffusion_model(args,'cuda',torch.bfloat16)
        finally:torch.nn.Module.load_state_dict=original
        if not loads or loads[-1].missing_keys or loads[-1].unexpected_keys:
            raise RuntimeError('Student weights did not load completely: '+str(loads[-1] if loads else None))
        self.vae=load_vae(str(root/'wan/Wan2.1_VAE.pth'),'cuda')
        self.wav2vec,self.extractor=load_wav2vec(str(root/'wav2vec'),'cuda')
        text_cache=root/'person-talking-text.pt'
        provenance=root/'person-talking-text.json'
        text_identity={'prompt':'a person talking','source_revision':SOURCE_REVISION,
            'encoder_sha256':sha(root/'wan/models_t5_umt5-xxl-enc-bf16.pth')}
        if text_cache.exists():
            record=json.loads(provenance.read_text())
            if record!={**text_identity,'cache_sha256':sha(text_cache)}:
                raise RuntimeError('Text cache provenance mismatch')
        text_args=SimpleNamespace(text_embeds_path=str(text_cache) if text_cache.exists() else None,
            text_encoder_path=None if text_cache.exists() else str(root/'wan/models_t5_umt5-xxl-enc-bf16.pth'),
            prompt='a person talking')
        self.text=load_or_encode_text(text_args,'cuda',torch.bfloat16)
        if not text_cache.exists():
            torch.save(self.text.cpu(),text_cache)
            provenance.write_text(json.dumps({**text_identity,'cache_sha256':sha(text_cache)},indent=2))
        self.mask=torch.as_tensor(np.asarray(Image.open(mask_path).convert('L')).copy(),device='cuda').float()[None,None]/255
        if self.mask.shape[-2:]!=(512,512):self.mask=F.interpolate(self.mask,(512,512),mode='bilinear',align_corners=False)
        from app.foreground import FaceParser
        self.parser=FaceParser()
        self.audit()

    def audit(self):
        for name,model in [('dit',self.model),('vae',self.vae),('wav2vec',self.wav2vec)]:
            if any(p.device.type!='cuda' for p in [*model.parameters(),*model.buffers()]):
                raise RuntimeError(name+' left CUDA')
        if self.text.device.type!='cuda' or self.mask.device.type!='cuda':raise RuntimeError('Conditioning left CUDA')
        return {'dit':'cuda','vae':'cuda','wav2vec':'cuda','text':'cuda','resampler':'cuda','crop':'cuda','compositing':'cuda'}

    def render(self,case):
        import torch
        import torch.nn.functional as F
        import torchaudio.functional as af
        import soundfile as sf
        from inference_segmentwise import run_inference
        from app.decoder import SequentialCudaDecoder
        from app.encoder import GpuEncoder
        from app.engine import probe
        from app.tensors import composite,stable_color_parameters,apply_color_parameters
        from app.foreground import masks,POLICY as matte_policy
        started=time.perf_counter();self.audit();torch.cuda.reset_peak_memory_stats()
        source=Path(case['source']);audio=Path(case['audio']);output=Path(case['output'])
        output.parent.mkdir(parents=True,exist_ok=True)
        video=next(s for s in probe(source)['streams'] if s['codec_type']=='video')
        from fractions import Fraction
        if Fraction(video['avg_frame_rate'])!=25:raise ValueError('Source must use the prepared 25 FPS grid')
        data,rate=sf.read(audio,dtype='float32',always_2d=True)
        frames=round(len(data)*25/rate)
        if not 1<=frames<=500 or abs(frames/25-len(data)/rate)>.002:
            raise ValueError('Quality cases must be on the frame grid and at most 20 seconds')
        latent_frames,conditioning_frames=generation_grid(frames)
        x,y,size=case['roi']
        if min(x,y)<0 or size<50 or x+size>video['width'] or y+size>video['height']:raise ValueError('Invalid GPU crop')
        dec=SequentialCudaDecoder(source)
        if len(dec)<frames:raise ValueError('Source looping is prohibited')
        from app.engine import tracks_for
        from lipforcing_alignment import matrices,warp,restore
        stat=source.stat();tracks=tracks_for(str(source),stat.st_size,stat.st_mtime_ns)
        identity=case['identity']
        points=torch.as_tensor(tracks['landmarks'][identity][:frames],device='cuda')
        if len(points)!=frames:raise ValueError('Incomplete GPU face landmarks')
        alignment=matrices(points,case['roi'])
        crops=[];count=0
        while count<frames:
            n=min(4,frames-count);scene=dec.read(n)
            crops.append(warp(scene[:,:,y:y+size,x:x+size],alignment[count:count+n],512,512).round().clamp(0,255).byte());count+=n
        references=torch.cat(crops);del crops,scene,dec
        padded=torch.cat([references,references[-1:].expand(conditioning_frames-frames,-1,-1,-1)])
        tensor=padded.permute(1,0,2,3).float().div(127.5).sub(1).bfloat16()
        # Neural audio normalization and resampling remain on CUDA. File I/O
        # supplies host PCM once, as in our existing speech pipeline.
        wave=torch.as_tensor(data,device='cuda').mean(-1)
        if rate!=16000:wave=af.resample(wave,rate,16000)
        if self.extractor.do_normalize:wave=(wave-wave.mean())/(wave.var(correction=0)+1e-7).sqrt()
        audio_frames=max(conditioning_frames,math.ceil(len(wave)/640))
        wave=F.pad(wave,(0,audio_frames*640-len(wave)))
        with torch.inference_mode():
            features=self.wav2vec(wave[None],seq_len=audio_frames,output_hidden_states=True)
            audio_emb=torch.cat([features.last_hidden_state,*features.hidden_states],dim=-1)[:,:conditioning_frames].bfloat16()
            self.vae.to(dtype=torch.bfloat16)
            ref_sequence=self.vae.encode([tensor],device='cuda').bfloat16()
            masked=self.vae.encode([tensor*(self.mask[0]>.5)[:,None]],device='cuda').bfloat16()
            self.vae.float()
            mask=(F.interpolate(self.mask,ref_sequence.shape[-2:],mode='bilinear',align_corners=False)[0,0]>.5).float()
            condition={'text_embeds':self.text,'audio_emb':audio_emb,'ref_latent':ref_sequence[:,:,:1],
                'mask':mask,'masked_video':masked,'ref_sequence':ref_sequence}
            latents=run_inference(self.model,condition,latent_frames,[.999,.769,0.],3,0.,case.get('seed',42),'cuda',torch.bfloat16)
            decoded=self.vae.decode([latents[0].float()],device='cuda')[0]
            generated=decoded[:,:frames].permute(1,0,2,3).float().add(1).mul(127.5).clamp(0,255).byte()
            if len(generated)!=frames:raise RuntimeError('Full Wan decode produced an incomplete timeline')
            labels,_=self.parser.parse(references);generated_labels,_=self.parser.parse(generated)
            alpha,support=masks(labels,generated_labels)
            parameters=stable_color_parameters(generated,references)
            del tensor,padded,features,ref_sequence,masked,condition,latents,decoded,audio_emb
            self.model.clear_caches()
            writer=GpuEncoder(output,video['width'],video['height']);dec=SequentialCudaDecoder(source);count=0
            try:
                while count<frames:
                    n=min(4,frames-count);scene=dec.read(n)
                    corrected=(apply_color_parameters(generated[count:count+n].float()/255,
                        tuple(p[count:count+n] for p in parameters))*255).byte()
                    writer.write(restore(scene,corrected,alpha[count:count+n],support[count:count+n],alignment[count:count+n],case['roi']));count+=n
                writer.finish(frames)
            finally:writer.abort()
        self.audit();torch.cuda.synchronize()
        report={'renderer':'lipforcing','variant':'14B','source_revision':SOURCE_REVISION,'checkpoint_sha256':STUDENT_SHA,
            'frames':frames,'conditioning_frames':conditioning_frames,'conditioning_padding_frames':conditioning_frames-frames,
            'exported_padding_frames':0,'source_looping':False,'steps':2,'decoder':'full Wan 2.1 VAE',
            'alignment':'GPU three-landmark similarity; reference 420x560 to 512 geometry','identity':identity,'roi':case['roi'],'seed':case.get('seed',42),'source_sha256':sha(source),'driving_audio_sha256':sha(audio),
            'output_sha256':sha(output),'devices':self.audit(),'cpu_offload':False,'compositing_policy':matte_policy,
            'seconds':time.perf_counter()-started,'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(),
            'experimental':True,'perceptual_quality_certified':False}
        output.with_suffix('.quality.json').write_text(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--mask',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True);args=p.parse_args()
    renderer=Renderer(args.weights,args.mask)
    for case in json.loads(args.cases.read_text()):
        print('CASE',case['id'],flush=True)
        report=renderer.render(case);print('COMPLETE',case['id'],report['seconds'],flush=True)


if __name__=='__main__':main()
