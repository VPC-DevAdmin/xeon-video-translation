"""New dual-person LongCat motion with persistent latent continuation and NVENC."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--resolution', choices=['480p','720p'], default='720p')
    p.add_argument('--segments', type=int, default=10)
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).parent));sys.path.insert(0, str(args.source))
    from native_attention import install
    install()
    import torch
    import torch.distributed as dist
    import torchaudio
    import soundfile as sf
    from PIL import Image
    from transformers import AutoTokenizer, UMT5EncoderModel, WhisperModel, AutoFeatureExtractor
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
    from longcat_video.context_parallel import context_parallel_util
    from native_audio import whisper_embeddings
    from region_attention import install as install_region_attention
    install_region_attention()
    from encoder import GpuEncoder
    plan = json.loads((args.results/'manifest.json').read_text())
    verified = json.loads((args.models/'verified-models.json').read_text())
    if verified['models'] != {'meituan-longcat/LongCat-Video':plan['models']['base_revision'],
                             'meituan-longcat/LongCat-Video-Avatar-1.5':plan['models']['avatar_revision']}:
        raise ValueError('Unapproved model revisions')
    # The downloader verified upstream LFS/git hashes; recheck every loaded file.
    for relative, metadata in verified['files'].items():
        if digest(args.models/relative) != metadata['sha256']:
            raise ValueError('Pinned model bytes changed: '+relative)
    if digest(args.source/'longcat_video/pipeline_longcat_video_avatar.py') != json.loads(
        (args.results/'source-seal.json').read_text())['patched_pipeline_sha256']:
        raise ValueError('Unapproved upstream patch')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    # Single-device context avoids depending on the previously failing fabric.
    torch.cuda.set_device(0)
    import datetime
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=60))
    context_parallel_util.init_context_parallel(context_parallel_size=1, global_rank=0, world_size=1)
    base=args.models/'LongCat-Video';avatar=args.models/'LongCat-Video-Avatar-1.5'
    started=time.perf_counter()
    print('Loading pinned LongCat BF16 models onto CUDA',flush=True)
    tokenizer=AutoTokenizer.from_pretrained(base/'tokenizer',local_files_only=True)
    text_encoder=UMT5EncoderModel.from_pretrained(base/'text_encoder',torch_dtype=torch.bfloat16,
                                                local_files_only=True).cuda().eval()
    vae=AutoencoderKLWan.from_pretrained(base/'vae',torch_dtype=torch.bfloat16,local_files_only=True).cuda().eval()
    dit=LongCatVideoAvatarTransformer3DModel.from_pretrained(avatar/'base_model',torch_dtype=torch.bfloat16,
        cp_split_hw=[1,1],local_files_only=True).cuda().eval()
    dit.load_lora(str(avatar/'lora/dmd_lora.safetensors'),'dmd',multiplier=1.,lora_network_dim=128,lora_network_alpha=64)
    dit.enable_loras(['dmd'])
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(avatar/'scheduler',local_files_only=True)
    audio_encoder=WhisperModel.from_pretrained(avatar/'whisper-large-v3',attn_implementation='sdpa',
                                              local_files_only=True).cuda().eval()
    feature=AutoFeatureExtractor.from_pretrained(avatar/'whisper-large-v3',local_files_only=True)
    for module in (text_encoder,vae,dit,audio_encoder):
        module.requires_grad_(False)
        if {q.device.type for q in module.parameters()} != {'cuda'}:
            raise RuntimeError('Neural CPU offload is forbidden')
    pipe=LongCatVideoAvatarPipeline(tokenizer,text_encoder,vae,scheduler,dit,audio_encoder,feature,'avatar-v1.5')
    negative='writing, text, letters, captions, diagrams, subtitles, watermarks, camera movement, cuts, extra people, distorted faces, distorted hands, blurry skin, changing clothing, speaking while listening, exaggerated gestures'
    # Reuse exact CUDA text embeddings and unload the encoder after its work.
    prompt_args=dict(prompt=plan['prompt'],negative_prompt=negative,do_classifier_free_guidance=False,
        num_videos_per_prompt=1,max_sequence_length=512,dtype=dit.dtype,device='cuda')
    with torch.inference_mode():cached=pipe.encode_prompt(**prompt_args)
    def cached_prompt(**kwargs):
        if kwargs['prompt'] != plan['prompt'] or kwargs['negative_prompt'] != negative or kwargs['do_classifier_free_guidance']:
            raise ValueError('Prompt cache key changed')
        return cached
    pipe.encode_prompt=cached_prompt
    from types import SimpleNamespace
    # Continuation still queries caption dimensions while building its KV cache.
    # Retain that small metadata object after unloading the actual GPU model.
    pipe.text_encoder=SimpleNamespace(config=text_encoder.config,dtype=text_encoder.dtype)
    del text_encoder;gc.collect();torch.cuda.empty_cache()
    print('CUDA prompt cache ready; text encoder unloaded',flush=True)
    samples=round((93+(args.segments-1)*80)/25*48000)
    embeddings=[]
    for speaker in ('S0','S1'):
        path=args.results/f'{speaker}-full.wav';data,rate=sf.read(path,dtype='float32',always_2d=True)
        wave=torch.as_tensor(data,device='cuda').mean(1)
        wave=torch.nn.functional.pad(wave,(0,samples-wave.numel()))
        wave=torchaudio.functional.resample(wave,rate,16000)
        embeddings.append(whisper_embeddings(pipe,wave))
    pipe.audio_encoder=None;del audio_encoder;gc.collect();torch.cuda.empty_cache()
    print('Whisper CUDA conditioning ready; audio encoder unloaded',flush=True)
    image=Image.open(args.image).convert('RGB');w,h=image.size
    masks=torch.zeros((2,h,w),device='cuda')
    masks[0,40:1000,:720]=1;masks[1,160:1080,1320:]=1
    generator=torch.Generator(device='cuda').manual_seed(plan['seed'])
    common=dict(prompt=plan['prompt'],negative_prompt=negative,num_frames=93,num_inference_steps=8,
        text_guidance_scale=1.,audio_guidance_scale=1.,output_type='both_cuda',generator=generator,
        ref_target_masks=masks,use_distill=True)
    def audio_at(start):
        idx=(torch.arange(start,start+93,device='cuda')[:,None]+torch.arange(-2,3,device='cuda')[None])
        return torch.cat([e[idx.clamp(0,e.shape[0]-1)][None] for e in embeddings])
    encoder=None;reports=[];total=0;current=None;latent=None;anchor=None
    target=min(750,93+(args.segments-1)*80)
    cache=args.results/f'checkpoints-{args.resolution}';cache.mkdir(exist_ok=True)
    signature=dict(policy='longcat-studio-checkpoint-v1',plan_sha256=digest(args.results/'manifest.json'),
        image_sha256=digest(args.image),audio_sha256=[digest(args.results/f'{s}-full.wav') for s in ('S0','S1')],
        source_seal_sha256=digest(args.results/'source-seal.json'),models_manifest_sha256=digest(args.models/'verified-models.json'),
        region_pooling=True,seed=plan['seed'],segments=args.segments,resolution=args.resolution)
    state_path=cache/'state.pt';resume=0
    if state_path.exists():
        state=torch.load(state_path,map_location='cuda',weights_only=True)
        if state['signature']!=signature:raise ValueError('Checkpoint inputs or algorithm changed')
        current,latent,anchor=state['current'],state['latent'],state['anchor']
        width,height=state['width'],state['height'];reports=state['reports'];resume=state['completed']
        generator.set_state(state['generator_state'].cpu())
        encoder=GpuEncoder(args.results/f'longcat-{args.resolution}.silent.mp4',width,height)
        for j in range(resume):
            rgb=torch.load(cache/f'frames-{j:02d}.pt',map_location='cuda',weights_only=True)
            encoder.write(rgb);total+=rgb.shape[0];del rgb
        print(json.dumps(dict(status='verified checkpoint resume',segments=resume,frames=total)),flush=True)
    try:
        with torch.inference_mode():
            for i in range(resume,args.segments):
                torch.cuda.synchronize();begin=time.perf_counter()
                print(json.dumps(dict(segment=i+1,status='generating')),flush=True)
                if i==0:
                    current,latent=pipe.generate_ai2v(image=image,resolution=args.resolution,audio_emb=audio_at(0),**common)
                    anchor=latent[:,:,:1].clone()
                    height,width=current.shape[-2:]
                    encoder=GpuEncoder(args.results/f'longcat-{args.resolution}.silent.mp4',width,height)
                    keep=current[0]
                else:
                    current,latent=pipe.generate_avc(video=current,video_latent=latent,height=height,width=width,
                        num_cond_frames=13,use_kv_cache=True,offload_kv_cache=False,enhance_hf=False,
                        audio_emb=audio_at(i*80),ref_latent=anchor,ref_img_index=10,mask_frame_range=3,**common)
                    keep=current[0,:,13:]
                frames=min(keep.shape[1],target-total)
                rgb=((keep[:,:frames].permute(1,0,2,3).float().clamp(-1,1)+1)*127.5).round().byte()
                if rgb.device.type!='cuda' or not frames:raise ValueError('Invalid generated frames')
                # Checkpoint files are recovery I/O, not CPU neural offload.
                pending=cache/f'frames-{i:02d}.pending.pt';torch.save(rgb.cpu(),pending)
                pending.replace(cache/f'frames-{i:02d}.pt')
                torch.cuda.synchronize()
                reports.append(dict(segment=i+1,frames=frames,seconds=time.perf_counter()-begin))
                pending=cache/'state.pending.pt'
                torch.save(dict(signature=signature,current=current[:,:,-13:].cpu(),latent=latent.cpu(),anchor=anchor.cpu(),
                    generator_state=generator.get_state(),width=width,height=height,reports=reports,completed=i+1),pending)
                pending.replace(state_path)
                encoder.write(rgb);total+=frames
                (args.results/'generation-progress.json').write_text(json.dumps(dict(frames=total,segments=reports),indent=2))
                print(json.dumps(reports[-1]),flush=True)
                if total==target:break
            encoder.finish(target)
    except BaseException:
        if encoder is not None:encoder.abort()
        raise
    report=dict(policy='longcat-new-dual-performance-v1',model_type='avatar-v1.5',models=plan['models'],
        models_manifest_sha256=digest(args.models/'verified-models.json'),source_image_sha256=digest(args.image),
        audio_channel_sha256={s:digest(args.results/f'{s}-full.wav') for s in ('S0','S1')},
        width=width,height=height,frames=total,fps=25,seconds=total/25,segments=reports,
        elapsed_seconds=time.perf_counter()-started,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),cpu_offload=False,quantization=False,attention='native CUDA flash SDPA',
        reference_routing='flash-SDPA regional pooling; measured BF16 parity',
        text_encoder='GPU preprocessing then unloaded; exact CUDA embeddings reused',
        audio_encoder='GPU conditioning then unloaded; CUDA embeddings retained',
        audio_frontend='CUDA resampling, K-weighted loudness and Whisper log-mel',encoder='GPU NVENC P7 CQ16',
        output_sha256=digest(args.results/f'longcat-{args.resolution}.silent.mp4'),human_review_pending=True)
    (args.results/f'longcat-{args.resolution}.report.json').write_text(json.dumps(report,indent=2))
    dist.destroy_process_group();print(json.dumps(dict(status='complete',frames=total)),flush=True)


if __name__=='__main__':main()
