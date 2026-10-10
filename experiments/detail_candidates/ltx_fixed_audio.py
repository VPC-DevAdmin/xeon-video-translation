"""Experimental Dub-It video-reference adaptation with accepted audio frozen.

Use through ltx_trial.py, which validates assets, inputs and physical GPU ownership.
Pinned upstream remains untouched. This is an unvalidated conditioning combination,
not an official Dub-It feature. Media I/O is still upstream research code.
"""
import hashlib
import json
from pathlib import Path
import subprocess

DUBIT_CODE_SHA256='ab5269957d411d4d0ab3518c468a2fc152ec96cf697fbb1852bef60dcee7870b'


def pcm_digest(path):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),
        '-map','0:a:0','-f','f32le','-c:a','pcm_f32le','pipe:1'])
    return {'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def mux_audio(video,audio,output):
    """Copy both compressed streams, then verify decoded PCM bit for bit."""
    if Path(output).exists():raise ValueError('Refuse to replace an existing output')
    before=pcm_digest(audio)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(video),'-i',str(audio),
        '-map','0:v:0','-map','1:a:0','-c','copy','-movflags','+faststart',str(output)],check=True)
    after=pcm_digest(output)
    if before!=after:raise ValueError('Audio copy changed decoded PCM or sample count')
    return before,after


def pipeline_class(upstream):
    import torch
    from ltx_core.model.audio_vae import encode_audio as vae_encode_audio
    from ltx_core.types import Audio,AudioLatentShape
    from ltx_pipelines.chunks import replace_chunks_audio

    class FixedAudioDubIt(upstream.DubItPipeline):
        @torch.inference_mode()
        def stream_chunks(self,*,prompt,seed,height,width,images,reference_video_path,target_audio_path,
                          audio_reference_mode='target',reference_strength=1.0,enhance_prompt=False,
                          enhance_static_cache=False,vae_dtype=None,tiling_config=upstream.AUTO_TILING,
                          stage_1_sigmas=upstream.DISTILLED_SIGMAS,
                          stage_2_sigmas=upstream.STAGE_2_DISTILLED_SIGMAS,
                          color_space=None,chunk_config=None,generated_keyframes=0,decode_with_keyframes=False):
            if chunk_config is not None or generated_keyframes or decode_with_keyframes:
                raise ValueError('Fixed-audio research adapter supports one ordinary bounded chunk')
            if audio_reference_mode not in ('source','target'):raise ValueError('Unknown audio reference mode')
            self.audio_audit=[]
            ctx=self._prepare_run(prompt=prompt,seed=seed,height=height,width=width,images=images,
                reference_video_path=reference_video_path,reference_strength=reference_strength,
                enhance_prompt=enhance_prompt,enhance_static_cache=enhance_static_cache,
                vae_dtype=vae_dtype,tiling_config=tiling_config,chunk_config=None)
            decoded=upstream.decode_audio_from_file(target_audio_path,self.device)
            if decoded is None:raise ValueError('Accepted target audio has no audio stream')
            if decoded.waveform.device.type!='cuda':raise RuntimeError('Target audio must be encoded on CUDA')
            duration=decoded.waveform.shape[-1]/decoded.sampling_rate
            if abs(duration-ctx.num_frames/ctx.frame_rate)>1/decoded.sampling_rate:
                raise ValueError('Accepted audio must cover exactly the source frame timeline')
            channels=decoded.waveform.shape[-2]
            if channels not in (1,2):raise ValueError('Target audio must be mono or stereo')
            self.channel_policy='mono duplicated on CUDA for conditioning only' if channels==1 else 'stereo unchanged'
            encoding_audio=Audio(waveform=decoded.waveform.expand(-1,2,-1).contiguous(),
                                 sampling_rate=decoded.sampling_rate) if channels==1 else decoded
            latent=self.audio_conditioner(lambda enc:vae_encode_audio(encoding_audio,enc,None))
            expected=AudioLatentShape.from_duration(batch=1,duration=duration,channels=8,mel_bins=16).frames
            if latent.shape[2]<expected:raise ValueError('Target audio latent does not cover the clip')
            latent=latent[:,:,:expected]
            reference=latent if audio_reference_mode=='target' else ctx.ref_audio_latent
            target=upstream.VideoPixelShape(batch=1,frames=ctx.num_frames,height=ctx.stage_1_height,
                                            width=ctx.stage_1_width,fps=ctx.frame_rate)
            frame_source=upstream.SequentialVideoFrameSource(ctx.reference_video_path,self.device)
            make_video=self._video_conditionings(ctx.images,ctx.num_frames,ctx.reference_video_path,
                ctx.reference_strength,color_space,frame_source=frame_source)
            chunks=upstream.generate_uniform_chunks(target=target,
                context=upstream.VideoAudio(video=ctx.video_context,audio=ctx.audio_context),
                device=self.device,dtype=ctx.dtype,config=ctx.chunk_config,
                video_scale_factors=self.stage.video_scale_factors,audio_latent=latent,
                make_video_conditionings=make_video,
                make_audio_conditionings=self._audio_conditionings(latent=reference,fps=ctx.frame_rate))

            def frozen_stage(chunks,sigmas,label):
                # One bounded chunk: keep a pre-stage clone so in-place mutation
                # cannot masquerade as successful freezing.
                count=0
                for chunk in chunks:
                    count+=1
                    if count!=1 or chunk.audio is None:raise RuntimeError('Unexpected fixed-audio chunk layout')
                    before=chunk.audio.clone()
                    result=next(upstream.denoise_chunks(iter([chunk]),self.stage,
                        sigmas=sigmas.to(device=self.device,dtype=torch.float32),
                        noiser=ctx.noiser,fps=ctx.frame_rate,freeze_audio=True))
                    unchanged=torch.equal(before,result.audio)
                    self.audio_audit.append({'stage':label,'latent_unchanged':unchanged,
                        'shape':list(before.shape),'device':str(before.device),'freeze_audio':True,
                        'max_abs_delta':float((before-result.audio).abs().max())})
                    if not unchanged:raise RuntimeError('Accepted target audio latent changed')
                    yield result
            base=frozen_stage(chunks,stage_1_sigmas,'stage-1')
            upscaled=upstream.spatially_upsample_chunks(base,self.upsampler)
            stage_2=upstream.replace_audio_conditionings(upscaled,self._audio_conditionings(latent=None,fps=ctx.frame_rate))
            refined=frozen_stage(stage_2,stage_2_sigmas,'stage-2')
            # Upstream's intermediate exporter requires a stereo payload even
            # when encode_video(audio=None) discards it. Delivery below copies
            # the original mono/stereo compressed stream, never this payload.
            source_audio=Audio(waveform=encoding_audio.waveform.squeeze(0),sampling_rate=decoded.sampling_rate)

            def outputs():
                try:
                    result=upstream.decode_chunks(refined,self.video_decoder,audio_decoder=None,
                        fps=ctx.frame_rate,tiling_config=ctx.tiling_config,generator=ctx.generator,
                        dtype=ctx.vae_dtype,keyframes=False)
                    yield from replace_chunks_audio(result,source_audio,ctx.frame_rate)
                finally:
                    frame_source.close()
            return outputs(),ctx.num_frames,ctx.tiling_config
    return FixedAudioDubIt


def main():
    import logging
    import torch
    import ltx_pipelines.dubit as upstream
    logging.basicConfig(level=logging.INFO)
    if hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest()!=DUBIT_CODE_SHA256:
        raise ValueError('Installed Dub-It source differs from the pinned adapter contract')
    parser=upstream.dubit_arg_parser(params=upstream.resolve_cli_params(distilled=True))
    parser.add_argument('--target-audio',required=True)
    parser.add_argument('--audio-reference-mode',choices=('target','source'),default='target')
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if args.offload_mode!=upstream.OffloadMode.NONE:raise ValueError('Weight offload is disabled')
    if not args.lora or len(args.lora)!=1:raise ValueError('Exactly one pinned Dub-It LoRA required')
    output=Path(args.output_path)
    video=output.with_suffix('.video-only.mp4')
    if output.exists() or video.exists():raise ValueError('Use fresh output paths')
    with torch.inference_mode():
        pipeline=pipeline_class(upstream)(model_paths=args.model_paths,
            spatial_upsampler_path=args.spatial_upsampler_path,ic_lora=args.lora[0],
            quantization=args.quantization,compilation_config=args.compile,
            offload_mode=args.offload_mode,prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root,
            diffvae_optimization=args.diffvae_optimization)
        chunks,frames,tiling=pipeline.stream_chunks(prompt=args.prompt,seed=args.seed,height=args.height,
            width=args.width,images=[],reference_video_path=args.reference_video,
            reference_strength=args.reference_strength,target_audio_path=args.target_audio,
            audio_reference_mode=args.audio_reference_mode,tiling_config=upstream.AUTO_TILING)
        result=upstream.pipeline_output_from_chunks(chunks,num_frames=frames,tiling_config=tiling)
        upstream.encode_video(video=result.video,fps=25,audio=None,output_path=str(video),
            video_chunks_number=upstream.get_video_chunks_number(result.num_frames,result.tiling_config),color_space=None)
        before,after=mux_audio(video,args.target_audio,output)
        report={'policy':'experimental-ltx-fixed-audio-v1','audio_reference_mode':args.audio_reference_mode,
            'stages':pipeline.audio_audit,'conditioning_channels':pipeline.channel_policy,
            'audio_decoder_used':False,'audio_stream_copied':True,
            'input_pcm_sha256':before['sha256'],'output_pcm_sha256':after['sha256'],
            'decoded_pcm_bytes':before['bytes'],'cuda_weight_offload':False,
            'upstream_dubit_sha256':DUBIT_CODE_SHA256,'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'official_fixed_audio_dubit_feature':False,'production_promotion':False}
        output.with_suffix('.fixed-audio.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
