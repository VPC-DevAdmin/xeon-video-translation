"""CUDA resize / VAE reconstruction ablation, independent of speech synthesis."""
import json
from pathlib import Path
from fractions import Fraction

POLICY='source-detail-ablation-v1'


def region_metrics(reference, candidate, labels):
    import torch
    import torch.nn.functional as F
    if reference.shape!=candidate.shape or reference.ndim!=4 or reference.shape[1]!=3:
        raise ValueError('Detail comparison requires matching RGB batches')
    a,b=reference.float()/255,candidate.float()/255
    gray=lambda v:(v*v.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    high=lambda v:v-F.avg_pool2d(F.pad(v,(1,1,1,1),mode='replicate'),3,1)
    ta,tb=high(gray(a)).abs(),high(gray(b)).abs()
    error=(a-b).abs().mean(1,keepdim=True)
    regions={'head':(1,2,3,4,5,6,7,8,9,10,11,12,13,17,18),
             'eyes_brows':(2,3,4,5,6),'hair':(17,),'mouth':(11,12,13),'skin':(1,)}
    rows={}
    for name,classes in regions.items():
        mask=torch.isin(labels,labels.new_tensor(classes))[:,None]
        # Exclude label boundaries so resized silhouettes do not dominate texture.
        mask=(-F.max_pool2d(F.pad(-mask.float(),(1,1,1,1),value=0),3,1))>0
        count=int(mask.sum());energy=float(ta[mask].mean()) if count else 0
        rows[name]={'pixels':count,'assessed':count>=32 and energy>1e-5,
            'mae':float(error[mask].mean()) if count>=32 else None,
            'texture_ratio':float(tb[mask].mean()/ta[mask].mean()) if count>=32 and energy>1e-5 else None}
    return rows


def audit(engine, req):
    import torch
    import torch.nn.functional as F
    from .decoder import SequentialCudaDecoder
    from .engine import probe,media_checksum,SOURCE_REVISION,STUDENT_SHA256
    from .tensors import preprocess_video
    from .encoder import GpuEncoder
    if not torch.cuda.is_available():raise RuntimeError('Detail ablation requires CUDA')
    if req.frames%4!=1:raise ValueError('VAE diagnostic frame count must be 4k+1')
    source=Path(req.video_path);out=Path(req.output_dir)
    if out.exists():raise ValueError('Use a fresh diagnostic directory')
    info=next(s for s in probe(source)['streams'] if s['codec_type']=='video')
    if Fraction(info['avg_frame_rate'])!=25:raise ValueError('Use a normalized 25 fps source')
    if any(float(s.get('rotation',0))!=0 for s in info.get('side_data_list',[])) or float(info.get('tags',{}).get('rotate',0)):
        raise ValueError('Normalize display rotation')
    x,y,size=req.roi
    if min(x,y)<0 or size<64 or x+size>info['width'] or y+size>info['height']:
        raise ValueError('Diagnostic ROI is outside source')
    # Even dimensions are necessary for NVENC. No silent geometric adjustment.
    if size%2:raise ValueError('Diagnostic ROI must have an even size')
    dec=SequentialCudaDecoder(source)
    if req.start_frame+req.frames>len(dec):raise ValueError('Diagnostic range exceeds source')
    skipped=0;values=[]
    while skipped<req.start_frame+req.frames:
        n=min(4,req.start_frame+req.frames-skipped);batch=dec.read(n)
        lo=max(0,req.start_frame-skipped)
        if lo<n:values.append(batch[lo:,:,y:y+size,x:x+size])
        skipped+=n
    native=torch.cat(values);decode=dec.audit();del dec,values,batch
    with torch.inference_mode():
        crops=F.interpolate(native.float(),(512,512),mode='bilinear',align_corners=False,antialias=True).round().byte()
        labels,_=engine.face_parser.parse(crops)
        native_labels=F.interpolate(labels[:,None].float(),(size,size),mode='nearest')[:,0].byte()
        resized=F.interpolate(crops.float(),(size,size),mode='bilinear',align_corners=False,antialias=True).round().byte()
        engine.pipeline.load_models_to_device(['vae'])
        # The upstream convenience encode/decode stages tensors on CPU. Invoke
        # their identical non-tiled CUDA kernels directly for this short ablation.
        vae=engine.pipeline.vae
        if any(p.device.type!='cuda' for p in [*vae.parameters(),*vae.buffers()]):
            raise RuntimeError('VAE ablation model is off CUDA')
        inputs=preprocess_video(crops,engine.pipeline.torch_dtype,engine.pipeline.device)
        latent=vae.single_encode(inputs,engine.pipeline.device)
        reconstructed=vae.single_decode(latent,engine.pipeline.device)
        decoded=((reconstructed[0].permute(1,0,2,3).float()+1)*127.5).clamp(0,255).byte()
        if decoded.shape!=crops.shape:raise RuntimeError('VAE diagnostic timeline mismatch')
        expanded=F.interpolate(decoded.float(),(size,size),mode='bilinear',align_corners=False,antialias=True).round().byte()
        rows={'resize_vs_native':region_metrics(native,resized,native_labels),
              'vae_vs_resized':region_metrics(crops,decoded,labels),
              'resize_and_vae_vs_native':region_metrics(native,expanded,native_labels)}
        out.mkdir(parents=True)
        for name,frames in [('native',native),('resize',resized),('vae',expanded)]:
            writer=GpuEncoder(out/(name+'.mp4'),size,size)
            try:
                for i in range(0,len(frames),4):writer.write(frames[i:i+4])
                writer.finish(len(frames))
            finally:writer.abort()
    report={'policy':POLICY,'device':'cuda','cpu_offload':False,'source_sha256':media_checksum(source),
        'source_revision':SOURCE_REVISION,'checkpoint_sha256':STUDENT_SHA256,'roi':req.roi,
        'start_frame':req.start_frame,'frames':req.frames,'decoder':decode,'metrics':rows,
        'metrics_scope':'unencoded tensors; preview videos use NVENC',
        'denoising_or_composition_assessed':False,'beard_specific_metric':False,
        'perceptual_quality_certified':False}
    (out/'detail.json').write_text(json.dumps(report,indent=2))
    return report
