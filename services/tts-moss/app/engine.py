"""Pinned MOSS-TTS v1.5: CUDA BF16 LM, FP32 codec and native token duration."""
import hashlib
import json
import os
from pathlib import Path
import time

POLICY='moss-tts-v1.5-cuda-v1'
MODEL_REVISION='cdd3b911b1585e3f2dbc7775ef10f9926f58850a'
CODEC_REVISION='3cd226ba2947efa357ef453bcad111b6eafba782'
# Every language the model documents. Which of them a translation may use is decided
# by the caller (the backend's own list of languages checked end to end).
LANGUAGES={'en':'English','es':'Spanish','fr':'French','de':'German','it':'Italian','pt':'Portuguese',
    'zh':'Chinese','yue':'Cantonese','ja':'Japanese','ko':'Korean','ru':'Russian','ar':'Arabic','cs':'Czech',
    'da':'Danish','nl':'Dutch','fi':'Finnish','el':'Greek','he':'Hebrew','hi':'Hindi','hu':'Hungarian',
    'mk':'Macedonian','ms':'Malay','fa':'Persian','pl':'Polish','ro':'Romanian','sw':'Swahili','sv':'Swedish',
    'tl':'Tagalog','th':'Thai','tr':'Turkish','vi':'Vietnamese'}


def validate(root,revision):
    manifest=json.loads((root/'download-manifest.json').read_text())
    if manifest['revision']!=revision:raise RuntimeError('Unapproved model revision')
    for name,checksum in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:
            raise RuntimeError(f'Checkpoint checksum mismatch: {name}')


class Engine:
    def __init__(self):
        import torch
        from transformers import AutoModel,AutoProcessor
        from transformers.utils import logging
        if not torch.cuda.is_available():raise RuntimeError('MOSS requires CUDA; CPU fallback disabled')
        torch.set_num_threads(4)
        torch.backends.cuda.enable_cudnn_sdp(False)
        logging.disable_progress_bar()
        root=Path(os.environ.get('MOSS_MODEL_DIR','/models/moss-tts-v1.5-oct8'))
        codec=Path(os.environ.get('MOSS_CODEC_DIR','/models/moss-codec-oct8'))
        validate(root,MODEL_REVISION);validate(codec,CODEC_REVISION)
        # Custom model code is among the revision-pinned, checksummed files.
        self.processor=AutoProcessor.from_pretrained(str(root),codec_path=str(codec),trust_remote_code=True)
        self.processor.audio_tokenizer=self.processor.audio_tokenizer.float().to('cuda').eval()
        self.model=AutoModel.from_pretrained(str(root),trust_remote_code=True,attn_implementation='sdpa',dtype=torch.bfloat16).to('cuda').eval()
        config=json.loads((codec/'config.json').read_text())
        self.token_rate=config['sampling_rate']/config['downsample_rate']
        self.gpu=torch.cuda.get_device_name();self.references={}
        self.audit()

    def audit(self):
        for name,model in [('language_model',self.model),('codec_encoder_decoder',self.processor.audio_tokenizer)]:
            if {p.device.type for p in model.parameters()}!={'cuda'}:raise RuntimeError(f'{name} has non-CUDA parameters')
        return {'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}

    def render(self,req):
        return self.render_many(req,[(req.seed,req.output_path)],single=True)[0]

    def render_many(self,req,takes,single=False):
        """Takes of one line that differ only in their seed, made in one pass of the model.

        Each take draws its random numbers from its own seed, in the order it would
        alone, so a take is the same audio whether it is made alone or with others.
        `single` is the original one-take path, kept as it was.
        """
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        self.audit()
        reference=Path(req.reference_path)
        info=sf.info(reference)
        if not 1<=info.duration<=30:raise ValueError('Use 1–30 seconds of clean single-speaker reference')
        reference_hash=hashlib.sha256(reference.read_bytes()).hexdigest()
        started=time.perf_counter()
        with torch.inference_mode():
            if reference_hash not in self.references:
                data,rate=sf.read(reference,dtype='float32',always_2d=True)
                wave=torch.from_numpy(data.T.copy()).to('cuda')
                if rate!=self.processor.model_config.sampling_rate:
                    wave=torchaudio.functional.resample(wave,rate,self.processor.model_config.sampling_rate)
                tokens=self.processor.encode_audios_from_wav([wave],self.processor.model_config.sampling_rate,n_vq=self.processor.model_config.n_vq)[0]
                if len(self.references)>=32:self.references.pop(next(iter(self.references)))
                self.references[reference_hash]=tokens
            if single:torch.manual_seed(req.seed)
            kwargs={'text':req.text,'reference':[self.references[reference_hash]],'language':LANGUAGES[req.language]}
            if req.target_seconds is not None:kwargs['tokens']=max(1,round(req.target_seconds*self.token_rate))
            if req.style=='conversational':kwargs['instruction']='Speak naturally, warmly and conversationally.'
            batch=self.processor([[self.processor.build_user_message(**kwargs)]],mode='generation')
            if single:
                outputs=self.model.generate(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'),max_new_tokens=512)
                audios=[self.processor.decode(outputs)[0].audio_codes_list[0]]
            else:
                generators=[torch.Generator(device='cuda').manual_seed(seed) for seed,_ in takes]
                outputs=generate_rows(self.model,batch['input_ids'].to('cuda').repeat(len(takes),1,1),batch['attention_mask'].to('cuda').repeat(len(takes),1),512,generators)
                audios=[]
                for generator,output in zip(generators,outputs):
                    # The decoder sees what it would after this take alone.
                    torch.cuda.set_rng_state(generator.get_state())
                    audios.append(self.processor.decode([output])[0].audio_codes_list[0])
            torch.cuda.synchronize()
        seconds=time.perf_counter()-started
        return [self._save(req,seed,path,audio,reference_hash,kwargs,seconds,len(takes)) for (seed,path),audio in zip(takes,audios)]

    def _save(self,req,seed,output_path,audio,reference_hash,kwargs,seconds,together):
        import numpy as np
        import soundfile as sf
        data=audio.detach().float().cpu().numpy().reshape(-1)
        if not data.size or not np.isfinite(data).all():raise ValueError('Empty or invalid generated speech')
        peak=float(np.abs(data).max())
        if peak>=1:data*=.98/peak
        output=Path(output_path);output.parent.mkdir(parents=True,exist_ok=True)
        pending=output.with_suffix('.pending.wav');rate=self.processor.model_config.sampling_rate
        sf.write(pending,data,rate,subtype='PCM_24');pending.replace(output)
        report={'policy':POLICY,'model_revision':MODEL_REVISION,'codec_revision':CODEC_REVISION,
                'dtype':'bfloat16','codec_dtype':'float32','devices':self.audit(),'cpu_offload':False,'gpu':self.gpu,
                'reference_sha256':reference_hash,'language':req.language,'text':req.text,'style':req.style,'seed':seed,
                'target_seconds':req.target_seconds,'requested_tokens':kwargs.get('tokens'),'token_rate':self.token_rate,
                'sample_rate':rate,'audio_seconds':len(data)/rate,'generation_seconds':seconds,**({'made_together':together} if together>1 else {}),
                'pre_gain_peak':peak,'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
        output.with_suffix('.model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        return report


def generate_rows(model,input_ids,attention_mask,max_new_tokens,generators):
    """The model's own `generate` for identical prompts, with one random stream per row.

    The model runs once per step for every row. Everything after it -- masking,
    sampling, the delay pattern -- is the model's code applied to one row at a time
    with that row's generator, so a row's tokens do not depend on its neighbours.
    A row stops where it would alone; it is then fed padding the others never see.
    """
    import inspect
    import sys
    import torch
    import torch.nn.functional as F
    module=sys.modules[type(model).__module__]
    utils=sys.modules[module.sample_token.__module__]
    config=model.config
    defaults={name:value.default for name,value in inspect.signature(model.generate).parameters.items()}
    if defaults['audio_repetition_penalty']!=1.0 or defaults['text_temperature']<=0 or defaults['audio_temperature']<=0:
        raise RuntimeError('Unexpected MOSS sampling defaults')

    def sample(logits,top_p,top_k,generator):
        # inference_utils.sample_token without a repetition penalty, drawing from `generator`.
        size=logits.size(-1);shape=logits.shape
        flat=logits.view(-1,size)
        if top_k is not None and top_k>0:flat=utils.apply_top_k(flat,top_k)
        if top_p is not None and top_p<1.0:flat=utils.apply_top_p_optimized(flat,top_p)
        return torch.multinomial(F.softmax(flat,dim=-1),num_samples=1,generator=generator).view(shape[:-1])

    device=input_ids.device
    rows,seq_len,n_vq=input_ids.shape
    if rows!=len(generators) or any(not torch.equal(input_ids[0],row) for row in input_ids[1:]):
        raise RuntimeError('Takes made together must share one prompt')
    n_vq-=1
    big=torch.iinfo(torch.int64).max
    exclude0=torch.tensor([config.pad_token_id,config.audio_assistant_gen_slot_token_id,config.audio_assistant_delay_slot_token_id,config.audio_end_token_id],device=device)
    exclude1=torch.ones(config.language_config.vocab_size,device=device).bool()
    exclude1[[config.audio_assistant_gen_slot_token_id,config.audio_assistant_delay_slot_token_id]]=False
    state=[]
    for row in range(rows):
        ids=input_ids[row:row+1]
        continuing=(ids[:,-1,0]==config.audio_start_token_id)|(ids[:,-1,0]==config.audio_assistant_gen_slot_token_id)
        starts=module.find_last_equal_C(ids[...,0],config.audio_start_token_id)
        started=continuing&(starts!=-1)
        lengths=torch.zeros(1,dtype=torch.int64,device=device)
        lengths[started]=seq_len-starts[started]
        state.append({'stopping':torch.zeros(1,dtype=torch.bool,device=device),'audio_lengths':lengths,
            'delayed':torch.full((1,),big,dtype=torch.int64,device=device),'is_audio':started.clone(),'ids':ids[:],'done':False})
    padding=torch.cat([torch.full((1,1,1),config.pad_token_id,device=device,dtype=input_ids.dtype),
                       torch.full((1,1,n_vq),config.audio_pad_code,device=device,dtype=input_ids.dtype)],dim=2)
    current,mask,past=input_ids,attention_mask,None
    for step in range(max_new_tokens):
        outputs=model(input_ids=current,attention_mask=mask,past_key_values=past,use_cache=True)
        past=outputs.past_key_values
        fed=[];alive=[]
        for row,(one,generator) in enumerate(zip(state,generators)):
            if one['done']:
                fed.append(padding);alive.append(torch.zeros(1,dtype=torch.bool,device=device));continue
            logits=[(logit[row:row+1,-1,:]/defaults['text_temperature']) if index==0 else (logit[row:row+1,-1,:]/defaults['audio_temperature']) for index,logit in enumerate(outputs.logits)]
            logits[0]=logits[0].clone()
            stopping,delayed,is_audio=one['stopping'],one['delayed'],one['is_audio']
            text=torch.full((1,),config.pad_token_id,device=device)
            text[~stopping&(delayed<n_vq)]=config.audio_assistant_delay_slot_token_id
            audio_end=~stopping&(delayed==n_vq)
            text[audio_end]=config.audio_end_token_id
            is_audio[audio_end]=False
            sampling_text=~stopping&(delayed>n_vq)
            logits[0][~is_audio]=logits[0][~is_audio].index_fill(-1,exclude0,float('-inf'))
            logits[0][is_audio]=logits[0][is_audio].masked_fill(exclude1,float('-inf'))
            if step==0:logits[0][...,151662]=float('-inf')
            if step<=n_vq:logits[0][...,config.im_end_token_id]=float('-inf')
            text[sampling_text]=sample(logits[0][sampling_text],defaults['text_top_p'],defaults['text_top_k'],generator)
            is_audio[text==config.audio_start_token_id]=True
            stopping[text==config.im_end_token_id]=True
            audio=torch.full((1,n_vq),config.audio_pad_code,device=device)
            before=one['audio_lengths'].unsqueeze(1)>torch.arange(n_vq,dtype=int,device=device).expand(1,n_vq)
            after=torch.arange(n_vq,dtype=int,device=device).expand(1,n_vq)>delayed.unsqueeze(1)-1
            after[delayed==big]=True
            sampling_audio=before&after
            audio[~sampling_audio]=config.audio_pad_code
            if sampling_audio.sum()>0:
                first=logits[1][sampling_audio[:,0]]
                rest=torch.stack(logits[2:],dim=1)[sampling_audio[:,1:]]
                first[...,config.audio_pad_code]=float('-inf')
                rest[...,config.audio_pad_code]=float('-inf')
                audio[:,0][sampling_audio[:,0]]=sample(first,defaults['audio_top_p'],defaults['audio_top_k'],generator)
                audio[:,1:][sampling_audio[:,1:]]=sample(rest,defaults['audio_top_p'],defaults['audio_top_k'],generator)
            one['audio_lengths'][(text==config.audio_start_token_id)|(text==config.audio_assistant_gen_slot_token_id)|(text==config.audio_assistant_delay_slot_token_id)]+=1
            one['audio_lengths'][text==config.audio_end_token_id]=0
            delayed[(delayed==big)&(text==config.audio_assistant_delay_slot_token_id)]=0
            delayed[delayed!=big]+=1
            delayed[delayed>n_vq]=big
            token=torch.cat([text[:,None,None],audio[:,None,:]],dim=2)
            one['ids']=torch.cat([one['ids'],token],dim=1)
            fed.append(token);alive.append(~stopping)
            if bool(stopping.sum()==1):one['done']=True
        current=torch.cat(fed,dim=0)
        mask=torch.cat([mask,torch.cat(alive)[:,None]],dim=-1)
        if all(one['done'] for one in state):break
    results=[]
    for one in state:
        start=module.find_last_equal_C(input_ids[:1,:,0],config.im_start_token_id)+3
        results.append((seq_len-start[0],one['ids'][0][start[0]:]))
    return results
