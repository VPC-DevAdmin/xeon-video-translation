"""Run the pinned upstream TAVR with one narrowly scoped Blackwell adapter."""
import argparse,json,logging,runpy,sys,time
from pathlib import Path
from blackwell import install,probe
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--sample',required=True);p.add_argument('--models',required=True);p.add_argument('--output',required=True)
a=p.parse_args();sys.path.insert(0,a.source);install()
root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
(root/'attention-probe.json').write_text(json.dumps(probe(),indent=2))
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
import onnxruntime as ort
ort.preload_dlls()
from tavr.pipeline import Sample,Tavr
from tavr.preprocess import audio
from short_audio import _normalise_loudness
audio._normalise_loudness=_normalise_loudness
from tavr.sampling import SamplingConfig
from tavr import sampling
original_scheduler=sampling.build_scheduler
def logged_scheduler(*args,**kwargs):
    sched=original_scheduler(*args,**kwargs);step=sched.step;counter=[0]
    def logged_step(*a,**kw):
        result=step(*a,**kw);counter[0]+=1
        if counter[0]%6==0:logging.info("Denoising step %d/24",counter[0])
        return result
    sched.step=logged_step;return sched
sampling.build_scheduler=logged_scheduler
import torch
started=time.monotonic()
with torch.inference_mode():
    engine=Tavr(Path(a.models)/'TAVR/tavr_transformer.safetensors',Path(a.models))
    providers=engine.pose.session.get_providers()
    if 'CUDAExecutionProvider' not in providers: raise RuntimeError('Pose CUDA provider missing')
    engine.run(Sample.from_dir(Path(a.sample)),root/'generated_target.mp4',SamplingConfig())
(root/'runtime.json').write_text(json.dumps(dict(seconds=time.monotonic()-started,peak_vram_bytes=torch.cuda.max_memory_allocated(),providers=providers),indent=2))
