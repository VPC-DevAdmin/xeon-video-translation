"""Download fixed LipForcing inference assets into an independent model folder."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCES=[
 ('JinhyukJang/lipforcing','49f1f15bdc0d266e6e6ef64ccaa1ee86367a8799',
  ['lipforcing_14b.pth'],''),
 ('Wan-AI/Wan2.1-T2V-14B','a064a6c71f5be440641209c07bf2a5ce7a2ff5e4',
  ['Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth','google/umt5-xxl/special_tokens_map.json',
   'google/umt5-xxl/spiece.model','google/umt5-xxl/tokenizer.json','google/umt5-xxl/tokenizer_config.json'],'wan'),
 ('facebook/wav2vec2-base-960h','22aad52d435eb6dbaf354bdad9b0da84ce7d6156',
  ['config.json','preprocessor_config.json','pytorch_model.bin'],'wav2vec'),
]
STUDENT_SHA='ea9f111f374a208a80b6604e2c698639f03ad666bb7cda72c727a93cd43e4307'


def sha(path):
 value=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''):value.update(chunk)
 return value.hexdigest()


def main():
 from huggingface_hub import snapshot_download,HfApi
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=True);manifest=[]
 for repo,revision,names,folder in SOURCES:
  info=HfApi().model_info(repo,revision=revision,files_metadata=True)
  if info.sha!=revision:raise RuntimeError('Model revision mismatch')
  metadata={s.rfilename:s for s in info.siblings}
  destination=args.output/folder
  snapshot_download(repo,revision=revision,allow_patterns=names,local_dir=destination,max_workers=2)
  files={}
  for name in names:
   path=destination/name;actual=sha(path);lfs=metadata[name].lfs
   expected=lfs.sha256 if lfs else None
   if expected and actual!=expected:raise RuntimeError('Downloaded checksum mismatch: '+name)
   if name=='lipforcing_14b.pth' and actual!=STUDENT_SHA:raise RuntimeError('Unexpected LipForcing checkpoint')
   files[name]={'bytes':path.stat().st_size,'sha256':actual}
  manifest.append({'repo':repo,'revision':revision,'folder':folder,'files':files})
  (args.output/'download-manifest.json').write_text(json.dumps(manifest,indent=2))
  print(repo,'verified',flush=True)


if __name__=='__main__':main()
