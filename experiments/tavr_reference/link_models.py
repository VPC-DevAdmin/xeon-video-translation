from pathlib import Path
import shutil
root=Path('/tavr-models');base=root/'pretrained/Wan2.1-T2V-14B';base.mkdir(parents=True,exist_ok=True)
for name in ['Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth','google']:
 p=base/name
 if not p.exists():p.symlink_to(Path('/models/lipforcing-oct9/wan')/name)
for name,target in [('wav2vec2-xlsr-53-espeak-cv-ft',root/'wav2vec2-xlsr-53-espeak-cv-ft'),('dw-ll_ucoco_384.onnx',root/'DWPose/dw-ll_ucoco_384.onnx')]:
 p=base/name
 if not p.is_symlink():p.symlink_to(target)
shutil.copy('/evaluation/yolo11x.pt',base/'yolo11x.pt')
