# t2v.py NAME... : one 5 s text-to-video take per scene, one after another on one GPU (natively soft focus; loop is made later by playing it forward then back)
import glob, json, os, sys, time, torch
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
R = "/work2/scenes"; W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"; M = W + "/Wan2.2-T2V-A14B"
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，畸形的，静止不动的画面，杂乱的背景，倒着走，慢动作，镜头推进，变焦，快速运动，抖动，镜头移动，摇镜头，前景人物，特写人脸，行人走近，汽车驶近，前景植物，前景物体，相机，摄像机，三脚架，拍摄设备，显示屏"
pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
    ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
    tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/"))
for n in sys.argv[1:]:
    o = f"{R}/{n}-a.mp4"
    if os.path.exists(o): continue
    j = json.load(open(f"{R}/{n}.json")); t = time.time()
    v = pipe(prompt=j["prompt"], negative_prompt=NEG, seed=j.get("seed", 1), tiled=True, height=720, width=1280, num_frames=81)
    save_video(v, o + ".tmp.mp4", fps=16, quality=9); os.rename(o + ".tmp.mp4", o); print(time.strftime("%H:%M:%S"), n, "done", round(time.time() - t), flush=True)
