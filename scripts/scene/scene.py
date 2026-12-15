# scene.py NAME : text-to-video scene (5 s), then a first/last-frame bridge back to the start, giving a 10 s loop.
import glob, json, os, sys, time, torch
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
n = sys.argv[1]; R = "/work2/scenes"; j = json.load(open(f"{R}/{n}.json"))
W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，畸形的，静止不动的画面，杂乱的背景，倒着走，慢动作，镜头推进，变焦，快速运动，抖动，镜头移动，摇镜头，前景人物，特写人脸"
def load(M):
    return WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
        ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
        ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
        ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
        tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/"))
def log(*a): print(time.strftime("%H:%M:%S"), n, *a, flush=True)
a = f"{R}/{n}-a.mp4"; b = f"{R}/{n}-b.mp4"
if not os.path.exists(a):
    t = time.time(); pipe = load(W + "/Wan2.2-T2V-A14B"); log("t2v loaded")
    v = pipe(prompt=j["prompt"], negative_prompt=NEG, seed=j.get("seed", 1), tiled=True, height=720, width=1280, num_frames=81)
    v[0].save(f"{R}/{n}-first.png"); v[-1].save(f"{R}/{n}-last.png")
    save_video(v, a + ".tmp.mp4", fps=16, quality=9); os.rename(a + ".tmp.mp4", a); log("t2v done", round(time.time() - t))
    del pipe, v; torch.cuda.empty_cache()
if not os.path.exists(b):
    from PIL import Image
    t = time.time(); pipe = load(W + "/Wan2.2-I2V-A14B"); log("i2v loaded")
    s = Image.open(f"{R}/{n}-last.png").convert("RGB"); e = Image.open(f"{R}/{n}-first.png").convert("RGB")
    v = pipe(prompt=j["prompt"], negative_prompt=NEG, seed=j.get("seed", 1), tiled=True, input_image=s, end_image=e,
             height=720, width=1280, num_frames=81, switch_DiT_boundary=0.9)
    save_video(v, b + ".tmp.mp4", fps=16, quality=9); os.rename(b + ".tmp.mp4", b); log("bridge done", round(time.time() - t))
