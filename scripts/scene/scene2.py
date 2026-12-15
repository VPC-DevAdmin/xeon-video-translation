# scene2.py NAME : rebuild the loop with ONE model. Start still = a mid frame of the earlier image-to-video pass (already in the
# look of that model); pass c runs on from it, pass d returns to it (first/last-frame). c + d = 10 s loop.
import glob, json, os, sys, time, torch, cv2
from PIL import Image
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
n = sys.argv[1]; R = "/work2/scenes"; j = json.load(open(f"{R}/{n}.json"))
W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"; M = W + "/Wan2.2-I2V-A14B"
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，畸形的，静止不动的画面，杂乱的背景，倒着走，慢动作，镜头推进，变焦，快速运动，抖动，镜头移动，摇镜头，前景人物，特写人脸"
def log(*a): print(time.strftime("%H:%M:%S"), n, *a, flush=True)
c = cv2.VideoCapture(f"{R}/{n}-b.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, 60); ok, f = c.read()
s0 = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); s0.save(f"{R}/{n}-s0.png")
pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
    ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
    tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/")); log("loaded")
def run(tag, start, end):
    o = f"{R}/{n}-{tag}.mp4"; t = time.time()
    v = pipe(prompt=j["prompt"], negative_prompt=NEG, seed=j.get("seed", 1), tiled=True, input_image=start, end_image=end,
             height=720, width=1280, num_frames=81, switch_DiT_boundary=0.9)
    save_video(v, o + ".tmp.mp4", fps=16, quality=9); os.rename(o + ".tmp.mp4", o); log(tag, "done", round(time.time() - t)); return v[-1]
last = run("c", s0, None); last.save(f"{R}/{n}-c-last.png"); run("d", last, s0)
