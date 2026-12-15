# cont.py NAME K : run the scene on without repeating. Each new 5 s take starts from the last frame of the take before it (image-to-video).
import glob, json, os, re, sys, time, torch, cv2
from PIL import Image
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
n = sys.argv[1]; K = int(sys.argv[2]); T = sys.argv[3] if len(sys.argv) > 3 else "x"; R = "/work2/scenes"; j = json.load(open(f"{R}/{n}.json"))
W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"; M = W + "/Wan2.2-I2V-A14B"
NEG = re.search(r"NEG = \"(.*)\"", open("/work2/t2v.py").read()).group(1)
c = cv2.VideoCapture(f"{R}/{n}-a.mp4"); f = None
while True:
    ok, g = c.read()
    if not ok: break
    f = g
last = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
    ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
    tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/"))
for k in range(1, K + 1):
    o = f"{R}/{n}-{T}{k}.mp4"; t = time.time()
    if os.path.exists(o):
        c = cv2.VideoCapture(o)
        while True:
            ok, g = c.read()
            if not ok: break
            f = g
        last = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); continue
    v = pipe(prompt=j.get("prompt_" + T, j["prompt"]), negative_prompt=NEG, seed=j.get("seed", 1) + 10 * k + (100 if T != "x" else 0), tiled=True, input_image=last,
             height=720, width=1280, num_frames=81, switch_DiT_boundary=0.9)
    save_video(v, o + ".tmp.mp4", fps=16, quality=9); os.rename(o + ".tmp.mp4", o); last = v[-1]
    print(time.strftime("%H:%M:%S"), n, k, "done", round(time.time() - t), flush=True)
