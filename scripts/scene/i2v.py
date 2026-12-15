# i2v.py JSON OUT STARTVIDEO STARTFRAME [ENDVIDEO ENDFRAME] : one 5 s take from a chosen start frame (and optional end frame). Frame -1 is the last.
import glob, json, os, re, sys, time, torch, cv2
from PIL import Image
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
R = "/work2/scenes"; j = json.load(open(f"{R}/{sys.argv[1]}.json")); o = f"{R}/{sys.argv[2]}.mp4"
def grab(p, i):
    c = cv2.VideoCapture(f"{R}/{p}.mp4"); fr = []
    while True:
        ok, g = c.read()
        if not ok: break
        fr.append(g)
    return Image.fromarray(cv2.cvtColor(fr[int(i)], cv2.COLOR_BGR2RGB))
kw = dict(input_image=grab(sys.argv[3], sys.argv[4]))
if len(sys.argv) > 6: kw["end_image"] = grab(sys.argv[5], sys.argv[6])
W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"; M = W + "/Wan2.2-I2V-A14B"
pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
    ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
    ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
    tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/"))
t = time.time()
v = pipe(prompt=j["prompt"], negative_prompt=j["neg"], seed=j.get("seed", 1), tiled=True, height=720, width=1280, num_frames=81, switch_DiT_boundary=0.9, **kw)
save_video(v, o + ".tmp.mp4", fps=16, quality=9); os.rename(o + ".tmp.mp4", o)
print(time.strftime("%H:%M:%S"), o, "done", round(time.time() - t), flush=True)
