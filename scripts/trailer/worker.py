# worker.py KIND WORKER_ID : restart-safe queue worker. Jobs: /work/trailer/jobs/KIND/NAME.json
# Output exists = done. Claim = /work/trailer/claims/NAME (dir, atomic). Stale claims are taken over.
import glob, json, os, sys, time, traceback
KIND, WID = sys.argv[1], sys.argv[2]
R = "/work/trailer"; PRI = ["qie", "i2v", "t2v"]
EXT = {"qie": ("stills", ".png"), "i2v": ("clips", ".mp4"), "t2v": ("clips", ".mp4")}
STALE = {"qie": 900, "i2v": 4200, "t2v": 4200}
def outp(kind, name): d, e = EXT[kind]; return f"{R}/{d}/{name}{e}"
def pending(kind):
    res = []
    for f in sorted(glob.glob(f"{R}/jobs/{kind}/*.json")):
        n = os.path.basename(f)[:-5]
        if os.path.exists(outp(kind, n)) or os.path.exists(f"{R}/failed/{n}"): continue
        res.append(n)
    return res
def avail(kind):
    r = []
    for n in pending(kind):
        c = f"{R}/claims/{n}"
        if os.path.isdir(c) and time.time() - os.path.getmtime(c) < STALE[kind]:
            own = open(c + "/owner").read().strip() if os.path.exists(c + "/owner") else ""
            if own != WID: continue
        r.append(n)
    return r
def claim(kind, n):
    c = f"{R}/claims/{n}"
    try: os.mkdir(c)
    except FileExistsError:
        try:
            own = open(c + "/owner").read().strip() if os.path.exists(c + "/owner") else ""
            if own == WID: os.utime(c); return True
            if time.time() - os.path.getmtime(c) < STALE[kind]: return False
            os.rename(c, f"{c}.stale.{WID}.{int(time.time())}"); os.mkdir(c)
        except OSError: return False
    open(c + "/owner", "w").write(WID); return True
def log(*a): print(time.strftime("%m-%d %H:%M:%S"), WID, KIND, *a, flush=True)
if not avail(KIND): sys.exit(0)
if any(avail(k) for k in PRI[:PRI.index(KIND)]): sys.exit(0)
import torch
from PIL import Image
W = "/models/wow"; A = W + "/Wan2.2-Animate-14B"
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走，噘嘴，撅嘴，闭眼，闭着眼睛，长时间眨眼，张嘴，张开嘴巴，说话，嘴唇动，露出牙齿，慢动作，镜头推进，变焦，快速运动，抖动"
t0 = time.time()
if KIND == "qie":
    from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
    pipe = QwenImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
        ModelConfig(path=sorted(glob.glob(W + "/Qwen-Image-Edit-2511/transformer/diffusion_pytorch_model*.safetensors"))),
        ModelConfig(path=sorted(glob.glob(W + "/Qwen-Image/text_encoder/model*.safetensors"))),
        ModelConfig(path=W + "/Qwen-Image/vae/diffusion_pytorch_model.safetensors")],
        processor_config=ModelConfig(path=W + "/Qwen-Image-Edit/processor/"))
else:
    from diffsynth.utils.data import save_video
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    M = W + ("/Wan2.2-I2V-A14B" if KIND == "i2v" else "/Wan2.2-T2V-A14B")
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=[
        ModelConfig(path=sorted(glob.glob(M + "/high_noise_model/diffusion_pytorch_model*.safetensors"))),
        ModelConfig(path=sorted(glob.glob(M + "/low_noise_model/diffusion_pytorch_model*.safetensors"))),
        ModelConfig(path=A + "/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=A + "/Wan2.1_VAE.pth")],
        tokenizer_config=ModelConfig(path=A + "/google/umt5-xxl/"))
log("loaded", round(time.time() - t0, 1))
def run(j, n):
    out = outp(KIND, n); tmp = out.replace(n, ".tmp-" + n)
    if KIND == "qie":
        refs = []
        for r in j["ref"]:
            im = Image.open(r).convert("RGB")
            if j.get("crop"): im = im.crop(tuple(j["crop"]))
            refs.append(im)
        img = pipe(j["prompt"], edit_image=refs, seed=j.get("seed", 1), num_inference_steps=40, height=720, width=1280,
                   edit_image_auto_resize=True, zero_cond_t=True)
        img.save(tmp)
    elif KIND == "i2v":
        im = Image.open(j["image"]).convert("RGB")
        end = Image.open(j["end"]).convert("RGB").resize(im.size) if j.get("end") else None   # optional last frame
        neg = NEG
        for t in j.get("neg_drop", []): neg = neg.replace(t + "，", "").replace(t, "")   # per-job: allow e.g. a toothy smile
        v = pipe(prompt=j["prompt"], negative_prompt=neg, seed=j.get("seed", 1), tiled=True, input_image=im, end_image=end,
                 height=im.height, width=im.width, num_frames=81, switch_DiT_boundary=0.9)
        save_video(v, tmp, fps=16, quality=9)
    else:
        v = pipe(prompt=j["prompt"], negative_prompt=NEG, seed=j.get("seed", 1), tiled=True, height=720, width=1280, num_frames=81)
        save_video(v, tmp, fps=16, quality=9)
    os.rename(tmp, out)
while True:
    if any(avail(k) for k in PRI[:PRI.index(KIND)]): log("higher-priority work waiting, yielding"); break
    n = next((x for x in pending(KIND) if claim(KIND, x)), None)
    if n is None: break
    t = time.time(); log("start", n)
    try:
        run(json.load(open(f"{R}/jobs/{KIND}/{n}.json")), n); log("done", n, round(time.time() - t, 1))
    except Exception as e:
        traceback.print_exc(); cnt = f"{R}/claims/{n}/fails"
        k = int(open(cnt).read()) + 1 if os.path.exists(cnt) else 1
        open(cnt, "w").write(str(k)); log("FAILED", n, k, repr(e)[:200])
        if k >= 3: open(f"{R}/failed/{n}", "w").write(repr(e))
        sys.exit(1)  # fresh process (and GPU check) before the next try
