import glob, os, soundfile as sf, torch
from cosyvoice.cli.cosyvoice import CosyVoice3
W="/data/accent-dec20/sota"; voice=CosyVoice3("/models/cosyvoice3-oct8", fp16=False, load_trt=False, load_vllm=False)
for f in sorted(glob.glob(W+"/r4/knn/*.wav")):
    try:
        parts=list(voice.inference_vc(f, W+"/refs/speaker-12s.wav", stream=False))
        w=torch.cat([p["tts_speech"] for p in parts], dim=1).squeeze(0).float().cpu().numpy()
        sf.write(W+"/r4/knn-cosy/"+os.path.basename(f), w, voice.sample_rate, subtype="PCM_16"); print(os.path.basename(f), flush=True)
    except Exception as e: print("ERR", os.path.basename(f), repr(e)[:200], flush=True)
