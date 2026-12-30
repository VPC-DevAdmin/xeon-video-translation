import glob, json, os, torch, torchaudio
from chatterbox.tts import ChatterboxTTS
W="/data/accent-dec20/sota"; m=ChatterboxTTS.from_pretrained(device="cuda"); lines=json.load(open(W+"/in/lines.json"))
for r in sorted(glob.glob(W+"/refs2/*.wav")):
    k=os.path.basename(r)[:-4]
    for l in lines:
        torch.manual_seed(l["i"]); w=m.generate(l["text"], audio_prompt_path=r, exaggeration=0.6, cfg_weight=0.4)
        torchaudio.save("%s/r2/raw/chatterbox-%s-L%d.wav"%(W,k,l["i"]), w.cpu(), m.sr)
    print(k, flush=True)
