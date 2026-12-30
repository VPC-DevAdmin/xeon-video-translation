import json, torch, torchaudio
from chatterbox.tts import ChatterboxTTS
W="/data/accent-dec20/sota"; m=ChatterboxTTS.from_pretrained(device="cuda")
lines=json.load(open(f"{W}/in/lines.json"))
for ref in ("hurston-male","p310"):
    for tag,ex,cfg in (("default",0.5,0.5),("strong",0.75,0.3)):
        for l in lines:
            torch.manual_seed(l["i"])
            w=m.generate(l["text"], audio_prompt_path=f"{W}/refs/{ref}.wav", exaggeration=ex, cfg_weight=cfg)
            torchaudio.save(f"{W}/out/chatterbox/L{l[chr(105)]}-{ref}-{tag}.wav", w.cpu(), m.sr); print(l["i"],ref,tag,flush=True)
