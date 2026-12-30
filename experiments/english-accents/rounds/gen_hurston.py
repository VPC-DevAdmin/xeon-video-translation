import sys, json, torch, soundfile as sf
sys.path.insert(0, "/data/accent-dec20/sota/src/hurston-1")
from hurston import Hurston, describe
W = "/data/accent-dec20/sota"; import os; os.makedirs(f"{W}/out/hurston", exist_ok=True)
tts = Hurston(check=True)
lines = json.load(open(f"{W}/in/lines.json"))
for style in ("clear conversational voice", "casual conversational voice"):
    tag = style.split()[0]
    d = describe("Male", "adult", "Southern American accent", style, "natural pacing")
    for l in lines:
        for seed in (1, 2):
            torch.manual_seed(seed * 100 + l["i"])
            y = tts(l["text"], d)
            sf.write(f"{W}/out/hurston/L{l[i]}-{tag}-s{seed}.wav", y, 24000)
            print(l["i"], tag, seed, round(len(y) / 24000, 2), flush=True)
