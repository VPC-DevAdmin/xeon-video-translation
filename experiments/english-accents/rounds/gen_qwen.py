import json, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
W="/data/accent-dec20/sota"
m=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16)
V={"georgia":"A man in his forties from rural Georgia with a strong, authentic Southern American accent: slow drawl, long drawn-out vowels, warm and relaxed, speaking naturally to a camera.",
   "texas":"A middle-aged man from East Texas with a thick Texan Southern drawl and twang, friendly and unhurried, natural conversational delivery."}
for l in json.load(open(f"{W}/in/lines.json")):
    for k,v in V.items():
        torch.manual_seed(l["i"])
        w,sr=m.generate_voice_design(text=l["text"], instruct=v, language="English")
        sf.write(f"{W}/out/qwen/L{l[chr(105)]}-{k}.wav", w[0], sr); print(l["i"],k,flush=True)
