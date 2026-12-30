import json
import random
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

root = "/models/coqui-tts/tts/tts_models--multilingual--multi-dataset--xtts_v2"
config = XttsConfig()
config.load_json(root + "/config.json")
assert "hu" in config.languages
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=root, eval=True, use_deepspeed=False)
model.cuda()
if not Path("ref.wav").exists():
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            "13.76",
            "-t",
            "10.92",
            "-i",
            "/work2/scenes/london-e5-v18/original.mp4",
            "-af",
            "highpass=f=80,lowpass=f=10500",
            "-ar",
            "24000",
            "-ac",
            "1",
            "ref.wav",
        ],
        check=True,
    )
gpt, sp = model.get_conditioning_latents(
    audio_path=["ref.wav"], gpt_cond_len=10, gpt_cond_chunk_len=5, max_ref_length=11
)

# Filenames, RNG seeds and speed for the selected takes after listening and ASR.
takes = [
    ("fix-0-1", 21713, 1.06),
    ("hu-1-1", 4230, 1.10),
    ("hu-2-1", 4231, 1.10),
    ("hu-3-2", 4263, 1.15),
    ("fix-4-0", 21686, 1.035),
    ("last-5-0", 71346, 1.02),
    ("hu-6-2", 4266, 1.15),
    ("new-7-0", 28939, 1.06 - 0.07),
]
for (name, seed, speed), (lo, hi, text, line) in zip(
    takes, json.loads(Path("lines.json").read_text()), strict=True
):
    p = Path(name + ".wav")
    if p.exists():
        continue
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    with torch.no_grad():
        w = model.inference(
            line,
            "hu",
            gpt,
            sp,
            temperature=0.62,
            top_p=0.83,
            top_k=45,
            repetition_penalty=5.0,
            speed=speed,
            enable_text_splitting=False,
        )["wav"]
    sf.write(str(p), w, 24000)
    print(p, "want", round(hi - lo, 2), "got", round(len(w) / 24000, 2), flush=True)
