"""How far individual XTTS takes drift from the persona's voice (accent/style drift).

    python voice_drift.py --persona <id> --out /tmp/drift [--takes 8] [--temperatures 0.7,0.5]

Run inside the backend container (PYTHONPATH=/app). For each take: cosine similarity of
its XTTS speaker embedding and of its mean GPT style latent to the persona's own
conditioning. Takes are saved as WAV so the low-similarity ones can be listened to."""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

SENTENCES = [
    "Hi there, it's great to see you today.",
    "Our garden center carries several kinds of mulch, and the cedar blend is the most popular.",
    "You'll find the paint samples in aisle twelve, right next to the color matching station.",
    "If you're building a deck, pressure treated lumber is usually the best value.",
    "Let me know if there's anything else I can help you find.",
]


def cos(a, b):
    a, b = a.flatten().float().cpu(), b.flatten().float().cpu()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--persona", required=True); p.add_argument("--out", required=True)
    p.add_argument("--takes", type=int, default=8); p.add_argument("--temperatures", default="0.7,0.5"); p.add_argument("--voice"); p.add_argument("--sentences", default="")
    a = p.parse_args()
    from app.api.assistant import _speaker
    from app.pipeline import tts
    model, cond = _speaker(a.voice, a.persona)
    ref_gpt, ref_spk = cond["gpt_cond_latent"], cond["speaker_embedding"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for temperature in [float(t) for t in a.temperatures.split(",")]:
        chosen = [int(i) for i in a.sentences.split(",")] if a.sentences else range(len(SENTENCES))
        for s in chosen:
            sentence = SENTENCES[s]
            for take in range(a.takes):
                with torch.inference_mode():
                    wav = np.asarray(model.inference(sentence, tts.XTTS_LANG_CODES["en"], ref_gpt, ref_spk,
                                                     temperature=temperature, repetition_penalty=10.0)["wav"], np.float32)
                path = out / f"t{temperature}-s{s}-k{take}.wav"
                sf.write(str(path), wav, 24000)
                with torch.inference_mode():
                    gpt, spk = model.get_conditioning_latents(audio_path=[str(path)])
                rows.append({"file": path.name, "temperature": temperature, "sentence": s,
                             "speaker_sim": round(cos(spk, ref_spk), 4), "style_sim": round(cos(gpt.mean(1), ref_gpt.mean(1)), 4)})
                print(json.dumps(rows[-1]), flush=True)
    (out / "drift.json").write_text(json.dumps(rows, indent=1))
    for t in sorted({r["temperature"] for r in rows}):
        sub = [r for r in rows if r["temperature"] == t]
        for key in ("speaker_sim", "style_sim"):
            v = np.array([r[key] for r in sub])
            print(json.dumps({"temperature": t, "metric": key, "median": round(float(np.median(v)), 4), "p05": round(float(np.percentile(v, 5)), 4),
                              "min": round(float(v.min()), 4), "worst": sorted(sub, key=lambda r: r[key])[0]["file"]}))


if __name__ == "__main__":
    main()
