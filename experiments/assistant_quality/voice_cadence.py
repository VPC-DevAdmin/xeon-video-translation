"""Cadence of XTTS takes: pauses where the text has none, and stretched (over-stressed) words.

    python voice_cadence.py --persona <id> --out /tmp/cadence [--takes 4] \
        --configs 0.55:10,0.7:10,0.7:5,0.65:2 [--normalize]

Run inside the backend container (PYTHONPATH=/app). Each config is temperature:repetition_penalty.
Whisper word timestamps give, per take:
  odd_pauses   gaps >= 180 ms between words with no punctuation between them in the text
  stretched    words whose duration per letter is over 2x the take's median (drawn-out stress)
  style_sim    the accent/style similarity the live gate uses
The persona's own recording (voice_ref.wav / voice.wav) is scored the same way as the
natural reference. Takes are saved so the extremes can be listened to."""
import argparse, json, re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

SENTENCES = [
    "For latex paint, a synthetic bristle brush is best—look for ones made from nylon or polyester.",
    "They hold up well to water-based paints and don’t fray easily.",
    "A high-quality angled brush works great for cutting in along trim and corners.",
    "Our garden center carries several kinds of mulch, and the cedar blend is the most popular.",
    "If you're building a deck, pressure treated lumber is usually the best value.",
    "Hi there! How can I help you today?",
]


def normalize(text: str) -> str:
    """What the live path could feed XTTS: plain quotes, and dashes as commas."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s*[—–]\s*", ", ", text)


def cadence(words, text):
    """words: [(word, start, end)]. Gaps are 'expected' after a word carrying punctuation."""
    if len(words) < 3:
        return {"odd_pauses": 0, "odd_pause_ms": 0, "stretched": 0, "words": len(words)}
    odd, odd_ms = 0, 0.0
    for (w, s, e), (_, s2, _) in zip(words, words[1:]):
        gap = s2 - e
        if gap >= 0.18 and not re.search(r"[,.;:!?—–]$", w.strip()):
            odd += 1
            odd_ms += gap * 1000
    per_letter = np.array([(e - s) / max(1, len(re.sub(r"\W", "", w))) for w, s, e in words[:-1]])  # last word ends with release
    med = float(np.median(per_letter))
    stretched = int((per_letter > 2.0 * med).sum())
    return {"odd_pauses": odd, "odd_pause_ms": round(odd_ms), "stretched": stretched, "words": len(words),
            "wpm": round(60 * len(words) / max(0.1, words[-1][2] - words[0][1]))}


def score(path, language="en"):
    from app.pipeline import transcribe
    t = transcribe.transcribe(path, path.with_suffix(".json"), language)
    words = [(w.text, w.start, w.end) for seg in t.segments for w in seg.words]
    return cadence(words, t.text), t.text.strip()


def cos(a, b):
    a, b = a.flatten().float().cpu(), b.flatten().float().cpu()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--persona", required=True); p.add_argument("--out", required=True)
    p.add_argument("--takes", type=int, default=4); p.add_argument("--configs", default="0.55:10,0.7:10,0.7:5,0.65:2")
    p.add_argument("--normalize", action="store_true")
    a = p.parse_args()
    from app.api.assistant import _speaker
    from app.api import personas
    from app.pipeline import tts
    model, cond = _speaker(None, a.persona)
    ref_gpt = cond["gpt_cond_latent"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    directory = personas.ROOT / a.persona
    for name in ("voice_ref.wav", "voice.wav"):
        if directory and (Path(directory) / name).exists():
            ref = out / "reference.wav"
            audio, rate = sf.read(str(Path(directory) / name))
            sf.write(str(ref), audio, rate)
            m, heard = score(ref)
            rows.append({"config": "human-reference", **m, "heard": heard[:80]})
            print(json.dumps(rows[-1]), flush=True)
            break
    for config in a.configs.split(","):
        temperature, penalty = (float(x) for x in config.split(":"))
        for s, sentence in enumerate(SENTENCES):
            text = normalize(sentence) if a.normalize else sentence
            for take in range(a.takes):
                with torch.inference_mode():
                    wav = np.asarray(model.inference(text, tts.XTTS_LANG_CODES["en"], ref_gpt, cond["speaker_embedding"],
                                                     temperature=temperature, repetition_penalty=penalty)["wav"], np.float32)
                path = out / f"{config.replace(':', 'r')}{'-n' if a.normalize else ''}-s{s}-k{take}.wav"
                sf.write(str(path), wav, 24000)
                m, heard = score(path)
                with torch.inference_mode():
                    gpt, _ = model.get_conditioning_latents(audio_path=[str(path)])
                rows.append({"config": config + ("+norm" if a.normalize else ""), "file": path.name, "sentence": s,
                             "seconds": round(len(wav) / 24000, 2), "style_sim": round(cos(gpt.mean(1), ref_gpt.mean(1)), 4), **m,
                             "heard": heard[:80]})
                print(json.dumps(rows[-1]), flush=True)
    (out / "cadence.json").write_text(json.dumps(rows, indent=1))
    for config in dict.fromkeys(r["config"] for r in rows):
        sub = [r for r in rows if r["config"] == config]
        summary = {"config": config, "takes": len(sub)}
        for key in ("odd_pauses", "odd_pause_ms", "stretched", "wpm", "style_sim"):
            v = np.array([r[key] for r in sub if key in r], float)
            if len(v):
                summary[key + "_mean"] = round(float(v.mean()), 3)
        summary["takes_with_odd_pause"] = sum(r["odd_pauses"] > 0 for r in sub)
        if "style_sim" in sub[0]:
            summary["style_min"] = min(r["style_sim"] for r in sub)
        print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
