"""CUDA-only reproducible Qwen3-TTS voice-clone trial; never changes defaults.

Run in an isolated qwen-tts==0.1.1 environment with a Blackwell-compatible
PyTorch wheel. Manifest includes exact reference transcripts and time slots.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--revision")
    parser.add_argument("--attention", choices=["sdpa", "flash_attention_2"], default="sdpa")
    parser.add_argument("--decoder-fp32", action="store_true", help="Decode audio in CUDA FP32 after extracting the same BF16 reference prompts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import model_info
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available():
        raise RuntimeError("This trial requires CUDA; CPU fallback is disabled")
    manifest = json.loads(args.manifest.read_text())
    for reference in manifest["references"].values():
        reference["sha256"] = hashlib.sha256(Path(reference["audio"]).read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    revision = args.revision or model_info(args.model).sha
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(args.model, revision=revision,
        device_map="cuda:0", dtype=torch.bfloat16, attn_implementation=args.attention)
    # Verify weights stayed resident; accelerated CPU offload would invalidate timings.
    if any(p.device.type != "cuda" for p in model.model.parameters()):
        raise RuntimeError("Model weights are not entirely on CUDA")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-started
    prompts, rows = {}, []
    prompt_started = time.perf_counter()
    for speaker in dict.fromkeys(line["speaker"] for line in manifest["lines"]):
        ref = manifest["references"][speaker]
        prompts[speaker] = model.create_voice_clone_prompt(ref_audio=ref["audio"],
            ref_text=ref["text"], x_vector_only_mode=False)
    torch.cuda.synchronize()
    prompt_seconds = time.perf_counter() - prompt_started
    decoder = model.model.speech_tokenizer.model
    if args.decoder_fp32:
        decoder.float()
    if any(p.device.type != "cuda" for p in decoder.parameters()):
        raise RuntimeError("Audio decoder weights are not entirely on CUDA")
    for line in manifest["lines"]:
        speaker = line["speaker"]
        torch.manual_seed(args.seed + len(rows))
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            waves, rate = model.generate_voice_clone(text=line["text"], language=manifest["language"],
                voice_clone_prompt=prompts[speaker], max_new_tokens=2048)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        data = np.asarray(waves[0], dtype=np.float32)
        if not data.size or not np.isfinite(data).all():
            raise RuntimeError("Empty or non-finite generated audio")
        path = args.output / f"line-{len(rows):02d}.wav"
        sf.write(path, data, rate, subtype="PCM_24")
        seconds = len(data)/rate
        rows.append({**line,"path":str(path), "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "sample_rate":rate,"audio_seconds":seconds,"generation_seconds":elapsed,
            "rtf":elapsed/seconds,"required_speed":seconds/line["slot_seconds"],
            "peak":float(np.abs(data).max()),"full_scale_fraction":float((np.abs(data)>=.999).mean()),
            "seed":args.seed+len(rows)})
        report = {"model":args.model,"revision":revision,"attention":args.attention,
            "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda,"dtype":"bfloat16","cpu_offload":False,
            "qwen_tts":importlib.metadata.version("qwen-tts"),"load_seconds":load_seconds,
            "prompt_seconds":prompt_seconds,"decoder_dtype":str(next(decoder.parameters()).dtype),
            "peak_allocated_gb":torch.cuda.max_memory_allocated()/1024**3,
            "peak_reserved_gb":torch.cuda.max_memory_reserved()/1024**3,
            "manifest":manifest,"lines":rows,"production_approved":False,
            "remaining_review":["ASR content completeness","cross-language speaker similarity","blind listening","slot fitting and end-to-end video"]}
        (args.output/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
