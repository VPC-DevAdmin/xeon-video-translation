"""V18 equivalent of XE7740 i2v3.py with explicit per-action length and cadence."""

import json
import sys
import time
from pathlib import Path

import torch
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
from PIL import Image

ROOT = Path("/work2/scenes")
WAN = Path("/models/wow/Wan2.2-I2V-A14B")
AUX = WAN.parent / "Wan2.2-Animate-14B"


def run(names):
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            *[
                ModelConfig(
                    path=sorted(
                        str(p)
                        for p in (WAN / sub).glob(
                            "diffusion_pytorch_model*.safetensors"
                        )
                    )
                )
                for sub in ("high_noise_model", "low_noise_model")
            ],
            ModelConfig(path=str(AUX / "models_t5_umt5-xxl-enc-bf16.pth")),
            ModelConfig(path=str(AUX / "Wan2.1_VAE.pth")),
        ],
        tokenizer_config=ModelConfig(path=str(AUX / "google/umt5-xxl")),
    )
    for name in names:
        target = ROOT / (name + "-a.mp4")
        if target.exists():
            continue
        spec = json.loads((ROOT / (name + ".json")).read_text())
        start = time.monotonic()
        if spec["fps"] != 24 or spec["frames"] % 4 != 1:
            raise ValueError("Expected a 24 Hz Wan action of length 4k+1")
        dims = (spec["width"], spec["height"])

        def load(path, dims=dims):
            with Image.open(path) as im:
                return im.convert("RGB").resize(dims)

        result = pipe(
            prompt=spec["prompt"],
            negative_prompt=spec["neg"],
            seed=spec["seed"],
            tiled=True,
            height=dims[1],
            width=dims[0],
            num_frames=spec["frames"],
            input_image=load(spec["image"]),
            end_image=load(spec["end_image"]) if spec.get("end_image") else None,
            switch_DiT_boundary=0.9,
            cfg_scale=spec["cfg"],
            sigma_shift=spec["shift"],
            num_inference_steps=spec["steps"],
        )
        temp = target.with_suffix(".tmp.mp4")
        save_video(result, str(temp), fps=spec["fps"], quality=10)
        temp.replace(target)
        print(name, "done", round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
