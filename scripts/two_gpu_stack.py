#!/usr/bin/env python3
"""Write a compose file that runs the whole translation pipeline on two GPUs.

    docker compose <the deployment's -f files> config > merged.yml
    python3 scripts/two_gpu_stack.py merged.yml --gpus 0,1 --out two-gpu.yml
    docker compose -f two-gpu.yml --profile swap up --no-start tts-maya
    docker compose -f two-gpu.yml up -d

Layout (measured 9 Dec 2026 on 98 GB cards, peaks 86 GB and 93 GB):
  first GPU   backend (Whisper), renderer, face restore, MOSS voice, speech check, LatentSync
  second GPU  translation LLM, second MOSS voice -- or the maya2 voice in its place

The LLM claims its memory first, so the second card's voices wait for it to be healthy.
Voice replicas are shared (STREAM_GPU_SET_SIZE=0); jobs run one at a time. The voice-swap
service trades the second MOSS replica for maya2 when a job needs a maya2 language.
The output holds the deployment's resolved environment, secrets included: do not commit it.
"""
import argparse
import copy

import yaml

FIRST = ("backend", "lipsync-tbdub", "face-restore", "tts-moss", "speech-qc", "lipsync-latentsync")
SECOND_MOSS = "tts-moss-5"           # any replica definition will do; it is renamed below
DROP = ("ports", "restart", "networks", "depends_on", "build", "runtime", "profiles")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("merged"); p.add_argument("--gpus", default="0,1", help="first,second GPU index")
    p.add_argument("--out", default="two-gpu.yml"); p.add_argument("--project", default="polyglot2g")
    p.add_argument("--port", type=int, default=8188, help="host port of the backend")
    p.add_argument("--llm-memory", default="0.66", help="vLLM --gpu-memory-utilization")
    p.add_argument("--models-volume", default="xeon-video-translation_models")
    p.add_argument("--llm-cache-volume", default="xeon-video-translation_llm-cache")
    p.add_argument("--repo", default=None, help="repository root on this host (for the voice-swap source); default: taken from the backend's mounts")
    a = p.parse_args()
    first, second = a.gpus.split(",")
    S = yaml.safe_load(open(a.merged))["services"]
    # Only one translation dispatcher may own a jobs volume, so this stack gets its own.
    out = {"name": a.project, "services": {}, "volumes": {"jobs": {}, "models": {"external": True, "name": a.models_volume},
                                                          "llm-cache": {"external": True, "name": a.llm_cache_volume}}}

    def add(source, name, gpu):
        s = copy.deepcopy(S[source])
        for key in DROP:
            s.pop(key, None)
        s["container_name"] = f"{a.project}-{name}"
        s.setdefault("deploy", {}).setdefault("resources", {})["reservations"] = {
            "devices": [{"driver": "nvidia", "device_ids": [gpu], "capabilities": ["gpu"]}]}
        e = s.setdefault("environment", {})
        if "CUDA_VISIBLE_DEVICES" in e:
            e["CUDA_VISIBLE_DEVICES"] = "0"
        if e.get("NVIDIA_VISIBLE_DEVICES", "all") != "all":
            e["NVIDIA_VISIBLE_DEVICES"] = gpu
        out["services"][name] = s
        return s

    for name in FIRST:
        add(name, name, first)
    llm = add("llm-gpu", "llm-gpu", second)
    i = llm["command"].index("--gpu-memory-utilization"); llm["command"][i + 1] = a.llm_memory
    after_llm = {"llm-gpu": {"condition": "service_healthy"}}
    add(SECOND_MOSS, "tts-moss-b", second)["depends_on"] = after_llm
    maya = add("tts-maya", "tts-maya", second)
    maya["profiles"] = ["swap"]       # created, never started by `up`: the voice-swap service starts it

    b = out["services"]["backend"]; b["ports"] = [f"{a.port}:8000"]
    maya_languages = S["backend"]["environment"].get("TTS_MAYA_LANGUAGES") or "bn,ta,te,mr,gu,kn"
    b["environment"].update({
        "TBDUB_SERVICE_URLS": "http://lipsync-tbdub:8000", "TBDUB_SERVICE_URL": "http://lipsync-tbdub:8000",
        "TTS_MOSS_URLS": "http://tts-moss:8000,http://tts-moss-b:8000", "STREAM_GPU_SET_SIZE": "0",
        "TTS_MAYA_URL": "http://tts-maya:8000", "TTS_MAYA_LANGUAGES": maya_languages,
        "TTS_VOICE_SWAP_URL": "http://voice-swap:8000"})
    out["services"]["lipsync-tbdub"]["environment"]["FACE_RESTORE_URL"] = "http://face-restore:8000"

    repo = a.repo
    if repo is None:
        mounts = [v["source"] for v in S["backend"].get("volumes", []) if isinstance(v, dict) and v.get("target") == "/app/app"]
        repo = mounts[0].rsplit("/backend/app", 1)[0] if mounts else "."
    out["services"]["voice-swap"] = {
        "image": "python:3.12-slim", "container_name": f"{a.project}-voice-swap",
        "command": ["python", "/app/app.py"],
        "volumes": [f"{repo}/services/voice-swap/app.py:/app/app.py:ro", "/var/run/docker.sock:/var/run/docker.sock"],
        "environment": {"PYTHONUNBUFFERED": "1",
                        "SWAP_MOSS_CONTAINER": f"{a.project}-tts-moss-b", "SWAP_MAYA_CONTAINER": f"{a.project}-tts-maya",
                        "SWAP_MOSS_READY_URL": "http://tts-moss-b:8000/ready", "SWAP_MAYA_READY_URL": "http://tts-maya:8000/ready"}}
    yaml.safe_dump(out, open(a.out, "w"), sort_keys=False)
    print(f"wrote {a.out}: GPU {first}: {', '.join(FIRST)}; GPU {second}: llm-gpu, tts-moss-b <-> tts-maya")
    print(f"  docker compose -f {a.out} --profile swap up --no-start tts-maya")
    print(f"  docker compose -f {a.out} up -d")


if __name__ == "__main__":
    main()
