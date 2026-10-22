"""Time Ditto (PyTorch) on this box: models loaded once, offline and streaming modes.

    python ditto_bench.py --ditto /ditto --ckpt /d/checkpoints --image portrait.png --audio a.wav --out dir

Writes <mode>.mp4 per mode and prints render seconds, audio seconds, real-time ratio
and (streaming) time to the first written frame."""
import argparse, copy, json, math, os, pickle, sys, time
import numpy as np


def main():
    p = argparse.ArgumentParser()
    for k in ("ditto", "ckpt", "image", "audio", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--modes", default="offline,online")
    p.add_argument("--no-writer", action="store_true", help="drop frames instead of encoding an mp4 (a live service hands them to WebRTC)")
    p.add_argument("--amp", default="", help="comma list of stages to run under fp16 autocast, e.g. audio2motion,warp_f3d,decode_f3d")
    p.add_argument("--steps", type=int, default=10, help="streaming-mode diffusion steps (published online config: 10)")
    p.add_argument("--setup-json", default="{}", help='StreamSDK.setup kwargs, e.g. {"use_d_keys": {"exp": 1.3, "pitch": 1, "yaw": 1, "roll": 1, "t": 1}}')
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--lip-scale", type=float, default=1.0, help="scale only the 6 lip keypoints' motion relative to the portrait")
    a = p.parse_args()
    sys.path.insert(0, a.ditto); os.chdir(a.ditto)
    import librosa, torch
    from stream_pipeline_offline import StreamSDK as OfflineSDK
    from stream_pipeline_online import StreamSDK as OnlineSDK
    if a.lip_scale != 1.0:
        import core.atomic_components.motion_stitch as ms
        mix = ms._mix_s_d_info
        lips = np.zeros((21, 3), np.float32); lips[[6, 12, 14, 17, 19, 20]] = 1; lips = lips.reshape(1, -1)
        def scaled(x_s_info, x_d_info, *args, **kw):
            out = mix(x_s_info, x_d_info, *args, **kw)
            out["exp"] = out["exp"] + (out["exp"] - x_s_info["exp"]) * lips * (a.lip_scale - 1)
            return out
        ms._mix_s_d_info = scaled
    base = pickle.load(open(f"{a.ckpt}/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "rb"))
    online = copy.deepcopy(base)
    online["default_kwargs"].update(online_mode=True, overlap_v2=70, sampling_timesteps=a.steps)
    os.makedirs(a.out, exist_ok=True)
    pickle.dump(online, open(f"{a.out}/v0.4_hubert_cfg_pytorch_online.pkl", "wb"))
    audio, _ = librosa.load(a.audio, sr=16000)
    seconds = len(audio) / 16000
    for mode in a.modes.split(","):
        cfg = f"{a.ckpt}/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl" if mode == "offline" else f"{a.out}/v0.4_hubert_cfg_pytorch_online.pkl"
        t = time.perf_counter()
        sdk = (OfflineSDK if mode == "offline" else OnlineSDK)(cfg, f"{a.ckpt}/ditto_pytorch")
        load = time.perf_counter() - t
        stages = {}
        for name in ("wav2feat", "audio2motion", "motion_stitch", "warp_f3d", "decode_f3d", "putback", "writer"):
            fn = getattr(sdk, name, None)
            if fn is None:
                continue
            class Timed:
                """Times calls; other attributes (e.g. support_streaming) pass through."""
                def __init__(self, inner, label):
                    self._inner, self._label = inner, label
                def __getattr__(self, attr):
                    return getattr(self._inner, attr)
                def __call__(self, *args, **kw):
                    t1 = time.perf_counter()
                    try:
                        if self._label == "writer" and a.no_writer:
                            return None
                        if self._label in a.amp.split(","):
                            with torch.autocast("cuda", dtype=torch.float16):
                                return self._inner(*args, **kw)
                        return self._inner(*args, **kw)
                    finally:
                        if self._label in ("warp_f3d", "decode_f3d"):
                            torch.cuda.synchronize()
                        stages[self._label] = stages.get(self._label, 0.0) + time.perf_counter() - t1
            timed = Timed(fn, name)
            setattr(sdk, name, timed)
        for run in range(a.runs):                              # later runs are warm
            out = f"{a.out}/{mode}.mp4"
            first = {}
            writer_put = None
            t0 = time.perf_counter()
            stages.clear()
            sdk.setup(a.image, out, **json.loads(a.setup_json))
            setup = time.perf_counter() - t0
            q = sdk.writer_queue
            original = q.put
            def put(item, *args, _orig=original, **kw):
                first.setdefault("t", time.perf_counter())
                return _orig(item, *args, **kw)
            q.put = put
            num_f = math.ceil(seconds * 25)
            sdk.setup_Nd(N_d=num_f)
            start = time.perf_counter()
            if sdk.online_mode:
                chunk = (3, 5, 2)
                x = np.concatenate([np.zeros(chunk[0] * 640, np.float32), audio])
                span = int(sum(chunk) * 0.04 * 16000) + 80
                for i in range(0, len(x), chunk[1] * 640):
                    piece = x[i:i + span]
                    if len(piece) < span:
                        piece = np.pad(piece, (0, span - len(piece)))
                    sdk.run_chunk(piece, chunk)
            else:
                sdk.audio2motion_queue.put(sdk.wav2feat.wav2feat(audio))
            sdk.close()
            torch.cuda.synchronize()
            total = time.perf_counter() - start
            print(json.dumps({"mode": mode, "run": run, "load_s": round(load, 2), "setup_s": round(setup, 2),
                              "render_s": round(total, 2), "audio_s": round(seconds, 2), "ratio": round(seconds / total, 2),
                              "first_frame_s": round(first["t"] - start, 3) if "t" in first else None, "frames": num_f,
                              "stage_ms_per_frame": {k: round(1000 * v / num_f, 2) for k, v in stages.items()}}), flush=True)


if __name__ == "__main__":
    main()
