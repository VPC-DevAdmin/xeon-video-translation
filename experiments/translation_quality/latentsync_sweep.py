"""Challenge-window sweep using one source, WAV, track and deterministic seed.

Run inside a /jobs-sharing CUDA environment after warming the renderer.
Cache policy is an observed label, not a command that reconfigures services.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

CASES = [(20, 1.0), (20, 1.2), (20, 1.5), (40, 1.0), (40, 1.2), (40, 1.5)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--identity", type=int, required=True)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--end-frame", type=int)
    p.add_argument("--revision", required=True)
    p.add_argument("--cache-policy", required=True)
    p.add_argument("--url", default="http://lipsync-latentsync:8000")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [args.source,args.audio,args.track]}
    inventory = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.total","--format=csv,noheader"],text=True)
    rows = []
    for steps, guidance in CASES:
        label = f"steps-{steps}-guidance-{guidance:.1f}"
        out = args.output/f"{label}.mp4"
        body = {"video_path":str(args.source),"audio_path":str(args.audio),"output_path":str(out),
            "face_track_source":str(args.track),"face_track_offset_frames":args.offset,"face_track_identity":args.identity,
            "output_start_frame":args.start_frame,"output_end_frame":args.end_frame,
            "preserve_texture":True,"num_inference_steps":steps,"guidance_scale":guidance,"seed":42}
        req = urllib.request.Request(args.url+"/lipsync",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req,timeout=1800) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            result = {"status":"error","code":exc.code,"detail":exc.read().decode()}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            result = {"status":"error","detail":str(exc)}
        row = {"label":label,"request":body,"response":result,"wall_seconds":time.perf_counter()-started,"quality_status":"unreviewed"}
        if result.get("status") == "ok":
            row["probe"] = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries","stream=nb_read_frames,width,height:format=duration","-of","json",str(out)],text=True))
            row["audit"] = json.loads(out.with_suffix(".quality.json").read_text())
        rows.append(row)
        (args.output/"sweep.json").write_text(json.dumps({"source_revision":args.revision,"input_hashes":inputs,"hardware":inventory,
            "observed_cache_policy":args.cache_policy,"production_approved":False,"cases":rows},indent=2))
        print(json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
