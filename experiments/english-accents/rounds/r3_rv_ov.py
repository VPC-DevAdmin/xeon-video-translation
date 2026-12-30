import glob, os, sys
sys.path.insert(0, "/data/accent-dec20/sota/src/OpenVoice")
from huggingface_hub import snapshot_download
from openvoice.api import ToneColorConverter
W="/data/accent-dec20/sota"; d=snapshot_download("myshell-ai/OpenVoiceV2", allow_patterns=["converter/*"])
c=ToneColorConverter(d+"/converter/config.json", device="cuda"); c.load_ckpt(d+"/converter/checkpoint.pth")
tgt=c.extract_se([W+"/refs/speaker-25s.wav"])
for p in sorted(glob.glob(W+"/r3/raw/*.wav")):
    try: c.convert(audio_src_path=p, src_se=c.extract_se([p]), tgt_se=tgt, output_path=W+"/r3/openvoice/"+os.path.basename(p))
    except Exception as e: print("ERR",p,repr(e)[:200],flush=True)
print("done")
