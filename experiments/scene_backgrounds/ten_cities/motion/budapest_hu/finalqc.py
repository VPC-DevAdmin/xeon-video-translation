import glob
import json
import os
import sys

from faster_whisper import WhisperModel

m = WhisperModel(
    glob.glob("/models/faster-whisper/*/snapshots/*")[0],
    device="cuda",
    compute_type="float16",
)
for file in sorted(
    glob.glob(sys.argv[1] if len(sys.argv) > 1 else "revised/hungarian.wav")
):
    if os.path.isfile(file + ".json"):
        continue
    r, d = m.transcribe(
        file,
        language="hu",
        beam_size=4,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    segs = [
        dict(text=s.text, words=[[w.start, w.end, w.word] for w in s.words]) for s in r
    ]
    print(file, "%.2f" % d.duration, " ".join(x["text"] for x in segs), flush=True)
    json.dump(segs, open(file + ".json", "w"))
