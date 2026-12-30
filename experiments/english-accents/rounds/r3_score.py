import glob, os, re, json, difflib, collections, torch, torchaudio, whisper
from speechbrain.inference.speaker import EncoderClassifier
W="/data/accent-dec20/sota"; lines={l["i"]:l["text"] for l in json.load(open(W+"/in/lines.json"))}
asr=whisper.load_model("large-v3-turbo", device="cuda", download_root=W+"/hf/whisper")
spk=EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=W+"/hf/ecapa", run_opts={"device":"cuda"})
def emb(p):
    y,sr=torchaudio.load(p); y=torchaudio.functional.resample(y.mean(0,keepdim=True),sr,16000); e=spk.encode_batch(y.cuda()).reshape(-1); return e/e.norm()
norm=lambda s: re.sub(r"[^a-z0-9 ]","",s.lower()).split(); speaker=emb(W+"/refs/speaker-25s.wav"); g=collections.defaultdict(list)
for st in ("raw","seed","seedf0","cosy","chatterboxvc","openvoice"):
    for p in sorted(glob.glob(f"{W}/r3/{st}/*.wav")):
        i=int(p[-5]); c=difflib.SequenceMatcher(None,norm(lines[i]),norm(asr.transcribe(p,language="en")["text"])).ratio(); g[st].append((c,float(emb(p)@speaker)))
res={s:dict(words=round(sum(x[0] for x in v)/len(v),3),words_min=round(min(x[0] for x in v),2),voice=round(sum(x[1] for x in v)/len(v),3)) for s,v in g.items()}
json.dump(res,open(W+"/r3/scores.json","w"),indent=1); print(json.dumps(res))
