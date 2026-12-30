import glob, os, re, json, difflib, collections, torch, torchaudio, whisper
from speechbrain.inference.speaker import EncoderClassifier
W="/data/accent-dec20/sota"; lines={l["i"]:l["text"] for l in json.load(open(W+"/in/lines.json"))}
asr=whisper.load_model("large-v3-turbo", device="cuda", download_root=W+"/hf/whisper")
spk=EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=W+"/hf/ecapa", run_opts={"device":"cuda"})
def emb(p):
    y,sr=torchaudio.load(p); y=torchaudio.functional.resample(y.mean(0,keepdim=True),sr,16000); e=spk.encode_batch(y.cuda()).reshape(-1); return e/e.norm()
norm=lambda s: re.sub(r"[^a-z0-9 ]","",s.lower()).split(); speaker=emb(W+"/refs/speaker-25s.wav"); g=collections.defaultdict(list)
for st in ("knn","knn-seed","knn-cosy","respell"):
    for p in sorted(glob.glob(f"{W}/r4/{st}/*.wav")):
        b=os.path.basename(p)[:-4]; k,i=b.rsplit("-L",1); i=int(i)
        c=difflib.SequenceMatcher(None,norm(lines[i]),norm(asr.transcribe(p,language="en")["text"])).ratio(); g[st+"/"+k].append((c,float(emb(p)@speaker)))
for p in sorted(glob.glob(W+"/in/src-L*.wav")): g["original/speaker"].append((1.0,float(emb(p)@speaker)))
res={s:dict(words=round(sum(x[0] for x in v)/len(v),2),words_min=round(min(x[0] for x in v),2),voice=round(sum(x[1] for x in v)/len(v),2)) for s,v in g.items()}
json.dump(res,open(W+"/r4/scores.json","w"),indent=1)
for k,v in res.items(): print(k,v)
