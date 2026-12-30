import glob, os, re, json, difflib, collections, torch, torchaudio, whisper
from speechbrain.inference.speaker import EncoderClassifier
W="/data/accent-dec20/sota"; lines={l["i"]:l["text"] for l in json.load(open(W+"/in/lines.json"))}
asr=whisper.load_model("large-v3-turbo", device="cuda", download_root=W+"/hf/whisper")
spk=EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=W+"/hf/ecapa", run_opts={"device":"cuda"})
def emb(p):
    y,sr=torchaudio.load(p); y=torchaudio.functional.resample(y.mean(0,keepdim=True),sr,16000)
    e=spk.encode_batch(y.cuda()).reshape(-1); return e/e.norm()
norm=lambda s: re.sub(r"[^a-z0-9 ]","",s.lower()).split()
speaker=emb(W+"/refs/speaker-25s.wav"); rows=[]; g=collections.defaultdict(list)
for stage in ("raw","asspeaker-seed","asspeaker-cosy"):
    for p in sorted(glob.glob(f"{W}/{stage}/*.wav")):
        b=os.path.basename(p)[:-4]; m=re.match(r"(.*)-L(\d)$",b); meth,i=m.group(1),int(m.group(2))
        heard=asr.transcribe(p,language="en")["text"]; c=difflib.SequenceMatcher(None,norm(lines[i]),norm(heard)).ratio()
        v=float(emb(p)@speaker); info=torchaudio.info(p); dur=info.num_frames/info.sample_rate
        rows.append(dict(stage=stage,method=meth,line=i,words=round(c,3),voice=round(v,3),seconds=round(dur,2),heard=heard.strip())); g[(meth,stage)].append((c,v,dur))
json.dump(rows,open(W+"/scores.json","w"),indent=1)
for (m,s),v in sorted(g.items()): print(f"{m:28s} {s:13s} n={len(v)} words {sum(x[0] for x in v)/len(v):.2f} min {min(x[0] for x in v):.2f} | voice {sum(x[1] for x in v)/len(v):.2f} | secs {sum(x[2] for x in v):.1f}")
