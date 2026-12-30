import glob, json, os, random, torchaudio, whisper
W="/data/accent-dec20/sota"; random.seed(1)
SP={"carter":("Southern",["dl-sources/southern-carter-georgia.wav","dl-sources/southern-carter-georgia2.wav"]),"clinton":("Southern",["dl-sources/southern-clinton-arkansas.wav"]),
"hollings":("Southern",["dl-sources/southern-hollings-carolina.wav"]),"tuberville":("Southern",["dl-sources/southern-tuberville-alabama.wav"]),
"lbj":("Texan",["dl-sources3/texan-lbj-civilrights.wav","dl-sources3/texan-lbj-continue.wav"]),"gramm":("Texan",["dl-sources3/texan-gramm-911.wav","dl-sources3/texan-gramm-hearing.wav"]),
"gwbush":("Texan",["dl-sources/texan-gwbush-2001.wav","dl-sources/texan-gwbush-2008.wav"]),"walsh":("Boston",["dl-sources3/boston-walsh-jobs.wav","dl-sources3/boston-walsh-wage.wav"])}
asr=whisper.load_model("large-v3-turbo", device="cuda", download_root=W+"/hf/whisper"); rows=[]; tot={}
for sp,(acc,paths) in SP.items():
    clips=[]
    for p in paths:
        y,sr=torchaudio.load(W+"/"+p); segs=asr.transcribe(W+"/"+p,language="en")["segments"]; cur=None
        for s in segs+[None]:
            if s and s["no_speech_prob"]>0.5: continue
            if cur and (s is None or s["end"]-cur[0]>13 or s["start"]-cur[1]>1.0):
                if 4<=cur[1]-cur[0]<=16:
                    f="%s/ft/data/%s-%03d.wav"%(W,sp,len(clips)); torchaudio.save(f,y[:,int(max(0,cur[0]-0.1)*sr):int((cur[1]+0.15)*sr)],sr); clips.append((f,cur[2].strip(),cur[1]-cur[0]))
                cur=None
            if s: cur=[s["start"],s["end"],s["text"]] if cur is None else [cur[0],s["end"],cur[2]+s["text"]]
    tot[sp]=(len(clips),round(sum(c[2] for c in clips)))
    for n,(f,t,d) in enumerate(clips):
        ins="Speak with a strong %s accent."%acc; ref=clips[(n+1+random.randrange(max(1,len(clips)-1)))%len(clips)][0]
        rows.append({"audio":f,"text":t,"language":"English","instruction":ins,"ref_audio":ref}); rows.append({"audio":f,"text":t,"language":"English","instruction":ins})
random.shuffle(rows); open(W+"/ft/train_raw.jsonl","w").write("".join(json.dumps(r)+"\n" for r in rows)); print(tot,len(rows))
