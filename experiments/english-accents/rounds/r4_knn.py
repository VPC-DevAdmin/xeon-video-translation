import glob, os, torch, torchaudio, soundfile as sf
W="/data/accent-dec20/sota"; torch.hub.set_dir(W+"/hf/torchhub")
knn=torch.hub.load("bshall/knn-vc","knn_vc",prematched=True,trust_repo=True,pretrained=True,device="cuda")
POOLS={"southern-carter":["dl-sources/southern-carter-georgia.wav","dl-sources/southern-carter-georgia2.wav"],"southern-clinton":["dl-sources/southern-clinton-arkansas.wav"],
"texan-lbj":["dl-sources3/texan-lbj-civilrights.wav","dl-sources3/texan-lbj-continue.wav"],"texan-gramm":["dl-sources3/texan-gramm-911.wav","dl-sources3/texan-gramm-hearing.wav"],
"texan-gwbush":["dl-sources/texan-gwbush-2001.wav","dl-sources/texan-gwbush-2008.wav"],"boston-walsh":["dl-sources3/boston-walsh-jobs.wav","dl-sources3/boston-walsh-wage.wav"]}
def pieces(k,paths):
    out=[]
    for p in paths:
        y,sr=torchaudio.load(W+"/"+p); y=torchaudio.functional.resample(y.mean(0,keepdim=True),sr,16000)
        for j in range(0,y.shape[1]-16000,16000*25):
            f="%s/r4/pool/%s-%s-%d.wav"%(W,k,os.path.basename(p)[:-4],j); torchaudio.save(f,y[:,j:j+16000*25],16000); out.append(f)
    return out
q={i:knn.get_features("%s/in/src-L%d.wav"%(W,i),vad_trigger_level=0) for i in range(1,7)}
for k,paths in POOLS.items():
    ms=knn.get_matching_set(pieces(k,paths),vad_trigger_level=0); print(k,ms.shape,flush=True)
    for i,qs in q.items():
        for topk in (4,):
            w=knn.match(qs,ms,topk=topk); torchaudio.save("%s/r4/knn/%s-L%d.wav"%(W,k,i),w[None].cpu(),16000)
print("done")
