import glob, os, re, shutil, soundfile as sf
W="/data/accent-dec20/sota"
for p in glob.glob(W+"/out/qwen/*.wav")+glob.glob(W+"/out/chatterbox/*.wav")+glob.glob(W+"/out/moss/*.wav"):
    m=os.path.basename(os.path.dirname(p)); b=os.path.basename(p)[:-4]; L,rest=b.split("-",1)
    shutil.copy(p, f"{W}/raw/{m}-{rest}-{L}.wav")
for p in glob.glob(W+"/out/seedvc2/*/*.wav"):
    shutil.copy(p, f"{W}/raw/seedvc2-{os.path.basename(os.path.dirname(p))}.wav")
y,sr=sf.read(W+"/in/voice_reference.wav"); sf.write(W+"/refs/speaker-12s.wav", y[:12*sr], sr); sf.write(W+"/refs/speaker-25s.wav", y[:25*sr], sr)
print(len(glob.glob(W+"/raw/*.wav")))
