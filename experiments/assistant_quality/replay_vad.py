"""Replay PCM16 fixtures through deployed VAD/admission code without creating a session."""
import json,sys,wave
import numpy as np
sys.path.insert(0,'/app')
from app.vad import Detector
from app.noise_gate import NoiseGate
for file in sys.argv[1:]:
    with wave.open(file) as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,16000)
        audio=np.frombuffer(w.readframes(w.getnframes()),'<i2')
    detector=Detector();gate=NoiseGate();active=False;silence=0;turns=[]
    for i in range(0,len(audio)-320,320):
        block=audio[i:i+320];level=float(np.sqrt(np.mean(block.astype(np.float32)**2)))
        voiced=gate.speech(level,.02,detector.speech(block),active=active)
        if voiced and not active:active=True;turns.append({'start':i/16000,'probability':detector.probability,'rms':level,'floor':gate.floor})
        if active:
            silence=0 if voiced else silence+.02
            if silence>=.6:active=False;turns[-1]['end']=i/16000;silence=0
    print(json.dumps({'file':file,'turns':turns,'gate':gate.status()}),flush=True)
