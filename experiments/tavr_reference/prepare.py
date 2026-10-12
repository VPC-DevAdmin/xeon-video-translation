"""Prepare original-video references and unchanged previously generated voice takes."""
import argparse,hashlib,json,subprocess,wave
from pathlib import Path
from PIL import Image

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(*args):subprocess.run(['ffmpeg','-v','error','-y',*map(str,args)],check=True)
def prepare(source,voices,still,out):
 expected='ae0194168fcea44fd2bd86ee54db9c4ab1c4eab1ea14e9d4c0ba3d36db62c18d'
 if sha(source)!=expected:raise ValueError('Original source checksum differs')
 specifications=[('seamus',3.84,17.4,0,10.0,['seamus-question','seamus-check']),('chris',39.76,14.64,1200,12.0,['chris-explanation'])]
 manifest=[]
 for name,start,span,left,length,takes in specifications:
  dest=out/name;dest.mkdir(parents=True,exist_ok=True)
  run('-ss',start,'-i',source,'-t',span,'-vf',f'crop=720:1080:{left}:0,fps=25','-c:v','libx264','-crf','12','-preset','fast','-c:a','pcm_s16le',dest/'ref.mov')
  # MP4 supports lossless ALAC for the reference audio.
  run('-i',dest/'ref.mov','-c:v','copy','-c:a','alac',dest/'ref.mp4');(dest/'ref.mov').unlink()
  Image.open(still).crop((left,0,left+720,1080)).save(dest/'target.png')
  pieces=[];records=[];rate=None;cursor=.32
  for take in takes:
   path=voices/(take+'-seed-42.wav')
   with wave.open(str(path)) as w:
    assert w.getnchannels()==1
    width=w.getsampwidth();assert width==3
    if rate is None:rate=w.getframerate()
    assert rate==w.getframerate()
    samples=w.readframes(w.getnframes())
   pieces.append((round(cursor*rate),samples));records.append(dict(take=take,sha256=sha(path),start=cursor,duration=len(samples)/width/rate))
   cursor+=len(samples)/width/rate+.60
  track=bytearray(round(length*rate)*width)
  for offset,samples in pieces:
   offset*=width
   if offset+len(samples)>len(track):raise ValueError('Audio exceeds clip; never stretch or truncate speech')
   track[offset:offset+len(samples)]=samples
  with wave.open(str(dest/'target.wav'),'wb') as w:w.setnchannels(1);w.setsampwidth(width);w.setframerate(rate);w.writeframes(track)
  description=('bald adult man with a short grey beard wearing a white button-down shirt' if name=='seamus' else 'adult man with short dark hair and facial stubble wearing a white polo shirt')
  caption=f'A {description} speaks calmly and conversationally in a black lightboard studio. Natural restrained expressions, subtle head movement and relaxed eyes. Static camera, unchanged realistic appearance and lighting.'
  (dest/'target_caption.json').write_text(json.dumps(dict(caption=caption)))
  manifest.append(dict(name=name,reference_start=start,reference_duration=span,crop=[left,0,720,1080],duration=length,audio_takes=records,source_sha256=expected,files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
 (out/'samples.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--voices',type=Path,required=True);p.add_argument('--still',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.source,a.voices,a.still,a.out)
