"""Copy rendered video packets and mux the unchanged driving track for review."""
import argparse,hashlib,json,subprocess
from pathlib import Path

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def video_hash(path):
 return subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-c','copy','-f','hash','-hash','sha256','-']).decode().strip()
def main(root):
 report={}
 for who in ['seamus','chris']:
  raw=root/'results'/who/'generated_target.mp4';audio=root/'samples'/who/'target.wav';out=root/(who+'-tavr.mp4')
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(raw),'-i',str(audio),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out)],check=True)
  before,after=video_hash(raw),video_hash(out)
  assert before==after,'Video packets changed'
  report[who]=dict(raw_sha256=digest(raw),audio_sha256=digest(audio),published_sha256=digest(out),video_packet_hash=after,video_unchanged=True)
 (root/'publication.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
