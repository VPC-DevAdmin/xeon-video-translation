"""Prepare and assess six matched-audio quality cases in the isolated runner.

prepare -> LipForcing CUDA adapter -> finalize. The current and accepted masters
are compared without new speech synthesis. These are six excerpts from one
two-speaker video, not an unseen-video certification set.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

CASES=[('introduction',3.76,19.76,0),('first-speaker-turn',19.76,35.76,0),
       ('second-speaker',39.52,54.52,1),('gestures',54.52,70.52,1),
       ('later-turn',86.32,101.52,1),('reported-motion',90.,105.2,1)]
ACCEPTED=Path('/jobs/570c7924398c41a8bb026821e50e7848')
MASTERS={'accepted':ACCEPTED/'final.mp4',
         'head-exterior':Path('/jobs/quality-enhancements-oct9/visual-v4-head-exterior/final.mp4'),
         'continuity':Path('/jobs/quality-enhancements-oct9/visual-v5-continuity/final.mp4'),
         'matte-only':Path('/jobs/quality-enhancements-oct9/visual-v6-matte-only/final.mp4')}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def run(args):
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*map(str,args)],check=True)

def request(url,payload):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=3600) as response:return json.load(response)

def reference_variants(folder,first,last,audio):
    for variant,master in MASTERS.items():
        if not master.is_file():raise RuntimeError('Render this comparison master first: '+str(master))
        run(['-hwaccel','cuda','-hwaccel_output_format','cuda','-i',master,'-i',audio,
            '-filter:v',f'trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS',
            '-map','0:v','-map','1:a','-c:v','h264_nvenc','-preset','p7','-tune','lossless','-rc','constqp','-qp','0',
            '-c:a','aac','-b:a','192k','-movflags','+faststart',folder/(variant+'.mp4')])


def refresh(root):
    for case in json.loads((root/'cases.json').read_text()):
        first=round(case['source_start']*25)
        reference_variants(Path(case['source']).parent,first,first+case['frames'],case['audio'])


def prepare(root):
    from app.config import settings
    from app.pipeline.streaming import _cut_frames,duration
    settings.tbdub_service_urls='http://polyglot-quality-oct9-render:8000'
    # Import only crop geometry; tracking inference stays in the CUDA service.
    import importlib.util
    spec=importlib.util.spec_from_file_location('geometry','/trial/services/lipsync-tbdub/app/geometry.py')
    geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)
    tracks=request('http://lipsync-latentsync:8000/faces/identities',{'video_path':str(ACCEPTED/'input.mp4')})
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(ACCEPTED/'input.mp4')]))
    video=next(s for s in info['streams'] if s['codec_type']=='video')
    cases=[]
    for name,start,end,identity in CASES:
        folder=root/name;folder.mkdir(parents=True,exist_ok=True)
        first,last=round(start*25),round(end*25);count=last-first
        roi,actual_identity,_=geometry.select_roi(tracks,identity,first,count,video['width'],video['height'])
        if actual_identity!=identity:raise RuntimeError('Case face identity changed')
        source=folder/'source.mp4';audio=folder/'audio.wav'
        _cut_frames(ACCEPTED/'input.mp4',start,end,duration(ACCEPTED/'input.mp4'),source,lossless=True)
        run(['-i',ACCEPTED/'translated_audio.wav','-af',f'atrim=start={start}:end={end},asetpts=PTS-STARTPTS',
            '-c:a','pcm_s16le',audio])
        reference_variants(folder,first,last,audio)
        cases.append({'id':name,'source':str(source),'audio':str(audio),'output':str(folder/'lipforcing-silent.mp4'),
            'roi':roi,'identity':identity,'frames':count,'source_start':start,'seed':42})
    (root/'cases.json').write_text(json.dumps(cases,indent=2))

def finalize(root):
    cases=json.loads((root/'cases.json').read_text());results=[]
    for case in cases:
        folder=Path(case['source']).parent
        candidate=folder/'lipforcing.mp4'
        run(['-i',case['output'],'-i',case['audio'],'-map','0:v','-map','1:a','-c:v','copy',
            '-c:a','aac','-b:a','192k','-movflags','+faststart',candidate])
        variants={**{name:folder/(name+'.mp4') for name in MASTERS},'lipforcing':candidate}
        rows={};delivered_hash=None
        # Evaluate final encoded files, including complete-source boundary context.
        for variant,path in variants.items():
            decoded=folder/'delivered-audio.wav'
            run(['-i',path,'-vn','-map_metadata','-1','-c:a','pcm_f32le','-ar','24000',decoded])
            actual_audio=sha(decoded)
            if delivered_hash is not None and delivered_hash!=actual_audio:
                raise RuntimeError('Comparison variants do not have identical decoded audio')
            delivered_hash=actual_audio
            review=request('http://polyglot-quality-oct9-render:8000/video-review',{
                'video_path':str(path),'source_path':case['source'],'audio_path':str(decoded),
                'windows':[{'start_frame':0,'end_frame':case['frames'],'roi':case['roi']}]})
            if review['video_sha256']!=sha(path) or review['frames']!=case['frames']:
                raise RuntimeError('Review artifact/frame grid mismatch')
            review_path=folder/(variant+'-review.json');review_path.write_text(json.dumps(review,indent=2))
            rows[variant]={'video':str(path),'sha256':sha(path),'review':str(review_path)}
        results.append({**case,'variants':rows,'delivered_audio_sha256':delivered_hash})
    (root/'results.json').write_text(json.dumps({'cases':results,'unseen_videos':0,
        'same_driving_audio':True,'perceptual_quality_certified':False,
        'required_human_ratings':['lip sync','lip anatomy','beard/detail','motion continuity','naturalness']},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','refresh','finalize'])
    p.add_argument('--root',type=Path,default=Path('/jobs/quality-next-oct9/suite'))
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'refresh':refresh,'finalize':finalize}[a.mode](a.root)

if __name__=='__main__':main()
