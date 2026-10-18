"""Extract delivered speaking windows, preserving audio/video timing in each cut."""
import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',action='append',required=True,help='label=/absolute/run/directory');p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);segments=[]
for entry in a.run:
    label,directory=entry.split('=',1);root=Path(directory);raw=json.loads((root/'raw.json').read_text())
    origin=raw.get('recordingAt') or raw['samples'][0]['at']
    events=raw['events'];count=0
    for i,e in enumerate(events):
        if e['type']!='speaking':continue
        end=next((v for v in events[i+1:] if v['type']=='listening'),None)
        if end is None:continue
        start=max(0,(e['at']-origin)/1000-.4);duration=(end['at']-origin)/1000-start+.4
        if duration<2.8:continue
        # Cap long replies for a bounded smoke analysis; identify the sampled window.
        duration=min(duration,8);count+=1;name=f'{label}-{count}'
        video=out/f'{name}.mp4';wav=out/f'{name}.wav'
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(start),'-i',str(root/'received.webm'),'-t',str(duration),'-vf','fps=fps=25:start_time=0','-af','aresample=16000:async=1:first_pts=0','-c:v','libx264','-crf','18','-c:a','pcm_s16le','-ar','16000','-ac','1',str(out/f'{name}.mkv')],check=True)
        timing=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,start_time','-of','json',str(out/f'{name}.mkv')]))
        if any(abs(float(v.get('start_time',0)))>.001 for v in timing['streams']):raise RuntimeError('Nonzero track origin would bias the sync score')
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/f'{name}.mkv'),'-an','-c:v','copy',str(video)],check=True)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(out/f'{name}.mkv'),'-vn','-c:a','pcm_s16le',str(wav)],check=True)
        segments.append({'label':name,'video':'/eval/'+video.name,'audio':'/eval/'+wav.name,'preparation':'shared zero-origin 25fps/16k timeline v2','recording_offset_seconds':start,'duration_requested':duration,'track_origins':timing['streams'],'source_run':str(root.resolve()),'recording_origin':'recordingAt' if raw.get('recordingAt') else 'first stats sample (legacy approximation)'})
manifest={'voice_references':{'configured_voice':'/jobs/personas/2e53e791a3244c3dbb0daab56234d924/preview.wav','different_voice':'/jobs/personas/371f56d6499d468e99f93f2fa306f1fe/voice_ref.wav'},'voice_reference_description':'Home Depot persona preview: configured Craig Gutsy stock voice; different voice: Chris reference','references':{'intended':'/jobs/personas/2e53e791a3244c3dbb0daab56234d924/portrait.png','different_person':'/jobs/personas/371f56d6499d468e99f93f2fa306f1fe/portrait.png'},'segments':segments};(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Prepared',len(segments),'speaking segments')
