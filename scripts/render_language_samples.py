#!/usr/bin/env python3
"""Individual, full-scene language clips using the approved renderer settings.

Execute inside the isolated TBDub CUDA container. No source looping, speed
change, audio time stretch or combined-language playback. The context sample
uses natural speech and exposes duration differences; the Chris sample uses
native duration control. Source preparation uses NVENC, rendering uses NVDEC.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import urllib.request
import urllib.error

SOURCE_SHA = 'ae0194168fcea44fd2bd86ee54db9c4ab1c4eab1ea14e9d4c0ba3d36db62c18d'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def post(base, payload):
    req = urllib.request.Request(base + '/lipsync', data=json.dumps(payload).encode(),
                                 headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=1200) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'Renderer HTTP {exc.code}: {exc.read().decode()[:2000]}') from exc


def prepare(source, speech, video, audio, start_frame, total_frames):
    # Both video and audio start on the 25 fps grid. Add 80 ms before speech
    # and at least 160 ms after it; no stretching or speech truncation.
    seconds = total_frames / 25
    subprocess.run(['ffmpeg','-v','error','-y','-ss',str(start_frame/25),'-i',str(source),
        '-an','-frames:v',str(total_frames),'-vf','fps=25','-c:v','h264_nvenc','-preset','p7','-tune','hq',
        '-rc','constqp','-qp','12','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(speech),'-af','adelay=80:all=1,apad',
        '-t',str(seconds),'-ar','24000','-ac','1','-c:a','pcm_s24le',str(audio)],check=True)
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames',
        '-show_streams','-of','json',str(video)],text=True))
    stream = next(s for s in info['streams'] if s['codec_type']=='video')
    if stream['avg_frame_rate'] != '25/1' or int(stream['nb_read_frames']) != total_frames:
        raise ValueError('Prepared video has wrong frame cadence or length')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--renderer-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    manifest = json.loads((args.results/'manifest.json').read_text())
    source = Path('/jobs') / manifest['source_job'] / 'input.mp4'
    if digest(source) != SOURCE_SHA:
        raise ValueError('Source differs from the approved evaluation clip')
    from app.track_cache import read
    tracks = read('/models', SOURCE_SHA, 5)
    if tracks is None:
        raise RuntimeError('Shared source geometry is unavailable; do not start a second tracking pipeline implicitly')
    ready = json.load(urllib.request.urlopen(args.renderer_url + '/ready',timeout=30))
    if ready['checkpoint_sha256'] != '4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6' or ready['cpu_offload']:
        raise RuntimeError('Unapproved renderer')
    target = args.results / 'video'; target.mkdir(exist_ok=True)
    # Normalize once on a common source timeline. Seeking the original 59.94
    # fps independently would choose a different sampling phase per window.
    normalized_source = target / 'source-25fps.mp4'
    if not normalized_source.exists():
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-an','-vf','fps=25',
            '-c:v','h264_nvenc','-preset','p7','-tune','hq','-rc','constqp','-qp','12',
            '-pix_fmt','yuv420p',str(normalized_source)],check=True)
    previous = {r['case']:r for r in json.loads((target/'reports.json').read_text())} if (target/'reports.json').exists() else {}
    reports = []
    for language in manifest['languages']:
        for case, mode, identity in [('seamus-context','natural',0), ('chris-technical','timed',1)]:
            name = f'{language}-{case}-{mode}'
            record = json.loads((args.results/(name+'.evaluation.json')).read_text())
            speech = Path(record['request']['output_path'])
            if digest(speech) != record['synthesis']['report']['sha256']:
                raise ValueError('Driving speech checksum changed')
            frames = math.ceil((record['synthesis']['report']['audio_seconds']+.24)*25-1e-6)
            start = round(record['source_start']*25)-2
            if start+frames > tracks['frames'] or frames > 450:
                raise ValueError('Source must contain the whole trial; looping is forbidden')
            video, audio, output = [target/(name+suffix) for suffix in ('.source.mp4','.driving.wav','.mp4')]
            request = dict(video_path=str(video),audio_path=str(audio),output_path=str(output),
                face_track_source=str(source),face_track_offset_frames=start,face_track_identity=identity,
                seed=42,color_mode='stable_skin',crop_mode='tracked',stabilize_matte=True,
                source_detail_strength=0,encoded_video_checks=True)
            cached = previous.get(name)
            if (cached and cached['request'] == request and cached['source_sha256'] == SOURCE_SHA
                    and cached['speech_sha256'] == record['synthesis']['report']['sha256']
                    and output.is_file() and digest(output) == cached['output_sha256']):
                reports.append(cached)
                print(json.dumps({'case':name,'status':'verified cached'}),flush=True)
                continue
            prepare(normalized_source, speech, video, audio, start, frames)
            print(json.dumps({'case':name,'status':'rendering','frames':frames}),flush=True)
            result = post(args.renderer_url, request)
            # Renderer exports scene pixels; mux the unchanged driving audio.
            pending = output.with_name(output.stem+'.mux.mp4')
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(output),'-i',str(audio),
                '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k',
                '-movflags','+faststart',str(pending)],check=True)
            pending.replace(output)
            reports.append({'case':name,'language':language,'speaker':record['speaker'],
                'request':request,'render':result,'source_sha256':SOURCE_SHA,
                'speech_sha256':record['synthesis']['report']['sha256'],
                'output_sha256':digest(output),'output_path':str(output),
                'source_start_frame':start,'frames':frames,'audio_lead_seconds':.08,
                'timeline_fit_verified':False,'human_review_pending':True})
            (target/'reports.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
            print(json.dumps({'case':name,'status':'rendered'}),flush=True)


if __name__ == '__main__':
    main()
