"""Verify display timestamps and AAC payload equality for each motion export."""
import json
import subprocess as sp
from pathlib import Path

def verify(path):
    info=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,avg_frame_rate,duration:packet=pts_time','-of','json',str(path)]))
    stream=info['streams'][0]
    assert (stream['width'],stream['height'],stream['avg_frame_rate'],float(stream['duration']))==(1920,1080,'25/1',30)
    times=sorted(float(p['pts_time']) for p in info['packets'])
    assert times==[i/25 for i in range(750)]
    audio=sp.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','adts','-'])
    assert audio
    print(path,len(times),len(audio))
    return audio

base=verify(Path('v11/motion/London-E5-V11E.mp4'))
for key in ('V12A','V12B','V12C','V12D','V12D2'):
    assert verify(Path(f'v12/motion/London-E5-{key}.mp4'))==base
