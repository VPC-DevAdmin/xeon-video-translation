"""Prepare the same feeding pose for both ends of each feeding take and the start of flight."""
import json
import subprocess
from pathlib import Path
p=Path('v7/wan')
p.mkdir(exist_ok=True,parents=True)
root='/work2/scenes/london-e5-v7/'
subprocess.run(['ffmpeg','-v','error','-y','-i','v5/wan/feed.png','-vf',
 'scale=576:324:flags=lanczos,pad=864:576:56:244:color=0x00ff00','-frames:v','1',str(p/'start.png')],check=True)
actions=[
'The feeding pigeon raises its head alertly then springs off the ground with both feet and flies diagonally upward to the right with rapid powerful wingbeats. Side profile, leaving frame through the upper right.',
'The pigeon pecks once then suddenly takes flight up and right. Its feet push off the floor, broad grey wings beat rapidly, short legs tuck tightly under its rounded belly as it climbs out of view.',
'The rock pigeon looks up, crouches, jumps and flaps away to the upper right. Natural fast takeoff in side view. The two black bars on the grey wings remain visible. Bird exits the shot.',
'The pigeon stops feeding, briefly looks around then takes off in a burst of fast wingbeats and flies away diagonally right and up. Tail fans during takeoff. Feet tuck under the belly. It flies out of view.',
'The pigeon feeds in place. Short quick pecks with its beak at the ground, looks upright for a moment turning its head, then returns to pecking in the same place.',
'The pigeon takes a small step, looks around, pecks twice, looks up, and resumes pecking. Feet stay close to their original position. Natural head bobbing.',
'The hungry bird walks briskly right across the green floor, bobbing its head with each step and stopping to peck at the ground. Entire bird in profile, same distance from camera.']
for i,(action,seed) in enumerate(zip(actions,[107,241,319,583,101,421,937])):
    d=json.load(open('v5/wan/peck1.json'))
    d.update(seed=seed,width=864,height=576,image=root+'start.png',
             prompt=action+' One wild London rock pigeon with a short dark bill, compact head, iridescent slate neck, grey body, black twin wing bars, pink feet. Fixed tripod, constant focal length, natural speed, bright solid chroma green studio. Continuous wildlife footage.',
             neg=d['neg']+'，猛禽，鹰，白鸽，长腿，长脖子，变色，滑翔')
    if i in [4,5]:d['end_image']=d['image']
    (p/f'p{i}.json').write_text(json.dumps(d))
