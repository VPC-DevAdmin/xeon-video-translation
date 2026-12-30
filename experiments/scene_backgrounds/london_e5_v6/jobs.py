import subprocess as sp,json
from pathlib import Path
out=Path('v6/wan')
out.mkdir(exist_ok=True,parents=True)
root='/work2/scenes/london-e5-v6/'
def stage(name,source,filters):
    sp.run(['ffmpeg','-loglevel','error','-y','-i','v5/wan/'+source+'.png','-filter_complex',filters,'-frames:v','1',str(out/(name+'.png'))],check=True)
# A short ledge ends before the flight corridor. The landing pad is visible from frame one.
bg='color=0x00ff00:s=640x832,drawbox=x=0:y=704:w=640:h=128:c=0x00d900:t=fill,drawbox=x=0:y=704:w=640:h=4:c=0x44ff44:t=fill[stage];'
stage('drop','perch',bg+'[0:v]scale=640:360,crop=278:208:0:0[p];[stage][p]overlay=0:0')
stage('down','feed',bg+'[0:v]scale=448:252,colorkey=0x00ff00:0.26:0.12[p];[stage]drawbox=x=0:y=176:w=278:h=10:c=0x009900:t=fill[s];[s][p]overlay=294:556')
stage('in','air','scale=960:544')
stage('on','perch','[0:v]scale=672:378,crop=672:208:0:0,pad=960:544:288:244:0x00ff00,drawbox=x=0:y=429:w=288:h=13:c=0x009900:t=fill')
for k,seed in enumerate([28,121,309,467,34,162]):
    rail=k>=4
    action=[
    'The pigeon jumps off the short ledge to the lower green floor on the right. It drops steeply, flaps its wings rapidly to brake just above the floor, lands on its pink feet, absorbs its weight with bent legs, and immediately takes two short steps looking for food.',
    'Side view. One pigeon leans forward and springs off the end of the high bar, fluttering DOWN to the bright line at the bottom right. Its feet reach forward and touch the floor as its tail fans. Wings tuck and the bird pecks the floor.',
    'A pigeon hops off its high shelf and drops to the floor directly below and a little right, using two quick wingbeats for balance. It lands with a small bounce of the body and walks forward bobbing its head.',
    'The pigeon jumps down one metre onto the lower green platform. Quick downward flight in profile with flapping wings, pink feet land on platform, a quick balancing step, then pecks at the surface.',
    'The pigeon flies briskly right, beats wings rapidly, fans its tail, pitches up and grips the green rail with both feet, flaps once to balance and folds its wings, looking around.',
    'A rock pigeon flaps right and alights on the thin bar. Its legs extend while wings beat above its head. It grips the bar, settles its weight and looks down.'][k]
    d=json.load(open('bird.json'))
    d.update(seed=seed,image=root+('in' if rail else 'drop')+'.png',width=960 if rail else 640,height=544 if rail else 832,prompt=action+' One continuous real-time wildlife shot, fixed side camera, constant distance to camera, whole bird in view at constant scale, vivid green studio background. Static set.',neg=d['neg'].replace('，飞鸟','')+'，滑翔，漂浮，缩小')
    if k%2:d['end_image']=root+('on' if rail else 'down')+'.png'
    (out/f't{k}.json').write_text(json.dumps(d))
