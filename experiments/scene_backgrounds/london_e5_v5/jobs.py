import json
for name,ref,seed,action in [
('land1','air',53,'A single pigeon flying to the right beats its wings, descends and flares its wings to brake, extends its feet and lands on the horizontal green perch, folds wings and rests, turns head curiously.'),
('land2','air',97,'The pigeon flies right flapping its wings several times, tail fans as it gently lands feet first on the green bar and settles looking to the right. Side profile.'),
('hop1','perch',19,'The pigeon looks down, crouches, then leaps off the bar towards the right, opens its wings for a short downward flutter and lands on the flat green floor below, folds wings.'),
('hop2','perch',67,'One pigeon springs from the perch diagonally down to the right. A short hop with two wingbeats down to the green ground below. The bird walks on the ground.'),
('peck1','feed',71,'This pigeon pecks at the floor several times, moving a couple of steps to the right with natural head bobbing, looks up then pecks again.'),
('peck2','feed',15,'One pigeon forages on the spot, quickly touching beak to floor repeatedly, pausing, looking around, and pecking again.'),
('rest','perch',111,'The pigeon stays perched, looking around alertly, turns its head left then right, fluffs its feathers and looks down. Feet stay planted.')]:
 d=json.load(open('bird.json'));d.update(seed=seed,image='/work2/scenes/london-e5-v5-wan/'+ref+'.png',prompt=action+' Entire pigeon stays in frame, constant size, locked off tripod camera. Natural motion, real feathers, solid bright chroma key green studio throughout. No other objects or animals.',neg=d['neg'].replace('，飞鸟',''))
 json.dump(d,open('v5/wan/'+name+'.json','w'))
