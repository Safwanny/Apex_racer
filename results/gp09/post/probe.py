from pathlib import Path
import numpy as np
from apex.review09 import write
from apex.planner08 import HOLD,nav_state,follow
from apex.trial import Trial
from apex.car import STEER
from apex.load import low_priority,Load
low_priority()
out=Path('results/gp09/post')
rows=[]
with Load('probe',out):
 for name in ['silverstone','austin','qatar']:
  for folder,driver,model in [('il','il09',next(Path('runs').glob('*-il09/policy.pt'))),('final','ppo09',next(Path('runs').glob('*-ppo09/final.pt')))]:
   t=Trial(name,driver,clean=True,checkpoint=model,seed=42)
   p=t.pilot.planner
   while not t.outcome:
    switch=p.ticks>0 and p.ticks%HOLD==0
    if switch:
     old=follow(nav_state(t.pilot.nav),p.plan,p.aux.copy(),True)[0]
     prev=t.action[0]
    t.step()
    if switch:
     rows.append(dict(track=name,version=folder,t=t.frames[-1][0],speed=t.frames[-1][4]*3.6,continued=np.degrees((old-prev)*STEER),replaced=np.degrees((t.action[0]-prev)*STEER),plan_effect=np.degrees((t.action[0]-old)*STEER)))
   f=np.load(out/f'{folder}/traces/{driver}-{name}.npz')['frames']
   np.testing.assert_array_equal(f[:,5],np.asarray(t.frames)[:,5])
write(out/'replan.csv',rows)
for v in ['il','final']:
 d=[r for r in rows if r['version']==v and r['speed']>=160]
 print(v,len(d),*[np.sqrt(np.mean([r[k]**2 for r in d])) for k in ['continued','replaced','plan_effect']])
