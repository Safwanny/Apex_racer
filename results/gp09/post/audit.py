from pathlib import Path
import numpy as np,json
from apex.review09 import read,write
from apex.review08 import diagnostics
from apex.steering import high_speed
from apex.car import STEER,CONTROL
from apex.fleet08 import steering_cost
from apex.rules import outside
from apex.track import track
from apex.load import low_priority
low_priority()
run=sorted(Path('runs').glob('*-ppo09'))[-1]
il=next(Path('runs').glob('*-il09'))
out=Path('results/gp09/post')
settings=json.loads((run/'settings.json').read_text())
splits={n:s for s in ('training','validation','unseen') for n in settings[s]}
allrows=[]
events=[]
def avg(d,k):
 return float(np.mean([float(r[k]) for r in d]))
for label,driver,base in [('MPC08','mpc08',out.parent/'mpc08'),('PPO08','ppo08',out.parent.parent/'gp08/trained'),('IL09','il09',out/'il'),('10M','ppo09',out/'early'),('100M','ppo09',out/'final')]:
 rows=[]
 for r in read(base/'suite.csv'):
  if r['driver']!=driver:continue
  name=r['track']
  with np.load(base/'traces'/f'{driver}-{name}.npz') as data:
   f=data['frames']
  m=diagnostics(name,f)
  d=np.diff(f[:,5])/STEER
  cost=sum(steering_cost(x,y,v) for x,y,v in zip(d,np.r_[0,d[:-1]],f[1:,4]))
  row=dict(version=label,split=splits[name],**r,**high_speed(f),**{k:float(v) for k,v in m.items() if k!='steer_cost'},gen09_cost=cost)
  if label=='MPC08':row['gap']=0
  else:row['gap']=round(100*(float(r['seconds'])/ref[name]-1),3) if r['outcome']=='lap' else ''
  rows.append(row)
  if r['outcome']!='lap':
   g=track(name).g
   off=np.array([outside(g,int(t[61]),t[1:4]) for t in f])
   for i in np.where(off&~np.r_[False,off[:-1]])[0]:
    events.append(dict(version=label,track=name,time_s=round(f[i,0],2),distance_m=round(f[i,7]),speed_kmh=round(f[i,4]*3.6),offset_m=round(f[i,8],2)))
 if label=='MPC08':ref={r['track']:float(r['seconds']) for r in rows}
 allrows.extend(rows)
 good=[r for r in rows if r['outcome']=='lap']
 print(label,len(good),sum(r['gap']<0 for r in good),round(avg(good,'gap'),3),*[round(avg(rows,k),3) for k in ('steer_deg_s','straight_deg_s','pedal_s','fast_rate_deg_s','fast_reversals_s','fast_step99_deg','request_update_energy_pct','gen09_cost','near_edge_pct','full_power_pct','spin_s','lock_s')])
 print('splits',[(s,len(q),round(avg(q,'gap'),2)) for s in settings if (q:=[r for r in good if r['split']==s])])
write(out/'laps.csv',allrows)
write(out/'excursions.csv',events)
val=read(run/'validation.csv')
curve=[]
for step in dict.fromkeys(r['step'] for r in val):
 v=[r for r in val if r['step']==step]
 good=[r for r in v if r['outcome']=='lap']
 curve.append(dict(step=step,legal=len(good),violations=sum(int(r['violations']) for r in v),legal_gap_pct=avg(good,'gap_pct'),silverstone_s=float(v[1]['seconds']),fast_rate=avg(v,'fast_rate_deg_s'),reversals=avg(v,'fast_reversals_s'),excess=avg(v,'control_excess')))
write(out/'validation.csv',curve)
blocks=[]
episodes=read(run/'episodes.csv')
learning=read(run/'learning.csv')
for i in range(1,21):
 e=[r for r in episodes if (i-1)*5000000<int(r['step'])<=i*5000000]
 u=[r for r in learning if (i-1)*5000000<int(r['step'])<=i*5000000]
 blocks.append(dict(million=i*5,episodes=len(e),legal_pct=100*sum(r['outcome']=='lap' for r in e)/len(e),mean_return=avg(e,'reward'),reward_per_tick=sum(float(r['avg_reward'])*int(r['rollout_ticks']) for r in u)/sum(int(r['rollout_ticks']) for r in u),noise=avg(u,'noise'),kl=avg(u,'kl'),penalty=avg(u,'applied_penalty')))
write(out/'training.csv',blocks)
print(len(episodes),blocks[0],blocks[-1])

