from pathlib import Path
import numpy as np
from apex.review09 import read,write
from apex.track import track
from apex.control import corridor
out=Path('results/gp09/post')
segs=[]
for r in read(out/'laps.csv'):
 if r['version']!='100M' or r['outcome']!='lap': continue
 n=r['track']
 a=np.load(out.parent/f'mpc08/traces/mpc08-{n}.npz')['frames']
 b=np.load(out/f'final/traces/ppo09-{n}.npz')['frames']
 t=track(n)
 grid=np.r_[np.arange(0,t.length,5),t.length]
 def timing(x):
  d,i=np.unique(np.maximum.accumulate(x[:,7]),return_index=True)
  return np.interp(grid,d,x[i,0])
 dt=np.diff(timing(a)-timing(b))
 ix=np.searchsorted(t.g[:,4],(grid[1:]+grid[:-1])/2,side='right')-1
 k=abs(corridor(n,0.)[ix,5])
 segs.append(dict(track=n,straight_s=dt[k<.001].sum(),sweep_s=dt[(k>=.001)&(k<.006)].sum(),tight_s=dt[k>=.006].sum(),total_s=dt.sum()))
write(out/'sections.csv',segs)
for k in list(segs[0])[1:]:
 print(k,np.mean([s[k] for s in segs]),sum(s[k]>0 for s in segs))
print(segs)
