"""Distance-aligned corner audits and paired legal time comparisons."""
import csv
import numpy as np
from scipy.signal import find_peaks
from .study import OUT, GROUPS
from .control import corridor
from .track import track
from .rules import outside
from .corners import bends

def write(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def archived(n,kind='final'):
    if kind=='mpc':
        path=OUT.parent/'gp09/mpc08/traces'/f'mpc08-{n}.npz'
    else:
        path=OUT.parent/'gp09/post'/kind/'traces'/f'ppo09-{n}.npz'
    return np.load(path)['frames']

def events(n,f):
    g=track(n).g
    road=corridor(n,0.)
    k=road[:,5]
    peaks=find_peaks(abs(k),height=.006,prominence=.003,distance=8)[0]
    off=np.array([outside(g,int(x[61]),x[1:4]) for x in f])
    m=archived(n,'mpc')
    for x in f[off & ~np.r_[False,off[:-1]]]:
        s=x[7]
        p=peaks[np.argmin(abs(g[peaks,4]-s))]
        opp=peaks[k[peaks]*k[p]<0]
        d=g[opp,4]-g[p,4]
        other=d[np.argmin(abs(d))] if len(d) else np.inf
        yield dict(track=n,at=round(s),kmh=round(x[4]*3.6),direction='R' if k[p]>0 else 'L',
                   radius=round(1/abs(k[p])),relative_to_peak_m=round(s-g[p,4]),
                   opposite_peak_m=round(other,1),side='inside' if k[p]*x[8]>0 else 'outside',
                   offset=round(x[8],2),mpc_offset=round(np.interp(s,m[:,7],m[:,8]),2),
                   mpc_kmh=round(np.interp(s,m[:,7],m[:,4])*3.6))

def timing(f,s):
    d,i=np.unique(np.maximum.accumulate(f[:,7]),return_index=True)
    return np.interp(s,d,f[i,0])

def compare(folder, original=None):
    rows=[]
    for path in sorted(folder.glob('*.npz')):
        n=path.stem
        f=np.load(path)['frames']
        ref=archived(n) if original is None else np.load(original/path.name)["frames"]
        problems=[r['at'] for r in events(n,ref)]
        for i,_,_ in bends(track(n)):
            s=track(n).g[i,4]
            grid=np.array([s-60,s+60])
            dt=np.diff(timing(f,grid)-timing(ref,grid))[0]
            rows.append(dict(track=n,at=round(s),prior_issue=int(any(abs(s-p)<=60 for p in problems)),
                             delta_s=round(dt,4)))
    if rows:
        write(folder/'corners.csv',rows)

if __name__=='__main__':
    rows=[r for n in GROUPS['all'] for r in events(n,archived(n))]
    write(OUT/'excursions.csv',rows)

def summary():
    from statistics import mean, median
    refs=[]
    for group in ('trained','final'):
        with (OUT.parent/'gp08'/group/'suite.csv').open() as stream:
            refs.append({r['track']:float(r['seconds']) for r in csv.DictReader(stream)
                         if r['driver']=='ppo08' and r['outcome']=='lap'})
    scores=[]
    for path in sorted(OUT.glob('*-all-1/results.csv')):
        with path.open() as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)!=15:
            continue
        times={r['track']:float(r['seconds']) for r in rows if r['outcome']=='lap'}
        result=dict(model=path.parent.name,legal=len(times),strikes=sum(int(r['strikes']) for r in rows))
        for key in ('fast_rate_deg_s','fast_reversals_s','pedal'):
            result[key]=round(mean(float(r[key]) for r in rows),4)
        for label,ref in zip(('selected','final'),refs):
            gaps=[100*(times[n]/ref[n]-1) for n in ref if n in times]
            result[label+'_count']=len(gaps)
            result[label+'_wins']=sum(g<0 for g in gaps)
            result[label+'_mean_pct']=round(mean(gaps),3)
            result[label+'_median_pct']=round(median(gaps),3)
            result[label+'_worst_pct']=round(max(gaps),3)
        scores.append(result)
    if scores:
        write(OUT/'summary.csv',scores)

if __name__=='__main__':
    summary()
    for folder in OUT.glob('ppo-*-val-1'):
        compare(folder)
    compare(OUT/'ppo-.35,3-all-1')
    base = OUT/'cem42-0,0-all-1'
    compare(OUT/'cem42-1,.04-all-1',base)
    compare(OUT/'cem42-1,0-all-1',base)
    for folder in OUT.glob('cem*-all-1'):
        rows=[]
        for path in folder.glob('*.npz'):
            rows.extend(events(path.stem,np.load(path)['frames']))
        if rows:
            write(folder/'excursions.csv',rows)
