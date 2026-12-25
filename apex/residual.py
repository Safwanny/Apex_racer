"""Cross-entropy policy search over a smooth correction to MPC-08 speed."""
import json
import sys
import numpy as np
from numba import njit
from .car import GRIP, CONTROL
from .control import reference, grip_estimate, slip_feedback
from .fleet08 import Course
from .load import memory_guard
from .planner08 import motion
from .planning import speed_residual as residual
from .rollout import advance
from .track import locate
from .study import OUT, TRAIN08


@njit(cache=True)
def score(g, grids, plan):
    st = np.zeros(29)
    st[:2] = g[0,:2]
    st[2] = np.arctan2(g[0,3],g[0,2])
    cmd = np.zeros(3,np.float32)
    i = j = bad = cuts = 0
    grip = mu = 1.
    dist = pos = motion_cost = 0.
    length = g[-1,4]+g[-1,5]
    for k in range(6000):
        u,v,slip = motion(st)
        grip = grip_estimate(grip,u,st[14]+9.81*g[i,10],st[15],slip,st[28],.7)
        j = reference(cmd,st,u,v,st[5],plan,j,min(grip,mu),True)
        cmd[1] = slip_feedback(float(cmd[1]),st[28],u,-min(slip),max(slip))
        unstable = abs(np.arctan2(v,max(u,3.)))>.11 or max(-min(slip),max(slip))>.25
        bad = min(6,max(0,bad+(2 if unstable else -1)))
        mu = max(.7,min(1.,mu+(-.016 if bad>=3 else .0025 if bad==0 else .00065)))
        steer, pedal = st[27],st[28]
        hit,cut = advance(st,cmd[0],cmd[1],GRIP,900.,g,i,grids[int(g[i,11])])
        motion_cost += 20*(st[27]-steer)**2 + .01*(st[28]-pedal)**2
        if hit:
            return 500.,1,k+1
        cuts += int(cut)
        i,new,_ = locate(g,st,i)
        dist += (new-pos+length/2)%length-length/2
        pos = new
        if dist>=length:
            return (k+1)*CONTROL+motion_cost,cuts,k+1
    return 500.,1,6000

def train(seed, generations):
    folder = OUT/f'cem{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(seed)
    courses = {n: Course(n,1.,800,'physics',True) for n in TRAIN08}
    mean = np.array([.6,1.,1.,.4,0.])
    sigma = np.array([.9,1.,1.,.8,.7])
    best = np.zeros(5)
    log = folder/'search.jsonl'
    ticks = 0
    for gen in range(generations):
        history = []
        for par in np.vstack((best,mean,np.clip(rng.normal(mean,sigma,(10,5)),-1.5,4))):
            memory_guard(2048)
            trials = [score(c.args[0],c.args[-1],residual(n,par)) for n,c in courses.items()]
            loss = sum(t+25*(cuts>0)+.1*cuts for t,cuts,_ in trials)
            ticks += sum(v[2] for v in trials)
            history.append((loss,par))
            with log.open('a') as file:
                print(json.dumps(dict(generation=gen,params=par.tolist(),loss=loss,
                                      ticks=ticks,trials=dict(zip(courses,trials)))),file=file)
        history.sort(key=lambda pair:pair[0])
        elite = np.array([x for _,x in history[:4]])
        mean = elite.mean(axis=0)
        sigma = np.maximum(.11,.7*elite.std(axis=0)+.3*sigma)
        loss,best = history[0]
        tmp = folder/'weights.tmp'
        tmp.write_text(json.dumps(best.tolist()))
        tmp.replace(folder/'weights.json')
        print(seed,gen,ticks,round(loss,2),best,flush=True)

if __name__ == '__main__':
    train(int(sys.argv[1]),int(sys.argv[2]))
