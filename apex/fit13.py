"""Independent, restartable multi-start searches. Optimise the training circuits only."""
import argparse
import json
import time
from functools import lru_cache

from numba import njit
import numpy as np

from .car import CONTROL, GRIP, STEER
from .circuits import TRAIN08, VALID08
from .control import reference, grip_estimate, slip_feedback
from .fleet08 import Course
from .planner08 import motion
from .rollout import advance
from .search11 import store
from .season13 import FAMILIES, NEURAL, OUT, RUN, SEEDS, build
from .track import locate
from .turns12 import margins


@njit(cache=True)
def rollout(g, grids, path, kick=0., at=0.):
    st = np.zeros(29)
    st[:2] = g[0,:2]
    st[2] = np.arctan2(g[0,3],g[0,2])
    cmd = np.zeros(3,np.float32)
    i = j = bad = cuts = fast = rev = 0
    grip = mu = 1.
    dist = pos = wheel = pedal = prev = exit_speed = turn_speed = 0.
    corner = exits = 0
    room = 100.
    slide = 0.
    first = -1.
    length = g[-1,4]+g[-1,5]
    frames = np.empty((1,62))
    last_fast = False
    for k in range(6000):
        u,v,slip = motion(st)
        grip = grip_estimate(grip,u,st[14]+9.81*g[i,10],st[15],slip,st[28],.7)
        j = reference(cmd,st,u,v,st[5],path,j,min(grip,mu),True)
        cmd[1] = slip_feedback(float(cmd[1]),st[28],u,-min(slip),max(slip))
        beta = abs(np.arctan2(v,max(u,3.)))
        unstable = beta>.11 or max(-min(slip),max(slip))>.25
        bad = min(6,max(0,bad+(2 if unstable else -1)))
        mu = max(.7,min(1.,mu+(-.016 if bad>=3 else .0025 if bad==0 else .00065)))
        if kick and dist >= at:
            st[3] -= kick*np.sin(st[2])
            st[4] += kick*np.cos(st[2])
            st[5] -= .16*kick
            kick = 0.
        steer, old_pedal = st[27],st[28]
        hit,cut = advance(st,cmd[0],cmd[1],GRIP,900.,g,i,grids[int(g[i,11])])
        cuts += int(cut)
        if (hit or cut) and first<0:
            first = dist
        i,new,_ = locate(g,st,i)
        dist += (new-pos+length/2)%length-length/2
        pos = new
        frames[0,1:4] = st[:3]
        frames[0,61] = i
        room = min(room,margins(g,frames)[0])
        delta = np.degrees(st[27]-steer)
        speed = np.hypot(st[3],st[4])
        if speed*3.6>=160:
            fast += 1
            wheel += delta**2
            rev += int(last_fast and delta*prev<0 and min(abs(delta),abs(prev))>=.25)
        prev, last_fast = delta, speed*3.6>=160
        pedal += (st[28]-old_pedal)**2
        slide += max(0.,beta-.045)
        if abs(path[j,5]) > .012:
            turn_speed += speed
            corner += 1
        if path[j,7]>3. and speed<45:
            exit_speed += speed
            exits += 1
        if hit or dist>=length or (k>100 and dist<10):
            break
    return ((k+1)*CONTROL, cuts, int(hit or dist<length), room, (wheel/max(fast,1))**.5/CONTROL,
            rev/max(fast,1)/CONTROL, (pedal/(k+1))**.5/CONTROL, slide/(k+1),
            turn_speed/max(corner,1),exit_speed/max(exits,1),first,k+1)


@lru_cache(maxsize=16)
def course(name):
    if name not in TRAIN08 + VALID08:
        raise ValueError("No reporting tracks in the optimiser")
    return Course(name,1.,800,"physics",True)


def test_plan(name, role, weights, kick=0., at=0.):
    c = course(name)
    return rollout(c.args[0],c.args[-1],build(name,role,weights),kick,at)


def cost(role, a):
    _, style = FAMILIES[role]
    t, cuts, dnf, room, wheel, rev, pedal, slide, turn, exit_, _, _ = a.T
    penalty = 60*((cuts>0) | (dnf>0)) + .05*cuts + 100*dnf
    # Substantial movement near a boundary has a cost even before a cut occurs.
    loss = t + penalty + 3*np.maximum(.20-room,0)**2 + .1*wheel + rev + .12*pedal
    if style == "smooth":
        loss += 1.65*wheel + 8*rev + 1.4*pedal
    elif style == "margin":
        loss += 4*np.maximum(.95-room,0)**2 + 170*slide
    elif style == "chicane":
        loss += 6*np.maximum(.55-room,0)**2 + 30*slide
    elif style == "corner":
        loss -= .18*turn
    elif style == "exit":
        loss -= .15*exit_
    elif style == "line":
        loss += 120*slide + 1.8*pedal
    return float(loss.mean())


def evaluate(role, params, names):
    a = np.array([test_plan(n,role,params) for n in names])
    return dict(params=list(params), loss=round(cost(role,a),7), legal=int(np.sum((a[:,1]+a[:,2])==0)),
                time=round(float(a[:,0].mean()),5), room=round(float(a[:,3].min()),5),
                steer=round(float(a[:,4].mean()),4), pedal=round(float(a[:,6].mean()),4),
                ticks=int(a[:,-1].sum()), failures={n:round(float(r[10]),1) for n,r in zip(names,a) if r[1] or r[2]})


def limits(role):
    hi = np.array([2.5,2.,2.,2.,2.,2.,2.,.42,.45,.28])
    if role in ("linked","flow","il09","tour"):
        hi[9] = 0.
    lo = -hi
    lo[9] = -.7
    return lo,hi


def optimise(role, seed, generations, initial=None):
    key = f"{role}-{seed}"
    path = OUT/"search"/f"{key}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    history = json.loads(path.read_text()) if path.exists() else []
    rng = np.random.default_rng(seed)
    sigma = np.array([.78,.6,.6,.56,.45,.53,.44,.145,.16,.17])
    center = np.zeros(10) if initial is None else np.asarray(initial)
    if initial is not None:
        sigma *= .33
    best = None
    if history and not np.allclose(history[0]["initial"],center):
        raise ValueError("Search parent changed")
    for g in range(generations):
        pop = rng.normal(center,sigma,(8,10))
        pop[0] = center
        if g >= len(history):
            start = time.monotonic()
            trials = [evaluate(role,p,TRAIN08) for p in np.clip(pop,*limits(role))]
            history.append(dict(initial=list(center), generation=g, seconds=round(time.monotonic()-start,3),
                                trials=trials))
            store(path,history)
        rows = history[g]["trials"] + ([best] if best else [])
        rows.sort(key=lambda r:(-r["legal"],r["loss"]))
        best = rows[0]
        elite = np.array([r["params"] for r in rows[:3]])
        center = elite.mean(0)
        sigma = np.maximum(.3*sigma+.7*elite.std(0),.008)
    return best


def train(role):
    rows = []
    for seed in SEEDS:
        best = optimise(role,seed,7)
        val = evaluate(role,best["params"], VALID08)
        rows.append(dict(role=role,seed=seed,train=best,validation=val))
        print(role, seed, val["legal"], val["time"], val["failures"], flush=True)
    parent = min(rows,key=lambda r:(-r["train"]["legal"],r["train"]["loss"]))
    best = optimise(role,913,6,parent["train"]["params"])
    val = evaluate(role,best["params"],VALID08)
    rows.append(dict(role=role,seed=913,train=best,validation=val))
    store(OUT/"search"/f"{role}.json", rows)
    print(role,"refined",val["legal"],val["time"],val["failures"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roles",nargs="*",default=[r for r in FAMILIES if r not in NEURAL])
    for role in p.parse_args().roles:
        train(role)
