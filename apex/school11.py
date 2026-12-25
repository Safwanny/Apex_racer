"""Expert selection and dataset aggregation for the 25 Hz neural pilot."""
import json
import sys
import time

import numpy as np
from numba import njit
import torch
from torch.nn import functional as F

from .car import GRIP, RADIUS, STEER
from .circuits import TRAIN08, VALID08
from .control import reference, slip_feedback
from .direct11 import observe, controls, actor, save, SIZE, RATE
from .fleet08 import Course
from .plan11 import OUT, MODELS, plan
from .planner08 import motion
from .planning import cem_plan, race_plan
from .residual import score
from .rollout import advance
from .track import locate


@njit(cache=True)
def step(st, g, grids, action):
    i = int(st[29])
    steer, pedal = controls(action,st[27]/STEER)
    hit, cut = advance(st,steer,pedal,GRIP,900.,g,i,grids[int(g[i,11])])
    j,pos,e = locate(g,st,i)
    length = g[-1,4]+g[-1,5]
    delta = (pos-st[30]+length/2)%length-length/2
    st[29],st[30] = j,pos
    st[31] += delta
    st[32] += 1
    return hit,cut,st[31]>=length,delta


@njit(cache=True)
def expert(st, path):
    u,v,slip = motion(st)
    cmd = np.zeros(3,np.float32)
    reference(cmd,st,u,v,st[5],path,int(st[29]),1.,True)
    p = slip_feedback(float(cmd[1]),st[28],u,-min(slip),max(slip))
    return np.array([(cmd[0]-st[27]/STEER)/RATE,p],np.float32)


def course(name):
    if name not in TRAIN08 + VALID08:
        raise ValueError("No test circuits in development")
    c = Course(name,1.,800,"physics",True)
    if name in TRAIN08:
        teachers = {"cem10": cem_plan(name,0.),"mpc08":race_plan(name,0.),
                    **{k:plan(name,k,0.) for k in ("mpc11","cem11")}}
        scores = {k:score(c.args[0],c.args[-1],p) for k,p in teachers.items()}
        legal = [k for k,(loss,cuts,_) in scores.items() if not cuts and loss<500]
        if not legal:
            raise ValueError(f"No legal demonstrations for {name}")
        c.source = min(legal,key=lambda k:scores[k][0])
        c.target = teachers[c.source]
        c.reserve = teachers["mpc08"] if "mpc08" in legal else c.target
    return c


def start(c, rng=None):
    st = np.zeros(33)
    if rng is None:
        r = c.t.g[0]
    else:
        gate = rng.integers(len(c.road))
        r = c.target[gate]
        st[29:31] = gate,c.t.g[gate,4]
        speed = r[6]*rng.uniform(.78,1.)
        st[3:5] = r[2:4]*speed
        st[6:10] = speed/RADIUS
        st[5] = speed*r[5]
        st[27] = np.clip((2.8+.0018*speed**2)*r[5],-STEER,STEER)
    st[:2] = r[:2]
    st[2] = np.arctan2(r[3],r[2])
    if rng is not None:
        st[:2] += np.array([-r[3],r[2]])*rng.uniform(-1.,1.)
        st[2] += rng.uniform(-.03,.03)
    return st


@torch.no_grad()
def collect(model,courses,rng,blend,steps):
    assert set(courses) <= set(TRAIN08)
    cars = list(courses.values())
    states = [start(c) for c in cars]
    x = np.empty((steps,len(cars),SIZE),np.float32)
    y = np.empty((steps,len(cars),2),np.float32)
    for k in range(steps):
        for i,(c,st) in enumerate(zip(cars,states)):
            x[k,i] = observe(st,c.road,int(st[29]))
            # Use the conservative teacher when the learner approaches a boundary.
            risk = min(x[k,i,11],x[k,i,12]) < .23 or abs(x[k,i,1]) > 1.2
            y[k,i] = expert(st,c.reserve if risk and blend<1 else c.target)
        act = y[k] if blend==1 else blend*y[k]+(1-blend)*model(torch.from_numpy(x[k])).numpy()
        for i,(c,st) in enumerate(zip(cars,states)):
            hit,cut,done,_ = step(st,c.args[0],c.args[-1],act[i])
            if hit or cut or done or st[32]>=4000 or (st[32]>90 and st[31]<8):
                states[i] = start(c,rng)
    return torch.from_numpy(x.reshape(-1,SIZE)),torch.from_numpy(y.reshape(-1,2))


@torch.no_grad()
def validation(model,courses):
    cars = list(courses.values())
    states = [start(c) for c in cars]
    result = {}
    for k in range(5500):
        obs = np.array([observe(st,c.road,int(st[29])) for c,st in zip(cars,states)])
        act = model(torch.from_numpy(obs)).numpy()
        for i,(name,c) in enumerate(courses.items()):
            if name in result:
                continue
            st = states[i]
            hit,cut,done,_ = step(st,c.args[0],c.args[-1],act[i])
            if hit or cut or done or k==5499:
                result[name] = dict(legal=bool(done and not hit and not cut), seconds=(k+1)*.04,
                                    fraction=round(float(st[31]/c.t.length),5))
        if len(result)==len(cars):
            break
    return result


def rank(rows):
    return (sum(r["legal"] for r in rows.values()),sum(r["fraction"] if not r["legal"] else 1. for r in rows.values()),
            -sum(r["seconds"] for r in rows.values()))


def train(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    train = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    print({n:c.source for n,c in train.items()})
    model = actor()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    history, examples, best = [], [], None
    clock = time.monotonic()
    for stage,blend in enumerate([1.,.65,.35,.15,.05,0.,0.,0.]):
        examples.append(collect(model,train,rng,blend,3800 if stage==0 else 1600))
        x,y = [torch.cat(a) for a in zip(*examples)]
        for group in opt.param_groups:
            group["lr"] = .002 if stage==0 else .0007
        for epoch in range(45 if stage==0 else 10):
            for idx in torch.randperm(len(x)).split(512):
                obs, target = x[idx], y[idx]
                # Reflection doubles the range of corner directions without changing speed.
                mirror = torch.rand(len(idx)) < .5
                obs[mirror,:2] *= -1
                obs[mirror,3:6] *= -1
                obs[mirror,8] *= -1
                obs[mirror,11:13] = obs[mirror,11:13].flip(1)
                obs[mirror,16::3] *= -1
                obs[mirror,18::3] *= -1
                target[mirror,0] *= -1
                # Avoid copying prior pedal position instead of learning the braking point.
                obs[torch.rand(len(idx)) < .35,6:8] = 0.
                pred = model(obs)
                loss = F.smooth_l1_loss(pred,target,beta=.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        rows = validation(model,val)
        history.append(dict(stage=stage,blend=blend,count=len(x),loss=float(loss.detach()),
                            validation=rows,elapsed=time.monotonic()-clock))
        if best is None or rank(rows)>best:
            best = rank(rows)
            save(model,MODELS/"il11.pt","il11",seed,len(x))
        print(stage,len(x),rank(rows),flush=True)
        (OUT/f"multi-{seed}.json").write_text(json.dumps(dict(
            sources={n:c.source for n,c in train.items()}, stages=history),indent=2))


if __name__=="__main__":
    train(int(sys.argv[1]))
