"""Refit the archived neural planners, then assemble consistent whole-lap proposals."""
import json
from functools import lru_cache

import numpy as np
import torch

from . import ROOT
from .car import STEER
from .circuits import TRAIN08, VALID08
from .data12 import atomic, sha
from .legacy12 import SOURCES, sequences
from .network08 import Planner, actions, actions09, clone_loss, overlap_loss, NL
from .planner08 import maps
from .plan11 import basis, plan
from .planning import solve
from .search11 import store
from .season13 import MODELS, NEURAL, OUT, RUN, smooth


@lru_cache(maxsize=20)
def nominal(name):
    """Fixed 9 m stride, with a warm-up from the end of the circuit for GRU memory."""
    base = plan(name, "cem11", 0.)
    xy, normals = basis(name, 0.)[:2]
    off = np.sum((base[:,:2]-xy)*normals, axis=1)
    x = maps(name, 800, "physics").copy()
    speed, curve = base[:,6], base[:,5]
    x[:,0] = off/6
    x[:,2] = 5*np.sum(base[:,2:4]*normals,axis=1)
    x[:,3] = np.sqrt(np.maximum(0.,1-(x[:,2]/5)**2))
    x[:,4] = speed/60
    x[:,6] = speed*curve
    x[:,7] = np.clip((2.8+.0018*speed**2)*curve/STEER,-1,1)
    x[:,8] = np.clip(base[:,7]/10,-1,1)
    x[:,9] = base[:,7]/12
    x[:,10] = curve*speed**2/12
    return off, torch.from_numpy(x)


@torch.no_grad()
def predict(name, kind, model):
    off, x = nominal(name)
    order = np.arange(-3*32,len(x),3)
    pred = model(x[order%len(x)][None])[0][0,32:]
    y = (actions(pred) if kind=="ppo08" else actions09(pred)).numpy()
    return off, y, order[32:]


@lru_cache(maxsize=64)
def cached_prediction(name, kind, frozen):
    return predict(name, kind, load(kind, frozen))


def compile_plan(name, kind, model, gains=(.34, .58, 8), frozen=False):
    base = plan(name, "cem11", 0.)
    off, y, positions = (predict(name, kind, model) if model is not None
                         else cached_prediction(name, kind, frozen))
    xy, normals, _, room, _, _, linked, _ = basis(name, 0.)
    confidence = 1.-smooth(linked,5)
    def interpolate(v):
        return np.interp(np.arange(len(base)),positions,v,period=len(base))
    # Restrict deviations near linked turns. Predictions enter both line and speed.
    shift = interpolate(y[:,2])*7-off
    dv = (1+interpolate(y[:,NL+1]))*40-base[:,6]
    line = off + gains[0]*confidence*smooth(np.clip(shift,-1.,1.),gains[2])
    line = np.clip(line,-room[:,0],room[:,1])
    path = solve(xy+normals*line[:,None],base[:,8],True)
    path[:,6] = base[:,6] + gains[1]*confidence*smooth(np.clip(dv,-2.,2.),6)
    path[:,7] = (np.roll(path[:,6],-1)**2-path[:,6]**2)/(2*path[:,4])
    return path


@lru_cache(maxsize=6)
def load(kind, frozen=False):
    torch.set_num_threads(1)
    folder = MODELS/"parents" if frozen else MODELS
    state = torch.load(folder/f"{kind}.pt",map_location="cpu",weights_only=True)
    if state["driver"] != kind:
        raise ValueError("Wrong generation 13 parent")
    m = Planner()
    m.load_state_dict(state["weights"])
    return m.eval()


def proposal(name, kind, frozen=False, gains=(.34, .58, 8)):
    return compile_plan(name, kind, None, gains, frozen)


def assess(kind, model):
    from .fit13 import course, rollout, cost
    rows = []
    for name in VALID08:
        c = course(name)
        rows.append(rollout(c.args[0],c.args[-1],compile_plan(name,kind,model)))
    return dict(legal=sum(not (r[1] or r[2]) for r in rows), loss=cost(kind,np.array(rows)),
                mean_s=round(sum(r[0] for r in rows)/4,4),
                failures={n:round(r[10],1) for n,r in zip(VALID08,rows) if r[1] or r[2]})


def fit(kind, samples):
    if kind not in NEURAL:
        raise ValueError(kind)
    path = MODELS/"parents"/f"{kind}.pt"
    if not path.exists():
        path = ROOT/"runs"/SOURCES[kind]
    dest, log, resume = MODELS/f"{kind}.pt", OUT/f"fit-{kind}.json", RUN/f"{kind}-epoch.pt"
    fingerprint = sha(path)
    if log.exists():
        record = json.loads(log.read_text())
        if record["parent"]!=fingerprint or record["model"]!=sha(dest):
            raise ValueError("Fitted checkpoint or input changed")
        return
    torch.manual_seed(137)
    raw = torch.load(path, weights_only=True,map_location="cpu")
    assert raw["driver"] == kind and raw["mode"] == "physics" and raw["horizon"]==800
    model = Planner()
    model.load_state_dict(raw["weights"])
    model.critic.requires_grad_(False)
    x,y,shift = samples
    project = actions if kind=="ppo08" else actions09
    with torch.no_grad():
        anchor = torch.cat([project(model(b)[0]) for b in x.split(16)])
    opt = torch.optim.AdamW([dict(params=m.parameters()) for m in (model.road,model.memory,model.actor)])
    gen = torch.Generator().manual_seed(137)
    state = dict(parent=fingerprint, seed=137, examples=len(x)*32, history=[], tracks=list(TRAIN08))
    if resume.exists():
        item = torch.load(resume,weights_only=True)
        if item["record"]["parent"] != fingerprint:
            raise ValueError("Resume source mismatch")
        state = item["record"]
        model.load_state_dict(item["weights"])
        opt.load_state_dict(item["optimizer"])
        gen.set_state(item["rng"])
    else:
        state["before"] = assess(kind,model)
    for epoch in range(len(state["history"])+1,19):
        # Warm the head, unfreeze the representation and decay before the final passes.
        lr = (0.,0.,4e-5) if epoch<=3 else ((9e-6,1.8e-5,3e-5) if epoch<=12 else (2e-6,4e-6,8e-6))
        for group,rate in zip(opt.param_groups,lr):
            group["lr"] = rate
        model.road.requires_grad_(epoch>3)
        model.memory.requires_grad_(epoch>3)
        total = 0.
        for ix in torch.randperm(len(x),generator=gen).split(16):
            pred = project(model(x[ix])[0])
            mask = torch.zeros_like(shift[ix],dtype=torch.bool)
            err = clone_loss(pred,y[ix])
            # Emphasise changes of direction and braking while retaining successes.
            change = y[ix, :, :NL].diff(dim=-1).abs().amax(-1)
            loss = (err*(1+change.clamp(0,1))).mean()+.45*clone_loss(pred,anchor[ix]).mean()
            loss += .75*overlap_loss(pred,x[ix],shift[ix],mask,~mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(ix)
        row = dict(epoch=epoch, rates=lr, objective=total/len(x))
        if epoch%3==0:
            val = assess(kind,model)
            row["validation"] = val
            key = [val["legal"],-val["loss"]]
            if key>state.get("best",[]):
                state.update(best=key, selected=epoch)
                atomic(dest,dict(raw,weights=model.state_dict(),gp13_epoch=epoch))
            print(kind, epoch, round(row["objective"],6), val, flush=True)
        state["history"].append(row)
        atomic(resume,dict(record=state,weights=model.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state()))
    chosen = torch.load(dest,weights_only=True)["weights"]
    state["changed_tensors"] = [k for k,v in chosen.items() if not torch.equal(raw["weights"][k],v)]
    state["model"] = sha(dest)
    store(log,state)


if __name__=="__main__":
    torch.set_num_threads(1)
    for path in (OUT,MODELS,RUN):
        path.mkdir(exist_ok=True,parents=True)
    samples = sequences()
    for family in NEURAL:
        fit(family,samples)
