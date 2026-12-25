"""Constrained final spatial search. Each trial has its own output. No automatic replacement."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .circuits import TRAIN08, VALID08
from .data12 import sha
from .fit13 import cost, course, limits, rollout
from .search11 import store
from .season13 import MODELS, FAMILIES, deploy


def measure(spec, tracks):
    if not set(tracks)<=set(TRAIN08+VALID08):
        raise ValueError("No reporting tracks in refinement")
    rows = []
    for name in tracks:
        c = course(name)
        rows.append(rollout(c.args[0],c.args[-1],deploy(name,spec)))
    a = np.asarray(rows)
    legal = int(((a[:,1]+a[:,2])==0).sum())
    return dict(legal=legal, ticks=int(a[:,-1].sum()), room=round(float(a[:,3].min()),5),
                seconds=round(float(a[:,0].mean()),5) if legal==len(tracks) else "",
                steer=round(float(a[:,4].mean()),5), rev=round(float(a[:,5].mean()),6),
                pedal=round(float(a[:,6].mean()),5), loss=round(cost(spec["role"],a),6))


def acceptable(row, parent, size):
    return (row["legal"]==size and row["room"]>=min(.10,parent["room"]-.005)
            and row["steer"]<=parent["steer"]+.015 and row["rev"]<=parent["rev"]+.004
            and row["pedal"]<=parent["pedal"]+.01
            and row["seconds"]<=parent["seconds"] and row["loss"]<parent["loss"]-.001)


def tune(role, folder, seed=2026, *, use_selected=False):
    if role not in FAMILIES:
        raise ValueError("Select a spatial planner")
    folder.mkdir(exist_ok=True,parents=True)
    file = MODELS/f"{role}.json"
    if use_selected and (MODELS/"selected"/file.name).is_file():
        file = MODELS/"selected"/file.name
    parent = json.loads(file.read_text())
    parent.pop("record")
    log = folder/"refinement.json"
    if log.exists():
        record = json.loads(log.read_text())
        if record["parent"]!=sha(file) or record["seed"]!=seed:
            raise ValueError("Different parent or seed in this output directory")
        if record.get("finished"):
            return record
    else:
        record = dict(role=role,seed=seed,parent=sha(file),start=measure(parent,TRAIN08),
                      validation=measure(parent,VALID08),history=[])
    if record["start"]["legal"]!=8 or record["validation"]["legal"]!=4:
        raise ValueError("Resolve parent failures before fine-tuning")
    rng = np.random.default_rng(seed)
    sigma = np.array([.12,.15,.14,.12,.1,.13,.1,.025,.02,.055])
    best, center = record["start"],np.asarray(parent["params"])
    champion, stale = center, 0
    for epoch in range(12):
        # Paired perturbations make each positive change compete against its negative.
        eps = rng.normal(size=(4,10))*sigma
        pop = np.clip(np.vstack([center+eps,center-eps]),*limits(role))
        if epoch>=len(record["history"]):
            batch = [dict(params=list(p), **measure(dict(parent,params=list(p)),TRAIN08)) for p in pop]
            record["history"].append(batch)
            store(log,record)
        batch = record["history"][epoch]
        valid = sorted([d for d in batch if acceptable(d,record["start"],8)],key=lambda d:d["loss"])
        stale += 1
        if valid and valid[0]["loss"]<best["loss"]-.001:
            best,champion,stale = valid[0],np.array(valid[0]["params"]),0
        center = np.mean([champion,*[r["params"] for r in valid[:2]]],axis=0)
        sigma *= .82
        print(role,epoch+1,round(best["loss"],5),stale,flush=True)
        if epoch>=4 and stale>=4:
            break
    proposal = dict(parent, params=champion.tolist())
    val = measure(proposal,VALID08)
    passed = best is not record["start"] and acceptable(val,record["validation"],4)
    if passed:
        store(folder/"candidate.json",proposal)
    record.update(best=best,after=val,accepted=passed,finished=True,
                  ticks=sum(d["ticks"] for g in record["history"] for d in g))
    store(log,record)
    print("Validation",role,passed,val,flush=True)
    return record


if __name__=="__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--driver",choices=FAMILIES,required=True)
    parser.add_argument("--seed",type=int,default=2026)
    a = parser.parse_args()
    tune(a.driver,a.out,a.seed,use_selected=True)
