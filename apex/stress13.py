"""Reproducible MuJoCo challenges for every clean qualifier. No fitting."""
import argparse
import json

import numpy as np
import torch

from .circuits import ROSTER, VALID08
from .data12 import sha
from .pedal11 import crossings
from .qualify13 import write
from .season13 import MODELS, OUT
from .trial import Trial
from .turns12 import margins


def scenarios():
    for name in VALID08:
        yield name,"stint",0.
        for sign in (-1,1):
            if name in ("hungary","zandvoort"):
                yield name,"corner",sign*.70
            else:
                yield name,"launch",sign*4.5


def run(key, name, test, push, checkpoint=None):
    if key in ("R-271","R-guard"):
        from .data12 import WEIGHTS
        t = Trial(name,"apex12r",clean=True,seed=42,checkpoint=WEIGHTS/f"{key}.json")
    elif key == "cem11":
        t = Trial(name,key,clean=True,seed=42)
    else:
        t = Trial(name,"g13"+key,clean=True,seed=42,checkpoint=checkpoint or MODELS/f"{key}.json")
    if test=="launch":
        t.disturbance = (5.,push)
    if test=="corner":
        pos = ROSTER[name]["turn_m"][5]
        if name=="hungary":
            pos = (pos+ROSTER[name]["turn_m"][6])/2
    at = ""
    while not t.outcome:
        if test=="corner" and t.disturbance is None and t.progress>=pos:
            t.disturbance = (0.,push)
        if t.disturbance is not None and not t.kicked and t.car.data.time>=t.disturbance[0]:
            at = round(t.progress,2)
        t.step(continuous=test=="stint" and not t.results)
    assert not push or t.kicked
    records = []
    for r,f in zip(t.results,[*t.rows,np.asarray(t.frames)],strict=True):
        events = list(crossings(t.t,f,key,name))
        records.append(dict(model=key,track=name,test=test,impulse=push,at_m=at,lap=r["lap"],
                            outcome=r["outcome"],legal_s=r["seconds"] if r["outcome"]=="lap" else "",
                            cuts=r["violations"],room=round(float(margins(t.t.g,f).min()),5),
                            recovery_s=r["recovery_s"],first_cut_m=events[0]["at_m"] if events else ""))
    return records


def check(key):
    folder = OUT/"challenges"
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/f"{key}.json"
    path = MODELS/f"{key}.json"
    checksum = sha(path) if path.exists() else key
    record = json.loads(file.read_text()) if file.exists() else dict(model=checksum,results={})
    if record["model"]!=checksum:
        raise ValueError(f"{key} changed")
    for name,test,push in scenarios():
        tag = f"{name}-{test}-{push}"
        if tag in record["results"]:
            continue
        rows = run(key,name,test,push)
        record["results"][tag] = rows
        from .search11 import store
        store(file,record)
        print(key,tag,[(r["outcome"],r["room"]) for r in rows],flush=True)
    write("stress.csv",[r for p in sorted(folder.glob("*.json"))
                        for rows in json.loads(p.read_text())["results"].values() for r in rows])


if __name__=="__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("models",nargs="*")
    args = parser.parse_args()
    for model in args.models or ["cem11","R-271","R-guard",*[p.stem for p in sorted(MODELS.glob("*.json"))]]:
        check(model)
