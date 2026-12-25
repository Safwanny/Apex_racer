"""Turn repair, validation, broad replay. No fitting on reporting circuits."""
import argparse
import csv
import json
from statistics import mean

import numpy as np
import torch

from .circuits import TRAIN08, VALID08, UNSEEN08
from .data12 import sha
from .fit13 import cost, course, rollout
from .pedal11 import crossings
from .review12 import measure, reference
from .search11 import store
from .season13 import FAMILIES, MODELS, NEURAL, OUT, RUN, deploy
from .trial import CHANNELS, Trial
from .turns12 import margins, measure as windows

ALL = VALID08+TRAIN08+UNSEEN08
TRACKS = OUT/"replay"
TRACES = OUT/"traces"


def write(name, rows):
    if not rows:
        raise ValueError(f"No data for {name}")
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def screen(spec, names):
    if not set(names) <= set(TRAIN08+VALID08):
        raise ValueError("No reporting circuits in selection")
    rows = []
    for name in names:
        c = course(name)
        rows.append(rollout(c.args[0],c.args[-1],deploy(name,spec)))
    return dict(loss=round(cost(spec["role"],np.array(rows)),6),
                time=round(mean(r[0] for r in rows),4) if all(not (r[1] or r[2]) for r in rows) else "",
                room=round(min(r[3] for r in rows),5), legal=sum(not (r[1] or r[2]) for r in rows),
                ticks=sum(r[-1] for r in rows),
                failures={n:round(r[10],1) for n,r in zip(names,rows) if r[1] or r[2]})


def select(role):
    log = OUT/f"selection-{role}.json"
    if log.exists():
        return json.loads(log.read_text())
    seeds = json.loads((OUT/"search"/f"{role}.json").read_text())
    candidates = []
    for item in seeds:
        rec = dict(role=role,seed=item["seed"],params=item["train"]["params"])
        if role in NEURAL:
            rec["network"] = sha(MODELS/f"{role}.pt")
        candidates.append(dict(spec=rec,validation=item["validation"],train=item["train"],change="initial"))
    def rank(row):
        t,v = row["train"],row["validation"]
        return (-t["legal"],-v["legal"],v["room"]<.06, v["loss"])
    best = min(candidates,key=rank)
    before = best["spec"]
    # One-factor ablations before combining the repairs. Include the same linked correction
    # for every family with low margin, irrespective of the name of the failing circuit.
    options = [("placement",dict(line_scale=.4)),("speed",dict(fast_relief=.75)),
               ("linked",dict(chicane_relief=.26)), ("overall",dict(scale=.75)),
               ("combined",dict(fast_relief=.8,chicane_relief=.3,scale=.85))]
    if any(c["validation"]["legal"]<4 or c["validation"]["room"]<.10 for c in candidates):
        for label, kwargs in options:
            spec = dict(before,**kwargs)
            candidates.append(dict(spec=spec,validation=screen(spec,VALID08),train=screen(spec,TRAIN08),change=label))
    winner = min(candidates,key=rank)
    store(log,dict(initial=before, selected=winner["spec"],change=winner["change"],candidates=candidates))
    print("screen",role,winner["change"],winner["validation"],flush=True)
    return json.loads(log.read_text())


def trial_for(name, key, spec):
    if key.startswith("online-"):
        kind = key.split("-")[1]
        return Trial(name, kind, seed=42, clean=True,checkpoint=MODELS/f"{kind}.pt")
    path = RUN/f"{key}.json"
    store(path,spec)
    return Trial(name,"g13"+spec["role"],seed=42,clean=True,checkpoint=path)


def replay(key, spec, names):
    dest = TRACKS/f"{key}.json"
    for folder in (TRACKS, TRACES, RUN):
        folder.mkdir(parents=True,exist_ok=True)
    record = (json.loads(dest.read_text()) if dest.exists() else dict(spec=spec,results={}))
    if record["spec"] != spec:
        raise ValueError(f"Different parameters for {key}")
    results = record["results"]
    for name in names:
        if name in results:
            continue
        if name not in VALID08 and not all(results.get(n,{}).get("lap",{}).get("outcome")=="lap" for n in VALID08):
            break
        t = trial_for(name,key,spec)
        while not t.outcome:
            t.step()
        f = np.asarray(t.frames)
        row = measure(t,key,reference()[name])
        row.update(min_room=round(float(margins(t.t.g,f).min()),5),
                   beta=t.results[0]["peak_beta_deg"],max_kmh=t.results[0]["max_kmh"])
        faults = list(crossings(t.t,f,key,name))
        for fault in faults:
            if fault["turn"]!="":
                fault["turn"] = int(fault["turn"])
        turns = list(windows(key,name,f,row["outcome"]))
        results[name] = dict(lap=row,crossings=faults,turns=turns)
        np.savez_compressed(TRACES/f"{key}-{name}.npz",frames=f,columns=CHANNELS,
                            track=name,driver=t.kind,outcome=t.outcome)
        store(dest,record)
        print(key,name,row["outcome"],row["legal_s"],row["min_room"],flush=True)
    return [results[n]["lap"] for n in names if n in results]


def clean(laps):
    return len(laps)==15 and all(r["outcome"]=="lap" and not r["cuts"] for r in laps)


def qualify(role):
    if role in NEURAL:
        replay("online-"+role,dict(network=sha(MODELS/f"{role}.pt")),VALID08)
    result = select(role)
    recommended = result["selected"]
    if result["initial"]!=recommended:
        replay(role+"-before",result["initial"],VALID08)
    for scale in (1.,.7,.4):
        spec = recommended if scale==1. else dict(recommended,scale=scale,line_scale=scale,fast_relief=.8)
        key = role if scale==1. else f"{role}-{int(100*scale)}"
        laps = replay(key,spec,ALL)
        if clean(laps):
            store(MODELS/f"{role}.json",dict(spec,record=key))
            print("qualified",key,round(mean(r["gap"] for r in laps),4),flush=True)
            return
    print("failed after repair",role,flush=True)


def tables():
    groups = [s for path in sorted(TRACKS.glob("*.json"))
              for s in json.loads(path.read_text())["results"].values()]
    write("laps.csv",[s["lap"] for s in groups])
    write("turns.csv",[r for s in groups for r in s["turns"]])
    faults = [r for s in groups for r in s["crossings"]]
    if faults:
        write("crossings.csv",faults)


if __name__=="__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("roles",nargs="*",default=list(FAMILIES))
    for role in p.parse_args().roles:
        qualify(role)
        tables()
