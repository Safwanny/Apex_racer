"""Constrain neural plan changes on the training circuits before one validation check."""
from itertools import product
import json

import torch

from .circuits import TRAIN08, VALID08
from .data12 import sha
from .polish13 import acceptable, measure
from .qualify13 import write
from .search11 import store
from .season13 import MODELS, NEURAL, OUT


def better(row, baseline, size):
    return acceptable(row,baseline,size) and row["steer"]<=baseline["steer"]-.10


def fit(role):
    parent = MODELS/f"{role}.json"
    folder = OUT/"smooth"/role
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/"search.json"
    spec = json.loads(parent.read_text())
    spec.pop("record")
    record = (json.loads(file.read_text()) if file.exists() else
              dict(parent=sha(parent),train=measure(spec,TRAIN08),validation=measure(spec,VALID08),trials=[]))
    if record["parent"]!=sha(parent):
        raise ValueError("Parent changed")
    if record.get("finished"):
        return record
    grid = product((.12,.18,.24,.30,.34),(.42,.50,.58,.66,.74), (8,14))
    for i, gains in enumerate(grid):
        if i<len(record["trials"]):
            assert list(gains)==record["trials"][i]["gains"]
            continue
        row = dict(gains=list(gains),**measure(dict(spec,gains=gains),TRAIN08))
        record["trials"].append(row)
        store(file,record)
    options = [r for r in record["trials"] if better(r,record["train"],8)]
    accepted = False
    if options:
        best = min(options,key=lambda r:r["loss"]+.75*r["steer"])
        candidate = dict(spec,gains=best["gains"])
        val = measure(candidate,VALID08)
        accepted = better(val,record["validation"],4)
        record.update(best=best,after=val)
        if accepted:
            store(folder/"candidate.json",candidate)
    record.update(accepted=accepted,eligible=len(options),finished=True,
                  ticks=sum(r["ticks"] for r in record["trials"]))
    store(file,record)
    print(role,len(options),accepted,record.get("after"),flush=True)
    return record


if __name__=="__main__":
    torch.set_num_threads(1)
    rows = []
    for key in NEURAL:
        log = fit(key)
        rows.append(dict(model=key,eligible=log["eligible"],trials=len(log["trials"]),
                         ticks=log["ticks"],accepted=log["accepted"],gains=log.get("best",{}).get("gains",""),
                         **{f"{stage}_{m}":log.get(stage,{}).get(m,"")
                            for stage in ("validation","after") for m in ("seconds","steer","room","rev","loss")}))
    write("smooth.csv",rows)
