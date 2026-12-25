"""Combine evolved output gains with a training-only search over lateral input sensitivity."""
import copy
import json
import time

import numpy as np
import torch

from .circuits import TRAIN08, VALID08
from .data12 import OUT, WEIGHTS, atomic, sha
from .fit12 import rank
from .policy12 import Stream, restore
from .review12 import replay
from .school11 import course, validation
from .search11 import store


def adjust(initial, coefficients):
    offset, heading, edges, direction = coefficients
    out = copy.deepcopy(initial)
    with torch.no_grad():
        w = out.body[0].weight
        lateral = w[:,0].clone()
        w[:,0].mul_(1+offset)
        w[:,1].mul_(1+heading)
        # Shift perceived offset with the left/right clearance imbalance.
        w[:,11].add_(lateral, alpha=edges)
        w[:,12].sub_(lateral, alpha=edges)
        # Signed change in the upcoming road direction between 19 and 44 m.
        w[:,18+3*7].add_(lateral, alpha=direction)
        w[:,18+3*4].sub_(lateral, alpha=direction)
    return out


def train(courses, val, seed):
    if set(courses) != set(TRAIN08) or set(val) != set(VALID08):
        raise ValueError("Check split")
    source = WEIGHTS/"E-42.pt"
    base = restore(source)
    dest = WEIGHTS/f"X-{seed}.pt"
    path = OUT/f"X-{seed}.json"
    record = (json.loads(path.read_text()) if path.exists() else
              dict(seed=seed, source=sha(source), generations=[], finished=False))
    if record["source"] != sha(source):
        raise ValueError("Wrong starting policy")
    if record["finished"] and dest.exists() and sha(dest) == record["model"]:
        return
    rng = np.random.default_rng(seed)
    mean, best = np.zeros(4), np.zeros(4)
    sd = np.array([.15,.06,.12,.1])
    bounds = sd*3
    for i in range(3):
        pop = np.vstack([best,np.clip(rng.normal(mean,sd,(7,4)), -bounds,bounds)])
        if len(record["generations"]) <= i:
            t = time.monotonic()
            rows = []
            for p in pop:
                laps = validation(Stream(adjust(base,p)),courses)
                rows.append(dict(weights=p.tolist(),metric=rank(laps),training=laps))
            rows.sort(key=lambda r:r["metric"], reverse=True)
            record["generations"].append(dict(population=rows,seconds=round(time.monotonic()-t,3)))
            store(path,record)
        rows = record["generations"][i]["population"]
        elite = np.array([r["weights"] for r in rows[:3]])
        best, mean = elite[0], elite.mean(0)
        sd = .3*sd+.7*elite.std(0)
        print(dest.stem, i, rows[0]["metric"],flush=True)
    model = adjust(base,best)
    atomic(dest,dict(variant="FT", seed=seed, weights=model.state_dict()))
    record.update(validation=validation(Stream(model),val),model=sha(dest),finished=True)
    store(path,record)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train_courses = {n:course(n) for n in TRAIN08}
    validation_courses = {n:course(n) for n in VALID08}
    for seed in (42,137,271):
        train(train_courses,validation_courses,seed)
        replay(f"X-{seed}", challenge=True)
