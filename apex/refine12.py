"""Small learning-rate sweep and controlled fixed-data versus interactive imitation."""
import json
import time

import numpy as np
import torch

from .campaign12 import screens, selected
from .circuits import TRAIN08, VALID08
from .data12 import OUT, WEIGHTS, atomic, dataset, sha
from .fit12 import fit, rank
from .policy12 import Stream, restore
from .review12 import replay
from .rl11 import update
from .school11 import collect, course, validation
from .search11 import store


def interact(online, data, train, val, seed=42):
    key = f"{'Dagger' if online else 'Fixed'}-{seed}"
    path = OUT/f"{key}.json"
    start = WEIGHTS / "E-42.pt"
    dest = WEIGHTS / f"{key}.pt"
    if path.exists() and json.loads(path.read_text()).get("finished"):
        return key
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = restore(start)
    opt = torch.optim.AdamW(model.parameters(), lr=.00002)
    flat = data.flatten(0,1)
    history, best = [], None
    clock = time.monotonic()
    for stage in range(1,6):
        # Both have the same rehearsal half, batch order and optimisation budget.
        # New samples in the interactive half are labelled by the same CEM teacher.
        ids = torch.randperm(len(flat), generator=gen)[:16384]
        x, y = flat[ids,:70], flat[ids,70:72]
        if online:
            learner = lambda z:model(z)[0]
            x[:8192], y[:8192] = collect(learner,train,rng,0.,1024)
        for _ in range(4):
            for ix in torch.randperm(len(x), generator=gen).split(512):
                raw = model(x[ix])[0]
                update(opt, torch.nn.functional.smooth_l1_loss(raw, y[ix], beta=.1))
        rows = validation(Stream(model), val)
        history.append(dict(stage=stage,validation=rows,elapsed=round(time.monotonic()-clock, 3)))
        if best is None or rank(rows) > rank(history[best-1]["validation"]):
            best = stage
            atomic(dest, dict(variant="FT", weights=model.state_dict(), seed=seed, stage=stage))
        print(key, stage, rank(rows), flush=True)
    store(path, dict(start=sha(start), selected=best, stages=history, model=sha(dest), finished=True))
    return key


def main():
    torch.set_num_threads(1)
    data = dataset()
    val = {n:course(n) for n in VALID08}
    variants = []
    for scale in (.1,.33,3.):
        key = f"Rate{scale:g}-42"
        variants.append(key)
        fit("FT",42,data,val,scale=scale,tag=key)
    results = screens()
    winner = max(variants, key=lambda k:rank(selected(results[k])))
    replay(winner,challenge=True)
    train = {n:course(n) for n in TRAIN08}
    # Keep the teacher fixed, including in the learner's recovery states.
    for c in train.values():
        c.reserve = c.target
    for online in (False,True):
        replay(interact(online,data,train,val),challenge=True)


if __name__ == "__main__":
    main()
