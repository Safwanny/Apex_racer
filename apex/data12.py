"""One fixed collection of training-only sequences shared by all direct comparisons."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import ROOT
from .circuits import TRAIN08
from .direct11 import load, observe
from .plan11 import MODELS
from .school11 import course, expert, start, step
from .search11 import store
from .shared12 import RUN

OUT = ROOT / "results/gp12"
WEIGHTS = ROOT / "models/gp12"
DATA = RUN / "shared.pt"
WINDOW = 32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def input_hashes():
    sources = [MODELS / "il11.pt", MODELS / "cem11.json", Path(__file__)]
    sources += [ROOT / "data/circuits" / f"{n}.npz" for n in TRAIN08]
    return {p.name: sha(p) for p in sources}


def windows(sequence, horizon=10):
    """0.4 s future targets. Discard tails so labels never cross an episode reset."""
    if len(sequence) < WINDOW + horizon:
        return []
    x, y, plan, physics = map(np.asarray, zip(*sequence))
    size = ((len(x) - horizon) // WINDOW) * WINDOW
    future = x[horizon:size+horizon, :4]
    # The final four columns are privileged tyre and force targets.
    values = np.c_[x[:size], y[:size], future, plan[:size], physics[:size]]
    return list(values.astype(np.float32).reshape(-1, WINDOW, values.shape[1]))


@torch.no_grad()
def collect(courses, actor, seed=42, stages=((1., 4500), (.6, 2500), (.2, 2500), (0., 2500))):
    if not courses or not set(courses) <= set(TRAIN08):
        raise ValueError("Only training tracks may supply demonstrations")
    rng = np.random.default_rng(seed)
    cars = list(courses.values())
    samples, stats = [], []
    for blend, ticks in stages:
        states = [start(c) for c in cars]
        records = [[] for _ in cars]
        counts = np.zeros(len(cars), int)
        failures = np.zeros(len(cars), int)
        for k in range(ticks):
            obs = np.stack([observe(st, c.road, int(st[29])) for st,c in zip(states, cars)])
            proposed = actor(torch.from_numpy(obs)).numpy()
            for i, (c, st) in enumerate(zip(cars, states)):
                y = expert(st, c.target)
                gate = int(st[29])
                plan = []
                for distance in (0, 10):
                    j = (gate + distance) % len(c.road)
                    dx, dy = c.target[j, :2] - c.road[j, :2]
                    plan.extend(((dy*c.road[j, 2] - dx*c.road[j, 3])/5, c.target[j, 6]/50))
                act = blend*y + (1.-blend)*proposed[i]
                hit, cut, done, _ = step(st, c.args[0], c.args[-1], act)
                physical = [st[14]/15, st[15]/15, min(st[10:14])*5, max(st[10:14])*5]
                records[i].append((obs[i], y, plan, np.clip(physical, -4., 4.)))
                if hit or cut or done or st[32] >= 5000 or k+1 == ticks:
                    chunks = windows(records[i])
                    samples.extend(chunks)
                    counts[i] += len(chunks)
                    failures[i] += int(hit or cut)
                    records[i] = []
                    states[i] = start(c, rng)
        stats.append(dict(blend=blend, ticks=ticks*len(cars), windows=dict(zip(courses, counts.tolist())),
                          resets_on_error=dict(zip(courses, failures.tolist()))))
        print(stats[-1], flush=True)
    data = torch.from_numpy(np.stack(samples))
    if not torch.isfinite(data).all() or any(v == 0 for v in stats[0]["windows"].values()):
        raise ValueError("Non-finite or incomplete training collection")
    return data, stats


def dataset():
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = OUT / "dataset.json"
    hashes = input_hashes()
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["sources"] != hashes:
            raise ValueError("Changed examples or checkpoints. Version the dataset before fitting.")
        if DATA.exists():
            if sha(DATA) != manifest["sha256"]:
                raise ValueError("Stale training cache")
            return torch.load(DATA, weights_only=True)
    t = time.monotonic()
    courses = {n: course(n) for n in TRAIN08}
    data, stats = collect(courses, load("il11"))
    atomic(DATA, data)
    current = dict(sources=hashes, sha256=sha(DATA), seed=42, window=WINDOW, stages=stats,
                   samples=len(data)*WINDOW, teachers={n:c.source for n,c in courses.items()},
                   seconds=round(time.monotonic()-t, 2))
    if path.exists():
        if manifest["sha256"] != current["sha256"]:
            raise ValueError("Rebuilt training cache differs from study")
    else:
        store(path, current)
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(dataset().shape)
