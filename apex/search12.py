"""Small training-only CEM searches. E modifies network weights. R modifies the CEM-11 speed profile."""
import argparse
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .circuits import TRAIN08, VALID08
from .data12 import OUT, WEIGHTS, atomic, sha
from .fit12 import rank
from .plan11 import basis, plan
from .policy12 import Policy, Stream
from .residual import score
from .school11 import course, validation
from .search11 import store


def residual(name, weights, guard=False):
    base = plan(name, "cem11", 0.)
    speed, accel = base[:, 6], base[:, 7]
    inputs = np.stack([(speed-40)/20, accel/12, 30*abs(base[:, 5]),
                       (np.roll(speed, -12)-speed)/15], axis=1)
    w = np.asarray(weights)
    # 4-3-1 tanh network. The three hidden biases and output bias are learned too.
    h = np.tanh(inputs @ w[:12].reshape(4, 3) + w[12:15])
    delta = 1.6*np.tanh(h @ w[15:18] + w[18])
    p = base.copy()
    correction = gaussian_filter1d(delta, 4, mode="wrap")
    if guard:
        linked = basis(name, 0.)[6]
        correction *= 1 - gaussian_filter1d(linked, 5, mode="wrap")
    p[:, 6] += correction
    p[:, 7] = (np.roll(p[:, 6], -1)**2 - p[:, 6]**2)/(2*p[:, 4])
    return p


def calibrate(values):
    model = Policy("FT")
    with torch.no_grad():
        gain = torch.tensor([1+values[0], 1+values[1]], dtype=torch.float32)
        model.head.weight.mul_(gain[:, None])
        model.head.bias.mul_(gain)
        model.head.bias[1] += float(values[2])
    return model


def evaluate(kind, params, courses):
    if kind == "E":
        rows = validation(Stream(calibrate(params)), courses)
        return list(rank(rows)), rows
    records = {n: score(c.args[0], c.args[-1], residual(n, params)) for n,c in courses.items()}
    return [sum(r[1] == 0 for r in records.values()), -sum(r[1] for r in records.values()),
            -sum(r[0] for r in records.values())], records


def search(kind, seed, train, val):
    if set(train) != set(TRAIN08) or set(val) != set(VALID08):
        raise ValueError("Unexpected search split")
    key = f"{kind}-{seed}"
    path = OUT/f"{key}.json"
    record = (json.loads(path.read_text()) if path.exists() else
              dict(variant=kind, seed=seed, generations=[], finished=False))
    model = WEIGHTS / (key + (".json" if kind == "R" else ".pt"))
    if record["finished"] and model.exists() and sha(model) == record["model"]:
        return
    rng = np.random.default_rng(seed)
    sigma = np.array([.025,.09,.07]) if kind == "E" else np.array([.45]*15+[.19]*4)
    center = np.zeros_like(sigma)
    champ = center.copy()
    initial_std = sigma.copy()
    for i in range(3):
        pop = np.vstack([champ, np.clip(rng.normal(center, sigma, (7,len(sigma))),
                                        -3*initial_std, 3*initial_std)])
        if i >= len(record["generations"]):
            t = time.monotonic()
            rows = []
            for p in pop:
                metric, details = evaluate(kind, p, train)
                rows.append(dict(weights=p.tolist(), metric=metric, training=details))
            rows.sort(key=lambda r:r["metric"], reverse=True)
            record["generations"].append(dict(population=rows, seconds=round(time.monotonic()-t, 3)))
            store(path, record)
        rows = record["generations"][i]["population"]
        elite = np.array([r["weights"] for r in rows[:3]])
        champ, center = elite[0], elite.mean(0)
        sigma = .3*sigma + .7*elite.std(0)
        print(key, i, rows[0]["metric"], flush=True)
    metric, validation_rows = evaluate(kind, champ, val)
    if kind == "E":
        atomic(model, dict(variant="FT", seed=seed, weights=calibrate(champ).state_dict()))
    else:
        store(model, dict(variant=kind, seed=seed, weights=champ.tolist()))
    record.update(finished=True, validation=validation_rows, metric=metric, model=sha(model))
    store(path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", nargs="+", choices=("R","E"), default=["R","E"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    for kind in args.methods:
        search(kind, args.seed, train, val)
