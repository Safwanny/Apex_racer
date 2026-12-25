"""CEM with a small archive of elite controllers by braking and corner-speed profile."""
import json
import sys
import time

import numpy as np

from .circuits import TRAIN08, VALID08
from .fleet08 import Course
from .plan11 import INITIAL, OUT, MODELS, generate
from .residual import score


def evaluate(courses, params):
    times, brakes, speeds = [], [], []
    for name,c in courses.items():
        path = generate(name, params)
        times.append(score(c.args[0], c.args[-1], path))
        brakes.append(np.percentile(-path[:,7],95))
        speeds.append(np.mean(path[abs(c.road[:,5])>.01,6]))
    return dict(loss=sum(r[0]+35*(r[1]>0)+.2*r[1] for r in times),
                ticks=sum(r[2] for r in times), failures=sum(r[1]>0 for r in times),
                brake=float(np.mean(brakes)), speed=float(np.mean(speeds)), params=list(params))


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def search(seed, courses, count=4):
    path = OUT/f"search-{seed}.json"
    start = time.monotonic()
    history = json.loads(path.read_text()) if path.exists() else []
    # Reconstruct the sampling distribution at a generation boundary.
    rng = np.random.default_rng(seed)
    mean = np.array(INITIAL)
    std = np.array([.21,.28,.6,.65,.65,.32])
    best = mean
    archive = {}
    for g in range(count):
        pop = np.vstack([best, mean, rng.normal(mean,std,(8,6))])
        if g >= len(history):
            candidates = np.clip(pop,[-.5,-.6,.6,.2,-.4,-1],[.5,.6,3.8,2.4,2.4,.4])
            rows = [evaluate(courses, v) for v in candidates]
            history.append(sorted(rows,key=lambda r:r["loss"]))
            store(path,history)
        rows = history[g]
        for r in rows:
            if not r["failures"]:
                cell = (round(4*r["brake"]), round(4*r["speed"]))
                if cell not in archive or archive[cell]["loss"] > r["loss"]:
                    archive[cell] = r
        elite = np.array([r["params"] for r in rows[:3]])
        best, mean = elite[0], elite.mean(axis=0)
        std = .7*elite.std(axis=0)+.3*std
        print(seed,g,round(rows[0]["loss"],2),len(archive),round(time.monotonic()-start),flush=True)
    store(OUT/f"archive-{seed}.json", list(archive.values()))
    return best


if __name__ == "__main__":
    courses = {n: Course(n,1.,800,"physics",True) for n in TRAIN08}
    proposals = {str(s):search(s,courses) for s in (42,137,271)}
    validation = {n: Course(n,1.,800,"physics",True) for n in VALID08}
    ranks = {k:evaluate(validation,v) for k,v in proposals.items()}
    for k in ("train","validation"):
        ranks["mpc11-"+k] = evaluate(courses if k=="train" else validation, INITIAL)
    store(OUT/"screen.json", ranks)
    winner = min(proposals, key=lambda k:(ranks[k]["failures"],ranks[k]["loss"]))
    print(winner, ranks[winner])
    store(MODELS/"cem11.json",dict(seed=int(winner),params=ranks[winner]["params"]))
