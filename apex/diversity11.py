"""Small MAP-Elites continuation of the CEM archives, restricted to training tracks."""
import json
import numpy as np
from .search11 import OUT, Course, TRAIN08, evaluate, store


def retain(archive, row):
    if row["failures"]:
        return
    cell = round(4*row["brake"]), round(4*row["speed"])
    if cell not in archive or archive[cell]["loss"] > row["loss"]:
        archive[cell] = row


def main():
    archive = {}
    for seed in (42,137,271):
        for row in json.loads((OUT/f"archive-{seed}.json").read_text()):
            retain(archive,row)
    before = len(archive)
    rng = np.random.default_rng(42)
    courses = {n:Course(n,1.,800,"physics",True) for n in TRAIN08}
    history = []
    for _ in range(32):
        parent = list(archive.values())[rng.integers(len(archive))]
        params = np.clip(rng.normal(parent["params"],[.08,.1,.3,.3,.25,.13]),
                         [-.5,-.6,.6,.2,-.4,-1],[.5,.6,3.8,2.4,2.4,.4])
        row = evaluate(courses,params)
        retain(archive,row)
        history.append(row)
    store(OUT/"diversity.json",dict(seed=42,initial_cells=before,final_cells=len(archive),
                                   evaluations=history,archive=list(archive.values())))


if __name__=="__main__":
    main()
