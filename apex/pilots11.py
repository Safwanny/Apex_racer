"""Recheck the pilot checkpoints on validation circuits in MuJoCo, starting from rest."""
import json
import shutil
import csv

from .circuits import VALID08
from .drivers import DIRECT
from .plan11 import MODELS, OUT
from .rl11 import rank
from .trial import Trial, CHANNELS
import numpy as np


def select(kind):
    if kind == "il11":
        return MODELS/"il11.pt"
    def key(seed):
        record = json.loads((OUT/f"{kind}-{seed}-100.json").read_text())
        if not record["finished"]:
            raise ValueError("Incomplete pilot")
        return max(rank(row["validation"]) for row in record["history"])
    seed = max((42,137),key=key)
    source = MODELS/f"{kind}-{seed}-100.pt"
    path = MODELS/f"{kind}.pt"
    shutil.copyfile(source,path)
    return path


def test(kind):
    path = select(kind)
    folder = OUT/kind
    traces = folder/"traces"
    traces.mkdir(parents=True,exist_ok=True)
    if (folder/"suite.csv").exists():
        return
    with (folder/"suite.tmp").open("w") as stream:
        writer = None
        for n in VALID08:
            t = Trial(n,kind,clean=True,checkpoint=path)
            while not t.outcome:
                t.step()
            row = dict(scenario="clean", seed=42, **t.results[0])
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            np.savez_compressed(traces/f"{kind}-{n}.npz",frames=t.frames,track=n,columns=CHANNELS,
                                driver=kind,outcome=t.outcome)
            print(kind,n,t.outcome,row["progress"],flush=True)
    (folder/"suite.tmp").replace(folder/"suite.csv")


if __name__=="__main__":
    for kind in DIRECT:
        test(kind)
