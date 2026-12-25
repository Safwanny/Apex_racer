"""Cross-check frozen challenge results and perturb recovery on validation only."""
import csv
from statistics import mean

import torch

from . import ROOT
from .circuits import VALID08
from .data12 import OUT, WEIGHTS
from .review12 import write
from .trial import Trial


def compare():
    with (ROOT / "results/gp11/laps.csv").open() as stream:
        old = list(csv.DictReader(stream))
    with (OUT/"laps.csv").open() as stream:
        new = list(csv.DictReader(stream))
    rows = []
    for model in sorted({r["model"] for r in new}):
        laps = [r for r in new if r["model"] == model]
        if len(laps) != 15:
            continue
        for other in ("cem11","ppo08","final08","final09"):
            ref = {r["track"]:float(r["seconds"]) for r in old if r["driver"]==other and r["seconds"]}
            gaps = [100*(float(r["legal_s"])/ref[r["track"]]-1) for r in laps
                    if r["legal_s"] and r["track"] in ref]
            rows.append(dict(model=model, opponent=other, paired=len(gaps),
                             wins=sum(g<0 for g in gaps), gap=round(mean(gaps),4)))
    write("paired.csv", rows)


def recovery():
    path = OUT / "recovery.csv"
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
    for key in ("cem11","R-42","R-137","R-271","R-flat","R-guard"):
        if key != "cem11" and not (WEIGHTS / f"{key}.json").exists():
            continue
        for name in VALID08:
            if any(r["model"]==key and r["track"]==name for r in rows):
                continue
            base = key == "cem11"
            trial = Trial(name,"cem11" if base else "apex12r",clean=True,seed=42,
                          checkpoint=None if base else WEIGHTS/f"{key}.json",
                          disturbance=(5.,4.5))
            while not trial.outcome:
                trial.step()
            r = trial.results[0]
            assert trial.kicked
            rows.append(dict(model=key,track=name, outcome=r["outcome"], cuts=r["violations"],
                             recovery_s=r["recovery_s"], legal_s=r["seconds"] if r["outcome"]=="lap" else ""))
            write("recovery.csv", rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare()
    recovery()
