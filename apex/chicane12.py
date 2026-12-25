"""One fixed intervention on the planner, followed by a validation-only sensitivity check."""
import json

import numpy as np
import torch

from .circuits import ROSTER
from .data12 import WEIGHTS, sha
from .review12 import replay, write
from .search11 import store
from .trial import Trial
from .turns12 import margins


def test_kick(key, delta):
    track = "hungary"
    t6, t7 = ROSTER[track]["turn_m"][5:7]
    trigger = (t6+t7)/2
    base = key == "cem11"
    trial = Trial(track, "cem11" if base else "apex12r", clean=True, seed=42,
                  checkpoint=None if base else WEIGHTS / f"{key}.json")
    at = None
    while not trial.outcome:
        if at is None and trial.progress >= trigger:
            at = round(trial.progress, 2)
            trial.disturbance = (0., delta)
        trial.step()
    assert trial.kicked
    f = np.asarray(trial.frames)
    region = f[(f[:,7] >= trigger) & (f[:,7] < t7+45)]
    r = trial.results[0]
    return dict(model=key, track=track, kick_m_s=delta, at_m=at, cuts=r["violations"],
                outcome=r["outcome"], recovery_s=r["recovery_s"],
                margin_m=round(float(margins(trial.t.g, region).min()), 4),
                legal_s=r["seconds"] if r["outcome"]=="lap" else "")


def main():
    torch.set_num_threads(1)
    source, dest = WEIGHTS / "R-271.json", WEIGHTS / "R-guard.json"
    guarded = dict(json.loads(source.read_text()), guard=True, parent=sha(source))
    if dest.exists():
        if json.loads(dest.read_text()) != guarded:
            raise ValueError("Guard source changed")
    else:
        store(dest, guarded)
    replay("R-guard", "apex12r", challenge=True)
    rows = []
    for key in ("cem11", "R-flat", "R-271", "R-guard"):
        for delta in (-.70, -.35, .35, .70):
            rows.append(test_kick(key, delta))
            print(rows[-1], flush=True)
    write("chicane.csv", rows)


if __name__ == "__main__":
    main()
