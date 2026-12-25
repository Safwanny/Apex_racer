"""One-parameter control for the R search. Keep the line, tracker and scoring identical."""
import math

import numpy as np
import torch

from .circuits import TRAIN08
from .data12 import OUT, WEIGHTS, sha
from .review12 import replay
from .school11 import course
from .search11 import store
from .search12 import evaluate


def constant(delta):
    # With all incoming weights zero the only nonzero term is the output bias.
    return [0.] * 18 + [math.atanh(delta / 1.6)]


def main():
    torch.set_num_threads(1)
    train = {n: course(n) for n in TRAIN08}
    candidates = []
    for delta in np.linspace(0, 1.59, 24):
        score, rows = evaluate("R", constant(delta), train)
        candidates.append(dict(delta=float(delta), score=score, training=rows))
    best = max(candidates, key=lambda row: row["score"])
    path = WEIGHTS / "R-flat.json"
    weights = dict(variant="R", constant_m_s=best["delta"], weights=constant(best["delta"]))
    if path.exists():
        import json
        if json.loads(path.read_text()) != weights:
            raise ValueError("Constant setting changed since the previous experiment")
    else:
        store(path, weights)
    store(OUT / path.name, dict(model=sha(path), selected=best["delta"], candidates=candidates))
    print("Selected constant m/s", best["delta"], flush=True)
    replay("R-flat", "apex12r", challenge=True)


if __name__ == "__main__":
    main()
