"""Measure validation telemetry at numbered landmarks and at first passage only."""
import csv
import math

import numpy as np
import torch
from numba import njit

from . import ROOT
from .circuits import ROSTER, VALID08
from .data12 import OUT, WEIGHTS
from .review12 import TRACES, write
from .rules import outside
from .track import track
from .trial import CHANNELS, Trial

MODELS = ("cem11", "R-flat", "R-guard", "R-42", "R-137", "R-271", "E-42", "X-137", "TD3-137", "SAC-137",
          "TD3-271", "SAC-271")


@njit(cache=True)
def margins(g, frames):
    """Signed distance of the last in-bounds tyre to the legal limit at each sample."""
    result = np.empty(len(frames))
    for k, frame in enumerate(frames):
        q, i = frame[1:4], int(frame[61])
        best = -np.inf
        for axle in (1.54, -1.26):
            for side in (-.78, .78):
                x = q[0] + math.cos(q[2])*axle - math.sin(q[2])*side
                y = q[1] + math.sin(q[2])*axle + math.cos(q[2])*side
                a = i
                for _ in range(5):
                    b = (a+1) % len(g)
                    if (x-g[a,0])*g[a,2] + (y-g[a,1])*g[a,3] < 0:
                        a = (a-1) % len(g)
                    elif (x-g[b,0])*g[b,2] + (y-g[b,1])*g[b,3] >= 0:
                        a = b
                    else:
                        break
                clearance = np.inf
                for j in (6, 8):
                    dx, dy = g[b,j]-g[a,j], g[b,j+1]-g[a,j+1]
                    det = dx*(y-g[a,j+1]) - dy*(x-g[a,j])
                    clearance = min(clearance, (det if j == 6 else -det) / math.hypot(dx,dy) + .15)
                best = max(best, clearance)
        if (best < 0) != outside(g, i, q):
            raise ValueError("Measured margin disagrees with the simulator")
        result[k] = best
    return result


def trace(key, name):
    if key == "cem11":
        path = ROOT / f"results/gp11/cem11/traces/cem11-{name}.npz"
        driver, weights = key, None
    else:
        path = TRACES / f"{key}-{name}.npz"
        hybrid = key.startswith("R-")
        driver = "apex12r" if hybrid else "apex12"
        weights = WEIGHTS / (key + (".json" if hybrid else ".pt"))
    if path.exists():
        with np.load(path) as data:
            return data["frames"]
    trial = Trial(name, driver, clean=True, seed=42, checkpoint=weights)
    while not trial.outcome:
        trial.step()
    return np.asarray(trial.frames)


def measure(key, name, frames, outcome):
    # The edge channel estimates body placement. Lap legality uses all four contact patches.
    distance, idx = np.unique(np.maximum.accumulate(frames[:, 7]), return_index=True)
    f = frames[idx]
    room = margins(track(name).g, frames)[idx]
    turns = ROSTER[name]["turn_m"]
    for i, marker in enumerate(turns):
        start = max(marker - 45, (marker + turns[i-1])/2 if i else 0)
        end = min(marker + 45, (marker + turns[i+1])/2 if i+1 < len(turns) else marker + 45)
        if start > distance[-1]:
            continue
        def at(pos, channel, factor=1.):
            if pos < distance[0] or pos > distance[-1]:
                return ""
            return round(float(factor * np.interp(pos, distance, f[:, channel])), 3)
        mask = (distance >= start) & (distance < end)
        if not mask.any():
            continue
        row = dict(model=key, track=name, outcome=outcome, turn=i+1, marker_m=marker,
                   entry_m=start, exit_m=end, complete=int(distance[-1] >= end))
        for phase, pos in (("entry",start), ("marker",marker), ("exit",end)):
            row[phase+"_kmh"] = at(pos, 4, 3.6)
            row[phase+"_offset_m"] = at(pos, 8)
        row["edge_min_m"] = round(float(f[mask,CHANNELS.index("edge_m")].min()), 3)
        row["legal_margin_m"] = round(float(room[mask].min()), 4)
        row["segment_s"] = (round(at(end, 0) - at(start, 0), 3)
                            if outcome == "lap" and row["complete"] and start >= distance[0] else "")
        yield row


def main():
    torch.set_num_threads(1)
    with (OUT / "laps.csv").open() as stream:
        outcomes = {(r["model"], r["track"]): r["outcome"] for r in csv.DictReader(stream)}
    rows = []
    for name in VALID08:
        for key in MODELS:
            outcome = "lap" if key == "cem11" else outcomes[key, name]
            rows.extend(measure(key, name, trace(key, name), outcome))
    write("turns.csv", rows)


if __name__ == "__main__":
    main()
