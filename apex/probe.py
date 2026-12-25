"""One-tick paired perturbations on real PPO-06 100M policy inputs. No updates."""

import csv

import numpy as np
import torch

from . import ROOT
from .car import STEER
from .circuits import CIRCUITS
from .load import Load, low_priority
from .trial import Trial

DEST = ROOT / "results/gp07"


@torch.inference_mode()
def measure(name):
    t = Trial(name, "ppo", checkpoint=ROOT / "models/ppo100/policy.pt", record=False)
    actor = t.pilot.net
    rows = []
    while not t.outcome:
        if t.car.speed > 18 and t.car.data.time % 0.16 < 0.04 and min(t.obs[47:49]) > 0.4:
            # Same recurrent state and all other channels held fixed.
            x = np.tile(t.obs, (5, 1))
            for b, d in [(1, 1.0), (2, -1.0)]:
                u = x[b, 34] * 40.0
                x[b, 0] += d * (0.16 + 50.0 / max(12.0, u) ** 2)
                x[b, 6] += d / 6.0
                x[b, 41] = abs(x[b, 6])
                x[b, 47] += d / 7.0
                x[b, 48] -= d / 7.0
            x[3, 16:34] = 0.0  # signed curvature past the first 25 m
            x[4, 8:16] = 0.0
            h = actor.h.expand(-1, len(x), -1).contiguous()
            y = actor.model(torch.from_numpy(x[:, None]), h)[0][:, 0, 0].numpy()
            rows.append(
                np.degrees(STEER * np.array([(y[1] - y[2]) * 0.5, y[3] - y[0], y[4] - y[0]]))
            )
        t.step()
    a = np.asarray(rows)
    return [
        name,
        t.outcome,
        len(a),
        np.mean(a[:, 0] < 0),
        np.median(a[:, 0]),
        *np.median(abs(a[:, 1:]), axis=0),
    ]


if __name__ == "__main__":
    low_priority()
    with Load("probe", DEST), (DEST / "probe.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "track",
                "outcome",
                "states",
                "inward_fraction",
                "steer_deg_per_m",
                "far_abs_deg",
                "near_abs_deg",
            ]
        )
        for name in CIRCUITS:
            w.writerow(measure(name))
            stream.flush()
