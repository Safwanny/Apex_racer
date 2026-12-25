"""Evaluate short paired perturbations on frozen weights, without training."""

import csv

import numpy as np
import torch

from .circuits import CIRCUITS
from .drivers import NEXT
from .load import Load, low_priority
from .rollout import Fleet
from .strategy import HOLD, Decision, execute


@torch.no_grad()
def replay(base, style):
    # Each vehicle draws the same starting state and observation noise in every arm.
    f = Fleet(512, 925, False, tuple(CIRCUITS), race=True)
    mask = f.obs[:, 34] > 0.35
    h = None
    rng = np.random.default_rng(814)
    result = []
    choice = torch.zeros((f.count, 2))
    live = np.ones(f.count, bool)
    for j in range(50):
        if style == "sustained":
            choice[:, 0] = 0.8
        if style == "held" and j % HOLD == 0:
            choice[:, 0] = torch.from_numpy(rng.normal(0, 0.30, f.count)).clamp(-1, 1)
        raw, h, _ = execute(base, torch.from_numpy(f.obs), choice, h)
        if style in ("early", "late"):
            raw[:, 0] += torch.from_numpy(
                rng.normal(0, 0.0225 if style == "early" else 0.0036, f.count)
            )
        _, alive = f.step(raw.numpy(), 0.0, ~live)
        live &= (alive > 0) & (f.states[:, 40] == 0)
        if (j + 1) % 10 == 0:
            result.append((f.states[:, :2].copy(), f.states[:, 2].copy(), (mask & live).copy()))
    return mask, result


def main():
    low_priority()
    torch.set_num_threads(1)
    base = Decision("ppo07").base
    with Load("exploration", NEXT), (NEXT / "exploration.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["mode", "seconds", "starts", "valid", "matched", "median_lateral_change_m", "p90_m"]
        )
        _, baseline = replay(base, "neutral")
        for arm in ("early", "late", "held", "sustained"):
            mask, pair = replay(base, arm)
            for i, ((p, a, valid), (q, _, legal)) in enumerate(zip(baseline, pair)):
                delta = q - p
                changes = abs(delta[:, 1] * np.cos(a) - delta[:, 0] * np.sin(a))[legal & valid]
                writer.writerow(
                    [
                        arm,
                        round(0.4 * (i + 1), 1),
                        mask.sum(),
                        legal.sum(),
                        len(changes),
                        *np.round(np.percentile(changes, [50, 90]), 3),
                    ]
                )


if __name__ == "__main__":
    main()
