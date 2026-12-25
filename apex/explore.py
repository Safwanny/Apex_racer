"""Episodic PPO warm start for the direct network's linear readouts.

Each rollout samples one set of readout weights as a Gaussian action. The return
is compared with other samples at the same track and start. There are no labels,
target controls, racing line or hand-initialized feedback gains.
"""

import csv
import math
import time

import numba
import numpy as np
import torch
from numba import njit, prange

from .car import CONTROL, GRIP, RADIUS
from .load import memory_guard
from .neural import save
from .rollout import advance, fill
from .rules import points
from .track import locate


@njit(cache=True, parallel=True)
def evaluate(weights, g, road, walls, starts, noise, steps, returns, counts):
    for b in prange(len(weights)):
        st = np.zeros(48)
        st[47] = 1.0
        i = int(starts[b, 0])
        u = starts[b, 1]
        e = starts[b, 2]
        yaw = starts[b, 3]
        st[0] = g[i, 0] - g[i, 3] * e
        st[1] = g[i, 1] + g[i, 2] * e
        st[2] = math.atan2(g[i, 3], g[i, 2]) + yaw
        st[3] = u * math.cos(st[2])
        st[4] = u * math.sin(st[2])
        st[6:10] = u / RADIUS
        st[35] = i
        length = g[-1, 4] + g[-1, 5]
        pos = g[i, 4]
        obs = np.zeros(64, np.float32)
        memory = np.ones(len(g))
        total = 0.0
        distance = best = 0.0
        stall = 0
        w = weights[b]
        for j in range(steps):
            fill(st, g, road, road, obs, noise[j], False, memory)
            turn = w[0] * obs[0] + w[1] * obs[1] + w[2] * obs[2] + w[3] * obs[3]
            turn += w[4] * (obs[8] + obs[9]) * 0.5 + w[5] * (obs[10] + obs[11]) * 0.5
            pedal = w[6] + w[7] * obs[34] + w[8] * obs[36] + w[9] * obs[37]
            hit, cut = advance(
                st, math.tanh(turn), math.tanh(pedal), GRIP * starts[b, 4], 900.0, g, i, walls
            )
            i, p, _ = locate(g, st[:3], i)
            distance += (p - pos + length * 0.5) % length - length * 0.5
            pos = p
            gain = max(0.0, distance - best)
            best = max(distance, best)
            stall = stall + 1 if gain < 0.005 else 0
            total += points(0.0 if cut else gain, CONTROL, cut, hit, False, stall >= 100)
            if cut or hit or stall >= 100:
                # A failed run cannot save time by ending early.
                total -= CONTROL * (steps - j - 1)
                break
        counts[b] = j + 1
        returns[b] = total


def initialize(model, f, opts):
    numba.set_num_threads(min(opts.threads, numba.config.NUMBA_NUM_THREADS))
    rng = np.random.default_rng(opts.seed + 823)
    mean = torch.nn.Parameter(torch.zeros(10))
    start = time.monotonic()
    count = 0
    size = 128
    spread = torch.tensor([0.15, 0.20, 0.14, 0.12, 0.17, 0.17, 1.3, 0.52, 1.15, 0.55])
    ret = np.zeros(size)
    actual = np.zeros(size)
    with (opts.out / "exploration.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "mean_return", "best_return", "seconds", "clip_fraction"])
        for epoch in range(opts.explore):
            if epoch % 10 == 0:
                memory_guard(1350)
            phase = epoch / max(1, opts.explore - 1)
            n = int(rng.integers(len(f.roads)))
            g = f.geometry[n]
            steps = int(160 + 530 * phase**1.8)
            starts = rng.uniform(size=(8, 5))
            starts[:, 0] *= len(g)
            starts[:, 1] = 5 + starts[:, 1] * (20 + phase * 18)
            starts[:, 2] = (starts[:, 2] - 0.5) * 4
            starts[:, 3] = (starts[:, 3] - 0.5) * 0.16
            starts[:, 4] = 0.96 + 0.06 * starts[:, 4] - phase * 0.09
            starts = np.repeat(starts, size // 8, axis=0)
            noise = rng.normal(size=(steps, 10))
            sigma = spread * (0.065 + 0.935 * (1.0 - phase) ** 1.85)
            prior = mean.detach().clone()
            sample = prior + sigma * torch.randn(size, 10)
            evaluate(sample.numpy(), g, f.roads[n], f.grids[n], starts, noise, steps, ret, actual)
            count += int(actual.sum())
            score = torch.from_numpy(ret).float().view(8, -1)
            advantage = (
                (score - score.mean(1, keepdim=True)) / (score.std(1, keepdim=True) + 0.2)
            ).flatten()
            old = -0.5 * ((sample - prior) / sigma).square().sum(1)
            for _ in range(6):
                logp = -0.5 * ((sample - mean) / sigma).square().sum(1)
                ratio = (logp - old).clamp(-8, 8).exp()
                objective = torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                ).mean()
                grad = torch.autograd.grad(objective, mean)[0]
                with torch.no_grad():
                    mean += 0.22 * sigma * sigma * grad
            with torch.no_grad():
                model.lateral.weight[0, :4] = mean[:4]
                model.lateral.weight[0, 8:10] = mean[4] / 2
                model.lateral.weight[0, 10:12] = mean[5] / 2
                model.longitudinal.bias[0] = mean[6]
                model.longitudinal.weight[0, 0] = mean[7]
                model.longitudinal.weight[0, 2:4] = mean[8:]
            writer.writerow(
                [
                    count,
                    round(float(ret.mean()), 4),
                    round(float(ret.max()), 4),
                    round(time.monotonic() - start, 1),
                    round(float(((ratio - 1).abs() > 0.2).float().mean()), 4),
                ]
            )
            if epoch % 20 == 0 or epoch + 1 == opts.explore:
                stream.flush()
                print(
                    "Parameter PPO",
                    epoch,
                    count,
                    round(float(ret.mean()), 3),
                    mean.detach().numpy().round(3),
                    flush=True,
                )
                save(model, opts.out / "warm.pt", count)
    return count
