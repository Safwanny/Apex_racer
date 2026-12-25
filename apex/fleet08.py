"""Dry generation 08 simulator. One decision advances at most five control ticks."""

import math

import numpy as np
from numba import njit

from .car import CONTROL, GRIP, RADIUS, STEER
from .circuits import TRAIN08
from .control import corridor
from .planner08 import HOLD, NA, NX, decode, encode, follow, maps, master, station_shift, teach
from .rollout import advance
from .track import locate, track


@njit(cache=True)
def steering_cost(change, last, speed=0.0):
    # Applied front-wheel change per 40 ms, normalised by full steering lock.
    # A steady turn-in is cheaper than an immediate reversal.
    weight = 1.0 + min(2.0, (speed / 45.0) ** 2)
    return weight * (
        0.025 * change**2 + 0.07 * (change - last) ** 2 + 0.08 * max(0.0, -change * last)
    )


@njit(cache=True)
def segment(st, aux, g, road, teacher, features, grids, action, limit, penalty, continuous=False):
    # st[29:] = gate, position, progress, high water, ticks, last gain, invalid, off,
    # plan anchor, peak, previous applied steering increment, stations advanced
    i = int(st[29])
    local = decode(road, int(st[37]), action)
    length = g[-1, 4] + g[-1, 5]
    reward = cost = 0.0
    done = 0
    for tick in range(limit):
        cmd = follow(st, local, aux, continuous)
        old_s, old_p = st[27] / STEER, st[28]
        hit, cut = advance(st, cmd[0], cmd[1], GRIP, 900.0, g, i, grids[int(g[i, 11])])
        j, pos, offset = locate(g, st, i)
        delta = (pos - st[30] + length / 2) % length - length / 2
        st[29], st[30] = j, pos
        st[31] += delta
        st[33] += 1
        if st[31] > st[38] + 0.5:
            st[38], st[34] = st[31], st[33]
        # Progress is a potential in teacher seconds. Debit before rewarding a re-entry.
        gain = max(0.0, min(length, st[31]) - st[32])
        st[32] += gain
        if cut:
            st[35] = 1.0
            excess = max(0.0, offset - road[j, 7], -offset - road[j, 6])
            cost += (1.0 - st[36]) + 0.04 * (1 + min(excess, 10.0))
        elif not st[36]:
            reward += gain * teacher[i, 4] / (teacher[i, 6] * road[i, 4])
        st[36] = 1.0 if cut else 0.0
        reward -= CONTROL + 0.002 * (cmd[1] - old_p) ** 2
        if not continuous:
            reward -= 0.012 * (cmd[0] - old_s) ** 2
        else:
            # Penalise oscillatory control, never slip angle, wheelspin or lock.
            change = st[27] / STEER - old_s
            reward -= steering_cost(change, st[39], math.hypot(st[3], st[4]))
            st[39] = change
        i = j
        if hit or st[33] - st[34] > 100 or st[33] * CONTROL > length / 6:
            done = 2
            reward -= 12.0
            break
        if st[31] >= length:
            done = 3 if st[35] else 1
            reward += -3.0 if st[35] else 6.0
            break
    anchor, x = encode(st, road, features, i)
    st[40] = station_shift(anchor, int(st[37]), len(road))
    st[37] = anchor
    return x, reward - penalty * cost, cost, done, tick + 1


class Course:
    def __init__(self, name, scale, horizon, mode, continuous=False):
        self.t = track(name)
        self.road = corridor(name, 0.0)
        self.features = maps(name, horizon, mode)
        self.teacher = master(name, scale, continuous)
        ids = np.zeros(len(self.road))
        grids = [self.t.walls]
        for j in self.t.decks or ():
            ids[abs(np.arange(len(ids)) - j) < 88] = len(grids)
            grids.append(self.t.layers.at(j))
        # Fixed tuple types avoid recompiling on track switches.
        while len(grids) < 3:
            grids.append(self.t.walls)
        self.args = (
            np.ascontiguousarray(np.c_[self.t.g, self.t.grade, ids]),
            self.road,
            self.teacher,
            self.features,
            tuple(grids),
        )
        self.weights = np.minimum(4, 1 + abs(self.road[:, 5]) * 70)
        self.failures = np.zeros(len(self.road))


class Fleet:
    def __init__(
        self, count, seed, scales, horizon=800, mode="physics", names=TRAIN08, continuous=False
    ):
        if not set(names) <= set(TRAIN08):
            raise ValueError("Held-out circuits cannot be used for training")
        self.rng = np.random.default_rng(seed)
        self.courses = [Course(n, scales[n], horizon, mode, continuous) for n in names]
        self.which = np.zeros(count, int)
        self.state = np.zeros((count, 41))
        self.continuous = continuous
        self.aux = np.zeros((count, 3))
        self.x = np.zeros((count, NX), np.float32)
        self.targets = np.zeros((count, NA), np.float32)
        for b in range(count):
            self.reset(b, b % len(names))

    def reset(self, b, idx=None, standing=False):
        rng = self.rng
        if idx is None:
            idx = rng.integers(len(self.courses))
        self.which[b] = idx
        course = self.courses[idx]
        st = self.state[b]
        st[:] = 0
        self.aux[b] = 1, 1, 0
        if standing or rng.random() < 0.30:
            gate = 0
            st[:2] = course.t.g[0, :2]
            st[2] = math.atan2(course.t.g[0, 3], course.t.g[0, 2])
        else:
            w = course.weights + course.failures
            gate = int((rng.choice(len(w), p=w / w.sum()) - rng.integers(10, 55)) % len(w))
            r = course.teacher[gate]
            d = rng.uniform(-1.3, 1.3)
            st[0], st[1] = r[0] - d * r[3], r[1] + d * r[2]
            st[2] = math.atan2(r[3], r[2]) + rng.uniform(-0.035, 0.035)
            v = r[6] * rng.uniform(0.68, 0.99)
            st[3:5] = v * np.array([math.cos(st[2]), math.sin(st[2])])
            st[6:10] = v / RADIUS
        st[29], st[30] = gate, course.t.g[gate, 4]
        st[37], self.x[b] = encode(st, course.road, course.features, gate)
        self.targets[b] = teach(course.road, course.teacher, int(st[37]), self.x[b], True)

    def step(self, actions, budget, penalty=2.0):
        n = len(self.state)
        reward, cost, done, ticks = np.zeros((4, n), np.float32)
        for b in range(n):
            if budget <= 0:
                break
            c = self.courses[self.which[b]]
            st = self.state[b]
            self.x[b], reward[b], cost[b], done[b], ticks[b] = segment(
                st,
                self.aux[b],
                *c.args,
                actions[b],
                min(HOLD, int(budget)),
                penalty,
                self.continuous,
            )
            budget -= int(ticks[b])
            if cost[b] or done[b] == 2:
                gate = int(st[29])
                # Give earlier corner approaches a chance to change the entry.
                if self.continuous:
                    ids = (gate - np.arange(0, 37, 6)) % len(c.failures)
                    c.failures[ids] = np.minimum(60.0, c.failures[ids] + 4.0)
                else:
                    c.failures[gate] = min(60.0, c.failures[gate] + 8)
            if done[b]:
                c.failures *= 0.995
                self.reset(b)
            else:
                self.targets[b] = teach(c.road, c.teacher, int(st[37]), self.x[b], True)
        return reward, cost, done, ticks
