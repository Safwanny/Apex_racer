"""Fast fixed-step planar training backend. Uses the same tyres, rules and track as MuJoCo.
Observation errors approximate onboard estimation. Actual tests use the instrument stack.
"""

import math

import numpy as np
from numba import njit
from numba.typed import List

from .car import CONTROL, DT, GRIP, RADIUS, STEER, forces
from .control import N_OBS, controls, corridor, demand_features, grip_estimate, observe, reference
from .rules import outside, points
from .track import TRAIN, contact, locate, track


@njit(cache=True)
def advance(state, steer, pedal, mu, mass, g, gate, walls):
    """Semi-implicit Euler for the diagonal three-DOF chassis, in SI units."""
    q = state[:3]
    vel = state[3:6]
    wheel = state[6:10]
    slip = state[10:14]
    acc = state[14:16]
    applied = state[16:19]
    use = state[19:23]
    br = state[23:27]
    state[28] = pedal
    cut = False
    for _ in range(8):
        state[27] += min(0.008, max(-0.008, steer * STEER - state[27]))
        forces(q, vel, applied, wheel, slip, acc, state[27], pedal, mass, mu, 0.60, False, use, br)
        for k in range(3):
            a = applied[k] / mass
            if k < 2:
                a -= 9.81 * g[gate, 10] * g[gate, 2 + k]
            else:
                a /= 1.72
            vel[k] += DT * a
            q[k] += DT * vel[k]
        if outside(g, gate, q):
            cut = True
        if contact(q, *walls):
            return True, cut
    return False, cut


@njit(cache=True)
def fill(state, g, road, plan, obs, noise, hybrid, mem, race=False):
    # Approximate localization and encoder error. True pose and grip are never
    # a policy input. Full delayed GNSS / IMU / lidar fusion runs at evaluation.
    est = state[:3].copy()
    est[0] += 0.019 * noise[0]
    est[1] += 0.019 * noise[1]
    est[2] += 0.002 * noise[2]
    c, s = math.cos(est[2]), math.sin(est[2])
    u = state[3] * c + state[4] * s + 0.045 * noise[3]
    v = state[4] * c - state[3] * s + 0.045 * noise[4]
    yaw = state[5] + 0.003 * noise[5]
    slip = state[10:14].copy()
    for i in range(4):
        slip[i] += 0.003 * noise[6 + i]
    index = observe(
        obs,
        est,
        u,
        v,
        yaw,
        state[27],
        state[28],
        state[14],
        state[15],
        slip,
        road,
        int(state[35]),
        mem,
    )
    state[35] = index
    state[47] = grip_estimate(state[47], u, state[14], state[15], slip, state[28])
    demand_features(obs, state[47], not race)
    if hybrid:
        state[36] = reference(
            obs[61:], est, u, v, yaw, plan, int(state[36]), mem[index] * min(state[45], state[47])
        )
    else:
        obs[61:] = 0.0


@njit(cache=True)
def step_batch(
    states,
    geometries,
    roads,
    plans,
    grids,
    obs,
    noise,
    raw,
    rewards,
    alive,
    stats,
    hybrid,
    stage,
    mem,
    paused,
    race,
    events,
):
    for b in range(len(states)):
        if paused[b]:
            continue
        st = states[b]
        z = noise[b]
        restart = st[39] == 0
        if not restart:
            n = int(st[29])
            gate = int(st[30])
            g = geometries[n]
            road = roads[n]
            length = g[-1, 4] + g[-1, 5]
            steer, pedal = controls(raw[b], obs[b, 61:], hybrid)
            friction = st[31] * (st[42] if 0.42 < g[gate, 4] / length < 0.57 else 1.0)
            if hybrid:
                bad = obs[b, 39] > 0.55 or max(-obs[b, 45], obs[b, 46]) > 0.25
                st[46] = min(6.0, max(0.0, st[46] + (2.0 if bad else -1.0)))
                st[45] = min(1.0, max(0.70, st[45] + (-0.016 if st[46] >= 3 else 0.00065)))
            hit, off = advance(
                st, steer, pedal, GRIP * friction, st[32], g, gate, grids[int(g[gate, 11])]
            )
            i, position, _ = locate(g, st[:3], gate)
            delta = (position - st[33] + length * 0.5) % length - length * 0.5
            st[33] = position
            st[30] = i
            st[34] += delta
            st[38] += CONTROL
            st[39] += 1
            if st[34] > st[37] + 0.5:
                st[37] = st[34]
                st[38] = 0.0
            stuck = st[38] > 4.0
            first = off and st[40] == 0
            if off:
                st[40] = 1.0
            gain = 0.0
            if not st[40]:
                gain = max(0.0, min(st[34], length) - st[41])
                st[41] += gain
            else:
                st[43] += CONTROL
            complete = st[34] >= length
            success = complete and not st[40] and not hit
            rewards[b] = points(gain, CONTROL, first, hit, success, stuck)
            if first:
                stats[1] += 1
            # Invalid laps continue to train a safe re-entry, with no more
            # progress paid for the skipped section. Timed attempts stay void.
            recovered = st[40] and not off and not hit and st[43] > 0.2
            if recovered:
                stats[3] += 1
            if hit:
                stats[0] += 1
            if race:
                # Match the live section feedback timing. No changes inside a lap.
                section = int(st[35]) // 30
                if obs[b, 34] > 0.2 and (max(-obs[b, 45], obs[b, 46]) > 0.22 or obs[b, 39] > 0.525):
                    events[b, section] += 1.0
                if 7.0 * min(obs[b, 47], obs[b, 48]) < 1.05:
                    events[b, section] += 0.3
            elif (max(-obs[b, 45], obs[b, 46]) > 0.22 or obs[b, 39] > 0.525) and obs[b, 34] > 0.2:
                for a in range(-9, 6):
                    k = (int(st[35]) + a) % len(road)
                    mem[b, k] = max(0.72, mem[b, k] - 0.008)
            if success:
                for a in range(len(road)):
                    risk = events[b, a // 30] if race else 0.0
                    update = 0.026 if risk < 2 else -min(0.08, risk * 0.004)
                    mem[b, a] = min(1.14, max(0.72, mem[b, a] + update))
                events[b, :] = 0.0
                stats[2] += 1
                st[44] += 1
                st[34] -= length
                st[37] = st[41] = 0.0
            restart = (
                hit
                or stuck
                or recovered
                or st[43] > 4.0
                or (complete and not success)
                or st[44] >= 3.0
            )
            alive[b] = 0.0 if restart else 1.0
            if not restart:
                fill(st, g, road, plans[n], obs[b], z, hybrid, mem[b], race)
        if restart:
            st[:] = 0.0
            mem[b, :] = 1.0
            events[b, :] = 0.0
            n = int(z[10] * len(roads))
            g = geometries[n]
            i = int(z[11] * len(g))
            # Extra all-GP starts before bends. Keep uniform starts for straights.
            if race:
                # The start gate must not share a random draw with the curriculum.
                # Otherwise the first 30% of each lap loses uniform coverage.
                i = int(z[22] * len(g))
            if len(roads) == 8 and z[11] < 0.3:
                if not race:
                    i = int(z[11] / 0.3 * len(g))
                j = i
                for ahead in range(1, 90):
                    candidate = (i + ahead) % len(g)
                    if abs(roads[n][candidate, 5]) > abs(roads[n][j, 5]):
                        j = candidate
                i = (j - 25) % len(g)
            disturbed = z[12] < 0.2 * stage
            offset = (z[13] - 0.5) * (3.6 if not disturbed else 6.0)
            if race and not disturbed and z[23] < 0.5:
                # Try both sides, irrespective of bend direction. No privileged apex targets.
                side = 1 if z[13] > 0.5 else -1
                width = roads[n][i, 7 if side > 0 else 6]
                offset = side * (width - 1.15) * (0.60 + 0.39 * z[24])
            heading = math.atan2(g[i, 3], g[i, 2])
            speed = 3.0 + z[14] * (25.0 + stage * 10.0)
            if z[15] < 0.08:
                speed = 0.0
            yaw = (z[16] - 0.5) * (0.16 if not disturbed else 0.52)
            st[0] = g[i, 0] - g[i, 3] * offset
            st[1] = g[i, 1] + g[i, 2] * offset
            st[2] = heading + yaw
            st[3] = math.cos(heading + 0.45 * yaw) * speed
            st[4] = math.sin(heading + 0.45 * yaw) * speed
            st[5] = (z[17] - 0.5) * (2.0 if disturbed else 0.10)
            st[6:10] = speed / RADIUS
            if disturbed:
                st[8:10] *= 0.66 + z[18] * 0.84
                stats[4] += 1
            st[29] = n
            st[30] = i
            st[31] = 1.0 + stage * (0.26 * z[19] - 0.20)
            st[32] = 900.0 + stage * (z[20] - 0.45) * 120.0
            st[33] = g[i, 4]
            st[35] = st[36] = i
            st[45] = st[47] = 1.0
            st[39] = 1.0
            st[42] = 1.0 - stage * 0.14 * z[21]
            if race and z[25] < 0.7:
                st[31], st[32], st[42] = 1.0, 900.0, 1.0
            fill(st, g, roads[n], plans[n], obs[b], z, hybrid, mem[b], race)


class Fleet:
    def __init__(self, count, seed, hybrid=False, names=TRAIN, race=False):
        self.race = race
        self.running = np.zeros(count, bool)
        self.rng = np.random.default_rng(seed)
        self.count = count
        self.hybrid = hybrid
        self.geometry = List()
        self.roads = List()
        self.plans = List()
        self.grids = List()
        for name in names:
            t = track(name)
            grid_ids = np.full(len(t.g), len(self.grids))
            self.grids.append(t.walls)
            if t.decks:
                for i in t.decks:
                    grid_ids[np.abs(np.arange(len(t.g)) - i) < 88] = len(self.grids)
                    self.grids.append(t.layers.at(i))
            self.geometry.append(np.ascontiguousarray(np.c_[t.g, t.grade, grid_ids]))
            self.roads.append(corridor(name))
            if hybrid:
                from .planning import trajectory

                self.plans.append(trajectory(name))
            else:
                self.plans.append(np.zeros((1, 9)))
        self.mem = np.ones((count, max(map(len, self.geometry))))
        self.events = np.zeros((count, math.ceil(self.mem.shape[1] / 30)))
        self.states = np.zeros((count, 48))
        self.obs = np.zeros((count, N_OBS), np.float32)
        self.stats = np.zeros(5)
        self.reward = np.zeros(count, np.float32)
        self.alive = np.ones(count, np.float32)
        self.step(np.zeros((count, 2), np.float32), 0.0)

    def step(self, raw, stage, paused=None):
        noise = self.rng.random((self.count, 26 if self.race else 22))
        noise[:, :10] = self.rng.normal(size=(self.count, 10))
        step_batch(
            self.states,
            self.geometry,
            self.roads,
            self.plans,
            self.grids,
            self.obs,
            noise,
            raw,
            self.reward,
            self.alive,
            self.stats,
            self.hybrid,
            stage,
            self.mem,
            self.running if paused is None else paused,
            self.race,
            self.events,
        )
        return self.reward, self.alive
