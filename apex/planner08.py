"""Generation 08. One local map encoder and trajectory tracker for both simulators."""

import math
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .car import RADIUS, STEER
from .control import corridor, grip_estimate, reference, slip_feedback
from .planning import project, race_plan, trajectory

HOLD = 5
DIST = np.r_[0:101:5, 115:401:15, 440:801:40]
MODES = ("geometry", "physics", "mpc")
LAT = np.array([-6, -3, 0, 2, 4, 6, 8, 10, 12, 16, 21, 28, 37, 48, 62, 80])
VEL = np.array([-1, 0, 1, 2, 3, 4, 6, 10, 16, 28, 48, 80])
NL, NA = len(LAT), len(LAT) + len(VEL)
NC = 10
BODY = 18
NX = BODY + NC * len(DIST)
ORIGIN = 10
X = np.arange(-ORIGIN, 81)


def basis(knots):
    return CubicSpline(knots, np.eye(len(knots)), bc_type="natural")(
        np.clip(X, knots[0], knots[-1])
    )


BP, BV = basis(LAT), basis(VEL)
FILTER = gaussian_filter1d(np.eye(11), 1.15)[5]


@njit(cache=True)
def preview(road, profile, horizon, mode):
    """Sample by arclength. Frenet frame is attached to the nearest centre gate."""
    out = np.zeros((len(road), NX), np.float32)
    for i, r in enumerate(road):
        j = i
        d = 0.0
        found = False
        for n, m in enumerate(DIST):
            if m > horizon:
                break
            while d + road[j, 4] < m:
                d += road[j, 4]
                j = (j + 1) % len(road)
            b = (j + 1) % len(road)
            frac = (m - d) / road[j, 4]
            v = road[j] + frac * (road[b] - road[j])
            dx, dy = v[0] - r[0], v[1] - r[1]
            k = v[5]
            speed = min(90.0, math.sqrt(11.42 / max(0.0001, abs(k) - 0.00076))) if mode else 0.0
            if mode == 2:
                speed = profile[j] + frac * (profile[b] - profile[j])
            if abs(k) > 0.006 and not found:
                out[i, 16] = m / 800
                out[i, 17] = speed / 80
                found = True
            a = BODY + n * NC
            out[i, a] = (dx * r[2] + dy * r[3]) / (25 + m)
            out[i, a + 1] = (dy * r[2] - dx * r[3]) / (25 + m)
            out[i, a + 2] = v[2] * r[2] + v[3] * r[3]
            out[i, a + 3] = v[3] * r[2] - v[2] * r[3]
            out[i, a + 4] = k * 24
            out[i, a + 5] = v[6] / 7
            out[i, a + 6] = v[7] / 7
            out[i, a + 7] = speed / 80
            out[i, a + 8] = v[8] * 10
            out[i, a + 9] = 1.0
    return out


@lru_cache(maxsize=24)
def maps(name, horizon=800, mode="physics"):
    if horizon not in (150, 350, 800):
        raise ValueError("Invalid horizon")
    road = corridor(name, 0.0)
    speed = trajectory(name, 0.0, True)[:, 6] if mode == "mpc" else np.zeros(1)
    return preview(road, speed, horizon, MODES.index(mode))


@njit(cache=True)
def motion(st):
    c, s = math.cos(st[2]), math.sin(st[2])
    u, v = st[3] * c + st[4] * s, st[4] * c - st[3] * s
    slip = np.empty(4)
    for j in range(4):
        vel = u - st[5] * (0.78 if j % 2 else -0.78)
        if j < 2:
            vel = vel * math.cos(st[27]) + (v + 1.54 * st[5]) * math.sin(st[27])
        slip[j] = (st[6 + j] * RADIUS - vel) / max(4.0, abs(vel))
    return u, v, slip


@njit(cache=True)
def encode(st, road, features, gate):
    i, d, e = project(st, road[:, :2], road[:, 2:4], gate)
    a = st[2] - math.atan2(road[i, 3], road[i, 2])
    u, v, slip = motion(st)
    out = features[i].copy()
    out[0] = e / 6
    out[1] = d / 1.5
    out[2] = math.sin(a) * 5
    out[3] = math.cos(a)
    out[4] = u / 60
    out[5] = v / 5
    out[6] = st[5]
    out[7] = st[27] / STEER
    out[8] = st[28]
    out[9] = st[14] / 12
    out[10] = st[15] / 12
    for j in range(4):
        out[11 + j] = min(3.0, max(-3.0, slip[j] * 5))
    out[15] = math.atan2(v, max(abs(u), 3.0)) * 5
    return i, out


@njit(cache=True)
def teach(road, plan, i, obs, recover=False):
    """Sample the spatial teacher at the student's location, with a smooth rejoin after excursions."""
    out = np.empty(NA, np.float32)
    for a, d in enumerate(LAT):
        j = (i + d) % len(road)
        r = road[j]
        off = (plan[j, 1] - r[1]) * r[2] - (plan[j, 0] - r[0]) * r[3]
        out[a] = off / 7
    error = obs[0] * 6 - out[2] * 7
    excess = max(0.0, abs(error) - 1.5)
    if recover and excess > 0:
        # Only ease the initial correction. The tracker still steers back towards the line.
        for a, d in enumerate(LAT):
            t = max(0.0, min(1.0, d / 20))
            out[a] += math.copysign(min(2.0, excess) * 0.5 / 7, error) * (
                1 - 3 * t * t + 2 * t * t * t
            )
    for a, d in enumerate(VEL):
        speed = plan[(i + d) % len(road), 6]
        if recover:
            speed *= 1 - min(0.15, excess * 0.025) * max(0.0, 1 - d / 30)
        out[NL + a] = (speed - 40.0) / 40.0
    return out


@njit(cache=True)
def decode(road, i, action):
    """Reconstruct a metric path and its feed-forward acceleration. No teacher lookup."""
    p = np.zeros((len(X), 9))
    for a, d in enumerate(X):
        r = road[(i + d) % len(road)]
        offset = speed = 0.0
        for b in range(NL):
            offset += BP[a, b] * action[b]
        for b in range(NA - NL):
            speed += BV[a, b] * action[NL + b]
        offset = max(-r[6] + 0.95, min(r[7] - 0.95, offset * 7))
        p[a, 0], p[a, 1] = r[0] - offset * r[3], r[1] + offset * r[2]
        p[a, 6] = max(3.0, min(95.0, 40 + speed * 40))
        p[a, 8] = r[8]
    k = np.zeros(len(X))
    ox = oy = 0.0
    for a in range(len(X) - 1):
        x, y = p[a + 1, 0] - p[a, 0], p[a + 1, 1] - p[a, 1]
        ds = max(0.01, math.hypot(x, y))
        x, y = x / ds, y / ds
        norm = max(0.01, math.hypot(x + ox, y + oy))
        tx, ty = (x + ox) / norm, (y + oy) / norm
        p[a, 2], p[a, 3], p[a, 4] = tx, ty, ds
        k[a] = 2 * ((y - oy) * tx - (x - ox) * ty) / (ds + p[a - 1, 4])
        p[a, 7] = max(-20.0, min(10.0, (p[a + 1, 6] ** 2 - p[a, 6] ** 2) / (2 * ds)))
        ox, oy = x, y
    for a in range(5, len(k) - 5):
        for b in range(11):
            p[a, 5] += k[a - 5 + b] * FILTER[b]
    return p


@njit(cache=True)
def follow(st, p, aux, continuous=False):
    """MPC-07 tracker and encoder-based slip control at 25 Hz."""
    u, v, slip = motion(st)
    aux[0] = grip_estimate(aux[0], u, st[14] + 9.81 * p[ORIGIN, 8], st[15], slip, st[28], 0.70)
    cmd = np.zeros(3, np.float32)
    reference(cmd, st, u, v, st[5], p, ORIGIN, min(aux[0], aux[1]), True)
    cmd[1] = slip_feedback(float(cmd[1]), st[28], u, -min(slip), max(slip))
    unstable = abs(math.atan2(v, max(abs(u), 3.0))) > 0.11 or max(-min(slip), max(slip)) > 0.25
    aux[2] = min(6, max(0, aux[2] + (2 if unstable else -1)))
    aux[1] = max(
        0.7,
        min(
            1.0,
            aux[1]
            + (-0.016 if aux[2] >= 3 else (0.0025 if continuous and aux[2] == 0 else 0.00065)),
        ),
    )
    return cmd


def nav_state(nav):
    st = np.zeros(29)
    st[:5] = nav.x[:5]
    st[5] = nav.yaw
    st[6:10] = nav.wheels / RADIUS
    st[14:16] = nav.ax, nav.ay
    st[27:29] = nav.steer, nav.pedal
    return st


def master(name, scale=1.0, continuous=False):
    plan = (race_plan(name, 0.0) if continuous else trajectory(name, 0.0, True)).copy()
    # Local safety corrections from the training-only clean MPC audit, in map metres.
    # This profile supplies labels and the reward potential, never the default observation.
    trouble = {"spa": 6169.0}
    if not continuous and name in trouble and scale != 1:
        road = corridor(name, 0.0)
        length = road[:, 4].sum()
        s = np.r_[0, np.cumsum(road[:-1, 4])]
        distance = abs((s - trouble[name] + length / 2) % length - length / 2)
        taper = np.clip((distance - 100.0) / 340.0, 0.0, 1.0)
        scale = 1.0 - (1.0 - scale) * (0.5 + 0.5 * np.cos(np.pi * taper))
    plan[:, 6] *= scale
    plan[:, 7] = (np.roll(plan[:, 6], -1) ** 2 - plan[:, 6] ** 2) / (2 * plan[:, 4])
    return plan


class Controller:
    """One 5 Hz plan per five 25 Hz steering updates, independent memory per car."""

    def __init__(self, name, agent, horizon=800, mode="physics", continuous=False):
        self.continuous = continuous
        self.road = corridor(name, 0.0)
        self.features = maps(name, horizon, mode)
        self.agent = agent
        self.aux = np.array([1.0, 1.0, 0.0])
        self.ticks = 0
        self.hidden = None
        self.plan = None

    def command(self, nav):
        st = nav_state(nav)
        if self.ticks % HOLD == 0:
            i, x = encode(st, self.road, self.features, nav.segment)
            y, self.hidden = self.agent(i, x, self.hidden)
            self.plan = decode(self.road, i, y)
        self.ticks += 1
        return follow(st, self.plan, self.aux, self.continuous)


@njit(cache=True)
def station_shift(i, j, n):
    return (i - j + n // 2) % n - n // 2
