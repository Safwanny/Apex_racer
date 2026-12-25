"""Planning in a local metric frame. No MuJoCo or truth pose enters this module."""

import math
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from .onboard import survey
from .track import track


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def geometry(xy):
    f = np.roll(xy, -1, axis=0) - xy
    ds = np.linalg.norm(f, axis=1)
    u = unit(f)
    t = unit(u + np.roll(u, 1, axis=0))
    n = np.c_[-t[:, 1], t[:, 0]]
    k = np.sum((u - np.roll(u, 1, axis=0)) * n, axis=1) / ((ds + np.roll(ds, 1)) * 0.5)
    return t, n, ds, k


@njit(cache=True)
def project(x, xy, t, prev):
    best = 1.0e20
    idx = 0
    size = len(xy)
    for i in range(-10 if prev >= 0 else 0, 11 if prev >= 0 else size):
        j = (prev + i) % size
        d = (x[0] - xy[j, 0]) ** 2 + (x[1] - xy[j, 1]) ** 2
        if d < best:
            best, idx = d, j
    u, v = x[0] - xy[idx, 0], x[1] - xy[idx, 1]
    return idx, u * t[idx, 0] + v * t[idx, 1], v * t[idx, 0] - u * t[idx, 1]


@lru_cache(maxsize=32)
def line(name, error=0.05, margin=1.05):
    """Minimize a quadratic approximation to bending and length within the survey."""
    atlas = survey(name, error)
    p = atlas.xy
    t, n, ds, _ = geometry(p)
    # The normal-offset variable is bounded by the body envelope and margin.
    room = room_for(atlas, margin)
    size = len(p)
    eye = sparse.eye(size, format="csc")
    d = sparse.coo_matrix(
        (1 / ds, (np.arange(size), (np.arange(size) + 1) % size)), shape=eye.shape
    ).tocsc() - sparse.diags(1 / ds)
    b = d.T @ d
    Q = b.T @ b + 0.00015 * b
    H = eye * 1e-6
    f = np.zeros(size)
    for a in range(2):
        N = sparse.diags(n[:, a])
        H = H + N @ Q @ N
        f -= n[:, a] * (Q @ p[:, a])
    # Split the bounded offset from the smooth trajectory (ADMM).
    rho = 0.000035
    solve = sparse.linalg.factorized((H + rho * eye).tocsc())
    z = np.zeros(size)
    dual = z.copy()
    for _ in range(85):
        x = solve(f + rho * (z - dual))
        z = np.clip(x + dual, -room[:, 0], room[:, 1])
        dual += x - z
    z = gaussian_filter1d(z, 1.0, mode="wrap")
    return p + z[:, None] * n


@njit(cache=True)
def steer_mpc(e, heading, curve, ds, i, speed):
    # Finite-horizon linearized spatial bicycle. Solve via backward Riccati
    # recursion for a sequence of curvature corrections, apply only the first.
    preview = max(6.0, speed * 0.42)
    a, b, d = 3.0, 0.0, preview**2
    for j in range(17, -1, -1):
        segment = ds[(i + j) % len(ds)]
        u, v = 0.5 * segment * segment, segment
        bu = a * u + b * v
        bv = b * u + d * v + segment * bu
        inv = 1.0 / (preview**4 + u * bu + v * (b * u + d * v))
        gain_e, gain_h = bu * inv, bv * inv
        a, b, d = (
            a + 1 - bu * gain_e,
            b + segment * a - bu * gain_h,
            d + 2 * segment * b + segment * segment * a + 0.35 * preview**2 - bv * gain_h,
        )
    return curve - gain_e * e - gain_h * heading


class Stability:
    """Slip feedback at 100 Hz. No friction or physics-engine slip input."""

    def __init__(self):
        self.pull = self.brake = 1.0
        self.interventions = 0

    def apply(self, nav, action):
        u, _ = nav.motion()
        slip = nav.slip()
        wheelspin = max(slip[2], slip[3])
        lock = -min(slip)
        self.pull = max(
            0.04, min(1.0, self.pull + max(-0.22, min(0.025, (0.119 - wheelspin) * 0.72)))
        )
        self.brake = (
            max(0.05, min(1.0, self.brake + max(-0.32, min(0.035, (0.127 - lock) * 0.92))))
            if u > 3
            else 1.0
        )
        pedal = max(-self.brake, min(self.pull, action[1]))
        self.interventions += int(abs(pedal - action[1]) > 0.001)
        return action[0], pedal


def room_for(atlas, margin):
    # Half body width, map uncertainty and a swept-body allowance in tight bends.
    k = geometry(atlas.xy)[3]
    clearance = margin + min(0.48, 2 * atlas.error) + np.minimum(0.45, 8.0 * np.abs(k))
    return np.maximum(
        0.1, np.linalg.norm(atlas.edges - atlas.xy[:, None, :], axis=2) - clearance[:, None]
    )


@njit(cache=True)
def envelope(ds, k, grade, attack=False, lateral_extra=0.0, brake_extra=0.0):
    """Cyclic backward braking and forward traction passes in squared-speed space."""
    n = len(ds)
    # Conservative fraction of measured peak lateral grip with quadratic downforce.
    lateral_limit = (11.42 if attack else 11.15) + lateral_extra
    v2 = lateral_limit / np.maximum(np.abs(k) - 0.00076, 0.0001)
    for j in range(2 * n - 1, -1, -1):
        a, b = j % n, (j + 1) % n
        lateral = abs(k[b]) * v2[b] / (lateral_limit + 0.00076 * v2[b])
        reserve = math.sqrt(max(0.035, 1.0 - lateral**2))
        braking = (
            (11.65 if attack else 11.7)
            + (0.0009 if attack else 0.00112) * min(5500.0, v2[b])
            + brake_extra
        ) * reserve + 9.81 * grade[b]
        v2[a] = min(v2[a], v2[b] + 2 * ds[a] * max(0.1, braking))
    for j in range(2 * n):
        a, b = j % n, (j + 1) % n
        lateral = abs(k[a]) * v2[a] / (lateral_limit + 0.00076 * v2[a])
        available = min(9.75, 380.0 / max(1.0, math.sqrt(v2[a]))) * math.sqrt(
            max(0.055, 1.0 - lateral * lateral)
        )
        acc = available - 0.000689 * v2[a] - 0.14 - 9.81 * grade[a]
        v2[b] = min(v2[b], max(1.0, v2[a] + 2 * ds[a] * acc))
    return np.sqrt(v2)


def solve(xy, grade, attack=False):
    t, _, ds, k = geometry(xy)
    k = gaussian_filter1d(k, 1.15, mode="wrap")
    v = envelope(ds, k, grade, attack)
    feed = (np.roll(v, -1) ** 2 - v**2) / (2 * ds)
    return np.ascontiguousarray(np.c_[xy, t, ds, k, v, feed, grade])


@lru_cache(maxsize=24)
def trajectory(name, error=0.05, attack=False, extra_clearance=0.0):
    """Improve predicted lap time by local variations around the smooth bounded path."""
    a = survey(name, error)
    grade = track(name).grade
    normal = geometry(a.xy)[1]
    margin = (1.07 if attack else 1.05) + extra_clearance
    limits = room_for(a, margin)
    z = np.clip(
        np.sum((line(name, error, margin) - a.xy) * normal, axis=1), -limits[:, 0], limits[:, 1]
    )
    path = solve(a.xy + normal * z[:, None], grade, attack)
    best = np.sum(path[:, 4] / path[:, 6])
    # Vary whole corner complexes first, then refine turn-in and exit separately.
    passes = (
        ((54, 0.85), (30, 0.52), (20, 0.26), (14, 0.12)) if attack else ((24, 0.38), (24, 0.16))
    )
    for radius, step in passes:
        for centre in range(0, len(z), radius // 2 if attack else radius):
            ix = np.arange(-radius, radius + 1)
            bump = 0.5 + 0.5 * np.cos(ix * np.pi / radius)
            ix = (ix + centre) % len(z)
            for sign in (-1, 1):
                candidate = z.copy()
                candidate[ix] += sign * step * bump
                if attack:
                    candidate[ix] = np.clip(candidate[ix], -limits[ix, 0], limits[ix, 1])
                if np.any(candidate[ix] < -limits[ix, 0]) or np.any(candidate[ix] > limits[ix, 1]):
                    continue
                new = solve(a.xy + normal * candidate[:, None], grade, attack)
                score = np.sum(new[:, 4] / new[:, 6])
                if score < best:
                    z, best, path = candidate, score, new
    return path


@lru_cache(maxsize=24)
def race_plan(name, error=0.05, lateral_extra=0.65, brake_extra=0.32):
    """MPC-08. Keep the bounded line, re-solve the speed profile and soften force transitions."""
    plan = trajectory(name, error, True, 0.30).copy()
    reserve = max(0.0, 1.0 - 6 * error)
    speed = envelope(
        plan[:, 4], plan[:, 5], plan[:, 8], True, lateral_extra * reserve, brake_extra * reserve
    )
    plan[:, 6] = gaussian_filter1d(speed, 1.0, mode="wrap")
    plan[:, 7] = (np.roll(plan[:, 6], -1) ** 2 - plan[:, 6] ** 2) / (2 * plan[:, 4])
    return plan


def speed_residual(name, params, relief=0., error=0., threshold=0.023):
    """Learned speed offsets on a fixed line, with optional tight chicane relief."""
    from scipy.ndimage import maximum_filter1d

    p = race_plan(name, error).copy()
    speed = p[:, 6].copy()
    delta = np.interp(speed, [20, 35, 50, 65], params[:4])
    delta += params[4] * np.clip(-p[:, 7] / 10, 0, 1)
    if relief:
        # Two opposing bends in a short section. No track ID or position lookup.
        k = geometry(survey(name, error).xy)[3]
        k = gaussian_filter1d(k, 1.35, mode="wrap")
        left = maximum_filter1d(-k, 31, mode="wrap")
        right = maximum_filter1d(k, 31, mode="wrap")
        linked = maximum_filter1d((np.minimum(left, right) > threshold).astype(float), 35, mode="wrap")
        delta *= 1 - relief * linked
    # With a biased survey, retain the base envelope through fast sweepers.
    if error > 0:
        delta *= 1 - min(1., error / .05) * np.clip((speed - 35.) / 10., 0, 1)
    p[:, 6] += gaussian_filter1d(delta, 4, mode="wrap") * max(0., 1 - 14 * error)
    p[:, 7] = (np.roll(p[:, 6], -1)**2 - p[:, 6]**2) / (2 * p[:, 4])
    return p


@lru_cache(maxsize=32)
def cem_plan(name, error=0.05):
    """CEM-10 uses frozen coefficients and the MPC-08 tracker."""
    import json
    from . import ROOT

    weights = json.loads((ROOT / "models/cem10/weights.json").read_text())
    return speed_residual(name, weights, relief=1., error=error, threshold=.04)
