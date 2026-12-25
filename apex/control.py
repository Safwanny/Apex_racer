"""Shared map features. The direct driver never builds a planned trajectory."""

import math
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from .car import STEER
from .onboard import survey
from .planning import geometry, project, steer_mpc
from .track import track

N_OBS = 64
PREVIEW = np.array(
    [
        0.0,
        3.0,
        6.0,
        9.0,
        12.0,
        16.0,
        20.0,
        25.0,
        30.0,
        36.0,
        43.0,
        50.0,
        60.0,
        70.0,
        80.0,
        90.0,
        105.0,
        120.0,
        140.0,
        160.0,
        185.0,
        210.0,
        240.0,
        275.0,
        310.0,
        350.0,
    ]
)


@lru_cache(maxsize=24)
def corridor(name, error=0.05):
    a = survey(name, error)
    t, n, ds, k = geometry(a.xy)
    widths = np.linalg.norm(a.edges - a.xy[:, None, :], axis=2)
    return np.ascontiguousarray(
        np.c_[a.xy, t, ds, gaussian_filter1d(k, 1.35, mode="wrap"), widths, track(name).grade]
    )


@njit(cache=True)
def observe(out, pose, u, v, yaw, steer, pedal, ax, ay, slip, road, index, memory):
    """Body-frame motion and road geometry only. Same feature units in both backends."""
    i, s, e = project(pose, road[:, :2], road[:, 2:4], index)
    h = pose[2] - math.atan2(road[i, 3], road[i, 2]) - s * road[i, 5]
    h = math.atan2(math.sin(h), math.cos(h))
    beta = math.atan2(v, max(abs(u), 3.0))
    # Speed-normalized lateral displacement, heading, sideslip and measured yaw.
    speed = max(12.0, u)
    out[0] = e * (0.16 + 50.0 / (speed * speed))
    out[1] = h * (2.0 + 36.0 / speed)
    out[2] = beta * (2.0 + 36.0 / speed)
    out[3] = yaw
    out[4] = steer / STEER
    out[5] = ay * 0.08
    out[6] = e / 6.0
    out[7] = h * 5.0
    demand = -1.0
    near = 0
    j = i
    d = -s
    for b in range(len(PREVIEW)):
        distance = PREVIEW[b]
        while d + road[j, 4] < distance:
            d += road[j, 4]
            j = (j + 1) % len(road)
        r = (distance - d) / road[j, 4]
        k = (1 - r) * road[j, 5] + r * road[(j + 1) % len(road), 5]
        out[8 + b] = k * 22.0
        if b < 4:
            out[8 + b] *= 1.0 + u * u / 1850.0
        # Centripetal demand expressed in acceleration units. No target speeds.
        acc = u * u * abs(k) / (1.0 + 2.0 * distance * abs(k))
        if acc > demand:
            demand = acc
            out[53] = memory[j] - 1.0
            out[54] = distance / 180.0
        if b in (3, 7, 10, 14, 18, 21):
            out[55 + near] = acc * 0.1
            near += 1
    out[34] = u / 40.0
    out[35] = u * u / 1800.0
    out[36] = demand / 10.0
    out[37] = abs(road[i, 5]) * u * u * 0.1
    out[38] = abs(yaw)
    out[39] = abs(beta) * 5.0
    out[40] = abs(h) * 4.0
    out[41] = abs(e) / 6.0
    out[42] = pedal
    out[43] = ax / 12.0
    out[44] = abs(ay) / 12.0
    out[45] = min(slip)
    out[46] = max(slip)
    out[47] = (road[i, 6] + e) / 7.0
    out[48] = (road[i, 7] - e) / 7.0
    out[49] = road[i, 8] * 10.0
    out[50] = memory[i] - 1.0
    out[51] = slip[1] - slip[0]
    out[52] = slip[3] - slip[2]
    for n in range(N_OBS):
        out[n] = max(-4.0, min(4.0, out[n]))
    return i


@njit(cache=True)
def reference(base, pose, u, v, yaw, plan, ix, scale, attack=False):
    """One finite-horizon spatial LQR step, followed by longitudinal feedback."""
    i, s, e = project(pose, plan[:, :2], plan[:, 2:4], ix)
    h = pose[2] - math.atan2(plan[i, 3], plan[i, 2]) - s * plan[i, 5]
    h = math.atan2(math.sin(h), math.cos(h))
    speed = max(u, 0.0)
    if attack:
        # Preview in metres along the plan. Interpolate through gate changes
        # rather than stepping the target yaw rate at each 3 m boundary.
        rem = s + 0.33 * speed
        j = i
        while rem > plan[j, 4]:
            rem -= plan[j, 4]
            j = (j + 1) % len(plan)
        k = plan[j, 5] + (plan[(j + 1) % len(plan), 5] - plan[j, 5]) * max(0.0, rem) / plan[j, 4]
    else:
        j = (i + max(1, int(0.12 * speed / plan[i, 4] + 0.5))) % len(plan)
        k = plan[j, 5]
    beta = math.atan2(v, max(7.0, speed))
    target = steer_mpc(e, h + (0.38 if attack else 0.56) * beta, k, plan[:, 4], i, speed)
    steer = (2.8 + 0.0018 * speed**2) * target - (0.135 if attack else 0.058) * (yaw - speed * k)
    frac = min(1.0, abs(s) / plan[i, 4])
    goal = plan[i, 6] + frac * (plan[(i + (1 if s > 0 else -1)) % len(plan), 6] - plan[i, 6])
    accel = plan[i, 7] * scale + 2.35 * (goal * math.sqrt(scale) - speed)
    power = accel + 0.0007 * speed * speed + 0.14 + 9.81 * plan[i, 8]
    pedal = power / (min(9.28, 353 / max(speed, 1.0)) if power > 0 else 19.0)
    if attack:
        # Keep recovery authority even when large velocity error saturates the pedal.
        pedal = max(-1.0, min(1.0, pedal))
        if pedal < 0 and speed > 12:
            # Release braking as rear slip grows to leave lateral grip for turn-in.
            pedal *= 1.0 - min(0.55, max(0.0, (abs(beta) - 0.052) * 7.0))
        if pedal > 0 and speed > 5:
            pedal *= 1.0 - min(0.75, max(0.0, (abs(beta) - 0.048) * 8.0))
    # When rotation outpaces the intended turn, unwind the wheel and ease power.
    if abs(beta) > 0.105 and speed > 6:
        strength = min(1.0, (abs(beta) - 0.105) * 6.0)
        steer = steer * (1.0 - strength) + strength * (beta - 0.09 * yaw)
        pedal *= 1.0 - strength
    base[0] = max(-1.0, min(1.0, steer / STEER))
    base[1] = max(-1.0, min(1.0, pedal))
    base[2] = e / 3.0
    return i


@njit(cache=True)
def slip_feedback(pedal, previous, speed, braking_slip, drive_slip):
    """MPC-07 pedal request from wheel encoders and estimated body motion at 25 Hz."""
    if speed <= 4.0:
        return pedal
    # Limit pressure build-up relative to the last applied command once a
    # wheel nears the peak. Always allow the planner to lift immediately.
    if pedal < -0.10 and braking_slip > 0.095:
        change = max(-0.25, 1.05 * (0.142 - braking_slip))
        return max(pedal, -max(0.08, -previous + change))
    if pedal > 0.15 and drive_slip > 0.115:
        change = max(-0.22, 0.83 * (0.15 - drive_slip))
        return min(pedal, max(0.10, previous + change))
    return pedal


@njit(cache=True)
def controls(raw, base, hybrid):
    if hybrid:
        return (
            max(-1.0, min(1.0, base[0] + 0.095 * raw[0])),
            max(-1.0, min(1.0, base[1] + 0.38 * raw[1])),
        )
    return max(-1.0, min(1.0, raw[0])), max(-1.0, min(1.0, raw[1]))


@njit(cache=True)
def grip_estimate(prev, u, ax, ay, slip, pedal, gain=0.08):
    """Infer available longitudinal grip only during unambiguous two-wheel spin.

    Use a nominal mass, rolling drag, front wheel inertia, rear load transfer
    and the sliding branch of the tyre curve. Hold the estimate between probes.
    """
    if (
        4.0 < u < 36.0
        and abs(ay) < 1.2
        and pedal > 0.85
        and min(slip[2], slip[3]) > 0.86
        and 3.0 < ax < 8.0
    ):
        force = 1.0315 * ax + 0.14 + 0.000689 * u * u
        load = 0.55 * (9.81 + 0.85 * u * u / 900.0) + 0.34 * ax / 2.8
        measured = force / (load * 1.65 * 0.75)
        return (1.0 - gain) * prev + gain * max(0.70, min(1.0, measured))
    return prev


@njit(cache=True)
def demand_features(a, grip, use_pace=True):
    # Normalize corner demand by the available friction and previous lap data.
    # No target speed, steering or pedal correction is added to direct PPO.
    weight = 0.4 if use_pace else 0.0
    a[36] = min(4.0, a[36] / (grip * (1.0 + weight * a[53])))
    a[37] = min(4.0, a[37] / (grip * (1.0 + weight * a[50])))
