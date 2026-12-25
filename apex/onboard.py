"""Only Instruments reads simulated body data. Navigation accepts measurements and a survey."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from .car import DT, RADIUS
from .track import BarrierLayers, scan, track

BEAMS = np.deg2rad(np.arange(-180.0, 180.0))
FIX_DELAY = 4  # IMU ticks


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class Survey:
    xy: np.ndarray
    edges: np.ndarray
    lidar_map: BarrierLayers
    ds: float
    length: float
    error: float


@lru_cache(maxsize=24)
def survey(name, error=0.05):
    t = track(name)
    # A biased survey is saved independently from collision and timing data.
    phase = np.arange(len(t.g)) * 2 * np.pi / len(t.g)
    bias = error * np.c_[np.sin(5 * phase + 0.3), np.cos(8 * phase)]
    walls = [p + bias for p in t.barriers]
    xy = t.g[:, :2] + bias
    return Survey(
        xy,
        np.stack([t.left + bias, t.right + bias], axis=1),
        BarrierLayers(walls, t.decks),
        t.length / len(xy),
        t.length,
        error,
    )


@njit(cache=True)
def predict(x, P, ax, ay, gyro):
    c, s = math.cos(x[2]), math.sin(x[2])
    dx, dy = ax * c - ay * s, ax * s + ay * c
    x[0] += DT * x[3] + 0.5 * DT * DT * dx
    x[1] += DT * x[4] + 0.5 * DT * DT * dy
    x[2] += DT * (gyro - x[5])
    x[3] += DT * dx
    x[4] += DT * dy
    # Sparse F P F^T. Integrate heading / acceleration and gyro bias correlations.
    for i in range(6):
        P[0, i] += DT * P[3, i]
        P[1, i] += DT * P[4, i]
        P[3, i] -= dy * DT * P[2, i]
        P[4, i] += dx * DT * P[2, i]
        P[2, i] -= DT * P[5, i]
    for i in range(6):
        P[i, 0] += DT * P[i, 3]
        P[i, 1] += DT * P[i, 4]
        P[i, 3] -= dy * DT * P[i, 2]
        P[i, 4] += dx * DT * P[i, 2]
        P[i, 2] -= DT * P[i, 5]
    for i, q in enumerate((2e-6, 2e-6, 1.6e-7, 1.6e-4, 1.6e-4, 1e-10)):
        P[i, i] += q


@njit(cache=True)
def update(x, P, k, innovation, sigma):
    den = P[k, k] + sigma * sigma
    if innovation * innovation > 36 * den:
        return
    row = P[k].copy()
    for i in range(6):
        gain = P[i, k] / den
        x[i] += gain * innovation
        for j in range(6):
            P[i, j] -= gain * row[j]


@njit(cache=True)
def match(predicted, observed, yaw):
    # Point-to-line scan registration, robust to dropouts and grazing angles.
    H = np.eye(3) * 0.1
    rhs = np.zeros(3)
    count = 0
    for i in range(1, len(observed) - 1):
        a, b = predicted[i - 1], predicted[i + 1]
        r = predicted[i]
        if observed[i] <= 0 or observed[i] >= 149 or abs(observed[i] - r) > 2 or abs(a - b) > 2:
            continue
        theta = yaw + BEAMS[i]
        c, s = math.cos(theta), math.sin(theta)
        tx = b * math.cos(theta + 0.01745329252) - a * math.cos(theta - 0.01745329252)
        ty = b * math.sin(theta + 0.01745329252) - a * math.sin(theta - 0.01745329252)
        size = math.hypot(tx, ty)
        if size < 0.01:
            continue
        nx, ny = -ty / size, tx / size
        residual = (observed[i] - r) * (c * nx + s * ny)
        if abs(residual) > 0.75:
            continue
        h = (nx, ny, r * (c * ny - s * nx))
        for j in range(3):
            rhs[j] -= residual * h[j]
            for k in range(3):
                H[j, k] += h[j] * h[k]
        count += 1
    return H, rhs, count


class Instruments:
    """Generate time-stamped packets. No access to track progress or grip."""

    def __init__(self, world, seed, blackout=None, noise=1.0):
        self.world = world
        self.impulse = 0.0
        self.segment = 0
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.bias = self.rng.normal(size=3) * [0.026, 0.026, 0.0012] * noise
        self.blackout = blackout
        self.tick = 0
        self.pending = None
        self.pool = self.rng.normal(size=(4096, 14)) * noise

    def fix(self, car, n):
        return np.r_[car.q, car.vel[:2]] + n[:5] * [0.025, 0.025, 0.0025, 0.05, 0.05]

    def bootstrap(self, car):
        return self.fix(car, self.pool[0])

    def sample(self, car):
        self.tick += 1
        i = self.tick
        if not i % 4096:
            self.pool = self.rng.normal(size=self.pool.shape) * self.noise
        n = self.pool[i % 4096]
        # Accelerometer at the centre of mass in the body frame.
        c, s = math.cos(car.q[2]), math.sin(car.q[2])
        ax, ay = car.data.qacc[0], car.data.qacc[1]
        imu = (
            ax * c + ay * s + self.bias[0] + n[0] * 0.09,
            ay * c - ax * s + self.impulse / DT + self.bias[1] + n[1] * 0.09,
            car.vel[2] + self.bias[2] + n[2] * 0.003,
        )
        self.impulse = 0.0
        enc = None
        if i % 2 == 0:
            enc = (car.wheel * RADIUS + n[3:7] * 0.026, car.steer + n[7] * 0.00045, car.pedal)
        fix = None
        missing = self.blackout and self.blackout[0] <= i * DT < self.blackout[1]
        if i % 10 == 0 and not missing:
            self.pending = (i, self.fix(car, n[8:]))
        if self.pending and self.pending[0] + FIX_DELAY == i:
            fix = self.pending
            self.pending = None
        lidar = None
        if i % 20 == 0:
            lidar = np.empty(360)
            scan(car.q, *self.world.layers.at(self.segment), lidar, 150.0, BEAMS, 0.0)
            lidar += self.rng.normal(0, 0.035 * self.noise, 360)
            lidar[self.rng.random(360) < 0.015 * self.noise] = 0
        return i, imu, enc, fix, lidar


class Navigation:
    """World-frame x, y, heading, vx, vy and gyroscope bias with delayed GNSS."""

    def __init__(self, atlas, initial):
        self.map = atlas
        self.segment = 0
        self.x = np.r_[initial, 0.0]
        self.P = np.diag(np.square([0.03, 0.03, 0.004, 0.08, 0.08, 0.002]))
        self.history = np.tile(self.x, (FIX_DELAY + 1, 1))
        self.wheels = np.full(4, math.hypot(*initial[3:5]))
        self.steer = self.pedal = self.yaw = self.ax = self.ay = 0.0
        self.last_fix = self.tick = self.matches = 0
        self.rejected = 0
        self.candidate = None
        self.ranges = np.zeros(360)
        self.buffer = np.empty(360)
        self.scan_pose = self.x[:3].copy()

    def ingest(self, i, imu, enc, fix, lidar):
        self.tick = i
        x, P = self.x, self.P
        predict(x, P, *imu)
        self.ax += 0.12 * (imu[0] - self.ax)
        self.ay += 0.12 * (imu[1] - self.ay)
        self.yaw = imu[2] - x[5]
        if enc is not None:
            self.wheels, self.steer, self.pedal = enc
            # Weak rolling-speed constraint only when front wheels agree and coast.
            if self.pedal >= 0 and abs(self.steer) < 0.045 and abs(self.yaw) < 0.18:
                c, s = math.cos(x[2]), math.sin(x[2])
                diff = (self.wheels[0] + self.wheels[1]) * 0.5 - (x[3] * c + x[4] * s)
                if abs(diff) < 0.45:
                    update(x, P, 3, c * diff, 0.45)
                    update(x, P, 4, s * diff, 0.45)
        if fix is not None:
            stamp, data = fix
            old = self.history[stamp % len(self.history)]
            residual = data - old[:5]
            residual[2] = wrap(residual[2])
            sigma = np.array([0.035, 0.035, 0.003, 0.075, 0.075])
            if np.any(residual[:2] ** 2 > 36 * (np.diag(P)[:2] + sigma[:2] ** 2)):
                # One spike should not teleport the car. Repeated, kinematically
                # consistent fixes are evidence that dead reckoning diverged.
                self.rejected += 1
                P[0, 0] += 0.0025
                P[1, 1] += 0.0025
                if self.candidate is not None:
                    dt = (stamp - self.candidate[0]) * DT
                    previous = self.candidate[1]
                    jump = np.linalg.norm(data[:2] - previous[:2] - previous[3:5] * dt)
                    if jump > 0.38 or dt > 0.15:
                        self.rejected = 1
                self.candidate = (stamp, data)
                if self.rejected >= 3:
                    x[:5] += residual
                    P[:5, :] = 0.0
                    P[:, :5] = 0.0
                    for k, sig in enumerate(sigma):
                        P[k, k] = 4 * sig**2
                    self.last_fix = stamp
                    self.rejected = 0
            else:
                self.rejected = 0
                for k, sig in enumerate(sigma):
                    update(x, P, k, residual[k], sig)
                self.last_fix = stamp
        if lidar is not None:
            self.ranges = lidar
            scan(x, *self.map.lidar_map.at(self.segment), self.buffer, 150.0, BEAMS, 0.0)
            A, b, n = match(self.buffer, lidar, x[2])
            if n > 40:
                correction = np.linalg.solve(A, b)
                for k, sig in enumerate((0.12, 0.12, 0.007)):
                    if A[k, k] > 8:
                        update(x, P, k, correction[k], sig)
                self.matches += 1
            self.scan_pose = x[:3].copy()
        self.history[i % len(self.history)] = x

    @property
    def sigma(self):
        return math.sqrt(max(self.P[0, 0], self.P[1, 1]))

    def motion(self):
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        u, v = self.x[3:5]
        return u * c + v * s, v * c - u * s

    def slip(self):
        v, side = self.motion()
        out = []
        for i, speed in enumerate(self.wheels):
            longitudinal = v - self.yaw * (0.78 if i % 2 else -0.78)
            if i < 2:
                longitudinal = longitudinal * math.cos(self.steer) + (
                    side + 1.54 * self.yaw
                ) * math.sin(self.steer)
            out.append((speed - longitudinal) / max(4.0, abs(longitudinal)))
        return np.array(out)
