"""One race-control step contains four feedback cycles and eight MuJoCo ticks."""

import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .car import CONTROL, GRIP, RADIUS, Car
from .control import (
    N_OBS,
    controls,
    corridor,
    demand_features,
    grip_estimate,
    observe,
    reference,
    slip_feedback,
)
from .drivers import GP13, APEX12, checkpoints, BUNDLES, DIRECT, NEURAL_GP, PLANNERS
from .drivers import LABELS as LABELS
from .drivers import OUTPUT as OUTPUT
from .dynamics import metrics
from .onboard import Instruments, Navigation, survey, wrap
from .plan11 import plan as plan11
from .planning import Stability, cem_plan, race_plan, trajectory
from .rules import outside, points
from .track import locate, track

CHANNELS = """time x y heading speed steer pedal progress offset reward score lock spin yaw ax ay
odox odoy odoh distance left ml front mr right wfl wfr wrl wrr slip_fl slip_fr slip_rl slip_rr
use_fl use_fr use_rl use_rr brake_fl brake_fr brake_rl brake_rr position_error heading_error sigma
estimated_speed plan_ms tc limited rollout_ms requested_steer requested_pedal mpc_steer mpc_pedal
policy_steer policy_pedal beta grade invalid edge_m pace trajectory_offset segment estimated_grip""".split()


class Experience:
    """Per-section best times and observed handling. Lap resets keep this session's history."""

    def __init__(self, n, enabled):
        self.pace = np.ones(n)
        self.enabled = enabled
        self.n = n
        self.count = math.ceil(n / 30)
        self.best = np.full(self.count, np.inf)
        self.best_scale = np.ones(self.count)
        self.history = []
        self.clear()

    def clear(self):
        self.seconds = np.zeros(self.count)
        self.events = np.zeros(self.count)
        self.bounds = np.zeros(self.count)
        self.data = np.zeros((self.count, 8))
        self.data[:, 2] = np.inf
        self.data[:, 6] = -1.0

    def sample(self, index, nav, offset, width):
        i = index // 30
        speed, side = nav.motion()
        slip = max(abs(nav.slip()))
        beta = abs(math.atan2(side, max(3.0, abs(speed))))
        d = self.data[i]
        if self.seconds[i] == 0:
            d[0] = speed
        d[1] = speed
        if speed < d[2]:
            d[2:4] = speed, offset
        d[4] = max(d[4], beta)
        d[5] = max(d[5], slip)
        if nav.pedal < -0.1 and d[6] < 0:
            d[6] = index
        clearance = width - 0.93
        d[7] = clearance if self.seconds[i] == 0 else min(d[7], clearance)
        self.seconds[i] += CONTROL
        if speed > 8 and (slip > 0.22 or beta > 0.105):
            self.events[i] += 1.0
        if clearance < 0.12:
            self.bounds[i] += 1.0

    def learn(self, valid):
        self.history.append(
            np.c_[self.seconds, self.events, self.bounds, self.data, self.pace[::30]]
        )
        if self.enabled and valid:
            pace = self.pace[::30].copy()
            for i in range(self.count):
                if not self.seconds[i]:
                    continue
                if self.seconds[i] < self.best[i]:
                    self.best[i] = self.seconds[i]
                    self.best_scale[i] = pace[i]
                elif self.seconds[i] > self.best[i] + 0.08:
                    pace[i] = self.best_scale[i]
                risk = self.events[i] + 0.3 * self.bounds[i]
                pace[i] += 0.026 if risk < 2 else -min(0.08, risk * 0.004)
            self.pace[:] = gaussian_filter1d(
                np.repeat(np.clip(pace, 0.72, 1.14), 30)[: self.n], 9.0, mode="wrap"
            )
        elif self.enabled:
            # A void lap never sets a personal best. Back off locally before
            # the observed excursion and keep clean sections at their last best.
            pace = np.minimum(self.pace[::30], self.best_scale)
            for i in np.flatnonzero(self.bounds + self.events > 2):
                for j in (i - 1, i):
                    pace[j] = max(0.72, pace[j] - 0.045)
            self.pace[:] = gaussian_filter1d(np.repeat(pace, 30)[: self.n], 9.0, mode="wrap")
        self.clear()


def sense(obs, nav, u, v, road, index, pace, grip, kind):
    """Same sensor processing for live driving and a shadow student during collection."""
    slip = nav.slip()
    i = observe(
        obs, nav.x, u, v, nav.yaw, nav.steer, nav.pedal, nav.ax, nav.ay, slip, road, index, pace
    )
    # MPC-07 counters launch wheelspin immediately. There may be only
    # one usable two-wheel sample before traction returns.
    grip = grip_estimate(
        grip,
        u,
        nav.ax + 9.81 * road[i, 8],
        nav.ay,
        slip,
        nav.pedal,
        0.70 if kind in ("mpc07", "mpc08", "cem10", "mpc11", "cem11", "apex12r", *GP13) else 0.08,
    )
    demand_features(obs, grip, kind != "ppo07")
    return i, grip


class Pilot:
    """Control boundary. Only survey information and onboard estimates enter here."""

    def __init__(self, name, kind, atlas, initial, memory, checkpoint=None):
        if kind not in LABELS:
            raise ValueError(f"Choose one of {tuple(LABELS)}")
        self.kind = kind
        self.nav = Navigation(atlas, initial)
        self.road = corridor(name, atlas.error)
        self.experience = Experience(len(self.road), memory and kind != "il07")
        self.assist = Stability()
        self.plan = (
            plan11(name, kind, atlas.error)
            if kind in ("mpc11", "cem11")
            else cem_plan(name, atlas.error)
            if kind == "cem10"
            else race_plan(name, atlas.error)
            if kind == "mpc08"
            else trajectory(name, atlas.error, kind in ("mpc07", "mpc08", "cem10", "mpc11", "cem11", "apex12r", *GP13))
            if kind in (*PLANNERS, "hybrid")
            else None
        )
        self.net = None
        self.planner = None
        self.correction = None
        if kind in GP13:
            import json
            from pathlib import Path
            from .season13 import deploy
            checkpoint = checkpoint or next(iter(checkpoints(kind).values()),None)
            if checkpoint is None:
                raise ValueError(f"No qualified GP13 checkpoint for {kind}")
            record = json.loads(Path(checkpoint).read_text())
            if "g13"+record["role"] != kind:
                raise ValueError("Wrong GP13 checkpoint")
            self.plan = deploy(name,record)
            if "actor" in record:
                from .learn13 import Correction
                self.correction = Correction(name, record)
        elif kind in APEX12:
            checkpoint = checkpoint or next(iter(checkpoints(kind).values()), None)
            if checkpoint is None:
                raise ValueError(f"No completed {kind} checkpoint")
            if kind == "apex12r":
                import json
                from pathlib import Path
                from .search12 import residual
                record = json.loads(Path(checkpoint).read_text())
                if record["variant"] != "R":
                    raise ValueError("Wrong residual checkpoint")
                self.plan = residual(name, record["weights"], record.get("guard", False))
            else:
                from .policy12 import Driver
                self.planner = Driver(name, checkpoint)
        elif kind in DIRECT:
            from .direct11 import Direct

            self.planner = Direct(name, kind, checkpoint)
        elif kind in NEURAL_GP:
            from .network08 import driver

            self.planner = driver(name, kind, checkpoint)
        elif kind not in PLANNERS:
            from .neural import Actor

            if kind == "ppo100":
                if checkpoint:
                    raise ValueError("Use the ppo family for a custom PPO-06 checkpoint")
                self.net = Actor("ppo", BUNDLES[kind])
            elif kind in ("ppo07", "il07"):
                from .strategy import RacingActor

                self.net = RacingActor(kind, checkpoint, self.road)
            else:
                self.net = Actor(kind, checkpoint)
        elif checkpoint:
            raise ValueError("MPC has no checkpoint")
        self.obs = np.zeros(N_OBS, np.float32)
        self.raw = np.zeros(2)
        self.i = self.j = -1
        self.read_ms = 0.0
        self.mu = self.grip = 1.0
        self.bad = 0
        self.read()

    def read(self):
        start = time.perf_counter()
        n = self.nav
        u, v = n.motion()
        self.i, self.grip = sense(
            self.obs, n, u, v, self.road, self.i, self.experience.pace, self.grip, self.kind
        )
        n.segment = self.i
        if self.plan is not None:
            self.j = reference(
                self.obs[61:],
                n.x,
                u,
                v,
                n.yaw,
                self.plan,
                self.j,
                min(self.mu, self.grip) * self.experience.pace[self.i],
                self.kind in ("mpc07", "mpc08", "cem10", "mpc11", "cem11", "apex12r", *GP13),
            )

            if self.kind in ("mpc07", "mpc08", "cem10", "mpc11", "cem11", "apex12r", *GP13):
                a = self.obs
                a[62] = slip_feedback(float(a[62]), float(a[42]), u, -float(a[45]), float(a[46]))

        self.read_ms = (time.perf_counter() - start) * 1e3

    def command(self):
        if self.correction is not None:
            self.raw = self.correction.command(self.nav, self.obs[61:63])
            return self.raw.copy()
        if self.planner is not None:
            self.obs[61:] = self.planner.command(self.nav)
            return self.obs[61:63].copy()
        if self.net is None:
            return self.obs[61:63].copy()
        self.raw = (
            self.net(self.obs, self.i) if self.kind in ("ppo07", "il07") else self.net(self.obs)
        )
        return np.asarray(controls(self.raw, self.obs[61:], self.kind == "hybrid"))

    def log(self):
        a = self.obs
        e = 6.0 * a[6]
        width = min(self.road[self.i, 6] + e, self.road[self.i, 7] - e)
        self.experience.sample(self.i, self.nav, e, width)
        if self.plan is not None:
            self.bad = max(0, self.bad + (2 if a[39] > 0.55 or max(-a[45], a[46]) > 0.25 else -1))
            self.mu = max(
                0.7,
                min(
                    1.0,
                    self.mu
                    + (
                        -0.016
                        if self.bad >= 3
                        else (0.0025 if self.kind in ("mpc08", "cem10", "mpc11", "cem11", "apex12r", *GP13) and self.bad == 0 else 0.00065)
                    ),
                ),
            )
            self.bad = min(self.bad, 6)


class Trial:
    def __init__(
        self,
        name="austria",
        kind="mpc",
        seed=42,
        grip=1.0,
        mass=900.0,
        bias=0.60,
        noise=1.0,
        blackout=None,
        patch=1.0,
        memory=True,
        record=True,
        stability=False,
        start=0,
        offset=0.0,
        speed=0.0,
        yaw=0.0,
        checkpoint=None,
        delay=0,
        error=0.05,
        runoff=True,
        disturbance=None,
        clean=False,
    ):
        self.clean = clean or kind in NEURAL_GP
        if self.clean:
            error = noise = 0.0
            memory = stability = False
            delay, blackout = 0, None
            if (grip, mass, patch, bias) != (1.0, 900.0, 1.0, 0.60):
                raise ValueError("Clean benchmark requires the fixed dry vehicle")
        self.name, self.kind = name, kind
        self.t = track(name)
        self.car = Car()
        self.gate = start
        g = self.t.g[start]
        self.car.reset(
            (g[0] - g[3] * offset, g[1] + g[2] * offset, math.atan2(g[3], g[2]) + yaw),
            speed,
            mass,
            bias,
            False,
        )
        self.position = g[4]
        self.offset = offset
        self.progress = self.distance = self.score = self.begin = self.peak = self.last_gain = 0.0
        self.credit = 0.0
        self.invalid = self.beyond = False
        self.strikes = 0
        self.grip, self.patch, self.stability = grip, patch, stability
        self.instruments = Instruments(self.t, seed, blackout, noise)
        self.pilot = Pilot(
            name,
            kind,
            survey(name, error),
            self.instruments.bootstrap(self.car),
            memory,
            checkpoint,
        )
        self.obs = self.pilot.obs
        self.plan_ms = self.run_ms = self.spin = self.lock = self.err = self.top = 0.0
        self.limited = 0
        self.delay = delay
        self.pending = np.zeros(2)
        self.outcome = None
        self.record = record
        self.frames = []
        self.laps = []
        self.results = []
        self.rows = []
        self.action = np.zeros(2)
        self.reward = 0.0
        self.runoff = runoff
        self.disturbance = disturbance
        self.kicked = self.settled = 0.0
        self.recovered = None
        self.max_beta = 0.0
        self.capture()

    def instrument(self, c):
        if self.clean:
            nav = self.pilot.nav
            nav.x[:3], nav.x[3:5] = c.q, c.vel[:2]
            nav.yaw, nav.steer, nav.pedal = c.vel[2], c.steer, c.pedal
            nav.ax, nav.ay = c.acc
            nav.wheels = c.wheel * RADIUS
        else:
            self.pilot.nav.ingest(*self.instruments.sample(c))
        off = outside(self.t.g, self.gate, c.q)
        if off and not self.beyond:
            self.strikes += 1
            self.invalid = True
        self.beyond = off

    def capture(self):
        if not self.record:
            return
        p = self.pilot
        n = p.nav
        c = self.car
        a = np.array([105, 142, 180, 218, 255])
        left, right = np.linalg.norm(
            self.t.g[self.gate, 6:10].reshape(2, 2) - self.t.g[self.gate, :2], axis=1
        )
        clearance = min(left + self.offset, right - self.offset) - 0.93
        self.frames.append(
            (
                c.data.time - self.begin,
                *c.q,
                c.speed,
                c.steer,
                c.pedal,
                self.progress,
                self.offset,
                self.reward,
                self.score,
                c.lock,
                c.spin,
                c.vel[2],
                *c.acc,
                *n.x[:3],
                self.distance,
                *n.ranges[a],
                *c.wheel,
                *c.slip,
                *c.usage,
                *c.braking,
                self.err,
                wrap(n.x[2] - c.q[2]),
                n.sigma,
                n.motion()[0],
                self.plan_ms,
                p.assist.interventions,
                self.limited,
                self.run_ms,
                *self.action,
                *p.obs[61:63],
                *p.raw,
                self.beta(),
                self.t.grade[self.gate],
                float(self.invalid),
                clearance,
                p.experience.pace[p.i],
                3 * p.obs[63],
                self.gate,
                p.grip,
            )
        )

    def beta(self):
        c = self.car
        u, v = c.vel[:2]
        return math.atan2(v * math.cos(c.q[2]) - u * math.sin(c.q[2]), max(3.0, abs(c.speed)))

    def step(self, action=None, continuous=False):
        if self.outcome:
            raise RuntimeError("Trial finished")
        before = time.perf_counter()
        p, c = self.pilot, self.car
        self.action = p.command() if action is None else np.asarray(action)
        self.plan_ms = p.read_ms + (time.perf_counter() - before) * 1e3
        requested = self.pending if self.delay else self.action
        self.pending = self.action
        self.instruments.segment = self.gate
        lock = spin = 0.0
        prior = self.strikes
        mu = GRIP * self.grip * (self.patch if 0.42 < self.position / self.t.length < 0.57 else 1.0)
        self.limited = 0
        slope = self.t.grade[self.gate] * self.t.g[self.gate, 2:4]
        if self.disturbance and not self.kicked and c.data.time >= self.disturbance[0]:
            self.kicked = c.data.time
            kick = self.disturbance[1]
            c.vel[:2] += kick * np.array([-math.sin(c.q[2]), math.cos(c.q[2])])
            c.vel[2] -= kick * 0.16
            # A real impulse is also observed by the IMU. Integrate its delta-v once.
            self.instruments.impulse = kick
        t0 = c.data.time
        for _ in range(4):
            command = p.assist.apply(p.nav, requested) if self.stability else requested
            self.limited |= int(abs(command[1] - requested[1]) > 0.001)
            hit = c.advance(
                *command,
                mu,
                self.t.layers.at(self.gate),
                substeps=2,
                instrument=self.instrument,
                slope=slope,
            )
            lock += c.lock
            spin += c.spin
            if hit:
                break
        c.lock, c.spin = lock, spin
        self.lock += lock
        self.spin += spin
        self.top = max(c.speed, self.top)
        p.log()
        self.err = math.hypot(p.nav.x[0] - c.q[0], p.nav.x[1] - c.q[1])
        self.gate, pos, self.offset = locate(self.t.g, c.q, self.gate)
        length = self.t.length
        delta = (pos - self.position + length / 2) % length - length / 2
        self.position = pos
        self.progress += delta
        self.distance += np.linalg.norm(c.vel[:2]) * (c.data.time - t0)
        if self.progress > self.peak + 0.5:
            self.last_gain, self.peak = c.data.time, self.progress
        self.max_beta = max(self.max_beta, abs(self.beta()))
        if self.kicked and self.recovered is None:
            stable = (
                abs(self.beta()) < 0.05 and abs(c.vel[2]) < 0.45 and c.speed > 5 and not self.beyond
            )
            self.settled = self.settled + CONTROL if stable else 0.0
            if self.settled >= 0.48:
                self.recovered = c.data.time - self.kicked
        gain = 0.0
        if not self.invalid:
            gain = max(0.0, min(self.progress, length) - self.credit)
            self.credit += gain
        if hit:
            self.outcome = "wall"
        elif self.invalid and not self.runoff:
            self.outcome = "off track"
        elif self.progress >= length:
            self.outcome = "off track" if self.invalid else "lap"
        elif c.data.time - self.last_gain > 4.0:
            self.outcome = "stuck"
        elif c.data.time - self.begin > length / 6:
            self.outcome = "timeout"
        self.reward = points(
            gain,
            c.data.time - t0,
            self.strikes > prior,
            hit,
            self.outcome == "lap",
            self.outcome in ("stuck", "timeout"),
        )
        self.score += self.reward
        self.run_ms = p.read_ms + (time.perf_counter() - before) * 1e3
        self.capture()
        if self.outcome:
            self.finish(continuous)
        if not self.outcome:
            p.read()
        return self.reward

    def finish(self, continuous):
        duration = self.car.data.time - self.begin
        clean = self.outcome == "lap"
        f = np.asarray(self.frames)
        row = dict(
            track=self.name,
            driver=self.kind,
            lap=len(self.results) + 1,
            outcome=self.outcome,
            seconds=round(duration, 3),
            progress=round(min(1.0, self.progress / self.t.length), 5),
            max_kmh=round(self.top * 3.6, 2),
            spin_s=round(self.spin, 3),
            lock_s=round(self.lock, 3),
            violations=self.strikes,
            peak_beta_deg=round(math.degrees(self.max_beta), 2),
            recovery_s=round(self.recovered, 2) if self.recovered is not None else "",
        )
        if len(f):
            m = metrics(f)
            row.update(
                {
                    k: round(float(m[k]), 3)
                    for k in (
                        "peak_drive_kw",
                        "full_power_pct",
                        "peak_decel_g",
                        "tyre_use_pct",
                        "brake_use_pct",
                    )
                }
            )
            row.update(
                error95_m=round(float(np.percentile(f[:, 41], 95)), 4),
                peak_error_m=round(float(f[:, 41].max()), 4),
                plan99_ms=round(float(np.percentile(f[:, 45], 99)), 3),
                loop99_ms=round(float(np.percentile(f[:, 48], 99)), 3),
                missed=int((f[:, 48] > 40).sum()),
                peak_brake=round(-f[:, 6].min(), 3),
                throttle_pct=round(float(100 * (f[:, 6] >= 0.99).mean()), 2),
                near_edge_pct=round(float(100 * (f[:, 58] < 0.50).mean()), 2),
                full_brake_pct=round(float(100 * (f[:, 6] <= -0.99).mean()), 2),
                offset95_m=round(float(np.percentile(abs(f[:, 8]), 95)), 3),
            )
        self.results.append(row)
        self.pilot.experience.learn(clean)
        if clean:
            self.laps.append(duration)
        if continuous and self.progress >= self.t.length and self.outcome in ("lap", "off track"):
            self.begin = self.car.data.time
            self.progress -= self.t.length
            self.spin = self.lock = self.score = self.distance = self.top = self.max_beta = 0.0
            self.credit = self.peak = self.progress
            self.rows.append(f)
            self.frames = []
            self.outcome = None
            self.invalid = self.beyond
            self.strikes = int(self.invalid)
            self.car.lock = self.car.spin = self.reward = 0.0
            self.capture()
