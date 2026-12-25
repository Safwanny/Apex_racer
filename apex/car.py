"""Planar MuJoCo chassis with four nonlinear, combined-slip tyres.

Wheel spin is integrated in the tyre model. MuJoCo integrates chassis momentum
and yaw using world forces and torque, including the moment from each tyre.
"""

import math

import mujoco as mj
import numpy as np
from numba import njit

from .track import contact

DT = 0.005
SUBSTEPS = 8
CONTROL = DT * SUBSTEPS
MAX_SPEED = math.inf
STEER = 0.38
RADIUS = 0.32
POWER = 350_000.0
DRIVE_FORCE = 8900.0
BIAS = 0.60
GRIP = 1.65


def chassis(mass, scenery="", visuals="", assets=""):
    xml = f"""<mujoco model="Apex Five">
      <compiler angle="radian"/>
      <option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
      <visual><map znear=".0001" zfar="12"/><global offwidth="1280" offheight="720"/></visual>
      {assets}
      <worldbody>{scenery}
        <body name="car">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="{mass}" diaginertia="{mass * 0.42} {mass * 1.52} {mass * 1.72}"/>
          {visuals}
        </body>
      </worldbody>
    </mujoco>"""
    return mj.MjModel.from_xml_string(xml)


@njit(cache=True)
def forces(q, vel, applied, wheel, slip, acc, steer, pedal, mass, mu, bias, abs_on, usage, braking):
    c, s = math.cos(q[2]), math.sin(q[2])
    u, v, r = vel[0] * c + vel[1] * s, vel[1] * c - vel[0] * s, vel[2]
    load = mass * 9.81 + 0.85 * u * u
    transfer = mass * 0.34 * acc[0] / 2.8
    fx = -0.62 * u * abs(u) - 0.014 * mass * 9.81 * math.tanh(u)
    fy = moment = 0.0
    lock = spin = 0
    for i in range(4):
        front = i < 2
        x = 1.54 if front else -1.26
        y = 0.78 if i % 2 else -0.78
        # Quasi-static axle and left/right weight transfer.
        axle = load * 0.45 - transfer if front else load * 0.55 + transfer
        normal = max(50.0, axle / 2 - mass * 0.34 * acc[1] * y / (1.56**2))
        a = steer if front else 0.0
        ca, sa = math.cos(a), math.sin(a)
        longitudinal = (u - r * y) * ca + (v + r * x) * sa
        lateral = (v + r * x) * ca - (u - r * y) * sa
        drive = (
            0.0
            if front
            else max(0.0, pedal) * min(DRIVE_FORCE, POWER / max(1.0, abs(wheel[i]) * RADIUS)) / 2
        )
        brake = max(0.0, -pedal) * 19600.0 * (bias if front else 1 - bias) / 2
        cap = normal * mu
        # Sub-cycle the wheel inertia for stable rolling near standstill.
        tx = 0.0
        for _ in range(5):
            k = (wheel[i] * RADIUS - longitudinal) / max(4.0, abs(longitudinal))
            # Sliding tyres lose force after peak grip.
            f = cap * math.tanh(12 * k) * (1 - 0.25 * min(1.0, max(0.0, abs(k) - 0.16) * 1.5))
            torque = drive - brake
            if abs_on and k < -0.14 and longitudinal > 3.0:
                torque = drive
            # A locked wheel cannot create reverse drive. Coasting wheels can
            # roll backwards during a spin. Oppose rotation with brake torque.
            step = RADIUS * (DT / 5) / 1.45
            omega = wheel[i] + (drive - f) * step
            drag = (drive - torque) * step
            wheel[i] = math.copysign(max(0.0, abs(omega) - drag), omega)
            tx += f / 5
        slip[i] = k
        if longitudinal > 3 and k < -0.85:
            lock += 1
        if k > 0.35 and pedal > 0:
            spin += 1
        # Friction ellipse and side force from the effective slip angle.
        reserve = math.sqrt(max(0.0, cap * cap - tx * tx))
        if k < -0.5 or k > 0.5:
            reserve *= 0.25
        ty = -reserve * math.tanh(
            (7.5 if front else 9.5) * math.atan2(lateral, max(2.5, abs(longitudinal)))
        )
        braking[i] = max(0.0, -tx) / cap
        usage[i] = math.hypot(tx, ty) / cap
        bx, by = ca * tx - sa * ty, sa * tx + ca * ty
        fx += bx
        fy += by
        moment += x * by - y * bx
    acc[0] += 0.12 * (fx / mass - acc[0])
    acc[1] += 0.12 * (fy / mass - acc[1])
    applied[0], applied[1], applied[2] = c * fx - s * fy, s * fx + c * fy, moment
    return lock, spin


@njit(cache=True)
def limit_speed(q, v, ceiling=MAX_SPEED):
    c, s = math.cos(q[2]), math.sin(q[2])
    speed = c * v[0] + s * v[1]
    bounded = min(ceiling, speed)
    v[0] += c * (bounded - speed)
    v[1] += s * (bounded - speed)
    return bounded


class Car:
    def __init__(self):
        self.ceiling = MAX_SPEED
        self.braking = np.zeros(4)
        self.usage = np.zeros(4)
        self.model = chassis(900)
        self.data = mj.MjData(self.model)
        self.q, self.vel, self.applied = self.data.qpos, self.data.qvel, self.data.qfrc_applied
        self.wheel, self.slip, self.acc = np.zeros(4), np.zeros(4), np.zeros(2)

    def reset(self, pose, speed, mass=900.0, bias=BIAS, abs_on=False):
        if not math.isfinite(speed) or not 0 <= speed <= self.ceiling:
            raise ValueError("Speed outside forward range")
        self.mass, self.bias, self.abs = mass, bias, abs_on
        self.model.body_mass[1] = mass
        self.model.body_inertia[1] = np.array([0.42, 1.52, 1.72]) * mass
        mj.mj_setConst(self.model, self.data)
        mj.mj_resetData(self.model, self.data)
        self.q[:] = pose
        self.vel[:] = (math.cos(pose[2]) * speed, math.sin(pose[2]) * speed, 0.0)
        self.speed = speed
        self.braking[:] = 0.0
        self.usage[:] = 0.0
        self.wheel[:] = speed / RADIUS
        self.slip[:] = self.acc[:] = 0.0
        self.steer = self.pedal = self.lock = self.spin = 0.0

    def advance(
        self, steering, pedal, mu, grid=None, substeps=SUBSTEPS, instrument=None, slope=(0.0, 0.0)
    ):
        target = max(-1.0, min(1.0, steering)) * STEER
        self.pedal = max(-1.0, min(1.0, pedal))
        self.lock = self.spin = 0
        for _ in range(substeps):
            self.steer += max(-1.6 * DT, min(1.6 * DT, target - self.steer))
            lock, spin = forces(
                self.q,
                self.vel,
                self.applied,
                self.wheel,
                self.slip,
                self.acc,
                self.steer,
                self.pedal,
                self.mass,
                mu,
                self.bias,
                self.abs,
                self.usage,
                self.braking,
            )
            self.lock += (lock > 0) * DT
            self.spin += (spin > 0) * DT
            self.applied[0] -= self.mass * 9.81 * slope[0]
            self.applied[1] -= self.mass * 9.81 * slope[1]
            mj.mj_step(self.model, self.data)
            self.speed = limit_speed(self.q, self.vel, self.ceiling)
            if instrument is not None:
                instrument(self)
            if grid is not None and contact(self.q, *grid):
                return True
        return False
