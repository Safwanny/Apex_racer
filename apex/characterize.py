"""Instrument the simulated car on a flat test pad. No driver weights or GP maps."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .car import GRIP, STEER, Car
from .load import Load


def measure():
    car = Car()
    car.ceiling = math.inf
    car.reset((0, 0, 0), 0)
    rows = []
    samples = []

    def record(label, value, unit):
        rows.append((label, round(float(value), 3), unit))

    def advance(mode, steer, pedal):
        car.advance(steer, pedal, GRIP, substeps=2)
        samples.append(
            (mode, car.data.time, car.speed, car.steer, car.pedal, *car.acc, car.vel[2], *car.slip)
        )

    for target in [100, 200]:
        while car.speed * 3.6 < target and car.data.time < 40:
            advance("acceleration", 0, 1)
        record(f"0 to {target} km/h", car.data.time, "s")
    while car.data.time < 80:
        advance("acceleration", 0, 1)
    record("Speed after 80 s", car.speed * 3.6, "km/h")
    for ab in (False, True):
        car.reset((0, 0, 0), 100 / 3.6, abs_on=ab)
        locked = 0.0
        label = "ABS reference" if ab else "unassisted"
        for _ in range(600):
            advance("braking " + label, 0, -1)
            locked += car.lock
            if car.speed < 0.1:
                break
        record("100 to 0 km/h, " + label, car.q[0], "m")
        record("Time locked, " + label, locked, "s")
    # Constant-radius feedback on an isolated 60 m pad. Reject a speed if
    # radial error exceeds 1 m or if the car cannot maintain the target speed.
    best = 0.0
    for target in range(14, 39):
        car.reset((0, 0, 0), float(target))
        acceleration = []
        integral = 0.0
        for i in range(1200):
            x, y, a = car.q
            error = math.hypot(x, 60 - y) - 60.0
            heading = a - math.atan2(x, 60 - y)
            heading = math.atan2(math.sin(heading), math.cos(heading))
            integral = min(0.09, max(-0.09, integral + error * 0.00009))
            steer = (2.8 + 0.0018 * target**2) / 60 + 0.016 * error - 0.32 * heading + integral
            advance(
                f"pad {target}", steer / STEER, 0.025 + 0.003 * target + 0.6 * (target - car.speed)
            )
            if i >= 750:
                if abs(error) > 1 or abs(car.speed - target) > 1:
                    break
                acceleration.append(abs(car.acc[1]))
        else:
            best = max(best, np.mean(acceleration))
    record("Sustained lateral, 60 m skidpad", best, "m/s²")
    car.reset((0, 0, 0), 25.0)
    start = len(samples)
    for i in range(900):
        advance("slalom", 0.15 * math.sin(math.pi * i * 0.01), 0.11 + 0.35 * (25.0 - car.speed))
    record("Slalom peak lateral", max(abs(s[6]) for s in samples[start:]), "m/s²")
    car.reset((0, 0, 0), 36.0)
    start = len(samples)
    for i in range(150):
        advance("combined", 0.105, -0.48 if i >= 45 else 0.1)
    record(
        "Combined peak acceleration", max(math.hypot(s[5], s[6]) for s in samples[start:]), "m/s²"
    )
    return rows, samples


def calibrate(out):
    rows, samples = measure()
    with (out / "calibration.csv").open("w", newline="", encoding="utf8") as file:
        csv.writer(file).writerows([("test", "value", "unit"), *rows])
    with (out / "measurements.csv").open("w", newline="") as file:
        csv.writer(file).writerows(
            [
                (
                    "maneuver",
                    "time",
                    "speed",
                    "steer",
                    "pedal",
                    "ax",
                    "ay",
                    "yaw_rate",
                    "slip_fl",
                    "slip_fr",
                    "slip_rl",
                    "slip_rr",
                ),
                *samples,
            ]
        )
    for row in rows:
        print(*row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    folder = p.parse_args().out
    with Load("calibration", folder):
        calibrate(folder)
