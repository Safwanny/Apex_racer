"""Audit matched geometry windows on actual traces, separate from policy inputs."""

import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import ROOT
from .circuits import CIRCUITS
from .planning import geometry
from .track import track


def bends(t):
    # Filter curvature to avoid treating every survey wiggle as a turn.
    k = gaussian_filter1d(geometry(t.g[:, :2])[3], 4, mode="wrap")
    peaks = find_peaks(abs(k), height=0.006, prominence=0.004, distance=30)[0]
    for i in peaks:
        if i < 36 or i + 36 >= len(k):
            continue
        if abs(k[i - 10 : i + 11].sum() * 3) < 0.38:
            continue
        gap = min(abs(peaks[peaks != i] - i), default=len(k))
        yield i, np.sign(k[i]), bool(gap >= 60)


def measure(t, f):
    distance = t.g[:, 4]
    # Only the first forward traversal counts.
    progress, idx = np.unique(np.maximum.accumulate(f[:, 7]), return_index=True)
    offset = np.interp(distance, progress, f[idx, 8])
    speed = np.interp(distance, progress, f[idx, 4]) * 3.6
    times = np.interp(distance, progress, f[idx, 0])
    room = (
        np.linalg.norm(np.where((offset > 0)[:, None], t.right, t.left) - t.g[:, :2], axis=1) - 0.93
    )
    for i, sign, isolated in bends(t):
        if distance[i + 30] > progress[-1]:
            continue
        # Peak outside placement from 36 to 90 m away. Apex can move by 24 m.
        entry, apex, exit_ = slice(i - 30, i - 11), slice(i - 8, i + 9), slice(i + 12, i + 31)
        inside = sign * offset / room
        a, b, c = -min(inside[entry]), max(inside[apex]), -min(inside[exit_])
        yield dict(
            at_m=int(round(distance[i])),
            isolated=int(isolated),
            entry_pct=round(100 * a, 1),
            apex_pct=round(100 * b, 1),
            exit_pct=round(100 * c, 1),
            all_three=int(min(a, b, c) >= 0.5),
            span_m=round(np.ptp(offset[i - 30 : i + 31]), 2),
            entry_kmh=round(speed[i - 20], 1),
            exit_kmh=round(speed[i + 20], 1),
            seconds=round(times[i + 30] - times[i - 30], 3),
        )


def main():
    rows = []
    for name in CIRCUITS:
        for driver in ("mpc07", "ppo100", "ppo07", "il08", "ppo08"):
            group = "trained" if driver in ("il08", "ppo08") else "baseline"
            path = ROOT / "results/gp08" / group / "traces" / f"{driver}-{name}.npz"
            if not path.exists():
                continue
            with np.load(path) as data:
                rows.extend(
                    dict(track=name, driver=driver, lap=str(data["outcome"]), **r)
                    for r in measure(track(name), data["frames"])
                )
    with (ROOT / "results/gp08/corners.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for driver in sorted(set(r["driver"] for r in rows)):
        for mode in ("all", "isolated"):
            data = [r for r in rows if r["driver"] == driver and (mode == "all" or r["isolated"])]
            print(
                driver,
                mode,
                len(data),
                [
                    round(float(np.median([r[k] for r in data])), 2)
                    for k in ("entry_pct", "apex_pct", "exit_pct", "span_m")
                ],
                sum(r["all_three"] for r in data),
            )


if __name__ == "__main__":
    main()
