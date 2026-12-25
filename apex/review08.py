"""Audit clean GP08 traces, including steering at path replacement boundaries."""

import csv

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from . import ROOT
from .car import CONTROL, STEER
from .circuits import ROSTER
from .control import corridor
from .planner08 import HOLD, follow, nav_state
from .trial import Trial

OUT = ROOT / "results/gp08"
RUN = ROOT / "runs/20261217-143859-937321-ppo08"


def checkpoint(kind):
    folder = RUN if kind == "ppo08" else RUN.with_name(RUN.name + "-il08")
    return folder / "policy.pt"


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def diagnostics(name, f):
    k = corridor(name, 0.0)[:, 5]
    straight = (maximum_filter1d(abs(k), 21, mode="wrap")[f[1:, 61].astype(int)] < 0.001) & (
        f[1:, 4] > 20
    )
    # First frame is reset. Ignore launch impulse in phase comparisons.
    phase = np.arange(len(f) - 1)
    replan = (phase % HOLD == 0) & (phase > 0)
    between = phase % HOLD != 0
    angle = np.degrees(f[:, 5])
    rate = np.diff(angle) / CONTROL
    req = np.diff(np.degrees(f[:, 49] * STEER))
    km = np.sum(f[1:, 4]) * CONTROL / 1000
    peaks = sum(len(find_peaks(sign * angle, prominence=0.5)[0]) for sign in (-1, 1))
    return dict(
        steer_deg_s=rms(rate),
        straight_deg_s=rms(rate[straight]),
        bend_deg_s=rms(rate[~straight & (f[1:, 4] > 20)]),
        pedal_s=rms(np.diff(f[:, 6]) / CONTROL),
        travel_deg_km=np.sum(abs(np.diff(angle))) / km,
        peaks_km=peaks / km,
        rate_limit_pct=100 * np.mean(abs(rate) > np.degrees(1.59)),
        request_update_deg=rms(req[replan]),
        request_between_deg=rms(req[between]),
        request_update_energy_pct=100 * np.sum(req[replan] ** 2) / np.sum(req[1:] ** 2),
        steer_cost=0.012 * np.sum((f[1:, 49] - f[:-1, 5] / STEER) ** 2),
        high_slip_s=CONTROL * np.sum(abs(f[1:, 55]) > np.deg2rad(6)),
        straight_yaw_deg_s=rms(np.degrees(f[1:, 13][straight])),
        straight_ay=rms(f[1:, 15][straight]),
        straight_s=straight.sum() * CONTROL,
    )


def review():
    rows = []
    for group in ["baseline", "trained", "final"]:
        with (OUT / group / "suite.csv").open() as src:
            for row in csv.DictReader(src):
                if row["scenario"] != "clean":
                    continue
                name = row["track"]
                with np.load(OUT / group / "traces" / f"{row['driver']}-{name}.npz") as a:
                    assert str(a["outcome"]) == row["outcome"]
                    stats = diagnostics(name, a["frames"])
                rows.append(
                    dict(
                        group=group,
                        split=ROSTER[name]["split"],
                        **row,
                        **{k: round(float(v), 5) for k, v in stats.items()},
                    )
                )
    with (OUT / "steering.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def counterfactual():
    # On a copied tracker state, hold the old plan for one more tick without
    # applying that command. Require identical original replay before publishing.
    rows = []
    for name in ["qatar", "silverstone", "austin"]:
        for kind in ["ppo08", "il08"]:
            t = Trial(name, kind, clean=True, checkpoint=checkpoint(kind))
            p = t.pilot.planner
            while not t.outcome:
                switch = p.ticks > 0 and p.ticks % HOLD == 0
                if switch:
                    st = nav_state(t.pilot.nav)
                    old = follow(st, p.plan, p.aux.copy())[0]
                    prev = t.action[0]
                t.step()
                if switch:
                    rows.append(
                        [
                            name,
                            kind,
                            t.frames[-1][0],
                            *np.degrees(np.array([prev, old, t.action[0]]) * STEER),
                            np.degrees(t.frames[-1][5]),
                        ]
                    )
            with np.load(OUT / "trained" / "traces" / f"{kind}-{name}.npz") as data:
                np.testing.assert_array_equal(data["frames"][:, 5], np.asarray(t.frames)[:, 5])
    with (OUT / "replans.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "track",
                "driver",
                "time_s",
                "previous_deg",
                "continue_deg",
                "replace_deg",
                "applied_deg",
            ]
        )
        w.writerows(rows)


def smoothing_probe():
    """Offline sensitivity check only. Two-sample mean on steering, unchanged pedal."""
    out = []
    for name, r in ROSTER.items():
        if r["split"] == "unseen":
            continue
        t = Trial(name, "ppo08", clean=True, checkpoint=checkpoint("ppo08"))
        last = None
        while not t.outcome:
            cmd = t.pilot.command()
            steering = cmd[0]
            if last is not None:
                cmd[0] = 0.5 * (last + steering)
            last = steering
            t.step(action=cmd)
        stats = diagnostics(name, np.asarray(t.frames))
        out.append(dict(**t.results[0], **stats))
    with (OUT / "smoothing-probe.csv").open("w", newline="") as dst:
        w = csv.DictWriter(dst, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    review()
    counterfactual()
    smoothing_probe()
