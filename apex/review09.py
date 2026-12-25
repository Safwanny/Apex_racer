"""Reproduce the pre-training comparison and plot inputs. No optimisation."""

import csv

import numpy as np

from . import ROOT
from .charts import bins
from .review08 import RUN, diagnostics
from .steering import high_speed

OUT = ROOT / "results/gp09"
PREV = ROOT / "results/gp08"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def audit():
    rows = []
    for driver, base in [
        ("mpc07", PREV / "baseline"),
        ("mpc08", OUT / "mpc08"),
        ("il08", PREV / "trained"),
        ("ppo08", PREV / "trained"),
        ("smooth08", OUT / "smooth08"),
    ]:
        for row in read(base / "suite.csv"):
            if row["driver"] != driver:
                continue
            with np.load(base / "traces" / f"{driver}-{row['track']}.npz") as src:
                assert str(src["track"]) == row["track"] and str(src["driver"]) == driver
                a = diagnostics(row["track"], src["frames"])
                a.update(high_speed(src["frames"]))
            rows.append({**row, **{k: round(v, 5) for k, v in a.items()}})
    write(OUT / "comparison.csv", rows)

    def val(d, key):
        return np.array([float(r[key]) for r in d])

    ref = {r["track"]: float(r["seconds"]) for r in rows if r["driver"] == "mpc07"}
    for driver in dict.fromkeys(r["driver"] for r in rows):
        d = [r for r in rows if r["driver"] == driver]
        good = [r for r in d if r["outcome"] == "lap"]
        gap = val(good, "seconds") / np.array([ref[r["track"]] for r in good]) - 1
        print(
            driver,
            len(good),
            round(100 * gap.mean(), 3),
            sum(gap < 0),
            *[
                round(val(d, k).mean(), 3)
                for k in ["steer_deg_s", "straight_deg_s", "pedal_s", "peaks_km"]
            ],
        )
    for candidate in ("mpc08", "smooth08"):
        ids = {r["track"] for r in rows if r["driver"] == candidate and r["outcome"] == "lap"}
        for driver in ("ppo08", candidate, "mpc07"):
            d = [
                r
                for r in rows
                if r["driver"] == driver and r["track"] in ids and r["outcome"] == "lap"
            ]
            print(candidate, driver, len(d), val(d, "seconds").mean())
    learning = read(RUN / "learning.csv")
    values = bins(learning)
    keys = "million_ticks mean_reward minimum maximum legal_pct cost_per_1000 mean_penalty".split()
    write(OUT / "learning-blocks.csv", [dict(zip(keys, row)) for row in values.T])
    # Penalty was updated *after* rollout collection in 08. Reconstruct the applied coefficient.
    pressure = (
        val(learning, "cost")
        * np.r_[2.0, val(learning, "penalty")[:-1]]
        / np.diff(np.r_[0, val(learning, "step")])
    )
    print(
        "Correlation with applied cut debit",
        np.corrcoef(pressure, val(learning, "avg_reward"))[0, 1],
    )
    for section in (learning[:1000], learning[-1000:]):
        print(
            "1000 updates",
            val(section, "avg_reward").mean(),
            val(section, "legal").sum()
            / sum(val(section, k).sum() for k in ["legal", "invalid", "failures"]),
        )


if __name__ == "__main__":
    audit()
