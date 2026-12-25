"""Verify MPC demonstrations and compressed plan tracking without fitting a network."""

import csv
import hashlib
import json

import numpy as np

from . import ROOT
from .circuits import FOLDER, TRAIN08, VALID08
from .load import low_priority, memory_guard
from .planner08 import HOLD, NA, NX, Controller, encode, master, nav_state, teach
from .trial import Trial

DATA = ROOT / "runs/masters08"
NEXT_DATA = ROOT / "runs/masters09"


def fingerprints():
    return {
        name: hashlib.sha256((FOLDER / f"{name}.npz").read_bytes()).hexdigest()
        for name in TRAIN08 + VALID08
    }


def replay(name, scale, compressed, continuous=False):
    t = Trial(name, "mpc08" if continuous else "mpc07", clean=True, record=False)
    plan = master(name, scale, continuous)
    samples = []

    def label(i, x, h):
        y = teach(t.pilot.road, plan, i, x)
        samples.append((i, x, y))
        return y, h

    c = Controller(name, label, continuous=continuous)
    t.pilot.plan = plan
    t.pilot.read()
    steps = 0
    while not t.outcome:
        if compressed:
            t.step(c.command(t.pilot.nav)[:2], continuous=not t.results)
        else:
            if steps % HOLD == 0:
                i, x = encode(nav_state(t.pilot.nav), c.road, c.features, t.pilot.i)
                label(i, x, None)
            t.step(continuous=not t.results)
        steps += 1
        if len(t.results) == 1 and (
            t.results[0]["outcome"] != "lap" or t.results[0]["lock_s"] + t.results[0]["spin_s"] > 0
        ):
            break
    return t.results, samples


def collect(folder=DATA):
    continuous = folder == NEXT_DATA
    low_priority()
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in TRAIN08 + VALID08:
        memory_guard()
        for scale in (1.0, 0.99, 0.97, 0.94, 0.9, 0.85, 0.8):
            ref, samples = replay(name, scale, False, continuous)
            if len(ref) != 2 or any(
                r["outcome"] != "lap" or r["spin_s"] + r["lock_s"] > 0 for r in ref
            ):
                continue
            check, _ = replay(name, scale, True, continuous)
            gap = max(abs(b["seconds"] / a["seconds"] - 1) for a, b in zip(ref, check))
            if len(check) == 2 and all(r["outcome"] == "lap" for r in check) and gap <= 0.005:
                break
            print(name, scale, "round trip", check[-1]["outcome"], gap, flush=True)
        else:
            raise RuntimeError(f"No clean teacher round trip on {name}")
        row = dict(
            track=name,
            split="train" if name in TRAIN08 else "validation",
            scale=scale,
            reference_s=ref[0]["seconds"],
            decoded_s=check[0]["seconds"],
            flying_s=ref[1]["seconds"],
            decoded_flying_s=check[1]["seconds"],
            gap_pct=round(100 * gap, 4),
            count=len(samples),
        )
        rows.append(row)
        print(row, flush=True)
        if name in TRAIN08:
            i, x, y = zip(*samples)
            np.savez_compressed(folder / f"{name}.npz", gate=i, x=x, y=y)
    with (folder / "checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "sources.json").write_text(json.dumps(fingerprints(), indent=2))
    verify(folder)


def verify(folder=DATA):
    if json.loads((folder / "sources.json").read_text()) != fingerprints():
        raise ValueError("Rebuild demonstrations after map changes")
    with (folder / "checks.csv").open() as f:
        rows = list(csv.DictReader(f))
    if tuple(r["track"] for r in rows) != TRAIN08 + VALID08:
        raise ValueError("Wrong demonstration split")
    for r in rows:
        if float(r["flying_s"]) <= 0:
            raise ValueError("Missing flying lap")
        name = r["track"]
        if abs(float(r["gap_pct"])) > 0.50001 or (r["split"] == "train") != (name in TRAIN08):
            raise ValueError(f"Bad teacher on {name}")
        if name in TRAIN08:
            with np.load(folder / f"{name}.npz") as a:
                for key, width in (("x", NX), ("y", NA)):
                    if a[key].shape != (int(r["count"]), width) or not np.isfinite(a[key]).all():
                        raise ValueError(f"Invalid demonstration on {name}")
    return {r["track"]: float(r["scale"]) for r in rows}


if __name__ == "__main__":
    import sys

    collect(NEXT_DATA if "--gen09" in sys.argv else DATA)
