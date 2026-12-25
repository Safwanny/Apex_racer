"""Post-run evaluation of full, clean laps. No fitting, tuning or checkpoint selection."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import ROOT
from .circuits import TRAIN08, VALID08
from .corners import measure
from .track import track

BASE = ROOT / "results/gp08/baseline"


def rows(folder):
    with (folder / "suite.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["scenario"] == "clean" and r["seed"] == "42"]


def evaluate(folder):
    reference = {
        r["track"]: float(r["seconds"])
        for r in rows(BASE)
        if r["driver"] == "mpc07" and r["outcome"] == "lap"
    }
    result = []
    for r in rows(folder):
        kind, name = r["driver"], r["track"]
        with np.load(folder / "traces" / f"{kind}-{name}.npz") as archive:
            f = archive["frames"]
        ok = r["outcome"] == "lap"
        split = "training" if name in TRAIN08 else "validation" if name in VALID08 else "unseen"
        rates = np.sqrt(np.mean(np.square(np.diff(f[:, 5:7], axis=0) / 0.04), axis=0))
        bends = [b for b in measure(track(name), f) if b["isolated"]]
        gap = (
            100 * (float(r["seconds"]) / reference[name] - 1) if ok and name in reference else None
        )
        row = dict(
            driver=kind,
            track=name,
            split=split,
            outcome=r["outcome"],
            seconds=r["seconds"] if ok else "",
            gap_pct=round(gap, 3) if gap is not None else "",
            steer_rms_rad_s=round(rates[0], 4),
            pedal_rms_s=round(rates[1], 4),
            violations=r["violations"],
            spin_s=r["spin_s"],
            lock_s=r["lock_s"],
            isolated=len(bends),
            outside_inside_outside=sum(b["all_three"] for b in bends),
        )
        for key in ("entry_pct", "apex_pct", "exit_pct"):
            row[key] = round(float(np.median([b[key] for b in bends])), 1) if bends else ""
        result.append(row)
    if not result:
        raise ValueError("Provide a clean benchmark with seed 42")
    with (folder / "analysis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    kinds = sorted({r["driver"] for r in result})
    for split in ("training", "validation", "unseen", "all"):
        group = [r for r in result if r["split"] == split or split == "all"]
        if not group:
            continue
        matched = set.intersection(
            set(reference),
            *[{r["track"] for r in group if r["driver"] == k and r["seconds"]} for k in kinds],
        )
        for kind in kinds:
            attempts = [r for r in group if r["driver"] == kind]
            common = [r for r in attempts if r["track"] in matched]
            print(
                split,
                kind,
                f"{sum(bool(r['seconds']) for r in attempts)}/{len(attempts)} legal",
                len(common),
                "matched",
                *(
                    f"{key}={np.mean([float(r[key]) for r in common if r[key] != '']):.3f}"
                    for key in (
                        "seconds",
                        "gap_pct",
                        "steer_rms_rad_s",
                        "pedal_rms_s",
                        "entry_pct",
                        "apex_pct",
                        "exit_pct",
                    )
                    if any(r[key] != "" for r in common)
                ),
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=BASE)
    evaluate(p.parse_args().folder)
