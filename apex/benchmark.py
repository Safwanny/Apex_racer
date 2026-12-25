"""Paired controller validation. Each job owns a deterministic test case."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .circuits import CIRCUITS
from .drivers import CLI_DRIVERS, CURRENT, NEURAL_GP, PLANNERS
from .load import Load, low_priority, memory_guard
from .trial import CHANNELS, Trial

SCENARIOS = {
    "dry": {},
    "clean": dict(clean=True),
    "blackout": dict(blackout=(9.0, 16.0)),
    "grip": dict(grip=0.86),
    "stress": dict(grip=0.86, patch=0.84, delay=1, mass=965.0, noise=2.0, error=0.18),
    "recovery": dict(disturbance=(5.0, 4.5)),
    "memory": dict(memory=True),
    "fixed": dict(memory=False),
}


def run_case(job):
    name, kind, scenario, out, model, seed = job
    low_priority()
    memory_guard()
    with Load(f"{kind}-{name}-{scenario}-{seed}", out / "loads"):
        options = SCENARIOS[scenario]
        trial = Trial(name, kind, seed=seed, checkpoint=model, **options)
        count = 4 if scenario in ("memory", "fixed") else 1
        while not trial.outcome:
            trial.step(continuous=len(trial.results) < count - 1)
        if scenario in ("clean", "dry") and seed == 42:
            np.savez_compressed(
                out / "traces" / f"{kind}-{name}.npz",
                frames=trial.frames,
                sectors=trial.pilot.experience.history,
                columns=CHANNELS,
                track=name,
                driver=kind,
                outcome=trial.outcome,
            )
        return [dict(scenario=scenario, seed=seed, **r) for r in trial.results]


def benchmark(kinds, scenarios, names, out, workers=2, model=None, seeds=(42,)):
    if any(k in NEURAL_GP for k in kinds) and set(scenarios) != {"clean"}:
        raise ValueError("Neural GP comparisons require --cases clean")
    if model and (len(kinds) != 1 or kinds[0] in PLANNERS):
        raise ValueError("A checkpoint needs one matching neural driver")
    (out / "traces").mkdir(exist_ok=True, parents=True)
    if (out / "suite.csv").exists():
        raise ValueError("Choose a new results directory")
    jobs = [
        (n, k, s, out, model, seed)
        for seed in seeds
        for k in kinds
        for s in scenarios
        for n in names
    ]
    with (
        (out / "suite.csv").open("w", newline="") as stream,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        writer = None
        for rows in pool.map(run_case, jobs):
            for r in rows:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=r)
                    writer.writeheader()
                writer.writerow(r)
                stream.flush()
                print(
                    *(
                        r[k]
                        for k in (
                            "driver",
                            "track",
                            "scenario",
                            "lap",
                            "outcome",
                            "seconds",
                            "progress",
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policies", nargs="+", choices=CLI_DRIVERS, default=list(CURRENT))
    p.add_argument("--cases", nargs="+", choices=SCENARIOS, default=["dry", "grip", "blackout"])
    p.add_argument("--tracks", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = p.parse_args()
    benchmark(a.policies, a.cases, a.tracks, a.out, a.workers, a.checkpoint, a.seeds)
