"""Generation 09 is the default. Older jobs require an explicit driver."""

import argparse
import ctypes
import os
import subprocess
import sys
from datetime import datetime

from . import ROOT
from .drivers import BUNDLES, LABELS, RUNS

EPOCHS = 30


def schedule(driver, million, stamp):
    """Use separate run folders and processes to release each trainer's working set."""
    for family in ("il07", "ppo07") if driver == "all" else (driver,):
        folder = RUNS / f"{stamp}-{family}"
        if family == "il07":
            module = "apex.imitation"
            flags = ["fit", "--epochs", str(EPOCHS)]
            budget = f"{EPOCHS} epochs on MPC-07 master laps and supporting examples"
        else:
            module = "apex.school"
            racing = family == "ppo07"
            flags = [
                "--driver",
                family,
                "--all-gp",
                "--train-only",
                "--threads",
                "3",
                "--control-steps" if racing else "--steps",
                str(million * 1_000_000),
            ]
            budget = (
                f"{million}M active control ticks" if racing else f"{million}M additional steps"
            )
        yield (
            family,
            budget,
            folder,
            [sys.executable, "-u", "-m", module, *flags, "--out", str(folder)],
        )


def preflight(jobs):
    from .load import memory_guard

    memory_guard(1350)
    for family, _, folder, _ in jobs:
        if folder.exists():
            raise FileExistsError(folder)
        if family == "il07":
            from .imitation import DATA, validate

            if not (DATA / "manifest.csv").is_file():
                raise ValueError(
                    f"Missing master laps at {DATA}. Run python -m apex.imitation collect first."
                )
            rows = validate(DATA)
            train = [r for r in rows if r["split"] == "train"]
            masters = [r for r in train if r["role"] == "master"]
            print(
                f"IL-07 verified {len(masters)} clean masters, {len(train) - len(masters)} supporting laps, {len(rows) - len(train)} held out."
            )
        else:
            from .neural import load_model

            load_model(BUNDLES["ppo100" if family == "ppo07" else "ppo"], "ppo")
            print(f"Verified the base weights for {LABELS[family]}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--driver", choices=("gen09", "all", "ppo", "ppo07", "il07"), default="gen09"
    )
    parser.add_argument(
        "--million",
        type=int,
        choices=(10, 100, 200),
        default=100,
        help="PPO control steps in millions (default 100)",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Verify inputs and print the queue without training"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, choices=(150, 350, 800), default=800)
    parser.add_argument("--mode", choices=("physics", "mpc", "geometry"), default="physics")
    parser.add_argument("--stage", choices=("il", "ppo"), default="ppo")
    args = parser.parse_args(argv)
    if args.driver == "gen09":
        from .school08 import main as launch

        folder = RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + args.stage + "09")
        flags = [
            "--stage",
            args.stage,
            "--out",
            str(folder),
            "--steps",
            str(args.million * 1_000_000),
            "--horizon",
            str(args.horizon),
            "--seed",
            str(args.seed),
            "--mode",
            args.mode,
        ]
        if args.plan:
            return launch([*flags, "--plan"])
        print(f"Generation 09   {folder}", flush=True)
        awake = os.name == "nt" and ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            return launch(flags)
        finally:
            if awake:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    jobs = list(schedule(args.driver, args.million, datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    print("Legacy driver queue  |  sequential training  |  no evaluation")
    for i, (family, budget, folder, _) in enumerate(jobs, 1):
        print(f"{i}. {LABELS[family]}   {budget}")
        if not args.plan:
            print(f"   {folder}")
    try:
        preflight(jobs)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    if args.plan:
        print("Preflight complete. No training started.")
        return

    awake = False
    if os.name == "nt":
        # Request system availability on this thread. Allow the display to sleep.
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if not awake:
            print("Windows could not block automatic sleep. Check power settings.")
    try:
        for i, (family, _, folder, cmd) in enumerate(jobs, 1):
            print(f"Starting {i}/{len(jobs)}   {LABELS[family]}", flush=True)
            result = subprocess.run(cmd, cwd=ROOT)
            if result.returncode or not (folder / "policy.pt").is_file():
                print(f"{LABELS[family]} did not complete. Check {folder}. Remaining jobs stopped.")
                raise SystemExit(result.returncode or 1)
            print(f"Saved {folder / 'policy.pt'}", flush=True)
    except KeyboardInterrupt:
        print("Training interrupted. Check the current run for latest.pt.")
        raise SystemExit(130)
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    print("Training complete. No evaluation or comparison was run.")


if __name__ == "__main__":
    main()
