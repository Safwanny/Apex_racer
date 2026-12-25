"""Collect paired MPC-07 traces, or explicitly fit an independent imitation driver."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import ROOT
from .car import CONTROL
from .circuits import TRAIN08 as CIRCUITS
from .load import Load, low_priority, memory_guard
from .neural import save
from .strategy import FEATURES, Decision, features, road_preview
from .trial import Trial, sense

DATA = ROOT / "runs" / "mpc07-tum-masters"
CASES = {"dry": {}, "grip": {"grip": 0.86}, "recovery": {"disturbance": (5.0, 4.5)}}
ROLES = ("master", "start", "grip", "recovery")
SPLITS = {"train": (42, 83), "holdout": (17,)}
MASTER_WEIGHT = 3


def record(name, case, seed, count):
    """Run continuous MuJoCo laps. The teacher may adapt, the student sees no pace map."""
    t = Trial(name, "mpc07", seed=seed, memory=True, **CASES[case])
    p = t.pilot
    preview = road_preview(p.road)
    obs, pace = np.zeros_like(t.obs), np.ones(len(p.road))
    index, grip = -1, 1.0
    neutral = np.zeros(2, np.float32)
    for lap in range(1, count + 1):
        states, actions = [], []
        while len(t.results) < lap:
            # Reconstruct the student's inputs BEFORE each issued teacher command.
            index, grip = sense(obs, p.nav, *p.nav.motion(), p.road, index, pace, grip, "il07")
            states.append(features(obs, preview[index], neutral))
            actions.append(p.command())
            t.step(actions[-1], continuous=lap < count)
        f = t.rows[-1] if not t.outcome else np.asarray(t.frames)
        r = t.results[-1]
        role = ("start" if lap == 1 else "master") if case == "dry" else case
        row = dict(
            track=name,
            condition=case,
            seed=seed,
            role=role,
            lap=lap,
            outcome=r["outcome"],
            seconds=r["seconds"],
            lock_s=r["lock_s"],
            spin_s=r["spin_s"],
            peak_beta_deg=r["peak_beta_deg"],
            steering_travel_rad=round(float(np.abs(np.diff(f[:, 5])).sum()), 4),
            samples=len(actions),
        )
        yield row, np.asarray(states), np.asarray(actions, np.float32)
        if t.outcome:
            break


def eligible(row):
    if row["outcome"] != "lap":
        return False
    if row["role"] in ("master", "start"):
        return (
            float(row["lock_s"]) == 0
            and float(row["spin_s"]) == 0
            and float(row["peak_beta_deg"]) <= 10.0
        )
    return True


def select(candidates, role):
    valid = [item for item in candidates if item[0]["role"] == role and eligible(item[0])]
    if not valid:
        raise ValueError(f"No valid {role} lap for {candidates[0][0]['track']}")
    return min(
        valid, key=lambda a: (a[0]["seconds"], a[0]["peak_beta_deg"], a[0]["steering_travel_rad"])
    )


def collect_track(job):
    folder, name = job
    low_priority()
    memory_guard(1350)
    audit, selected = [], []
    for split, seeds in SPLITS.items():
        laps = []
        for seed in seeds:
            laps.extend(record(name, "dry", seed, 4 if split == "train" else 2))
        for case in ("grip", "recovery"):
            laps.extend(record(name, case, seeds[0], 1))
        for row, _, _ in laps:
            row.update(split=split, eligible=int(eligible(row)), selected=0)
            audit.append(row)
        for role in ROLES:
            row, x, y = select(laps, role)
            row["selected"] = 1
            file = folder / f"{name}-{role}-{split}.npz"
            np.savez_compressed(file, x=x, y=y)
            selected.append(
                dict(**row, file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            )
    return audit, selected


def write_table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def collect(folder):
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "manifest.csv").exists() or (folder / "candidates.csv").exists():
        raise ValueError("Choose a fresh collection folder")
    audit, selected = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for batch, chosen in pool.map(collect_track, [(folder, name) for name in CIRCUITS]):
            audit.extend(batch)
            selected.extend(chosen)
            print(chosen[0]["track"], "master lap", chosen[0]["seconds"], "s", flush=True)
    write_table(folder / "candidates.csv", audit)
    write_table(folder / "manifest.csv", selected)
    validate(folder)


def validate(folder):
    expected = {(name, role, split) for name in CIRCUITS for role in ROLES for split in SPLITS}
    with (folder / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        role, split = r["role"], r["split"]
        key = (r["track"], role, split)
        if (
            key not in expected
            or not eligible(r)
            or int(r["seed"]) not in SPLITS[split]
            or r["condition"] != ("dry" if role in ("master", "start") else role)
            or r["selected"] != "1"
            or r["file"] != "-".join(key) + ".npz"
            or (role == "master") != (int(r["lap"]) > 1)
        ):
            raise ValueError(f"Unexpected MPC demonstration {key}")
        expected.remove(key)
        path = folder / r["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Changed demonstration {path}")
        with np.load(path) as f:
            x, y = f["x"], f["y"]
        n = int(r["samples"])
        if (
            n < 128
            or not np.isclose(n * CONTROL, float(r["seconds"]), atol=1e-5, rtol=0)
            or x.dtype != np.float32
            or y.dtype != np.float32
            or x.shape != (n, FEATURES)
            or y.shape != (n, 2)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.abs(y).max() > 1
            or not np.array_equal(x[1:, 42], y[:-1, 1])
            or x[:, [50, 53, -2, -1]].any()
        ):
            raise ValueError(f"Invalid demonstration arrays {path}")
    if expected:
        raise ValueError(f"Missing MPC demonstrations: {sorted(expected)}")
    return rows


def sequences(folder, window=128):
    # Never concatenate across lap resets. Overlap the last block to cover the finish.
    xs, ys = [], []
    for r in validate(folder):
        if r["split"] != "train":
            continue
        with np.load(folder / r["file"]) as f:
            x, y = f["x"], f["y"]
        if len(x) < window:
            raise ValueError(r["file"])
        repeats = MASTER_WEIGHT if r["role"] == "master" else 1
        for i in range(0, len(x), window):
            j = min(i + window, len(x))
            xs.extend([x[j - window : j]] * repeats)
            ys.extend([y[j - window : j]] * repeats)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def fit(folder, out, epochs, seed):
    if (out / "settings.json").exists() or epochs < 1:
        raise ValueError("Choose a fresh training directory and positive epoch count.")
    x, y = sequences(folder)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    model = Decision("il07")
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                driver="il07",
                teacher="mpc07",
                master_weight=MASTER_WEIGHT,
                manifest_sha256=hashlib.sha256((folder / "manifest.csv").read_bytes()).hexdigest(),
                epochs=epochs,
                seed=seed,
                source=str(folder),
                training=tuple(CIRCUITS),
            ),
            indent=2,
        )
    )
    (out / "architecture.txt").write_text("il07")
    save(model, out / "initial.pt", 0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    with (out / "imitation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "steer_mae", "pedal_mae"])
        for epoch in range(epochs):
            memory_guard(1350)
            total = torch.zeros(2)
            for ii in torch.randperm(len(x)).split(32):
                pred, _, _ = model(x[ii], None)
                error = (pred - y[ii]).abs()
                total += error.detach().mean((0, 1)) * len(ii)
                loss = (4.0 * error[:, :, 0] + error[:, :, 1]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            save(model, out / "latest.pt", epoch + 1)
            row = [epoch + 1, *(total / len(x)).tolist()]
            writer.writerow(row)
            print(
                f"IL-07   epoch {epoch + 1:2d}/{epochs}   steering MAE {row[1]:.5f}   pedal MAE {row[2]:.5f}",
                flush=True,
            )
            f.flush()
    save(model, out / "policy.pt", epochs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["collect", "fit"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", default=30, type=int)
    args = parser.parse_args()
    low_priority()
    if args.operation == "collect":
        with Load("collection", args.data):
            collect(args.data)
    elif args.out is None:
        parser.error("Provide a new --out folder to fit IL-07")
    else:
        with Load("training", args.out):
            fit(args.data, args.out, args.epochs, 42)


if __name__ == "__main__":
    main()
