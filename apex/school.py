"""On-policy clipped recurrent PPO. GP-only training with optional full-roster scaling runs."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .circuits import CIRCUITS
from .load import Load, low_priority, memory_guard
from .neural import BUNDLED, WIDTH, Net, load_model, save
from .rollout import Fleet, fill
from .strategy import HOLD, Decision, DecisionFleet, load_decision
from .track import TRAIN, VALIDATION

CHUNK = 64
GAMMA = 0.998
GAE = 0.99
HORIZON = 1024


@torch.no_grad()
def validate(model, all_gp=False):
    """Independent noise stream. All-GP scores measure familiar tracks."""
    names = tuple(CIRCUITS) if all_gp else VALIDATION
    f = Fleet(len(names) * 2 if all_gp else len(names) * 4, 61, model.kind == "hybrid", names)
    length = np.zeros(f.count)
    for b in range(f.count):
        n = b % len(names)
        g = f.geometry[n]
        length[b] = g[-1, 4] + g[-1, 5]
        i = 0 if all_gp else int(len(g) * b / f.count)
        st = f.states[b]
        st[:] = 0.0
        st[:2] = g[i, :2]
        st[2] = math.atan2(g[i, 3], g[i, 2])
        speed = 24.0 if b and not all_gp else 0.0
        st[3:5] = g[i, 2:4] * speed
        st[6:10] = speed / 0.32
        st[29] = n
        st[30:34] = [i, 0.86 if all_gp and b >= len(names) else 1.0, 900.0, g[i, 4]]
        st[35:37] = i
        st[39] = st[42] = st[45] = st[47] = 1.0
        fill(st, g, f.roads[n], f.plans[n], f.obs[b], np.zeros(22), f.hybrid, f.mem[b])
    active = np.ones(f.count, bool)
    best = np.zeros(f.count)
    ticks = np.zeros(f.count)
    h = None
    for _ in range(6000):
        actions, _, h = model(torch.from_numpy(f.obs)[:, None], h)
        _, alive = f.step(actions[:, 0].numpy(), 0.0)
        ticks += active
        valid = active & (alive > 0) & (f.states[:, 40] == 0)
        best[valid] = np.maximum(
            best[valid], f.states[valid, 34] / length[valid] + f.states[valid, 44]
        )
        active = valid & (best < 1.0)
        if not active.any():
            break
    laps = int((best >= 1.0).sum())
    if all_gp:
        return (
            laps,
            round(float(200 * np.minimum(best, 1.0).sum() - 0.04 * ticks[best >= 1.0].sum()), 4),
            best,
            ticks,
        )
    return laps, round(
        float(np.minimum(1.0, best).sum() * 200 - np.sum(0.04 * ticks * (best >= 1.0))), 4
    )


def review(model, out, step):
    laps, score, progress, ticks = validate(model, True)
    with (out / "evaluation.csv").open("a", newline="") as stream:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["step", "track", "grip", "legal", "progress", "lap_s"])
        for i, name in enumerate(tuple(CIRCUITS) * 2):
            valid = progress[i] >= 1
            writer.writerow(
                [
                    step,
                    name,
                    1 if i < len(CIRCUITS) else 0.86,
                    int(valid),
                    round(min(1.0, progress[i]), 5),
                    round(0.04 * ticks[i], 2) if valid else "",
                ]
            )
    return laps, score


def rollout_progress(done, target, capacity):
    """Anneal over complete batches even when early terminations shorten decisions."""
    return min(1.0, done / max(1, target - capacity))


def train(model, opts):
    batch = opts.envs
    racing = model.kind == "ppo07"
    gamma, gae = (GAMMA**HOLD, 0.97) if racing else (GAMMA, GAE)
    f = Fleet(
        batch,
        opts.seed,
        model.kind == "hybrid",
        tuple(CIRCUITS) if opts.all_gp else TRAIN,
        race=racing,
    )
    if racing:
        f = DecisionFleet(model, f, GAMMA)
    if opts.driver == "ppo" and opts.explore and not opts.init:
        from .explore import initialize

        initialize(model, f, opts)
    groups = (
        [
            dict(params=model.lateral.parameters(), lr=0.0020),
            dict(params=model.longitudinal.parameters(), lr=0.008),
            dict(
                params=[
                    *model.body.parameters(),
                    *model.gru.parameters(),
                    *model.output.parameters(),
                ],
                lr=0.00048,
            ),
            dict(params=model.value.parameters(), lr=0.003),
        ]
        if not racing
        else [
            dict(
                params=[
                    *model.body.parameters(),
                    *model.gru.parameters(),
                    *model.output.parameters(),
                ],
                lr=0.00022,
            ),
            dict(params=model.value.parameters(), lr=0.001),
        ]
    )
    opt = torch.optim.Adam(groups, eps=1.0e-5)
    rates = [group["lr"] for group in opt.param_groups]
    rounds = math.ceil(opts.steps / (batch * HORIZON))
    target = opts.control_steps or rounds * batch * HORIZON
    capacity = batch * HORIZON * (HOLD if opts.control_steps else 1)
    h = torch.zeros(1, batch, WIDTH)
    best = (-1, -1e10)
    if opts.train_only:
        psutil.cpu_percent()
        last_report = -15.0
    elif opts.all_gp:
        best = review(model, opts.out, 0)
        save(model, opts.out / "policy.pt", 0)
        (opts.out / "selected.txt").write_text("0")
    start = time.monotonic()
    shape = (HORIZON, batch)
    states = torch.empty(*shape, f.obs.shape[1])
    h0 = torch.empty(*shape, WIDTH)
    actions = torch.empty(*shape, 2)
    logp, values, rewards, alive = [torch.empty(shape) for _ in range(4)]

    def lp(a, mu):
        return -0.5 * ((a - mu) / sd).square().sum(-1)

    with (opts.out / "learning.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step",
                "elapsed_s",
                "avg_reward",
                "walls",
                "cuts",
                "laps",
                "rejoins",
                "disturbed",
                "clip_fraction",
                "val_laps",
                "val_score",
                "offset_sd" if racing else "steer_sd",
                "pedal_sd" if not racing else "pedal_adjustment_sd",
                "control_ticks",
            ]
        )
        epoch = done = 0
        while done < target:
            memory_guard(1350)
            progress = rollout_progress(done, target, capacity)
            stage = min(1.0, progress * 2.0) if not opts.init else 1.0
            sd = torch.tensor([0.05 - 0.042 * progress, 0.18 - 0.14 * progress])
            if opts.driver == "hybrid":
                sd[0] *= 2.2
            if opts.init or (opts.driver == "ppo" and opts.explore):
                sd *= 0.45
            if racing:
                sd = torch.tensor([0.30 - 0.245 * progress, 0.28 - 0.22 * progress])
                stage = 1.0
            f.stats[:] = 0.0
            for rate, group in zip(rates, opt.param_groups):
                group["lr"] = (
                    rate
                    * (1.0 - 0.77 * progress)
                    * (
                        1.0
                        if racing
                        else (
                            0.15 if opts.init or (opts.driver == "ppo" and opts.explore) else 0.55
                        )
                    )
                )
            torch.set_num_threads(1)
            with torch.no_grad():
                for j in range(HORIZON):
                    states[j] = torch.from_numpy(f.obs)
                    h0[j] = h[0]
                    mu, v, h = model(states[j, :, None], h)
                    actions[j] = mu[:, 0] + sd * torch.randn(batch, 2)
                    logp[j] = lp(actions[j], mu[:, 0])
                    values[j] = v[:, 0]
                    r, mask = f.step(actions[j].numpy(), stage)
                    rewards[j] = torch.from_numpy(r)
                    alive[j] = torch.from_numpy(mask)
                    h *= alive[j][None, :, None]
                future = model(torch.from_numpy(f.obs)[:, None], h)[1][:, 0]
                adv = torch.zeros_like(values)
                a = 0.0
                for j in reversed(range(HORIZON)):
                    a = rewards[j] + gamma * alive[j] * (future + gae * a) - values[j]
                    adv[j] = a
                    future = values[j]
                returns = adv + values
                adv = (adv - adv.mean()) / (adv.std() + 1.0e-6)
            chunks = []
            for b in range(batch):
                j = 0
                for end in [*list(np.flatnonzero(alive[:, b].numpy() == 0) + 1), HORIZON]:
                    while j < end:
                        chunks.append((b, j, min(CHUNK, end - j)))
                        j += CHUNK
                    j = int(end)
            chunks = torch.tensor(chunks, dtype=torch.long)
            torch.set_num_threads(opts.threads)
            clipped = []
            for _ in range(4):
                for batch_ix in torch.randperm(len(chunks)).split(48):
                    b, j, n = chunks[batch_ix].T
                    ticks = torch.arange(CHUNK)
                    mask = ticks[None, :] < n[:, None]
                    ix = ((j[:, None] + ticks).clamp(max=HORIZON - 1), b[:, None])
                    m, v, _ = model(states[ix], h0[j, b][None])
                    ratio = (lp(actions[ix], m) - logp[ix]).clamp(-8, 8).exp()
                    gain = torch.minimum(ratio * adv[ix], ratio.clamp(0.82, 1.18) * adv[ix])
                    loss = -gain[mask].mean() + 0.1 * torch.nn.functional.smooth_l1_loss(
                        v[mask], returns[ix][mask]
                    )
                    clipped.append(float(((ratio[mask] - 1).abs() > 0.18).float().mean()))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            step = (epoch + 1) * HORIZON * batch
            save(model, opts.out / "latest.pt", step)
            laps, score = "", ""
            previous = done
            done = f.elapsed if opts.control_steps else step
            finished = done >= target
            interval = 50000 if racing and not opts.control_steps else 500000
            check = (
                (done // interval != previous // interval)
                if opts.all_gp
                else (epoch == 0 or (epoch + 1) % max(4, rounds // 8) == 0)
            )
            if opts.train_only:
                if check or finished:
                    save(model, opts.out / f"step-{step:09d}.pt", step)
                if finished:
                    save(model, opts.out / "policy.pt", step)
            elif check or finished:
                torch.set_num_threads(1)
                if opts.all_gp:
                    save(model, opts.out / f"step-{step:09d}.pt", step)
                    laps, score = review(model, opts.out, step)
                else:
                    laps, score = validate(model)
                if (laps, score) > best:
                    best = laps, score
                    save(model, opts.out / "policy.pt", step)
                    (opts.out / "selected.txt").write_text(str(step))
            row = [
                step,
                round(time.monotonic() - start, 1),
                round(float(rewards.mean()), 6),
                *map(int, f.stats),
                round(float(np.mean(clipped)), 4),
                laps,
                score,
                *np.round(sd.numpy(), 4).tolist(),
                f.elapsed if racing else step,
            ]
            writer.writerow(row)
            stream.flush()
            if opts.train_only:
                elapsed = time.monotonic() - start
                if elapsed - last_report >= 15 or finished:
                    last_report = elapsed
                    rate = done / max(0.001, elapsed)
                    eta = max(0, target - done) / rate
                    unit = "control ticks" if opts.control_steps else "steps"
                    print(
                        f"{time.strftime('%H:%M:%S')}  {min(100, 100 * done / target):6.2f}%  "
                        f"{done:,} {unit}  {rate:,.0f}/s  remaining {int(eta // 3600)}h {int(eta // 60) % 60:02d}m  "
                        f"CPU {psutil.cpu_percent():.0f}%  free RAM {psutil.virtual_memory().available / 2**30:.1f} GiB  "
                        f"reward/decision {row[2]:+.4f}",
                        flush=True,
                    )
            elif epoch % 5 == 0 or laps != "":
                print(row[:-2], flush=True)
            epoch += 1


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--driver", choices=["ppo", "hybrid", "ppo07"], default="ppo")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=2097152)
    budget.add_argument(
        "--control-steps",
        type=int,
        help="PPO-07 active 25 Hz ticks, rounded up to a complete rollout",
    )
    p.add_argument("--explore", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--init", type=Path)
    p.add_argument(
        "--all-gp", action="store_true", help="Continue standalone PPO on all TUM F1 circuits"
    )
    p.add_argument(
        "--train-only",
        action="store_true",
        help="Save final weights and snapshots without evaluation",
    )
    a = p.parse_args(argv)
    racing = a.driver == "ppo07"
    if a.control_steps is not None:
        if not racing or a.control_steps < 1:
            p.error("--control-steps requires PPO-07 and a positive tick budget")
        # Lower bound only. Episodes may terminate before all HOLD ticks run.
        a.steps = math.ceil(a.control_steps / HOLD)
    if racing:
        a.all_gp = a.train_only = True
        a.explore = 0
        print(
            "PPO-07 / line decisions every 0.4 s, frozen 100M PPO controls at 25 Hz. No evaluation."
        )
    if a.train_only and not a.all_gp:
        p.error("--train-only requires --all-gp")
    if a.all_gp and not racing:
        if a.driver != "ppo":
            p.error("--all-gp is for standalone PPO")
        a.init = a.init or BUNDLED["ppo"]
        a.explore = 0
    if a.explore < 0 or min(a.threads, a.steps, a.envs) < 1 or (a.out / "settings.json").exists():
        p.error("Choose a fresh training directory and positive sizes")
    low_priority()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    with Load("training", a.out):
        (a.out / "settings.json").write_text(
            json.dumps(
                dict(
                    **vars(a),
                    training=tuple(CIRCUITS) if a.all_gp else TRAIN,
                    validation=()
                    if a.train_only
                    else (tuple(CIRCUITS) if a.all_gp else VALIDATION),
                    horizon=HORIZON,
                    gamma=GAMMA**HOLD if racing else GAMMA,
                    gae=0.97 if racing else GAE,
                    hold=HOLD if racing else 1,
                    chunk=CHUNK,
                ),
                default=str,
                indent=2,
            )
        )
        (a.out / "architecture.txt").write_text(a.driver)
        if racing:
            model = load_decision(a.driver, a.init).train() if a.init else Decision(a.driver)
        else:
            model = load_model(a.init, a.driver) if a.init else Net(a.driver)
        save(model, a.out / "initial.pt", 0)
        train(model, a)


if __name__ == "__main__":
    main()
