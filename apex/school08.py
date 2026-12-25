"""Train trajectory imitation first, then recurrent PPO on clean dry GP circuits."""

import argparse
import copy
import csv
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import ROOT
from .circuits import TRAIN08, UNSEEN08, VALID08
from .fleet08 import Fleet
from .load import Load, low_priority, memory_guard
from .masters08 import NEXT_DATA as DATA
from .masters08 import verify
from .network08 import (
    HIDDEN,
    Planner,
    clone_loss,
    mirrored,
    overlap_loss,
    policy,
    save,
)
from .network08 import (
    actions09 as actions,
)
from .planner08 import BODY, HOLD, MODES, NA, NL, Controller, maps
from .steering import high_speed
from .trial import Trial

WINDOW = 32
BATCH = 16
ROLLOUT = 128
GAMMA = 0.998


def log(path, **row):
    first = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        if first:
            writer.writeheader()
        writer.writerow(row)


def examples(config):
    xs, ys, shifts = [], [], []
    for name in TRAIN08:
        with np.load(DATA / f"{name}.npz") as a:
            x, y = a["x"], a["y"]
            x[:, BODY:] = maps(name, config.horizon, config.mode)[a["gate"], BODY:]
            x[:, 16:18] = maps(name, config.horizon, config.mode)[a["gate"], 16:18]
            n = len(maps(name, config.horizon, config.mode))
            delta = np.r_[0, (np.diff(a["gate"].astype(int)) + n // 2) % n - n // 2]
            # The standing start and flying lap form one continuous sequence.
            for j in [*range(0, len(x) - WINDOW, WINDOW // 2), len(x) - WINDOW]:
                xs.append(x[j : j + WINDOW])
                ys.append(y[j : j + WINDOW])
                shifts.append(delta[j : j + WINDOW])
    return (
        torch.tensor(np.asarray(xs)),
        torch.tensor(np.asarray(ys)),
        torch.zeros((len(xs), WINDOW), dtype=torch.bool),
        torch.tensor(np.asarray(shifts)),
    )


def fit(model, data, epochs, folder, stage):
    x, y, resets, shifts = data
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009 if stage == 0 else 0.00025)
    for epoch in range(epochs):
        memory_guard()
        losses = []
        for idx in torch.randperm(len(x)).split(32):
            a, b = x[idx], y[idx]
            am, bm = mirrored(a, b)
            reset = resets[idx].repeat(2, 1)
            z, _, _ = model(torch.cat([a, am]), reset=reset if reset.any() else None)
            prediction = actions(z)
            loss = clone_loss(prediction, torch.cat([b, bm])).mean()
            loss += 0.6 * overlap_loss(
                prediction,
                torch.cat([a, am]),
                shifts[idx].repeat(2, 1),
                reset,
                torch.ones_like(reset),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        log(folder / "imitation.csv", stage=stage, epoch=epoch + 1, loss=np.mean(losses))
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"IL-09   stage {stage}   epoch {epoch + 1}/{epochs}   loss {np.mean(losses):.5f}",
                flush=True,
            )


@torch.no_grad()
def dagger(model, fleet, steps=512):
    """Student commands all five ticks. Keep failures and reset recurrent state after terminal transitions."""
    h = None
    xs, ys, alive, shifts = [], [], [], []
    for _ in range(steps):
        x = torch.tensor(fleet.x)
        xs.append(x)
        shifts.append(torch.tensor(fleet.state[:, 40], dtype=torch.long))
        ys.append(torch.tensor(fleet.targets))
        z, _, h = model(x[:, None], h)
        _, _, done, _ = fleet.step(actions(z[:, 0]).numpy(), len(x) * HOLD)
        mask = torch.from_numpy(done == 0)
        alive.append(mask)
        h *= mask[None, :, None]
    x, y, m = map(torch.stack, (xs, ys, alive))
    reset = torch.zeros_like(m)
    reset[1:] = ~m[:-1]
    chunks = tuple(a.unfold(0, WINDOW, WINDOW // 2).transpose(2, 3).flatten(0, 1) for a in (x, y))
    batch = (*chunks, reset.unfold(0, WINDOW, WINDOW // 2).flatten(0, 1))
    if not fleet.continuous:
        return batch
    return (*batch, torch.stack(shifts).unfold(0, WINDOW, WINDOW // 2).flatten(0, 1))


def aggregate(a, b):
    return tuple(torch.cat([old, new]) for old, new in zip(a, b))


@lru_cache(maxsize=4)
def baseline(name):
    if name not in VALID08:
        raise ValueError("Only validation laps may select checkpoints")
    path = ROOT / "results/gp09/mpc08/traces" / f"mpc08-{name}.npz"
    with np.load(path) as a:
        if str(a["outcome"]) != "lap" or str(a["track"]) != name:
            raise ValueError("Bad reference")
        frames = a["frames"]
    return frames[-1, 0], control_rates(frames), high_speed(frames)


def control_rates(frames):
    return np.sqrt(np.mean((np.diff(frames[:, 5:7], axis=0) / 0.04) ** 2, axis=0))


def ranking(legal, violations, failures, excess, mean_gap):
    # Tolerate small numerical and driving differences inside the control budget.
    # Do not let a few milliseconds dominate a severe oscillation.
    return (legal, -failures, -violations, -round(excess, 3), -round(mean_gap, 5))


@torch.no_grad()
def validate(model, config, folder, step):
    threads = torch.get_num_threads()
    training = model.training
    try:
        torch.set_num_threads(1)
        model.eval()
        return validation_laps(model, config, folder, step)
    finally:
        model.train(training)
        torch.set_num_threads(threads)


def validation_laps(model, config, folder, step):
    """No training data from this route. Evaluate in MuJoCo, not the fast approximation."""
    legal = 0
    gaps = []
    rough = []
    failures = violations = 0
    for name in VALID08:
        t = Trial(name, "mpc08", clean=True)
        t.pilot.plan = None
        t.pilot.planner = Controller(
            name, policy(model, True), config.horizon, config.mode, continuous=True
        )
        while not t.outcome:
            t.step()
        ref, ref_rates, fast_ref = baseline(name)
        secs = t.results[0]["seconds"]
        rates = control_rates(np.asarray(t.frames))
        violations += t.strikes
        failures += int(t.outcome not in ("lap", "off track"))
        excess = np.maximum(0.0, rates / ref_rates - [1.35, 1.25])
        fast = high_speed(np.asarray(t.frames))
        # Also screen for fast chatter that a full-lap RMS can hide.
        speed_excess = sum(
            max(0.0, fast[k] / max(fast_ref[k], floor) - 1.5)
            for k, floor in (("fast_rate_deg_s", 1.0), ("fast_accel_deg_s2", 15.0))
        )
        rough.append(float(excess.sum()) + speed_excess)
        ok = t.outcome == "lap"
        if ok:
            legal += 1
            gaps.append(secs / ref - 1.0)

        log(
            folder / "validation.csv",
            step=step,
            track=name,
            outcome=t.outcome,
            seconds=secs,
            gap_pct=round(100 * (secs / ref - 1.0), 3) if ok else "",
            steer_rms=rates[0],
            pedal_rms=rates[1],
            spin_s=t.spin,
            lock_s=t.lock,
            violations=t.strikes,
            control_excess=rough[-1],
            **fast,
        )
    worst = max(gaps, default=float("inf"))
    avg = float(np.mean(gaps)) if gaps else float("inf")
    report = f"mean legal gap {avg:.2%}   worst {worst:.2%}" if gaps else "no valid lap times"
    print(f"Validation   {legal}/{len(VALID08)} legal   {report}", flush=True)
    return ranking(legal, violations, failures, sum(rough), avg), worst


def imitation(model, config, folder, fleet):
    data = examples(config)
    fit(model, data, 100, folder, 0)
    best = None
    for stage in range(1, 9):
        memory_guard()
        data = aggregate(data, dagger(model, fleet))
        fit(model, data, 20, folder, stage)
        save(folder / "latest.pt", model, "il09", config, stage)
        score, worst = validate(model, config, folder, stage)
        # Select by the same legal, smooth, fast criteria as the RL checkpoints.
        rank = score
        if best is None or rank > best:
            best = rank
            chosen = copy.deepcopy(model.state_dict())
            chosen_stage = stage
    model.load_state_dict(chosen)
    save(folder / "policy.pt", model, "il09", config, chosen_stage)
    (folder / "selected.txt").write_text(str(chosen_stage))


def gae(r, v, done, ticks, last):
    adv = torch.zeros_like(r)
    tail = 0.0
    for j in reversed(range(len(r))):
        gamma = (GAMMA ** ticks[j]) * (done[j] == 0)
        valid = ticks[j] > 0
        delta = r[j] + gamma * last - v[j]
        tail = adv[j] = torch.where(valid, delta + gamma * 0.95 * tail, 0.0)
        last = torch.where(valid, v[j], last)
    return adv, adv + v


def deviation(explore):
    # Latent knot noise, in normalized path / speed coordinates.
    sd = torch.full((NA,), explore)
    sd[NL + 1 :] *= 3
    return sd


def likelihood(z, mean, sd):
    # Constant terms cancel because noise is frozen within a PPO update.
    return -0.5 * ((z - mean) / sd).square().sum(-1)


@torch.no_grad()
def collect(model, fleet, h, budget, sd, penalty, steps=ROLLOUT, episodes=None):
    batches = []
    for _ in range(steps):
        if budget <= 0:
            break
        x = torch.tensor(fleet.x)
        teacher = torch.tensor(fleet.targets)
        shift = torch.tensor(fleet.state[:, 40], dtype=torch.long)
        before = h[0]
        mean, val, h = model(x[:, None], h)
        z = mean[:, 0] + torch.randn_like(mean[:, 0]) * sd
        ll = likelihood(z, mean[:, 0], sd)
        if episodes is not None:
            which = fleet.which.copy()
        r, cost, done, ticks = fleet.step(actions(z).numpy(), budget, penalty)
        if episodes is not None:
            episodes.add(which, r, done, ticks)
        budget -= int(ticks.sum())
        h = h * torch.from_numpy(done == 0)[None, :, None]
        batches.append(
            (
                x,
                teacher,
                before,
                shift,
                z,
                val[:, 0],
                ll,
                *map(torch.from_numpy, (r, cost, done, ticks)),
            )
        )
    x, y, hidden, shift, z, v, ll, r, cost, done, ticks = map(torch.stack, zip(*batches))
    _, last, _ = model(torch.tensor(fleet.x)[:, None], h)
    adv, ret = gae(r, v, done, ticks, last[:, 0])
    valid = ticks > 0
    adv = (adv - adv[valid].mean()) / (adv[valid].std(unbiased=False) + 1e-6)
    reset = torch.zeros_like(valid)
    reset[1:] = done[:-1] != 0
    metrics = dict(
        steps=int(ticks.sum()),
        reward=float(r.sum() / ticks.sum()),
        cost=float(cost.sum()),
        failures=int((done == 2).sum()),
        laps=int((done == 1).sum()),
        invalid=int((done == 3).sum()),
    )
    # Keep sequence order and the actual initial state of every truncated chunk.
    chunks = []
    for j in range(0, len(r), WINDOW):
        chunk = [
            t[j : j + WINDOW].transpose(0, 1) for t in (x, y, z, ll, adv, ret, reset, valid, shift)
        ]
        chunks.append((hidden[j : j + 1], *chunk))
    return chunks, h, metrics


def objective(model, chunk, sd, anchor):
    h, x, y, z, old, adv, ret, reset, valid, shift = chunk
    mean, val, _ = model(x, h, reset)
    diff = (likelihood(z, mean, sd) - old)[valid]
    ratio = diff.clamp(-20, 20).exp()
    pg = -torch.minimum(ratio * adv[valid], ratio.clamp(0.85, 1.15) * adv[valid]).mean()
    value = (val[valid] - ret[valid]).square().mean()
    prediction = actions(mean)
    aux = clone_loss(prediction, y)[valid].mean()
    continuity = overlap_loss(prediction, x, shift, reset, valid)
    return pg + 0.25 * value + anchor * aux + 1.5 * continuity, (ratio - 1 - diff).mean().detach()


class Episodes:
    """Keep unfinished returns across PPO rollout boundaries. Log only complete episodes."""

    def __init__(self, folder, fleet):
        self.path = folder / "episodes.csv"
        self.names = [c.t.name for c in fleet.courses]
        self.total = 0
        self.rewards = np.zeros(len(fleet.x))
        self.ticks = np.zeros(len(fleet.x), dtype=np.int64)
        self.pending = []

    def add(self, which, rewards, done, ticks):
        self.rewards += rewards
        self.ticks += ticks.astype(np.int64)
        self.total += int(ticks.sum())
        for j in np.flatnonzero(done):
            self.pending.append(
                (
                    self.total,
                    self.names[which[j]],
                    self.rewards[j],
                    self.ticks[j],
                    ("", "lap", "failed", "invalid")[int(done[j])],
                )
            )
            self.ticks[j] = self.rewards[j] = 0

    def flush(self):
        if not self.pending:
            return
        with self.path.open("a", newline="") as out:
            w = csv.writer(out)
            if not out.tell():
                w.writerow(("step", "track", "reward", "ticks", "outcome"))
            w.writerows(self.pending)
        self.pending = []


def ppo(model, config, folder, fleet):
    episodes = Episodes(folder, fleet)
    actor = [p for k, p in model.named_parameters() if not k.startswith("critic.")]
    opt = torch.optim.Adam(
        [dict(params=actor, lr=2e-6), dict(params=model.critic.parameters(), lr=3e-4)], eps=1e-5
    )
    h = torch.zeros(1, BATCH, HIDDEN)
    start = time.monotonic()
    ticks = iteration = 0
    interval = min(5_000_000, max(1, config.steps // getattr(config, "checks", 20)))
    check = interval
    noise = 0.012
    penalty = 2.0
    # Preserve the selected imitation baseline if reinforcement makes it worse.
    best, _ = validate(model, config, folder, 0)
    save(folder / "best.pt", model, "ppo09", config, 0)
    while ticks < config.steps:
        memory_guard()
        applied_penalty = penalty
        sd = deviation(noise)
        chunks, h, m = collect(
            model, fleet, h, config.steps - ticks, sd, penalty, episodes=episodes
        )
        episodes.flush()
        ticks += m["steps"]
        iteration += 1
        anchor = max(0.25, 2.0 * (1 - ticks / (config.steps * 0.5)))
        for _ in range(3):
            kl = 0.0
            opt.zero_grad(set_to_none=True)
            for batch in chunks:
                loss, div = objective(model, batch, sd, anchor)
                kl += float(div) / len(chunks)
                (loss / len(chunks)).backward()
            if kl > 0.025:
                break
            torch.nn.utils.clip_grad_norm_(actor, 0.5, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        rate = opt.param_groups[0]
        rate["lr"] = min(
            1e-5, max(1e-8, rate["lr"] * (0.65 if kl > 0.025 else 1.08 if kl < 0.005 else 1.0))
        )
        violations = m["cost"] * 1000 / m["steps"]
        penalty = float(np.clip(penalty + 0.03 * (violations - 0.05), 0.5, 8))
        noise = float(
            np.clip(
                noise * (0.97 if m["failures"] or violations > 0.2 else 1.01 if m["laps"] else 1.0),
                0.003,
                0.024,
            )
        )
        elapsed = time.monotonic() - start
        log(
            folder / "learning.csv",
            step=ticks,
            avg_reward=m["reward"],
            rollout_ticks=m["steps"],
            imitation_weight=anchor,
            applied_penalty=applied_penalty,
            elapsed_s=round(elapsed, 2),
            cost=m["cost"],
            legal=m["laps"],
            invalid=m["invalid"],
            failures=m["failures"],
            penalty=penalty,
            noise=noise,
            kl=kl,
            lr=rate["lr"],
        )
        if iteration % 10 == 0 or iteration == 1 or ticks == config.steps:
            eta = (config.steps - ticks) * elapsed / ticks / 3600
            print(
                f"PPO-09   {ticks:,}/{config.steps:,} control steps   {ticks / elapsed:,.0f}/s   ETA {eta:.2f} h   noise {noise:.4f}   KL {kl:.4f}",
                flush=True,
            )
        if iteration % 50 == 0 or ticks == config.steps:
            save(folder / "latest.pt", model, "ppo09", config, ticks)
        if ticks >= check or ticks == config.steps:
            save(folder / f"step-{ticks}.pt", model, "ppo09", config, ticks)
            rank, _ = validate(model, config, folder, ticks)
            if rank > best:
                best = rank
                save(folder / "best.pt", model, "ppo09", config, ticks)
            check += interval
    save(folder / "final.pt", model, "ppo09", config, ticks)
    (folder / "best.pt").replace(folder / "policy.pt")
    selected = torch.load(folder / "policy.pt", weights_only=True)["control_steps"]
    (folder / "selected.txt").write_text(str(selected))
    print(
        f"Finished {ticks:,} steps. Selected {selected:,}. Zero means IL retained. Unseen evaluation is separate."
    )


def preflight(config):
    memory_guard(1350)
    scales = verify(DATA)
    for name in VALID08:
        baseline(name)
    if set(TRAIN08) & set(VALID08 + UNSEEN08) or set(VALID08) & set(UNSEEN08):
        raise ValueError("Map overlap")
    print(f"{len(TRAIN08)} training circuits   MPC-08 demonstrations + student recovery")
    print(
        f"Selection   {len(VALID08)} validation circuits. Legality, control stability, then pace."
    )
    if config.stage == "ppo":
        print(
            f"{config.steps:,} control steps   {config.horizon} m {config.mode} preview   {len(UNSEEN08)} unseen circuits excluded"
        )
    return scales


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--horizon", type=int, choices=(150, 350, 800), default=800)
    p.add_argument("--mode", choices=MODES, default="physics")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage", choices=("il", "ppo"), default="ppo")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args(argv)
    if a.steps < 1:
        p.error("Positive budget required")
    scales = preflight(a)
    from .drivers import latest_imitation

    source = None
    driver = a.stage + "09"
    if a.stage == "ppo":
        source = latest_imitation(a.horizon, a.mode)
        if source is None:
            msg = "No matching IL-09 checkpoint. Run Train-IL.cmd first with the same horizon and mode."
            if not a.plan:
                p.error(msg)
            print(msg)
        else:
            print("Starting weights", source)
            weights = torch.load(source, map_location="cpu", weights_only=True)
            if (
                weights["driver"] != "il09"
                or weights["format"] != 9
                or weights["mode"] != a.mode
                or weights["horizon"] != a.horizon
            ):
                p.error("Incompatible IL-09 checkpoint")
            Planner().load_state_dict(weights["weights"])
    print("Selected stage only:", a.stage.upper() + "-09")
    if a.plan:
        print("Preflight complete. No training started.")
        return
    low_priority()
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    folder = a.out
    (folder / "architecture.txt").write_text(driver)
    (folder / "settings.json").write_text(
        json.dumps(
            dict(
                driver=driver,
                initial_checkpoint=str(source.relative_to(ROOT)) if source else None,
                steps=a.steps if driver == "ppo09" else 0,
                training=TRAIN08,
                validation=VALID08,
                unseen=UNSEEN08,
                horizon=a.horizon,
                mode=a.mode,
                seed=a.seed,
                clean=True,
            ),
            indent=2,
        )
    )
    with Load("generation09", a.out):
        fleet = Fleet(BATCH, a.seed, scales, a.horizon, a.mode, continuous=True)
        model = Planner()
        if a.stage == "il":
            imitation(model, a, a.out, fleet)
            print("IL-09 complete", a.out / "policy.pt")
            return
        model.load_state_dict(weights["weights"])
        ppo(model, a, a.out, fleet)


if __name__ == "__main__":
    main()
