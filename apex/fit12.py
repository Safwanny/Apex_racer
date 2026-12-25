"""Paired, restartable fitting. No optimisation on validation states."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import policy12
from .circuits import VALID08
from .data12 import OUT, RUN, WEIGHTS, atomic, dataset, sha
from .policy12 import Policy, Stream, WARM, SCRATCH, AUX
from .school11 import course, validation
from .search11 import store


def rank(rows):
    return (sum(r["legal"] for r in rows.values()),
            sum(1 if r["legal"] else min(1., max(0., r["fraction"])) for r in rows.values()),
            -sum(r["seconds"] for r in rows.values() if r["legal"]))


def objective(model, data):
    x = data[..., :70]
    raw, aux, _ = model(x)
    loss = F.smooth_l1_loss(raw, data[..., 70:72], beta=.1)
    if model.variant in AUX:
        i = AUX[model.variant]
        loss = loss + .2*F.smooth_l1_loss(aux, data[..., i:i+4], beta=.1)
    if model.variant == "Smooth":
        # Penalise oscillation in requested steering angles, not the delta encoding.
        angle = raw[..., 0] + x[..., 5]/.08
        jerk = angle.diff(n=2, dim=1)
        loss = loss + .05*(jerk.square()*x[:, 2:, 2].square()).mean()
    return loss


def fit(variant, seed, data, val, epochs=8, scale=1., tag=None):
    key = tag or f"{variant}-{seed}"
    record, state, best = OUT/f"{key}.json", RUN/f"{key}.pt", WEIGHTS/f"{key}.pt"
    config = dict(variant=variant, seed=seed, epochs=epochs, scale=scale,
                  data=json.loads((OUT/"dataset.json").read_text())["sha256"],
                  source=[sha(Path(__file__)), sha(Path(policy12.__file__))])
    if record.exists():
        prior = json.loads(record.read_text())
        if prior["config"] != config:
            raise ValueError(f"{key} conflicts with saved study")
        if prior["finished"] and best.exists() and sha(best) == prior["model"]:
            return prior
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Policy(variant)
    warm = variant in WARM
    rates = [(.00006 if warm else .0015)*scale, (.0003 if warm else .0015)*scale]
    params = [p for n,p in model.named_parameters() if not n.startswith("body.") and p.requires_grad]
    opt = torch.optim.AdamW([dict(params=model.body.parameters(), lr=rates[0]),
                             dict(params=params, lr=rates[1])])
    history, best_weights, chosen = [], None, None
    if state.exists():
        old = torch.load(state, weights_only=True)
        if old["config"] != config:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(old["weights"])
        opt.load_state_dict(old["optimizer"])
        gen.set_state(old["rng"])
        torch.set_rng_state(old["torch"])
        history, best_weights, chosen = old["history"], old["best"], old["chosen"]
    started = time.monotonic()
    elapsed = history[-1]["elapsed"] if history else 0
    for epoch in range(len(history)+1, epochs+1):
        model.train()
        losses = []
        for g, lr in zip(opt.param_groups, rates):
            g["lr"] = lr*(1 if epoch <= epochs//2 else .3)
        for indices in torch.randperm(len(data), generator=gen).split(16):
            loss = objective(model, data[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        rows = validation(Stream(model), val)
        if chosen is None or rank(rows) > rank(history[chosen-1]["validation"]):
            best_weights = copy.deepcopy(model.state_dict())
            chosen = epoch
        history.append(dict(epoch=epoch, loss=sum(losses)/len(losses), validation=rows,
                            elapsed=round(elapsed+time.monotonic()-started, 3)))
        atomic(state, dict(config=config, weights=model.state_dict(), optimizer=opt.state_dict(),
                           history=history, torch=torch.get_rng_state(), rng=gen.get_state(),
                           chosen=chosen, best=best_weights))
        store(record, dict(config=config, history=history, finished=False))
        print(key, epoch, rank(rows), history[-1]["elapsed"], flush=True)
    atomic(best, dict(variant=variant, seed=seed, epoch=chosen, weights=best_weights))
    result = dict(config=config, history=history, selected=chosen, model=sha(best), finished=True,
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  actor_parameters=sum(p.numel() for n,p in model.named_parameters()
                                       if not n.startswith("aux.")))
    store(record, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", choices=WARM+SCRATCH, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = dataset()
    val = {n:course(n) for n in VALID08}
    for v in args.variants:
        fit(v, args.seed, data, val)
