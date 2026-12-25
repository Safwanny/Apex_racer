"""Small actor-head adaptation of the archived neural planners, with a retention loss."""
import json
import time

import numpy as np
import torch

from . import ROOT
from .circuits import TRAIN08
from .control import corridor
from .data12 import OUT, WEIGHTS, atomic, sha
from .masters08 import NEXT_DATA
from .network08 import Planner, actions, actions09, clone_loss, overlap_loss
from .plan11 import plan
from .planner08 import teach
from .search11 import store

SOURCES = {
    "ppo08": "20261217-143859-937321-ppo08/policy.pt",
    "ppo09": "20261217-211848-296822-ppo09/final.pt",
    "il09": "20261217-185616-590331-il09/policy.pt",
}


def sequences():
    xs, ys, shifts = [], [], []
    for name in TRAIN08:
        road, target = corridor(name, 0.), plan(name, "cem11", 0.)
        with np.load(NEXT_DATA / f"{name}.npz") as f:
            x, gates = f["x"], f["gate"].astype(int)
        y = np.stack([teach(road, target, i, obs, True) for i,obs in zip(gates,x)])
        n = len(road)
        delta = np.r_[0, (np.diff(gates)+n//2)%n-n//2]
        for j in range(0, len(x)-31, 32):
            xs.append(x[j:j+32])
            ys.append(y[j:j+32])
            shifts.append(delta[j:j+32])
    return tuple(torch.from_numpy(np.stack(arr)) for arr in (xs,ys,shifts))


def train(kind, source, samples):
    path = ROOT / "runs" / source
    key = f"legacy-{kind}-42"
    dest = WEIGHTS / f"{key}.pt"
    report = OUT / f"{key}.json"
    if report.exists():
        record = json.loads(report.read_text())
        if record["source_hash"] != sha(path) or sha(dest) != record["model"]:
            raise ValueError(f"{key} input or output changed")
        return
    torch.manual_seed(42)
    raw = torch.load(path, weights_only=True, map_location="cpu")
    if (raw["driver"],raw["horizon"],raw["mode"]) != (kind,800,"physics"):
        raise ValueError("Check legacy source settings")
    m = Planner()
    m.load_state_dict(raw["weights"])
    m.requires_grad_(False)
    m.actor.requires_grad_(True)
    project = actions if kind == "ppo08" else actions09
    x,y,shift = samples
    t = time.monotonic()
    with torch.no_grad():
        # Cache the frozen road and recurrent encoders for every pass.
        batches = []
        for batch in x.split(16):
            size, length, _ = batch.shape
            from .planner08 import BODY, NC
            z = m.road(batch[...,BODY:].reshape(size*length,-1,NC).transpose(1,2))
            z = z.reshape(size,length,-1)
            h,_ = m.memory(torch.cat((z, batch[...,:BODY]), -1))
            batch_features = torch.cat((h,z), -1)
            torch.testing.assert_close(m.actor(batch_features), m(batch)[0])
            batches.append(batch_features)
        features = torch.cat(batches)
        targets = project(m.actor(features))
    opt = torch.optim.AdamW(m.actor.parameters(), lr=3e-5)
    losses = []
    for _ in range(4):
        total = 0.
        for ix in torch.randperm(len(x)).split(24):
            pred = project(m.actor(features[ix]))
            reset = torch.zeros_like(shift[ix], dtype=torch.bool)
            loss = clone_loss(pred, y[ix]).mean() + 2*clone_loss(pred, targets[ix]).mean()
            loss += .6*overlap_loss(pred, x[ix], shift[ix], reset, ~reset)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.actor.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(ix)
        losses.append(total/len(x))
    raw["weights"] = m.state_dict()
    raw["adaptation_epochs"] = len(losses)
    atomic(dest, raw)
    store(report, dict(source=source, source_hash=sha(path), model=sha(dest), examples=len(x)*32,
                       losses=losses, seconds=round(time.monotonic()-t, 3), seed=42, finished=True))
    print(key, losses, flush=True)
