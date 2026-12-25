"""Diagnostic only. Can an independent neural pedal head fix the first control failures?"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .direct11 import SIZE, load
from .school11 import TRAIN08, VALID08, course, collect, validation, rank
from .plan11 import OUT
from .trial import Trial
from .report11 import write
from .circuits import ROSTER
from .planning import geometry
from scipy.ndimage import gaussian_filter1d
from .rules import outside
from .search11 import store


class PedalStudy(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = load("il11").requires_grad_(False)
        self.pedal = nn.Sequential(
            nn.Linear(SIZE, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.pedal[-1].weight)
        nn.init.zeros_(self.pedal[-1].bias)

    def forward(self, x):
        original = self.base(x)
        return torch.cat((original[..., :1], original[..., 1:] + self.pedal(x)), dim=-1)


def crossings(track, frames, driver, name):
    """Use roster markers since the wide corner windows merge nearby chicane turns."""
    curve = gaussian_filter1d(geometry(track.g[:, :2])[3], 3, mode="wrap")
    turns = np.asarray(ROSTER[name]["turn_m"])
    signs = [np.sign(curve[np.abs(track.g[:, 4] - m) <= 12].mean()) for m in turns]
    off = np.array([outside(track.g, int(x[61]), x[1:4]) for x in frames])
    for x in frames[off & ~np.r_[False, off[:-1]]]:
        nearest = np.argmin(abs(turns - x[7]))
        pos, sign = turns[nearest], signs[nearest]
        shape, delta, side, turn = "unmatched", "", "", ""
        if abs(pos - x[7]) <= 90 and sign:
            linked = any(s * sign < 0 and abs(d - pos) <= 180 for d, s in zip(turns, signs))
            shape = "opposing" if linked else "other bend"
            delta = round(x[7] - pos)
            turn = nearest + 1
            side = "inside" if x[8] * sign > 0 else "outside"
        yield dict(driver=driver, track=name, at_m=round(x[7]), kmh=round(x[4]*3.6),
                   turn=turn, type=shape, from_marker_m=delta, side=side)


def recheck(model, stage):
    """Check selected fast-simulator weights on the same four MuJoCo circuits."""
    rows, faults = [], []
    for name in VALID08:
        trial = Trial(name, "il11", clean=True, seed=42)
        trial.pilot.planner.model = model.eval()
        while not trial.outcome:
            trial.step()
        with np.load(OUT / "il11" / "traces" / f"il11-{name}.npz") as baseline:
            faults.extend(crossings(trial.t, baseline["frames"], "il11", name))
        faults.extend(crossings(trial.t, np.asarray(trial.frames), "pedal", name))
        result = trial.results[0]
        rows.append(dict(stage=stage, track=name, outcome=result["outcome"],
                         violations=result["violations"], progress=result["progress"],
                         seconds=result["seconds"] if result["outcome"]=="lap" else ""))
    write("pedal-check.csv", rows)
    if faults:
        write("pedal-crossings.csv", faults)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    train = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    model = PedalStudy()
    best = validation(model,val)
    selected = 0
    history = [dict(stage=0,validation=best)]
    opt = torch.optim.AdamW(model.pedal.parameters(),lr=.001)
    data = []
    for stage in range(1,6):
        data.append(collect(model,train,rng,0.,2000))
        x,y = [torch.cat(a) for a in zip(*data)]
        with torch.no_grad():
            base = model.base(x)[:,1]
        for epoch in range(8):
            for ix in torch.randperm(len(x)).split(512):
                change = model.pedal(x[ix]).flatten()
                loss = F.smooth_l1_loss(base[ix]+change,y[ix,1],beta=.1)+.05*change.square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        rows = validation(model,val)
        history.append(dict(stage=stage,validation=rows))
        if rank(rows)>rank(best):
            selected = stage
            best = rows
            torch.save(model.pedal.state_dict(), OUT/"pedal.pt")
        print(stage,rank(rows),flush=True)
        store(OUT/"pedal.json", history)

    if selected:
        model.pedal.load_state_dict(torch.load(OUT/"pedal.pt", weights_only=True))
    else:
        model = PedalStudy()
    recheck(model, selected)


if __name__=="__main__":
    main()
