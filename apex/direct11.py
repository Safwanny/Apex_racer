"""Direct neural controls at 25 Hz. No teacher or trajectory at inference."""
import numpy as np
from numba import njit
import torch
from torch import nn

from .car import STEER
from .control import corridor
from .planner08 import motion, nav_state
from .planning import project
from .plan11 import MODELS

DIST = np.array([0., 4., 8., 13., 19., 26., 34., 44., 56., 70., 86., 105., 128., 154., 185., 220., 265., 320.])
SIZE = 16 + 3*len(DIST)
RATE = .08


@njit(cache=True)
def observe(st, road, index):
    i, d, offset = project(st, road[:, :2], road[:, 2:4], index)
    h = st[2] - np.arctan2(road[i,3],road[i,2]) - d*road[i,5]
    u,v,slip = motion(st)
    x = np.empty(SIZE, np.float32)
    x[0],x[1] = offset/5, np.sin(h)*6
    x[2],x[3],x[4] = u/50, v/4, st[5]
    x[5],x[6],x[7] = st[27]/STEER, st[28], st[14]/15
    x[8],x[9],x[10] = st[15]/15, min(slip)*5, max(slip)*5
    x[11],x[12] = (road[i,6]+offset)/7, (road[i,7]-offset)/7
    x[13] = road[i,8]*10
    j, s = i, -d
    peak = 0.
    bound = 90.
    where = 0.
    for q,r in enumerate(DIST):
        while s+road[j,4] < r:
            s += road[j,4]
            j = (j+1)%len(road)
        t = (r-s)/road[j,4]
        nxt = (j+1)%len(road)
        k = road[j,5]*(1-t)+road[nxt,5]*t
        demand = u*u*abs(k)/(1+2*r*abs(k))/12
        # Geometry-only estimate of braking headroom. No planned racing line.
        bound = min(bound, np.sqrt(13./max(.0001, abs(k)-.00076) + 26*r))
        if demand > peak:
            peak,where = demand,r
        x[16+3*q] = 30*k
        x[17+3*q] = demand
        x[18+3*q] = np.sin(np.arctan2(road[j,3],road[j,2])+k*(r-s)-st[2])
    x[14],x[15] = (bound-u)/10,where/100
    return np.clip(x, -4., 4.).astype(np.float32)


@njit(cache=True)
def controls(raw, previous):
    return min(1.,max(-1., previous+RATE*raw[0])), min(1.,max(-1., raw[1]))


class Policy(nn.Module):
    """Learn a steering target and express it as a bounded-actuator rate request."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(SIZE,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,2))

    def forward(self, x):
        out = self.net(x)
        return torch.stack((out[...,0] - x[...,5]/RATE, out[...,1]),dim=-1)


def actor():
    return Policy()


def save(model, path, kind, seed, steps):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(kind=kind, seed=seed, steps=steps, weights=model.state_dict()),tmp)
    tmp.replace(path)


def load(kind, path=None):
    data = torch.load(path or MODELS/f"{kind}.pt", map_location="cpu", weights_only=True)
    if data["kind"] != kind:
        raise ValueError("Wrong direct policy checkpoint")
    model = actor()
    model.load_state_dict(data["weights"])
    return model.eval()


class Direct:
    plan = None

    def __init__(self, name, kind, checkpoint):
        torch.set_num_threads(1)
        self.model = load(kind,checkpoint)
        self.road = corridor(name,0.)

    @torch.no_grad()
    def command(self, nav):
        x = observe(nav_state(nav),self.road,nav.segment)
        y = self.model(torch.from_numpy(x)).numpy()
        return np.array((*controls(y,nav.steer/STEER),0.),np.float32)
