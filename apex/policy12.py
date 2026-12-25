"""Neural control at 25 Hz. The four auxiliary outputs never feed back into the car."""
import torch
from torch import nn

from .direct11 import SIZE, RATE, load, Direct, observe, controls
from .planner08 import nav_state
from .car import STEER
from .control import corridor
import numpy as np

WARM = ("B", "FT", "P", "F", "T", "M", "Smooth")
SCRATCH = ("MLP", "Wide", "Deep", "CNN", "GRU", "LSTM")
AUX = {"P": 72, "T": 76, "F": 80}


class Policy(nn.Module):
    def __init__(self, variant, warm=True):
        super().__init__()
        if variant not in WARM + SCRATCH:
            raise ValueError(variant)
        self.variant = variant
        self.conv = None
        self.memory = None
        dim = SIZE
        if variant == "CNN":
            self.conv = nn.Sequential(nn.Conv1d(3, 12, 3, padding=1), nn.SiLU(),
                                      nn.Conv1d(12, 6, 3, padding=1), nn.SiLU())
            dim = 16 + 6*18
        widths = {"Wide": (256, 256), "Deep": (256, 256, 128)}.get(variant, (128, 96))
        layers = []
        for width in widths:
            layers.extend([nn.Linear(dim, width), nn.SiLU()])
            dim = width
        self.body = nn.Sequential(*layers)
        if variant in ("GRU", "LSTM"):
            self.memory = getattr(nn, variant)(dim, 64, batch_first=True)
            dim = 64
        self.head = nn.Linear(dim, 2)
        self.aux = nn.Linear(dim, 4)
        if variant == "M":
            self.gate = nn.Linear(dim, 4)
            self.experts = nn.Linear(dim, 8)
            nn.init.zeros_(self.experts.weight)
            nn.init.zeros_(self.experts.bias)
        if warm and variant in WARM:
            old = load("il11").net
            self.body.load_state_dict(old[:-1].state_dict())
            self.head.load_state_dict(old[-1].state_dict())
        if variant == "B":
            self.body.requires_grad_(False)
        if variant not in AUX:
            self.aux.requires_grad_(False)

    def forward(self, x, hidden=None):
        if x.shape[-1] != SIZE:
            raise ValueError("Actor requires exactly 70 student features")
        features = x
        if self.conv is not None:
            road = x[..., 16:].reshape(-1, 18, 3).transpose(1, 2)
            features = torch.cat((x[..., :16], self.conv(road).reshape(*x.shape[:-1], -1)), -1)
        z = self.body(features)
        if self.memory is not None:
            z, hidden = self.memory(z, hidden)
        out = self.head(z)
        if self.variant == "M":
            gates = self.gate(z).softmax(-1).unsqueeze(-1)
            out = out + (gates*self.experts(z).unflatten(-1, (4, 2))).sum(-2)
        raw = torch.stack((out[..., 0] - x[..., 5]/RATE, out[..., 1]), -1)
        return raw, self.aux(z), hidden


class Stream:
    def __init__(self, model):
        self.model = model.eval()
        self.hidden = None

    @torch.no_grad()
    def __call__(self, x):
        action, _, self.hidden = self.model(x[:, None], self.hidden)
        return action[:, 0]


def restore(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    model = Policy(data["variant"], warm=False)
    model.load_state_dict(data["weights"])
    return model.eval()


class Driver(Direct):
    def __init__(self, name, path):
        torch.set_num_threads(1)
        self.model = Stream(restore(path))
        self.road = corridor(name, 0.)

    @torch.no_grad()
    def command(self, nav):
        x = observe(nav_state(nav), self.road, nav.segment)
        raw = self.model(torch.from_numpy(x)[None])[0].numpy()
        return np.array((*controls(raw, nav.steer/STEER), 0.), np.float32)
