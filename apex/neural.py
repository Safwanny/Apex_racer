"""Two PPO policies with the same map sensor features and no expert labels."""

import torch
from torch import nn

from . import ROOT
from .control import N_OBS

WIDTH = 48
BUNDLED = {"ppo": ROOT / "models/ppo06/policy.pt", "hybrid": ROOT / "models/hybrid06/policy.pt"}


class Net(nn.Module):
    """Spatial features and a GRU. The two readouts start at zero control."""

    def __init__(self, kind):
        super().__init__()
        if kind not in BUNDLED:
            raise ValueError(kind)
        self.kind = kind
        self.body = nn.Sequential(nn.Linear(N_OBS, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.gru = nn.GRU(64, WIDTH, batch_first=True)
        self.output = nn.Sequential(nn.Linear(WIDTH + 64, 64), nn.SiLU(), nn.Linear(64, 2))
        # Untrained direct policy has no steering, braking or speed prior.
        # Linear skip weights are also learned by the clipped PPO objective.
        self.lateral = nn.Linear(16, 1, bias=False)
        self.longitudinal = nn.Linear(12, 1, bias=True)
        self.value = nn.Sequential(
            nn.Linear(N_OBS, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 1)
        )
        for layer in (self.output[-1], self.lateral, self.longitudinal):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x, h):
        features = self.body(x)
        seq, h = self.gru(features, h)
        out = self.output(torch.cat([features, seq], -1))
        steer = self.lateral(x[:, :, :16]).squeeze(-1)
        pedal = self.longitudinal(
            torch.cat([x[:, :, 34:38], x[:, :, 39:42], x[:, :, 55:60]], 2)
        ).squeeze(-1)
        mu = torch.stack([steer + 0.08 * out[:, :, 0], pedal + out[:, :, 1]], 2)
        return mu.tanh(), self.value(x).squeeze(-1), h


def load_model(path, kind):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data.get("driver") != kind or data.get("format") != 1:
        raise ValueError(f"Checkpoint does not belong to {kind}")
    model = Net(kind)
    model.load_state_dict(data["weights"])
    return model


def save(model, path, step):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=1, driver=model.kind, step=step, weights=model.state_dict()), tmp)
    tmp.replace(path)


class Actor:
    def __init__(self, kind, path=None):
        torch.set_num_threads(1)
        self.model = load_model(path or BUNDLED[kind], kind).eval()
        self.h = None

    @torch.inference_mode()
    def __call__(self, obs):
        y, _, self.h = self.model(torch.from_numpy(obs)[None, None], self.h)
        return y[0, 0].numpy()
