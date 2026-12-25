"""Independent map-to-plan network. No policy weights or hand-written targets from PPO-07."""

import torch
from torch import nn

from .drivers import checkpoints
from .planner08 import BODY, BP, DIST, LAT, NA, NC, NL, ORIGIN, Controller

HIDDEN = 128


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.road = nn.Sequential(
            nn.Conv1d(NC, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 48, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * ((len(DIST) + 3) // 4), 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.memory = nn.GRU(192 + BODY, HIDDEN, batch_first=True)
        self.actor = nn.Sequential(nn.Linear(HIDDEN + 192, 192), nn.SiLU(), nn.Linear(192, NA))
        self.critic = nn.Sequential(nn.Linear(HIDDEN + 192, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, x, h=None, reset=None):
        b, t, _ = x.shape
        z = self.road(x[:, :, BODY:].reshape(b * t, -1, NC).transpose(1, 2)).reshape(b, t, -1)
        body = torch.cat([z, x[:, :, :BODY]], -1)
        if reset is None:
            y, h = self.memory(body, h)
        else:
            features = []
            for j in range(t):
                if h is not None:
                    h = h * (~reset[:, j])[None, :, None]
                y, h = self.memory(body[:, j : j + 1], h)
                features.append(y)
            y = torch.cat(features, dim=1)
        y = torch.cat([y, z], -1)
        return self.actor(y), self.critic(y).squeeze(-1), h


def actions(z):
    # The first speed is absolute. Nearby increments are small by construction.
    lat, s = z[..., :NL], z[..., NL:]
    increments = torch.cat(
        (s[..., :1], s[..., 1:6] * 0.035, s[..., 6:8] * 0.10, s[..., 8:] * 0.28), -1
    )
    return torch.cat((lat, increments.cumsum(-1)), -1)


# Columns integrate the local path slope from the road station under the car.
# The transform is invertible. No blending with past controls at inference.
def lateral_basis():
    matrix = torch.zeros(NL, NL)
    matrix[2, :] = 1.0
    for j in range(2):
        matrix[j, : j + 1] = -0.11 * float(LAT[j + 1] - LAT[j])
    for j in range(3, NL):
        matrix[j, j:] = 0.11 * float(LAT[j] - LAT[j - 1])
    return matrix


SLOPES = lateral_basis()
NEAR = torch.tensor(BP[ORIGIN - 1 : ORIGIN + 22].T.copy(), dtype=torch.float32)


def actions09(z):
    return torch.cat((z[..., :NL] @ SLOPES, actions(z)[..., NL:]), dim=-1)


def overlap_loss(pred, x, shift, reset, valid):
    """Match offsets, tangents and changes of tangent at the same map stations.
    Loss only, never a constraint on an action. Ignore resets and truncated pairs.
    """
    if pred.shape[1] < 2:
        return pred.sum() * 0.0
    path = pred[..., :NL] @ NEAR
    move = shift[:, 1:].long()
    paired = valid[:, 1:] & valid[:, :-1] & ~reset[:, 1:] & (move >= 0) & (move <= 10)
    take = move.clamp(0, 10).unsqueeze(-1) + torch.arange(13)
    diff = path[:, 1:, :13] - torch.gather(path[:, :-1], -1, take)
    position = diff.square().mean(-1)
    tangent = diff.diff(dim=-1).square().mean(-1)
    bend = diff.diff(n=2, dim=-1).square().mean(-1)
    # First 30 m. Weight successive plans more heavily at racing speed.
    weight = 1.0 + x[:, 1:, 4].square().clamp(max=2.0)
    error = position + weight * (12.0 * tangent + 100.0 * bend)
    return (error * paired).sum() / paired.sum().clamp_min(1)


def clone_loss(pred, teacher):
    err = pred - teacher
    path, speed = err[..., :NL], err[..., NL:]
    return (
        path.square().mean(-1)
        + 3 * speed.square().mean(-1)
        + 4 * path.diff(dim=-1).square().mean(-1)
        + 12 * path[..., :10].diff(n=2, dim=-1).square().mean(-1)
        + 10 * speed.diff(dim=-1).square().mean(-1)
    )


def mirrored(x, y):
    x, y = x.clone(), y.clone()
    x[..., [0, 2, 5, 6, 7, 10, 15]] *= -1
    x[..., 11:15] = x[..., [12, 11, 14, 13]]
    p = x[..., BODY:].view(*x.shape[:-1], -1, NC)
    p[..., [1, 3, 4]] *= -1
    p[..., [5, 6]] = p[..., [6, 5]]
    y[..., :NL] *= -1
    return x, y


def save(path, model, kind, config, step):
    data = dict(
        format=9 if kind.endswith("09") else 8,
        driver=kind,
        weights=model.state_dict(),
        horizon=config.horizon,
        mode=config.mode,
        control_steps=step,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def policy(model, continuous=False):
    interpret = actions09 if continuous else actions

    @torch.no_grad()
    def call(i, x, h):
        z, _, h = model(torch.from_numpy(x)[None, None], h)
        return interpret(z)[0, 0].numpy(), h

    return call


def driver(name, kind, path=None):
    if path is None:
        path = next(iter(checkpoints(kind).values()), None)
    if path is None:
        raise ValueError(f"No completed {kind} checkpoint")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["driver"] != kind or data["format"] != (9 if kind.endswith("09") else 8):
        raise ValueError("Wrong planner checkpoint")
    torch.set_num_threads(1)
    model = Planner()
    model.load_state_dict(data["weights"])
    return Controller(
        name,
        policy(model.eval(), kind.endswith("09")),
        data["horizon"],
        data["mode"],
        continuous=kind.endswith("09"),
    )
