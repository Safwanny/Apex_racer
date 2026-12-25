"""Generation 07. The two neural drivers never query the racing-line planner."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .drivers import BUNDLES, checkpoints
from .neural import WIDTH, load_model

HOLD = 10  # 0.4 seconds per line decision, 25 Hz actuator policy
AHEAD = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 65, 80, 100])
FEATURES = 61 + 3 * len(AHEAD) + 2


def road_preview(road):
    """Signed curvature and the individual surveyed half-widths every ~3 m of arclength."""
    ix = (np.arange(len(road))[:, None] + AHEAD[None, :]) % len(road)
    triplets = road[ix, 5:8] * np.array([35.0, 1 / 6.0, 1 / 6.0])
    return triplets.reshape(len(road), -1).astype(np.float32)


def features(obs, preview, last):
    # Channels 61:64 can contain MPC outputs. They are never student inputs.
    return np.concatenate([obs[..., :61], preview, last], axis=-1).astype(np.float32)


class Decision(nn.Module):
    """At zero initialization PPO-07 exactly reproduces the 100M PPO controller."""

    def __init__(self, kind):
        super().__init__()
        if kind not in ("il07", "ppo07"):
            raise ValueError(kind)
        self.kind = kind
        self.body = nn.Sequential(
            nn.Linear(FEATURES, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU()
        )
        self.gru = nn.GRU(96, WIDTH, batch_first=True)
        self.output = nn.Sequential(nn.Linear(96 + WIDTH, 96), nn.SiLU(), nn.Linear(96, 2))
        self.value = nn.Sequential(nn.Linear(FEATURES, 128), nn.SiLU(), nn.Linear(128, 1))
        if kind == "ppo07":
            nn.init.zeros_(self.output[-1].weight)
            nn.init.zeros_(self.output[-1].bias)
            self.base = load_model(BUNDLES["ppo100"], "ppo").eval().requires_grad_(False)
        else:
            # Direct control, including a fast path for feedback from the current state.
            self.feedback = nn.Linear(61, 2, bias=False)

    def forward(self, x, h):
        f = self.body(x)
        s, h = self.gru(f, h)
        out = self.output(torch.cat([f, s], dim=-1))
        if self.kind == "il07":
            out = out + self.feedback(x[..., :61])
        return out.tanh(), self.value(x).squeeze(-1), h


def reframe(obs, choice):
    """Move the low-level network's lateral origin. Retain true surveyed edge distances."""
    x = obs.clone()
    x[..., 61:] = 0
    # Only the strategic policy receives session feedback.
    x[..., 50] = x[..., 53] = 0
    e = x[..., 6] * 6
    half_left = 7 * x[..., 47] - e
    half_right = 7 * x[..., 48] + e
    side = torch.where(choice[..., 0] > 0, half_right, half_left)
    offset = choice[..., 0].clamp(-1, 1) * (side - 0.93).clamp(min=0.0)
    x[..., 0] = (
        x[..., 0] - offset * (0.16 + 50.0 / (x[..., 34] * 40.0).clamp(min=12.0).square())
    ).clamp(-4, 4)
    x[..., 6] -= offset / 6.0
    x[..., 41] = x[..., 6].abs()
    # Aim toward a point on the requested parallel line about 1.2 s ahead.
    # Fade the heading adjustment to zero at neutral, preserving the base driver.
    speed = (x[..., 34] * 40.0).clamp(min=12.0)
    aim = torch.atan2(offset - e, (speed * 1.2).clamp(min=24.0)) * choice[..., 0].abs().clamp(
        max=1.0
    )
    x[..., 1] -= aim * (2.0 + 36.0 / speed)
    x[..., 7] -= aim * 5.0
    x[..., 40] = torch.where(aim == 0, x[..., 40], x[..., 7].abs() * 0.8)
    return x, offset


def execute(base, obs, choice, h):
    x, offset = reframe(obs, choice)
    raw, _, h = base(x[:, None], h)
    action = raw[:, 0].clone()
    action[:, 1] = (action[:, 1] + 0.24 * choice[:, 1].clamp(-1, 1)).clamp(-1, 1)
    return action, h, offset


def load_decision(kind, path=None):
    if path is None:
        path = next(iter(checkpoints(kind).values()), None)
    if path is None:
        raise ValueError(f"No completed {kind} checkpoint. Train it before driving.")
    data = torch.load(Path(path), weights_only=True, map_location="cpu")
    if data.get("driver") != kind or data.get("format") != 1:
        raise ValueError(f"Expected a {kind} checkpoint")
    model = Decision(kind)
    model.load_state_dict(data["weights"])
    return model.eval()


class RacingActor:
    def __init__(self, kind, path, road):
        torch.set_num_threads(1)
        self.model = load_decision(kind, path)
        self.preview = road_preview(road)
        self.hidden = self.low_hidden = None
        self.choice = np.zeros(2, np.float32)
        self.count = 0
        self.offset = 0.0

    @torch.inference_mode()
    def __call__(self, obs, i):
        if self.model.kind == "il07" or self.count % HOLD == 0:
            x = features(obs, self.preview[i], self.choice)
            act, _, self.hidden = self.model(torch.from_numpy(x)[None, None], self.hidden)
            if self.model.kind == "il07":
                return act[0, 0].numpy()
            self.choice = act[0, 0].numpy()
        self.count += 1
        raw, self.low_hidden, offset = execute(
            self.model.base,
            torch.from_numpy(obs)[None],
            torch.from_numpy(self.choice)[None],
            self.low_hidden,
        )
        self.offset = offset.item()
        return raw[0].numpy()


class DecisionFleet:
    """One sampled high-level action per transition. Terminal resets are never stepped past."""

    def __init__(self, model, fleet, gamma):
        self.f = fleet
        self.base = model.base
        self.gamma = gamma
        self.stats = fleet.stats
        self.preview = np.zeros((len(fleet.roads), fleet.mem.shape[1], 3 * len(AHEAD)), np.float32)
        for k, r in enumerate(fleet.roads):
            self.preview[k, : len(r)] = road_preview(r)
        self.h = None
        self.elapsed = 0
        self.read(np.zeros((fleet.count, 2), np.float32))

    def read(self, action):
        track, gate = self.f.states[:, [29, 35]].astype(int).T
        self.obs = features(self.f.obs, self.preview[track, gate], action)

    @torch.no_grad()
    def step(self, action, stage):
        choice = torch.as_tensor(action, dtype=torch.float32).clamp(-1, 1)
        total = np.zeros(self.f.count, np.float32)
        active = np.ones(self.f.count, bool)
        for j in range(HOLD):
            raw, self.h, _ = execute(self.base, torch.from_numpy(self.f.obs), choice, self.h)
            self.elapsed += int(active.sum())
            reward, alive = self.f.step(raw.numpy(), stage, ~active)
            total[active] += self.gamma**j * reward[active]
            active &= alive > 0
            self.h[:, ~active] = 0.0
            if not active.any():
                break
        self.read(choice.numpy() * active[:, None])
        return total, active.astype(np.float32)
