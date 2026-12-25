"""Generation 08 checks run with gradients disabled and no optimizer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from apex import school08, unattended
from apex.circuits import CIRCUITS, TRAIN08, UNSEEN08, VALID08
from apex.fleet08 import Fleet
from apex.network08 import HIDDEN, Planner, mirrored, save
from apex.planner08 import BODY, DIST, NC, Controller, encode, maps, nav_state, teach
from apex.trial import Trial


def test_roster():
    assert (len(TRAIN08), len(VALID08), len(UNSEEN08)) == (8, 4, 3)
    assert set(TRAIN08 + VALID08 + UNSEEN08) == set(CIRCUITS)
    with pytest.raises(ValueError):
        Fleet(1, 42, {}, names=UNSEEN08)


@pytest.mark.parametrize("horizon", [150, 350, 800])
def test_map_wrap_and_ablation(horizon, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Using hidden teacher input")

    monkeypatch.setattr("apex.planner08.trajectory", forbidden)
    x = maps("bahrain", horizon, "physics")
    y = x[-1, BODY:].reshape(-1, NC)
    np.testing.assert_array_equal(y[:, -1], DIST <= horizon)
    assert not y[DIST > horizon].any()
    assert y[1, 0] > 0
    assert y[1, 5:7].min() > 0
    assert not maps("bahrain", horizon, "geometry")[:, BODY + 7 :: NC].any()


@pytest.mark.parametrize("name", ["austria", "suzuka"])
@pytest.mark.parametrize("continuous", [False, True])
def test_same_observations_and_controls(name, continuous):
    fleet = Fleet(1, 1, {name: 1.0}, names=[name], continuous=continuous)
    fleet.reset(0, 0, standing=True)
    t = Trial(name, "mpc07", clean=True, record=False)
    c = fleet.courses[0]
    agent = Controller(
        name, lambda i, x, h: (teach(c.road, c.teacher, i, x), None), continuous=continuous
    )
    for _ in range(90):
        _, x = encode(nav_state(t.pilot.nav), c.road, c.features, t.pilot.i)
        np.testing.assert_allclose(fleet.x[0], x, atol=2e-5)
        for _ in range(5):
            t.step(agent.command(t.pilot.nav)[:2])
        y = teach(c.road, c.teacher, int(fleet.state[0, 37]), fleet.x[0])
        fleet.step(y[None], 5)
        np.testing.assert_allclose(fleet.state[0, :10], nav_state(t.pilot.nav)[:10], atol=2e-5)
    assert t.err == 0 and not t.pilot.experience.enabled


@torch.no_grad()
def test_forward_only_batch(tmp_path):
    torch.set_num_threads(1)
    model = Planner()
    before = {k: p.clone() for k, p in model.state_dict().items()}
    f = Fleet(3, 42, {"austria": 1}, names=["austria"])
    sd = school08.deviation(0.01)
    chunks, _, m = school08.collect(model, f, torch.zeros(1, 3, HIDDEN), 503, sd, 2.0)
    assert m["steps"] == 503
    for chunk in chunks:
        loss, kl = school08.objective(model, chunk, sd, 1.0)
        assert torch.isfinite(loss) and abs(kl) < 0.00001
    x, y, reset = school08.dagger(model, f, steps=64)
    assert len(x) == 9 and reset.shape == x.shape[:2]
    assert torch.isfinite(model(x, reset=reset)[0]).all()
    a, b = mirrored(*mirrored(x, y))
    torch.testing.assert_close(a, x)
    torch.testing.assert_close(b, y)
    for k, p in model.state_dict().items():
        torch.testing.assert_close(p, before[k])
    path = tmp_path / "mock.pt"
    save(path, model, "il08", SimpleNamespace(horizon=150, mode="geometry"), 0)
    t = Trial("austria", "il08", checkpoint=path)
    assert t.clean and t.pilot.net is None and t.pilot.plan is None
    for _ in range(11):
        t.step()
    assert t.pilot.planner.ticks == 11


def test_queue_plan(monkeypatch):
    calls = []
    monkeypatch.setattr(school08, "main", calls.append)
    unattended.main(["--plan"])
    (flags,) = calls
    assert "--plan" in flags
    assert flags[flags.index("--steps") + 1] == "100000000"


def test_discount_stops_at_terminal():
    r = torch.ones((3, 1))
    adv, _ = school08.gae(
        r, torch.zeros_like(r), torch.tensor([[0.0], [1.0], [0.0]]), r * 5, torch.zeros(1)
    )
    assert adv[1] == 1 and adv[0].item() == pytest.approx(1 + 0.998**5 * 0.95)
