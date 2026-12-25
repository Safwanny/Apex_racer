"""Preflight checks. No optimizer or parameter updates."""

import numpy as np
import torch

from apex.circuits import CIRCUITS, LEGACY
from apex.control import corridor
from apex.corners import measure
from apex.drivers import BUNDLES, checkpoints
from apex.neural import load_model
from apex.rollout import Fleet
from apex.school import GAMMA
from apex.strategy import HOLD, Decision, DecisionFleet, execute, features, reframe, road_preview
from apex.trial import Trial


@torch.no_grad()
def test_no_planner_inputs():
    obs = np.zeros(64, np.float32)
    preview = road_preview(corridor("monza"))[0]
    x = features(obs, preview, np.zeros(2))
    obs[61:] = [1, -1, 0.4]
    np.testing.assert_array_equal(x, features(obs, preview, np.zeros(2)))
    assert Decision("il07")(torch.from_numpy(x)[None, None], None)[0].shape == (1, 1, 2)


@torch.no_grad()
def test_neutral_decision_preserves_direct_policy():
    model = Decision("ppo07")
    f = Fleet(16, 123, False, tuple(CIRCUITS), race=True)
    env = DecisionFleet(model, f, GAMMA)
    obs = torch.from_numpy(f.obs)
    choice = model(torch.from_numpy(env.obs)[:, None], None)[0][:, 0]
    assert not choice.any() and all(not p.requires_grad for p in model.base.parameters())
    direct = load_model(BUNDLES["ppo100"], "ppo")
    expected = direct(obs[:, None], None)[0][:, 0]
    output, _, offset = execute(model.base, obs, choice, None)
    assert not offset.any()
    torch.testing.assert_close(output, expected)
    for sign in (-1, 1):
        changed, x = reframe(obs, torch.ones_like(choice) * sign)
        assert torch.all(x * sign > 0.0)
        torch.testing.assert_close(changed[:, 47:49], obs[:, 47:49])
    assert not f.obs[:, 61:].any()


@torch.no_grad()
def test_temporal_discount_and_terminal_mask():
    model = Decision("ppo07")
    a, b = (Fleet(4, 456, False, tuple(CIRCUITS), race=True) for _ in range(2))
    # First environment must terminate at tick one.
    a.states[0, 38] = b.states[0, 38] = 5.0
    a.states[0, 37] = b.states[0, 37] = 10000.0
    env = DecisionFleet(model, a, GAMMA)
    action = np.zeros((4, 2), np.float32)
    total, active = env.step(action, 1.0)
    assert active[0] == 0 and a.states[0, 39] == 1 and not env.h[:, 0].any()
    assert not env.obs[0, -2:].any()
    h = None
    valid = np.ones(4, bool)
    expected = np.zeros(4)
    active_ticks = 0
    for j in range(HOLD):
        active_ticks += valid.sum()
        raw, _, h = model.base(torch.from_numpy(b.obs)[:, None], h)
        reward, alive = b.step(raw[:, 0].numpy(), 1.0, ~valid)
        expected[valid] += GAMMA**j * reward[valid]
        valid &= alive > 0
    np.testing.assert_allclose(total, expected, atol=1.0e-5)
    assert env.elapsed == active_ticks < 4 * HOLD
    np.testing.assert_array_equal(active, valid)
    np.testing.assert_allclose(a.states, b.states)


def test_driver_identity_and_reference():
    assert list(checkpoints("ppo100").values()) == [BUNDLES["ppo100"]]
    assert Trial("austria", "ppo100").pilot.plan is None
    t = Trial("austria", "mpc07")
    assert t.pilot.plan is not None
    t.step()
    assert not list(measure(t.t, np.asarray(t.frames)))


def test_only_line_choice_receives_memory():
    from apex.control import demand_features

    obs = np.zeros(64, np.float32)
    obs[[36, 37]] = 1.0
    obs[[50, 53]] = -0.2
    demand_features(obs, 1.0, False)
    np.testing.assert_array_equal(obs[[36, 37]], [1.0, 1.0])
    x = features(obs, road_preview(corridor("bahrain"))[0], np.zeros(2))
    assert x[50] < 0 and x[53] < 0
    base, _ = reframe(torch.from_numpy(obs)[None], torch.zeros(1, 2))
    assert not base[0, [50, 53]].any()


def test_completed_runs_only():
    from apex.drivers import LABELS, recorded

    assert LABELS["ppo100"] != LABELS["ppo"]
    for driver in ("mpc07", "ppo100"):
        for name in LEGACY:
            with np.load(recorded(driver, name)) as archive:
                assert str(archive["driver"]) == driver
                assert str(archive["outcome"]) == "lap"
