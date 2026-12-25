"""Race clocks, training metrics and continuity. No optimisation."""

import csv
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from apex.charts import bins, spectrum
from apex.drivers import ACTIVE
from apex.fleet08 import Fleet, steering_cost
from apex.masters08 import NEXT_DATA, verify
from apex.network08 import HIDDEN, Planner, driver, save
from apex.planner08 import station_shift
from apex.school08 import Episodes, collect, deviation, objective, ranking
from apex.timing import Passage, classification, gaps, lap_time


def ghost(s, t, lap=0):
    p = Passage()
    p.update(s, t)
    return NS(
        car=NS(data=NS(time=t)),
        results=[dict(outcome="lap") for _ in range(lap)],
        invalid=False,
        outcome=None,
        progress=s - lap * 1000,
        passage=p,
    )


def test_gap_interpolates_across_laps_and_stops():
    first = ghost(1100, 40, 1)
    second = ghost(990, 40)
    first.passage.update(1300, 50)
    assert classification([second, first], 1000) == [1, 0]
    assert gaps([second, first], 1000) == ["+4.000 s", "LEADER"]
    first.invalid = True
    assert gaps([second, first], 1000) == ["LEADER", "INVALID"]
    first.outcome = "wall"
    assert gaps([second, first], 1000) == ["LEADER", "DNF"]
    assert lap_time(59.9998) == "1:00.000"


def test_finish_gap_and_retired_drivers():
    a, b = ghost(1000, 30), ghost(1000, 32)
    for car in a, b:
        car.outcome = "lap"
        car.results = [dict(outcome="lap")]
    assert gaps([b, a], 1000) == ["+2.000 s", "LEADER"]
    assert not set(ACTIVE).intersection(
        {"ppo100", "ppo", "smooth08", "hybrid", "mpc", "ppo07", "il07"}
    )


def test_chart_weights_partial_updates_and_detects_chatter():
    rows = [
        dict(step=t, avg_reward=v, cost=0, penalty=1, legal=1, invalid=0, failures=0)
        for t, v in [(8, 0), (10, 10), (12, -1)]
    ]
    x, y, a, b, *_ = bins(rows, 2)
    np.testing.assert_allclose(y, [2, -1])
    assert a[0] == 0 and b[0] == 10 and x[-1] == 12e-6
    f = np.zeros((1000, 6))
    f[:, 0] = np.arange(len(f)) * 0.04
    f[:, 5] = np.sin(2 * np.pi * 5 * f[:, 0])
    x, p = spectrum(f)
    assert x[p.argmax()] == pytest.approx(5, abs=0.05)


def test_plan_overlap_and_scoring():
    assert station_shift(3, 998, 1000) == 5
    assert station_shift(998, 3, 1000) == -5
    assert steering_cost(0.02, -0.02) > steering_cost(0.02, 0.02) > 0
    assert steering_cost(0.0, 0.0) == 0.0
    assert ranking(4, 0, 0, 0.0, 0.0) > ranking(4, 0, 0, 0.2, -0.01) > ranking(3, 1, 0, 0.0, -0.1)
    assert ranking(4, 0, 0, 0.0, -0.01) > ranking(4, 0, 0, 0.0, 0.0)


@torch.no_grad()
def test_preview_rollout_and_episode_log(tmp_path):
    torch.set_num_threads(1)
    model = Planner()
    f = Fleet(2, 42, verify(NEXT_DATA), names=["austria"], continuous=True)
    logger = Episodes(tmp_path, f)
    chunks, _, m = collect(
        model, f, torch.zeros(1, 2, HIDDEN), 503, deviation(0.01), 2.0, episodes=logger
    )
    assert logger.total == m["steps"] == 503
    for chunk in chunks:
        loss, kl = objective(model, chunk, deviation(0.01), 0.25)
        assert torch.isfinite(loss) and abs(kl) < 1e-5
    f.reset(0, 0, standing=True)
    assert f.state[0, 39] == 0
    logger = Episodes(tmp_path, f)
    a = np.array([0, 0])
    logger.add(a, np.array([2.0, -1]), a, np.array([5, 4]))
    logger.add(a, np.array([1.0, -0.5]), np.array([1.0, 3.0]), np.array([1, 3]))
    logger.flush()
    with (tmp_path / "episodes.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert [int(r["ticks"]) for r in rows] == [6, 7]
    assert [float(r["reward"]) for r in rows] == [3.0, -1.5]
    assert [r["outcome"] for r in rows] == ["lap", "invalid"]
    path = tmp_path / "policy.pt"
    save(path, model, "ppo09", NS(horizon=800, mode="physics"), 0)
    assert driver("austria", "ppo09", path).continuous
    from apex.trial import Trial

    assert Trial("austria", "ppo09", checkpoint=path).clean
    with pytest.raises(ValueError):
        driver("austria", "ppo08", path)


def test_matching_paths_compare_at_world_stations_and_ignore_resets():
    from apex.network08 import SLOPES, actions09, overlap_loss
    from apex.planner08 import LAT, NA, NL

    assert torch.linalg.matrix_rank(SLOPES) == NL
    # Moving three stations on a line with a constant slope should cost nothing.
    q = torch.zeros(1, 2, NA)
    q[0, 0, :NL] = torch.tensor(LAT) * 0.01
    q[0, 1, :NL] = torch.tensor(LAT + 3) * 0.01
    shift = torch.tensor([[0, 3]])
    features = torch.zeros(1, 2, 18)
    reset = torch.zeros_like(shift, dtype=torch.bool)
    valid = ~reset
    assert overlap_loss(q, features, shift, reset, valid) < 1e-10
    q[0, 1, 3] += 0.12
    slow = overlap_loss(q, features, shift, reset, valid)
    features[:, :, 4] = 1
    assert overlap_loss(q, features, shift, reset, valid) > slow > 0
    assert overlap_loss(q, features, shift, valid, valid) == 0
    assert overlap_loss(q, features, shift, reset, reset) == 0
    # A single forward slope decision changes the rest of the path coherently.
    z = torch.zeros_like(q)
    z[:, :, 3] = 1
    y = actions09(z)
    assert torch.all(y[..., 3:NL] == y[..., 3:4]) and y[0, 0, 3] > 0
    assert steering_cost(0.02, -0.02, 65) > steering_cost(0.02, -0.02, 10)


def test_high_speed_reversals_are_not_an_angle_or_sideslip_penalty():
    from apex.steering import high_speed

    f = np.zeros((100, 63))
    f[:, 4] = 60.0
    f[:, 55] = 0.25
    f[:, 5] = np.radians(4.0)
    assert high_speed(f)["fast_reversals_s"] == 0
    f[::2, 5] += np.radians(0.8)
    assert high_speed(f)["fast_reversals_s"] == pytest.approx(25.0)
    f[:, 4] = 20.0
    assert high_speed(f)["fast_s"] == 0


def test_separate_training_stages(monkeypatch, tmp_path):
    from contextlib import nullcontext

    from apex import drivers
    from apex import school08 as school

    runs = tmp_path / "runs"
    monkeypatch.setattr(school, "ROOT", tmp_path)
    monkeypatch.setattr(drivers, "RUNS", runs)
    monkeypatch.setattr(school, "preflight", lambda a: {})
    monkeypatch.setattr(school, "low_priority", lambda: None)
    monkeypatch.setattr(school, "Fleet", lambda *a, **kw: object())
    monkeypatch.setattr(school, "Load", lambda *a: nullcontext())
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    calls = []
    expected = {}

    def fake_il(model, a, path, fleet):
        calls.append("il")
        expected.update(model.state_dict())
        school.save(path / "policy.pt", model, "il09", a, 1)

    def fake_ppo(model, a, path, fleet):
        calls.append("ppo")
        for key, value in model.state_dict().items():
            assert torch.equal(value, expected[key])

    monkeypatch.setattr(school, "imitation", fake_il)
    monkeypatch.setattr(school, "ppo", fake_ppo)
    with pytest.raises(SystemExit):
        school.main(["--out", str(runs / "missing"), "--stage", "ppo"])
    with torch.random.fork_rng(devices=[]):
        school.main(["--out", str(runs / "one-il09"), "--stage", "il"])
        assert drivers.latest_imitation(350, "physics") is None
        school.main(["--out", str(runs / "two-ppo09"), "--stage", "ppo", "--seed", "43"])
    assert calls == ["il", "ppo"]
