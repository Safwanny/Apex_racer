"""Regression tests for the map / measurement interface and deployment path."""

import csv
import json
import math

import numpy as np
import pytest

from apex import ROOT
from apex.car import CONTROL, Car, chassis
from apex.circuits import CIRCUITS, FOLDER, LEGACY, MAPS
from apex.control import N_OBS
from apex.onboard import Instruments, Navigation, survey
from apex.planning import geometry, trajectory
from apex.scenery import road, surface
from apex.track import TEST, TRAIN, VALIDATION, contact, track
from apex.trial import CHANNELS, Trial, outside


@pytest.mark.parametrize("name", CIRCUITS)
def test_gp(name):
    t = track(name)
    with np.load(FOLDER / (name + ".npz")) as data:
        assert t.length == pytest.approx(MAPS[name][1], abs=0.001)
        if CIRCUITS[name][1]:
            assert str(data["source"]) == CIRCUITS[name][1] + ".csv"
            assert (
                str(data["blob"])
                == json.loads((FOLDER / "tum.json").read_text())[str(data["source"])]
            )
        else:
            assert str(data["source"]) == MAPS[name][0]
        metadata = json.loads((FOLDER / "terrain" / (name + ".json")).read_text())
        assert np.isclose(np.ptp(data["z"]), metadata["range_m"])
        assert metadata["tiles"] and np.ptp(data["z"]) > 0
    assert abs(t.length / len(t.g) - 3.0) < 0.01
    assert np.isfinite(t.grade).all() and np.max(np.abs(t.grade)) < 0.2
    from apex.circuits import ROSTER, check_layout

    check_layout(name, t.g)
    r = ROSTER[name]
    reg = metadata["registration"]
    assert reg["start_reference"] == r["map"]
    np.testing.assert_allclose(
        [reg["longitude"], reg["latitude"]], r["race_start_lon_lat"], rtol=0, atol=0.000002
    )
    assert len(r["turn_m"]) == r["turns"] and abs(r["turn_m"][0] - r["first_bend_m"]) < 10
    assert min(np.diff([0, *r["turn_m"], t.length])) > 0
    width = np.linalg.norm(t.left - t.right, axis=1)
    if name == "qatar":
        np.testing.assert_allclose(width, 12.0)
    else:
        assert np.ptp(width) > 0.2
    normal = np.c_[-t.g[:, 3], t.g[:, 2]]
    for sign, edge, wall in zip((-1, 1), (t.left, t.right), t.barriers):
        assert np.min(np.sum((wall - edge) * sign * normal, axis=1)) >= 4.0 - 1e-6
        assert np.min(np.sum((np.roll(wall, -1, axis=0) - wall) * t.g[:, 2:4], axis=1)) > 0
    assert name in TRAIN + VALIDATION + TEST
    assert not np.shares_memory(survey(name).xy, t.g)
    for i in range(0, len(t.g), 61):
        x, y, c, s = t.g[i, :4]
        q = np.array([x, y, math.atan2(s, c)])
        assert surface(t, x, y, t.g[i, 4])[0] == pytest.approx(t.z[i], abs=0.0001)
        assert not contact(q, *t.layers.at(i))
        assert not outside(t.g, i, q)
        q[:2] = t.barriers[1][i]
        assert contact(q, *t.layers.at(i))
    # Trajectory is within the surveyed corridor and uses space off centre.
    atlas = survey(name)
    path = trajectory(name)[:, :2]
    off = ((path - atlas.xy) * geometry(atlas.xy)[1]).sum(1)
    room = np.linalg.norm(atlas.edges - atlas.xy[:, None, :], axis=2)
    assert off.min() < -2.0 and off.max() > 2.0
    assert np.min(np.minimum(room[:, 1] - off, room[:, 0] + off)) > 1.0


@pytest.mark.parametrize("name", CIRCUITS)
def test_native_mesh(name):
    body, assets = road(track(name))
    model = chassis(900, body, assets=assets)
    assert model.nmesh >= 10 and model.nv == 3


def test_measurement_timing():
    t = track("bahrain")
    car = Car()
    car.reset([*t.g[0, :2], 0], 0)
    instruments = Instruments(t, 9)
    packets = [instruments.sample(car) for _ in range(200)]
    assert sum(r[2] is not None for r in packets) == 100
    fixes = [(r[0], r[3][0]) for r in packets if r[3] is not None]
    assert len(fixes) == 19 and all(i - j == 4 for i, j in fixes)
    assert sum(r[4] is not None for r in packets) == 10
    assert packets[-1][4].shape == (360,)


def test_fix_recovery_requires_consistent_fixes():
    nav = Navigation(survey("bahrain"), np.zeros(5))
    for i in range(1, 35):
        fix = (i - 4, np.array([5.0, 0.0, 0.0, 0.0, 0.0])) if i in (14, 24, 34) else None
        nav.ingest(i, (0.0, 0.0, 0.0), None, fix, None)
        if i < 34:
            assert nav.x[0] == 0.0
    assert nav.x[0] == pytest.approx(5.0)
    assert nav.last_fix == 30


def test_no_truth_or_racing_line_in_ppo(monkeypatch):
    def forbidden(*args):
        raise AssertionError("neural inference consulted the planner")

    monkeypatch.setattr("apex.trial.trajectory", forbidden)
    monkeypatch.setattr("apex.trial.reference", forbidden)
    t = Trial("bahrain", "ppo", blackout=(0.0, 2.0))
    for _ in range(29):
        t.step()
    assert t.pilot.nav.matches >= 10 and t.pilot.nav.last_fix == 0
    assert t.obs.shape == (N_OBS,) and np.all(np.isfinite(t.obs))
    assert t.car.ceiling == math.inf
    assert len(t.frames[-1]) == len(CHANNELS)
    assert t.car.data.time == pytest.approx(29 * CONTROL)
    assert t.car.speed > 5 and t.pilot.net.h is not None
    original = t.obs.copy()
    t.car.q[:] = [99999, 0, 1.1]
    t.car.speed = 200
    t.grip = 0.1
    t.position = 1000
    t.pilot.read()
    np.testing.assert_array_equal(original, t.obs)
    assert not t.obs[61:].any() and t.pilot.plan is None


def test_lap_memory_and_controls():
    t = Trial("austria")
    while not t.results:
        t.step(continuous=True)
    assert t.results[0]["outcome"] == "lap"
    assert t.car.speed > 25 and t.frames[0][0] == pytest.approx(0.0)
    assert t.pilot.experience.pace.max() > 1.0
    assert np.max(np.abs(t.rows[0][:, 8])) > 2
    assert abs(t.progress) < 4.0
    t.step((0.0, -1.0))
    assert t.car.pedal < 0
    t.pilot.experience.bounds[1] = 40
    t.pilot.experience.learn(False)
    assert t.pilot.experience.pace.min() < 1.0


def test_controlled_skidpad():
    from apex.characterize import measure

    results = {name: v for name, v, _ in measure()[0]}
    assert results["Speed after 80 s"] > 280
    assert results["Time locked, ABS reference"] == 0
    assert results["Time locked, unassisted"] > 1
    assert results["Sustained lateral, 60 m skidpad"] > 9.3


@pytest.mark.parametrize("kind", ["ppo", "hybrid"])
def test_reward_only_checkpoint_and_pedal_range(kind):
    import json

    import torch

    from apex.neural import BUNDLED, load_model

    folder = BUNDLED[kind].parent
    before, after = (load_model(folder / file, kind) for file in ("initial.pt", "policy.pt"))
    obs = torch.randn(1, 1, N_OBS)
    assert torch.count_nonzero(before(obs, None)[0]) == 0
    assert not torch.equal(before.gru.weight_ih_l0, after.gru.weight_ih_l0)
    assert not torch.equal(before.output[-1].weight, after.output[-1].weight)
    with pytest.raises(ValueError):
        load_model(folder / "policy.pt", "ppo" if kind == "hybrid" else "hybrid")
    settings = json.loads((folder / "settings.json").read_text())
    assert len(settings["training"]) == 5 and tuple(settings["validation"]) == ("monza",)
    assert settings["gamma"] == 0.998
    with (folder / "learning.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[-1]["step"]) == 2097152
    assert any(0 < float(row["clip_fraction"]) < 1 for row in rows)
    checks = [row for row in rows if row["val_laps"]]
    selected = max(checks, key=lambda r: (int(r["val_laps"]), float(r["val_score"])))
    assert selected["step"] == (folder / "selected.txt").read_text()
    assert sum(int(row["disturbed"]) for row in rows) > 0
    if kind == "ppo":
        assert (folder / "exploration.csv").exists()
        warm = load_model(folder / "warm.pt", kind)
        assert not torch.equal(warm.lateral.weight, after.lateral.weight)
        assert not torch.equal(warm.longitudinal.weight, after.longitudinal.weight)


def test_published_comparisons():
    with (ROOT / "results/gp/suite.csv").open() as stream:
        results = list(csv.DictReader(stream))
    keys = {(r["driver"], r["seed"], r["track"], r["scenario"], r["lap"]) for r in results}
    assert len(keys) == len(results)
    for name in LEGACY:
        for seed in ("42", "17", "83"):
            for kind in ("mpc", "hybrid", "ppo"):
                assert (kind, seed, name, "dry", "1") in keys
            for case in ("grip", "stress", "blackout", "recovery"):
                for kind in ("mpc", "hybrid", "ppo"):
                    assert (kind, seed, name, case, "1") in keys
        for kind in ("mpc", "hybrid", "ppo"):
            for case in ("fixed", "memory"):
                assert (kind, "42", name, case, "1") in keys
