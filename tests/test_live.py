"""Rules, vehicle, and controller integration using only the GP roster."""

import math

import numpy as np
import pytest

from apex.car import CONTROL, GRIP, RADIUS, Car
from apex.circuits import CIRCUITS, FOLDER, LEGACY
from apex.control import controls
from apex.drivers import ARCHIVE, GP13, recorded
from apex.rollout import Fleet, advance
from apex.rules import outside, points
from apex.scenery import surface
from apex.track import TEST, TRAIN, VALIDATION, contact, track
from apex.trial import CHANNELS, LABELS, Trial


def test_roster():
    all_sets = TRAIN + VALIDATION + TEST
    assert len(set(all_sets)) == len(all_sets) == 15
    assert {p.stem for p in FOLDER.glob("*.npz")} == set(all_sets) == set(CIRCUITS)
    assert set(LABELS) == {*GP13,
        "apex12", "apex12r",
        "cem10", "mpc11", "cem11", "il11", "sac11", "td311", "ppo11",
        "mpc08",
        "ppo09",
        "il09",
        "mpc",
        "ppo",
        "hybrid",
        "mpc07",
        "ppo07",
        "ppo100",
        "il07",
        "il08",
        "ppo08",
    }
    for bad in (
        "generated",
        "austria-reverse",
        "unknown",
        "random",
        "shanghai",
        "sepang",
        "monaco",
        "melbourne",
    ):
        with pytest.raises(ValueError):
            track(bad)
    f = Fleet(16, 123)
    assert len(f.geometry) == len(TRAIN) and all(len(p) == 1 for p in f.plans)
    assert not f.obs[:, 61:].any()


def test_bridge():
    t = track("suzuka")
    a, b = t.decks
    assert np.linalg.norm(t.g[a, :2] - t.g[b, :2]) < 4
    x, y = t.g[a, :2]
    assert surface(t, x, y, t.g[b, 4])[0] - surface(t, x, y, t.g[a, 4])[0] > 6
    for i, j in [(a, b), (b, a)]:
        assert t.layers.at(i) is not t.layers.at(j)
        for k in range(i - 15, i + 16):
            q = np.r_[t.g[k, :2], math.atan2(t.g[k, 3], t.g[k, 2])]
            assert not contact(q, *t.layers.at(k))


def test_track_limits_and_reward():
    t = track("bahrain")
    g = t.g[0]
    normal = np.array([-g[3], g[2]])
    yaw = math.atan2(g[3], g[2])
    for sign, edge in ((1, t.right[0]), (-1, t.left[0])):
        assert not outside(t.g, 0, np.r_[edge + sign * 0.8 * normal, yaw])
        assert outside(t.g, 0, np.r_[edge + sign * 1.1 * normal, yaw])
    assert points(25.0, 1.0, False, False, False, False) == 0
    assert points(0.0, CONTROL, True, False, False, False) == -6 - CONTROL
    assert points(0.0, CONTROL, False, True, False, False) < -20
    assert points(100.0, 1.0, False, False, True, False) > points(
        100.0, 2.0, False, False, True, False
    )


def test_invalid_lap_cannot_buy_progress():
    t = Trial("bahrain", speed=10)
    t.invalid = True
    for _ in range(10):
        assert t.step([0, 1]) == pytest.approx(-CONTROL)
    assert t.progress > 3 and t.credit == 0
    t.progress = t.t.length
    t.step([0, 1])
    assert not t.laps and t.outcome == "off track"


def test_no_spin_abort_and_stuck():
    t = Trial("bahrain")
    t.car.vel[2] = 4.6
    t.step([0, 0])
    assert t.outcome is None
    t = Trial("bahrain")
    for _ in range(105):
        t.step([0, -1])
        if t.outcome:
            break
    assert t.outcome == "stuck" and 4 <= t.car.data.time < 4.09


def test_no_reverse_gear_or_artificial_speed_cap():
    c = Car()
    c.reset([0.0, 0.0, 0.0], 0.0)
    for _ in range(30):
        c.advance(0, -1, GRIP)
    assert c.speed == 0.0 and not c.wheel.any()
    c.reset([0, 0, 0], 94.0)
    c.advance(0, 0, GRIP)
    assert c.speed > 90
    c.vel[0] = -12.0
    c.wheel[:] = -12.0 / RADIUS
    c.advance(0, 0, GRIP)
    assert -12.0 < c.speed < 0.0
    with pytest.raises(ValueError):
        c.reset([0, 0, 0], -2.0)


@pytest.mark.parametrize("name", TRAIN)
def test_fast_backend_matches_mujoco(name):
    t = track(name)
    i = int(np.argmax(t.grade))
    g = np.ascontiguousarray(np.c_[t.g, t.grade])
    c = Car()
    c.reset([*t.g[i, :2], math.atan2(t.g[i, 3], t.g[i, 2])], 35.0, mass=932.0)
    st = np.zeros(48)
    st[:10] = np.r_[c.q, c.vel, c.wheel]
    for pedal in [1.0, 0.3, -1.0, -0.9, 0.2]:
        hit, _ = advance(st, -0.11, pedal, GRIP, 932.0, g, i, t.walls)
        assert hit == c.advance(-0.11, pedal, GRIP, t.walls, slope=t.grade[i] * g[i, 2:4])
        np.testing.assert_allclose(st[:14], np.r_[c.q, c.vel, c.wheel, c.slip], atol=2e-8)


def test_residual_is_distinct_from_direct():
    ref = np.array([0.15, 0.88, 0.0])
    np.testing.assert_allclose(controls(np.zeros(2), ref, True), ref[:2])
    np.testing.assert_allclose(controls(np.zeros(2), ref, False), [0, 0])
    np.testing.assert_allclose(controls(np.array([-1.0, 1.0]), ref, False), [-1.0, 1.0])
    np.testing.assert_allclose(controls(np.array([-1.0, 1.0]), ref, True), [0.055, 1.0])


@pytest.mark.parametrize("kind", (*ARCHIVE, "mpc07", "ppo100"))
def test_trace_consistency(kind):
    for name in LEGACY:
        with np.load(recorded(kind, name)) as data:
            assert list(data["columns"]) == CHANNELS
            f = data["frames"]
            assert np.isfinite(f).all() and f.shape[1] == len(CHANNELS)
            assert not f[:, 46:48].any()
            np.testing.assert_allclose(f[1:, 50], f[1:, 6], atol=1e-6)
            assert np.max(abs(f[1:, 49])) <= 1
            if kind in ("ppo", "ppo100"):
                assert not f[:, 51:53].any()
                np.testing.assert_allclose(f[:, 49:51], f[:, 53:55], atol=1e-6)
            elif kind == "hybrid":
                assert np.max(abs(f[1:, 53:55])) > 0
                expected = np.clip(f[1:, 51:53] + [0.095, 0.38] * f[1:, 53:55], -1.0, 1.0)
                np.testing.assert_allclose(f[1:, 49:51], expected, atol=1e-6)
            else:
                np.testing.assert_allclose(f[1:, 49:51], f[1:, 51:53])


def test_all_gp_training_selects_bridge_barriers():
    fleet = Fleet(16, 61, names=tuple(CIRCUITS))
    assert len(fleet.geometry) == 15
    for n, name in enumerate(CIRCUITS):
        t = track(name)
        for i in (0, *(t.decks or ())):
            grid_id = int(fleet.geometry[n][i, 11])
            np.testing.assert_array_equal(fleet.grids[grid_id][0], t.layers.at(i)[0])
