"""Controller, demonstration and queue checks. No fitting or training."""

import csv
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from apex import imitation, unattended
from apex.control import slip_feedback
from apex.drivers import NEXT
from apex.school import rollout_progress
from apex.trial import Trial


def test_releases_both_pedals_at_high_slip():
    assert slip_feedback(-1.0, -0.7, 40.0, 0.23, 0.0) > -0.7
    assert slip_feedback(1.0, 0.8, 24.0, 0.0, 0.23) < 0.8
    for pedal in (-1.0, 0.0, 1.0):
        assert slip_feedback(pedal, 0.0, 40.0, 0.05, 0.02) == pedal
    assert slip_feedback(0.0, -0.8, 40.0, 0.42, 0.3) == 0.0


@pytest.mark.parametrize("clean", [True, False])
def test_silverstone_braking_stays_stable_and_fast(clean):
    race = Trial("silverstone", "mpc07", seed=42, clean=clean)
    while not race.outcome:
        race.step()
    assert race.outcome == "lap"
    f = np.asarray(race.frames)
    # Updated start and elevation. The clean reference is 141.88 s.
    # With the estimator active, keep the same stability criteria and <1 s overhead.
    assert f[-1, 0] < (142 if clean else 141.88 + 1)
    assert race.lock == race.spin == 0.0
    corner = f[(f[:, 7] > 3400) & (f[:, 7] < 3650)]
    assert np.abs(np.degrees(corner[:, 55])).max() < 9
    assert np.min(corner[:, 31:33]) > -0.16
    assert np.abs(np.diff(corner[:, 5])).sum() < 0.6


def test_master_selection_filters_fast_but_bad_laps():
    base = dict(
        track="spa",
        role="master",
        outcome="lap",
        seconds=157.0,
        lock_s=0.0,
        spin_s=0.0,
        peak_beta_deg=7.0,
        steering_travel_rad=6.0,
    )
    candidates = [(base,), (dict(base, seconds=158.0),)]
    for change in (
        dict(outcome="off track"),
        dict(lock_s=0.01),
        dict(spin_s=0.05),
        dict(peak_beta_deg=11.0),
        dict(role="start"),
    ):
        candidates.append((dict(base, seconds=150.0, **change),))
    assert imitation.select(candidates, "master")[0] == base
    with pytest.raises(ValueError):
        imitation.select(candidates[2:], "master")


def test_fastest_eligible_flying_lap_per_track():
    with (NEXT / "candidates.csv").open() as stream:
        laps = list(csv.DictReader(stream))
    for name in {r["track"] for r in laps}:
        pool = [
            r
            for r in laps
            if r["track"] == name and r["role"] == "master" and r["split"] == "train"
        ]
        assert len(pool) == 6 and all(int(r["lap"]) > 1 and int(r["seed"]) != 17 for r in pool)
        (best,) = [r for r in pool if int(r["selected"])]
        assert imitation.eligible(best)
        assert float(best["seconds"]) == min(
            float(r["seconds"]) for r in pool if imitation.eligible(r)
        )


def test_windows_weight_masters_and_never_use_holdout(tmp_path, monkeypatch):
    rows = []
    for i, (role, split) in enumerate(
        [("master", "train"), ("start", "train"), ("master", "holdout")]
    ):
        file = f"{i}.npz"
        np.savez(
            tmp_path / file, x=np.full((128, 99), i, np.float32), y=np.full((128, 2), i, np.float32)
        )
        rows.append(dict(role=role, split=split, file=file))
    monkeypatch.setattr(imitation, "validate", lambda _: rows)
    x, y = imitation.sequences(tmp_path)
    assert x.shape == (4, 128, 99)
    assert y[:, 0, 0].tolist() == [0, 0, 0, 1]


def test_empty_manifest_fails_before_fit(tmp_path):
    (tmp_path / "manifest.csv").write_text("track,role,split\n")
    with pytest.raises(ValueError, match="Missing MPC"):
        imitation.validate(tmp_path)


def test_plan_verifies_both_without_launch(monkeypatch):
    verify, run = Mock(), Mock()
    monkeypatch.setattr(unattended, "preflight", verify)
    monkeypatch.setattr(unattended.subprocess, "run", run)
    unattended.main(["--driver", "all", "--plan"])
    run.assert_not_called()
    student, racing = verify.call_args.args[0]
    assert student[0] == "il07" and racing[0] == "ppo07"
    assert student[2] != racing[2]
    assert "fit" in student[3] and "30" in student[3]
    cmd = racing[3]
    assert "--train-only" in cmd and "--all-gp" in cmd
    assert cmd[cmd.index("--control-steps") + 1] == "100000000"
    assert "--steps" not in cmd


def test_unattended_launch_order_and_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(unattended, "RUNS", tmp_path)
    monkeypatch.setattr(unattended, "preflight", lambda _: None)
    if unattended.os.name == "nt":
        monkeypatch.setattr(unattended.ctypes, "windll", Mock())
    calls = []

    def fake_job(cmd, cwd):
        calls.append(cmd[3])
        directory = Path(cmd[-1])
        directory.mkdir()
        (directory / "policy.pt").touch()
        return Mock(returncode=0)

    monkeypatch.setattr(unattended.subprocess, "run", fake_job)
    unattended.main(["--driver", "all"])
    assert calls == ["apex.imitation", "apex.school"]
    failure = Mock(return_value=Mock(returncode=3))
    monkeypatch.setattr(unattended.subprocess, "run", failure)
    with pytest.raises(SystemExit) as exc:
        unattended.main(["--driver", "all"])
    assert exc.value.code == 3 and failure.call_count == 1


def test_budget_annealing_accounts_for_shortened_decisions():
    assert rollout_progress(0, 100000000, 163840) == 0.0
    assert 0 < rollout_progress(50000000, 100000000, 163840) < 0.51
    assert rollout_progress(99990000, 100000000, 163840) == 1.0
