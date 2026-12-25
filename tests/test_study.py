import numpy as np

from apex.planning import cem_plan, race_plan, speed_residual
from apex.quiet import should_pause
from apex.trial import Trial


def test_quiet_limits_and_hysteresis():
    assert should_pause(66, 6000, False)
    assert should_pause(10, 2000, False)
    assert not should_pause(55, 2500, False)
    assert should_pause(55, 4000, True)
    assert should_pause(40, 2500, True)
    assert not should_pause(40, 4000, True)


def test_cem_plan_only_changes_speed_and_acceleration():
    name = "hungary"
    baseline = race_plan(name, 0.)
    np.testing.assert_array_equal(speed_residual(name, np.zeros(5)), baseline)
    plan = cem_plan(name, 0.)
    np.testing.assert_array_equal(plan[:, :6], baseline[:, :6])
    assert np.any(plan[:, 6] > baseline[:, 6])
    assert np.any(plan[:, 6] == baseline[:, 6])
    np.testing.assert_allclose(plan[:, 7], (np.roll(plan[:, 6], -1)**2 - plan[:, 6]**2)/(2*plan[:, 4]))
    assert Trial(name, "cem10", clean=True).pilot.plan is plan


def test_counterfactual_reset_does_not_change_tracker():
    from apex.pilot10 import jump
    from apex.fleet08 import Fleet

    fleet = Fleet(1, 42, {"austria": 1.}, 800, "physics", names=("austria",), continuous=True)
    st = fleet.state[0]
    aux = fleet.aux[0]
    before = aux.copy()
    y = fleet.targets[0]
    assert jump(st, aux, fleet.courses[0].road, int(st[37]), y, y) == 0.
    np.testing.assert_array_equal(aux, before)


def test_uncertain_survey_limits_the_speed_boost():
    for error in (0.05, 0.18):
        base = race_plan("zandvoort", error)
        candidate = cem_plan("zandvoort", error)
        assert np.max(abs(candidate[:, 6] - base[:, 6])) <= 0.8
        if error == 0.18:
            np.testing.assert_array_equal(candidate, base)
