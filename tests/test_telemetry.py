import numpy as np
import pytest

from apex.dynamics import drive_kw, metrics


def test_telemetry_units():
    f = np.zeros((3, 41))
    f[:, 0] = [0.0, 1.0, 3.0]
    f[:, 4] = 10
    f[:, 6] = [0.0, 1.0, -0.8]
    f[:, 37:] = 0.64
    f[:, 33:37] = 0.7
    m = metrics(f)
    assert m["full_throttle_pct"] == pytest.approx(100 / 3)
    assert m["brake_use_pct"] == pytest.approx(64)
    assert m["tyre_use_pct"] == pytest.approx(70)
    assert np.isnan(metrics(f[:, :29])["tyre_use_pct"])


def test_drive_power_uses_both_wheels_and_force_limit():
    # 100% pedal, zero wheel speed gives zero shaft power.
    wheels = np.array([[0.0, 0.0], [31.25, 31.25], [0.0, 200.0], [200.0, 200.0], [200.0, 200.0]])
    np.testing.assert_allclose(
        drive_kw([1.0, 1.0, 1.0, 1.0, -1.0], wheels), [0.0, 89.0, 175.0, 350.0, 0.0]
    )
