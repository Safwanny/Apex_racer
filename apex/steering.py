"""High-speed corrections from applied road-wheel angles, independent of tyre slip."""

import numpy as np

from .car import CONTROL


def high_speed(frames):
    deg = np.degrees(frames[:, 5])
    delta = np.diff(deg)
    fast = frames[1:, 4] * 3.6 >= 160.0
    pair = fast[1:] & fast[:-1]
    # Require two substantial opposing movements, not sensor-scale zero crossings.
    reversal = (delta[1:] * delta[:-1] < 0) & (np.minimum(abs(delta[1:]), abs(delta[:-1])) >= 0.25)
    rate = delta[fast] / CONTROL
    acceleration = np.diff(delta)[pair] / CONTROL**2
    return dict(
        fast_s=float(fast.sum() * CONTROL),
        fast_rate_deg_s=float(np.sqrt(np.mean(rate**2))) if len(rate) else 0.0,
        fast_accel_deg_s2=float(np.sqrt(np.mean(acceleration**2))) if len(acceleration) else 0.0,
        fast_reversals_s=float((pair & reversal).sum() / max(1, pair.sum()) / CONTROL),
        fast_step99_deg=float(np.percentile(abs(delta[fast]), 99)) if len(rate) else 0.0,
    )
