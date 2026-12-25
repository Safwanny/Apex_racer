"""Engineering telemetry for a recorded lap. All samples use the driver's frame."""

import numpy as np

from .car import DRIVE_FORCE, POWER, RADIUS


def drive_kw(pedal, rear_wheels):
    """Estimate mechanical power at both rear shafts from sampled angular speeds.

    This includes power spent spinning a wheel. It is not ground power.
    """
    available = np.clip(DRIVE_FORCE * RADIUS * np.asarray(rear_wheels), -POWER, POWER)
    return np.maximum(0, pedal) * available.mean(axis=-1) / 1000.0


def metrics(f):
    dt = np.diff(f[:, 0], prepend=0.0)
    pedal = f[:, 6]
    braking = (pedal <= -0.5) & (f[:, 4] > 3.0)
    kw = drive_kw(pedal, f[:, 27:29])

    def mean(data, mask):
        return np.average(data[mask], weights=dt[mask]) if dt[mask].sum() > 0 else np.nan

    return dict(
        full_throttle_pct=100 * mean(pedal >= 0.99, dt > 0),
        mean_throttle_pct=100 * mean(np.maximum(0, pedal), dt > 0),
        peak_drive_kw=max(kw),
        full_power_pct=100 * mean(kw >= 0.99 * POWER / 1000.0, dt > 0),
        lock_s=sum(f[:, 11]),
        spin_s=sum(f[:, 12]),
        peak_decel_g=max(0.0, -min(f[:, 14])) / 9.81,
        brake_use_pct=100 * mean(f[:, 37:41].mean(axis=1), braking) if f.shape[1] >= 41 else np.nan,
        tyre_use_pct=100 * mean(f[:, 33:37].mean(axis=1), dt > 0) if f.shape[1] >= 37 else np.nan,
    )
