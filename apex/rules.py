"""Timing and legal progress, isolated from the drivers."""

import math

from numba import njit


@njit(cache=True)
def outside(g, i, q):
    # A tyre contact patch still on the white line counts as in bounds.
    for axle in (1.54, -1.26):
        for side in (-0.78, 0.78):
            x = q[0] + math.cos(q[2]) * axle - math.sin(q[2]) * side
            y = q[1] + math.sin(q[2]) * axle + math.cos(q[2]) * side
            a = i
            for _ in range(5):
                b = (a + 1) % len(g)
                t = (x - g[a, 0]) * g[a, 2] + (y - g[a, 1]) * g[a, 3]
                if t < 0:
                    a = (a - 1) % len(g)
                elif (x - g[b, 0]) * g[b, 2] + (y - g[b, 1]) * g[b, 3] >= 0:
                    a = b
                else:
                    break
            for j in (6, 8):
                bx, by = g[b, j] - g[a, j], g[b, j + 1] - g[a, j + 1]
                det = bx * (y - g[a, j + 1]) - by * (x - g[a, j])
                if (det if j == 6 else -det) < -0.15 * math.hypot(bx, by):
                    break
            else:
                return False
    return True


@njit(cache=True)
def points(gain, dt, cut, crash, finished, stuck):
    """Metres count only once. Sixty seconds of normalized credit for 1500 m."""
    r = gain / 25.0 - dt
    if cut:
        r -= 6.0
    if crash or stuck:
        r -= 22.0
    elif finished:
        r += 18.0
    return r
