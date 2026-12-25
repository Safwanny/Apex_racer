"""GP circuit geometry in metres. Positive yaw turns right on the map."""

import math
from functools import lru_cache

import numpy as np
from numba import njit

from .circuits import CIRCUITS, FOLDER, TRAIN08, UNSEEN08, VALID08

TRAIN, VALIDATION, TEST = TRAIN08, VALID08, UNSEEN08

CELL = 16


def grid(lines):
    # Sparse walls in a dense index. Padding includes all possible body corners.
    buckets = {}
    for j, (x, y, dx, dy) in enumerate(lines):
        for u in range(
            math.floor((min(x, x + dx) - 2.5) / CELL), math.floor((max(x, x + dx) + 2.5) / CELL) + 1
        ):
            for v in range(
                math.floor((min(y, y + dy) - 2.5) / CELL),
                math.floor((max(y, y + dy) + 2.5) / CELL) + 1,
            ):
                buckets.setdefault((u, v), []).append(j)
    low = np.min(list(buckets), axis=0)
    size = np.max(list(buckets), axis=0) - low + 1
    index = np.zeros((*size, 2), dtype=np.int32)
    ids = []
    for (u, v), group in buckets.items():
        index[u - low[0], v - low[1]] = len(ids), len(ids) + len(group)
        ids.extend(group)
    return lines, low, index, np.array(ids, dtype=np.int32)


def crossing(xy):
    """Find a non-adjacent crossing. The later straight runs over Degner at Suzuka."""
    from scipy.spatial import cKDTree

    i, j = cKDTree(xy).query_pairs(4.0, output_type="ndarray").T
    keep = np.minimum(j - i, len(xy) - (j - i)) > 120
    if not keep.any():
        return None
    i, j = i[keep], j[keep]
    a = np.argmin(np.linalg.norm(xy[i] - xy[j], axis=1))
    return int(i[a]), int(j[a])


class BarrierLayers:
    """Cut out the opposing deck from scans and collision queries near a bridge."""

    def __init__(self, walls, decks):
        lines = np.vstack([np.c_[w, np.roll(w, -1, axis=0) - w] for w in walls])
        self.full = grid(lines)
        self.decks = decks
        if decks:
            index = np.arange(len(lines)) % len(walls[0])
            self.level = [grid(lines[np.abs(index - other) > 32]) for other in reversed(decks)]

    def at(self, index):
        if self.decks:
            for level, i in enumerate(self.decks):
                if abs(index - i) < 88:
                    return self.level[level]
        return self.full


class Track:
    def __init__(self, name, gates, z):
        self.name, self.g = name, gates
        self.length = gates[-1, 4] + gates[-1, 5]
        self.left, self.right = gates[:, 6:8], gates[:, 8:10]
        self.scenery(z)

    def scenery(self, z):
        from scipy.ndimage import gaussian_filter1d, minimum_filter1d

        self.z = z
        g = self.g
        self.decks = crossing(g[:, :2])
        if self.decks:
            low, high = self.decks
            # Reconstruct a smooth seven metre separation for the two otherwise flat decks.
            extra = max(0.0, 7.0 - (z[high] - z[low])) * 0.5
            for i, sign in [(low, -1), (high, 1)]:
                self.z += sign * extra * np.exp(-0.5 * ((np.arange(len(z)) - i) / 30.0) ** 2)
        self.grade = (np.roll(self.z, -1) - np.roll(self.z, 1)) / (2 * g[:, 5])
        normal = np.c_[-g[:, 3], g[:, 2]]
        k = np.sum(
            (np.roll(g[:, 2:4], -1, axis=0) - np.roll(g[:, 2:4], 1, axis=0)) * normal, axis=1
        ) / (2 * g[:, 5])
        walls = []
        for side, edge in [(-1, self.left), (1, self.right)]:
            bend = gaussian_filter1d(np.maximum(0, -side * k), 15, mode="wrap")
            # Increase outside runoff, limiting the inside to avoid folded offsets.
            apron = 4.0 + np.minimum(22.0, bend * 950.0)
            cap = 0.93 / np.maximum(0.001, side * k) - np.linalg.norm(edge - g[:, :2], axis=1)
            cap = minimum_filter1d(cap, 15, mode="wrap")
            apron = gaussian_filter1d(np.clip(np.minimum(apron, cap), 4.0, 26.0), 4, mode="wrap")
            apron = np.maximum(4.0, np.minimum(apron, cap))
            walls.append(edge + side * apron[:, None] * normal)
        self.barriers = tuple(walls)
        self.layers = BarrierLayers(walls, self.decks)
        self.walls = self.layers.full


@lru_cache(maxsize=12)
def track(name):
    if name in CIRCUITS:
        with np.load(FOLDER / (name + ".npz")) as file:
            return Track(name, file["g"], file["z"])
    raise ValueError(f"{name!r} is not a GP circuit")


@njit(cache=True)
def scan(q, lines, low, index, ids, ranges, limit, angles, mount):
    x = q[0] + mount * math.cos(q[2])
    y = q[1] + mount * math.sin(q[2])
    for k in range(len(angles)):
        a = q[2] + angles[k]
        dx, dy = math.cos(a), math.sin(a)
        i, j = math.floor(x / CELL), math.floor(y / CELL)
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        tx = ((i + (dx > 0)) * CELL - x) / dx if dx else math.inf
        ty = ((j + (dy > 0)) * CELL - y) / dy if dy else math.inf
        step_x = CELL / abs(dx) if dx else math.inf
        step_y = CELL / abs(dy) if dy else math.inf
        best = limit
        while 0 <= i - low[0] < index.shape[0] and 0 <= j - low[1] < index.shape[1]:
            lo, hi = index[i - low[0], j - low[1]]
            for n in range(lo, hi):
                u, v, h, b = lines[ids[n]]
                det = dx * b - dy * h
                if abs(det) < 1e-12:
                    continue
                f = ((u - x) * dy - (v - y) * dx) / det
                if -1e-8 <= f <= 1 + 1e-8:
                    dist = ((u - x) * b - (v - y) * h) / det
                    if 0 <= dist < best:
                        best = dist
            if min(tx, ty) >= best:
                break
            if tx < ty:
                i += sx
                tx += step_x
            else:
                j += sy
                ty += step_y
        ranges[k] = best


@njit(cache=True)
def contact(q, lines, low, index, ids):
    x, y, a = q
    i, j = math.floor(x / CELL) - low[0], math.floor(y / CELL) - low[1]
    if i < 0 or j < 0 or i >= index.shape[0] or j >= index.shape[1]:
        return True
    c, s = math.cos(a), math.sin(a)
    lo, hi = index[i, j]
    for n in range(lo, hi):
        u, v, h, b = lines[ids[n]]
        mx, my = 2 * (u - x) + h, 2 * (v - y) + b
        along, across = abs(h * c + b * s), abs(b * c - h * s)
        if abs(mx * c + my * s) > 4.4 + along or abs(my * c - mx * s) > 1.86 + across:
            continue
        if abs(mx * b - my * h) <= 4.4 * across + 1.86 * along:
            return True
    return False


@njit(cache=True)
def locate(g, q, i):
    def dist(k):
        return (q[0] - g[k, 0]) * g[k, 2] + (q[1] - g[k, 1]) * g[k, 3]

    for _ in range(12):
        if dist(i) < 0:
            i = (i - 1) % len(g)
        elif dist((i + 1) % len(g)) >= 0:
            i = (i + 1) % len(g)
        else:
            break
    else:
        # Outside a tight apex the perpendicular projections can alternate.
        # Stay local, including at the bridge, rather than snapping across the lap.
        best = 1.0e30
        ix = i
        for d in range(-9, 10):
            k = (ix + d) % len(g)
            distance = (q[0] - g[k, 0]) ** 2 + (q[1] - g[k, 1]) ** 2
            if distance < best:
                i = k
                best = distance
        if dist(i) < 0:
            i = (i - 1) % len(g)
    j = (i + 1) % len(g)
    f = min(1.0, max(0.0, dist(i) / max(1e-9, dist(i) - dist(j))))
    off = (q[1] - g[i, 1] - f * (g[j, 1] - g[i, 1])) * g[i, 2] - (
        q[0] - g[i, 0] - f * (g[j, 0] - g[i, 0])
    ) * g[i, 3]
    return i, g[i, 4] + g[i, 5] * f, off
