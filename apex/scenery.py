"""Visual terrain ribbons. Collision geometry remains in the planar physics world."""

import math

import numpy as np


def road(track):
    g, z = track.g, track.z
    desert = track.name in ("bahrain",)
    grass = ".69 .54 .36" if desert else ".24 .43 .24"
    trim = {
        "austria": ".86 .14 .09",
        "bahrain": ".84 .11 .08",
        "barcelona": ".84 .15 .1",
        "suzuka": ".84 .085 .06",
        "spa": ".92 .65 .08",
        "monza": ".08 .49 .25",
        "silverstone": ".16 .39 .74",
    }.get(track.name, ".8 .19 .12")
    assets = [
        '<asset><texture type="skybox" builtin="gradient" rgb1=".36 .62 .85" rgb2=".91 .95 .98" width="512" height="512"/>'
    ]
    geoms = [
        '<light pos="0 0 300" dir="0.1 0.1 -1" type="directional" castshadow="false" diffuse=".29 .29 .29"/>',
        f'<geom type="plane" size="0 0 .1" pos="0 0 {z.min() - 1}" rgba="{grass} 1"/>',
    ]
    idx = np.arange(len(g))
    N = len(g)

    def strip(a, b, color, ha=0.0, hb=0.0, mask=None, reverse=False):
        k = idx if mask is None else idx[mask]
        j = (k + 1) % N
        v = np.vstack((np.c_[a[:, 0], -a[:, 1], z + ha], np.c_[b[:, 0], -b[:, 1], z + hb]))
        faces = np.vstack((np.c_[k, j, k + N], np.c_[k + N, j, j + N]))
        # Face the road upward. Upright panels face the driving corridor.
        if np.array_equal(ha, hb):
            ab, ac = v[j] - v[k], v[k + N] - v[k]
            if np.median(np.cross(ab, ac)[:, 2]) < 0:
                faces = faces[:, ::-1]
        elif a is track.barriers[1]:
            faces = faces[:, ::-1]
        if reverse:
            faces = faces[:, ::-1]
        used, inv = np.unique(faces.ravel(), return_inverse=True)
        vertex = " ".join("%.4f %.4f %.4f" % tuple(pt) for pt in v[used])
        face = " ".join(map(str, inv.tolist()))
        tag = f"s{len(assets)}"
        assets.append(
            f'<mesh name="{tag}" inertia="shell" vertex="{vertex}" face="{face}" maxhullvert="32"/>'
        )
        geoms.append(
            f'<geom type="mesh" mesh="{tag}" contype="0" conaffinity="0" rgba="{color} 1"/>'
        )

    strip(track.left, track.right, ".21 .235 .264")
    white = ".96 .96 .92"
    for edge, wall in zip((track.left, track.right), track.barriers):
        offset = edge - g[:, :2]
        unit = offset / np.linalg.norm(offset, axis=1)[:, None]
        strip(edge, wall, ".63 .54 .40" if desert else ".47 .51 .43", -0.012, -0.012)
        strip(edge - unit * 0.18, edge, white, 0.025, 0.025)
        strip(edge, edge + unit * 1.1, ".16 .52 .48", 0.008, 0.008)
        turn = (
            np.linalg.norm(np.roll(g[:, 2:4], -2, axis=0) - np.roll(g[:, 2:4], 2, axis=0), axis=1)
            > 0.036
        )
        for bit, color in enumerate((white, trim)):
            strip(edge, edge + unit * 0.83, color, 0.033, 0.033, turn & (idx % 2 == bit))
            strip(wall, wall, color, -0.04, 1.22, idx // 5 % 2 == bit)
        strip(wall - unit * 0.15, wall + unit * 0.15, white, 1.22, 1.22)
        # Close the outside of each elevated ribbon down to the ground plane.
        # Leave clearance below the upper bridge at the figure-eight crossing.
        depth = np.full(N, z.min() - 1.1) - z
        if track.decks:
            bridge = abs(idx - track.decks[1]) < 19
            depth[bridge] = -0.65
        strip(wall, wall, grass, depth, -0.035, reverse=True)
        strip(wall, wall, ".56 .58 .57", -0.04, 1.22, reverse=True)
    if track.decks:
        strip(*track.barriers, ".29 .31 .31", -0.64, -0.64, mask=bridge, reverse=True)
    # Timing gantry and start stripe.
    mid = (track.left[0] + track.right[0]) * 0.5
    width = np.linalg.norm(track.right[0] - track.left[0])
    yaw = math.atan2(-g[0, 3], g[0, 2])

    def box(d, h, length, w, b, color):
        x, y = mid + np.array([-g[0, 3], g[0, 2]]) * d
        geoms.append(
            f'<geom type="box" pos="{x} {-y} {z[0] + h}" size="{length} {w} {b}" euler="0 0 {yaw}" rgba="{color} 1"/>'
        )

    dark = ".07 .09 .11"
    for side in (-1, 1):
        box(side * (width * 0.5 + 1.6), 2.9, 0.24, 0.25, 2.9, dark)
    box(0, 5.6, 0.32, width * 0.5 + 1.9, 0.56, dark)
    box(0, 5.1, 0.33, width * 0.5 + 1.9, 0.06, trim)
    for i in range(24):
        box(width * ((i + 0.5) / 24 - 0.5), 0.03, 0.22, width / 48, 0.009, white if i % 2 else dark)
    return "".join(geoms), "".join(assets) + "</asset>"


def surface(t, x, y, progress=None):
    # Height and local slope at a point in the planar racing world.
    d = t.g[:, :2] - [x, y]
    distances = np.einsum("ij,ij->i", d, d)
    if t.decks and progress is not None:
        i = int(np.searchsorted(t.g[:, 4], progress % t.length)) % len(t.g)
        near = np.arange(i - 14, i + 15) % len(t.g)
        i = near[distances[near].argmin()]
    else:
        i = distances.argmin()
    if d[i] @ t.g[i, 2:4] > 0:
        i = (i - 1) % len(t.g)
    j = (i + 1) % len(t.g)
    grade = (t.z[j] - t.z[i]) / t.g[i, 5]
    return t.z[i] - grade * (d[i] @ t.g[i, 2:4]), grade * t.g[i, 2:4]
