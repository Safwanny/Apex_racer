"""Merge geographic GP maps, measured widths, published lengths and terrain."""

import hashlib
import json
from urllib.request import urlopen

import numpy as np

from . import ROOT
from .elevation import profile

FOLDER = ROOT / "data/circuits"
CACHE = ROOT / ".runtime"
ROSTER = json.loads((FOLDER / "roster.json").read_text(encoding="utf8"))
CIRCUITS = {key: (r["name"], r["tum"]) for key, r in ROSTER.items()}
MAPS = {key: (r["geo"], r["length_m"]) for key, r in ROSTER.items()}


def group(split):
    return tuple(k for k, r in ROSTER.items() if r["split"] == split)


TRAIN08, VALID08, UNSEEN08 = map(group, ("training", "validation", "unseen"))
LEGACY = ("austria", "bahrain", "barcelona", "monza", "suzuka", "spa", "silverstone", "qatar")


def load_tum(key):
    source = CIRCUITS[key][1] + ".csv"
    expected = json.loads((FOLDER / "tum.json").read_text())[source]
    path = CACHE / source
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        with urlopen(
            "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/" + source,
            timeout=30,
        ) as f:
            path.write_bytes(f.read())
    raw = path.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != expected:
        raise ValueError(f"{source}: unexpected TUM revision")
    return np.loadtxt(path, delimiter=",")


def arc(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1))]


def sample(p, n):
    s = arc(p)
    return np.stack([np.interp(np.arange(n) * s[-1] / n, s, np.r_[a, a[0]]) for a in p.T], 1)


def geo(key):
    raw = (FOLDER / "geographic.json").read_bytes()
    a = np.asarray(json.loads(raw)[MAPS[key][0]])
    lon, lat = a[0]
    b = np.deg2rad(lat)
    metres = [
        111412.84 * np.cos(b) - 93.5 * np.cos(3 * b),
        111132.92 - 559.82 * np.cos(2 * b) + 1.175 * np.cos(4 * b),
    ]
    return (a[:-1] - a[0]) * metres, lon, lat, metres


def align(a, ref):
    # Global similarity followed by robust closest point registration.
    from scipy.spatial import cKDTree

    n = 2048
    u, v = sample(a, n), sample(ref, n)
    f, g = [np.fft.fft(p - p.mean(0), axis=0) for p in (u, v)]
    shift = int(np.argmax(np.fft.ifft(g * f.conj(), axis=0).real.sum(axis=1)))
    A = u - u.mean(0)
    B = np.roll(v, -shift, axis=0)
    tree = cKDTree(sample(ref, round(arc(ref)[-1])))
    keep = np.ones(n, bool)
    points = tree.data
    for _ in range(40):
        X, Y = A[keep], B[keep]
        left, _, right = np.linalg.svd((X - X.mean(0)).T @ (Y - Y.mean(0)))
        rot = left @ right
        if np.linalg.det(rot) < 0:
            raise ValueError("Reference registration would mirror the circuit")
        origin = Y.mean(0) - (X.mean(0) + u.mean(0)) @ rot
        d, idx = tree.query(u @ rot + origin)
        B = points[idx]
        keep = d < max(6.0, np.percentile(d, 81))
    return a @ rot + origin, d, rot


def check_layout(key, g):
    r = ROSTER[key]
    if not np.isfinite(g).all() or abs(g[-1, 4] + g[-1, 5] - r["length_m"]) > 0.02:
        raise ValueError(f"{key}: length or numeric error")
    yaw = np.unwrap(np.arctan2(g[:, 3], g[:, 2]))
    if (
        np.cos(yaw[0] - np.deg2rad(r["heading_deg"])) < 0.999
        or np.max(abs(yaw[:35] - yaw[0])) > 0.04
    ):
        raise ValueError(f"{key}: wrong race start or heading")
    near = abs(g[:, 4] - r["first_bend_m"]) < 48
    # Inspect the first lobe independently of an immediate opposite turn at a chicane.
    change = yaw[near] - yaw[near][0]
    if np.max(change * (1 if r["first_bend"] == "R" else -1)) < 0.2:
        raise ValueError(f"{key}: first corner does not match the FIA map")
    for e in (g[:, 6:8], g[:, 8:10]):
        if np.min(np.sum((np.roll(e, -1, axis=0) - e) * g[:, 2:4], axis=1)) <= 0:
            raise ValueError(f"{key}: road boundary folds at an apex")


def build(key):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    def smooth(x, sigma):
        return gaussian_filter1d(x, sigma, axis=0, mode="wrap")

    ref, lon, lat, metres = geo(key)
    code, length = MAPS[key]
    n = round(length / 3)
    source = CIRCUITS[key][1]
    use_ref = not source or key in ("barcelona", "abudhabi", "zandvoort")
    info = dict(
        geo_id=code, nominal_m=length, centre="Bacinger" if use_ref else "TUM", rotation_rad=0.0
    )
    if source:
        a = load_tum(key)
        registered, errors, _ = align(a[:, :2], ref)
        info.update(
            widths=source + ".csv",
            median_alignment_error_m=round(float(np.median(errors)), 3),
            max_alignment_error_m=round(float(errors.max()), 3),
        )
    # Project the race-start marker independently of the source polyline origin.
    # Work in geographic metres before applying the length correction.
    r = ROSTER[key]
    anchor = (np.array(r["race_start_lon_lat"]) - [lon, lat]) * metres
    path = smooth(sample(ref if use_ref else registered, n), 3.0 if use_ref else 1.8)

    def anchored(path):
        delta = np.roll(path, -1, axis=0) - path
        frac = np.clip(np.sum((anchor - path) * delta, axis=1) / np.sum(delta**2, axis=1), 0.0, 1.0)
        nearest = path + delta * frac[:, None]
        j = np.argmin(np.linalg.norm(nearest - anchor, axis=1))
        if np.linalg.norm(nearest[j] - anchor) > 3:
            raise ValueError(f"{key}: start outside reference")
        return sample(np.vstack([nearest[j], np.roll(path, -j - 1, axis=0)]), n)

    p = anchored(path)
    # Protect the inside edge and a four-metre apron at sharp hairpins.
    # Smooth only bends where the inward offset would fold back on itself.
    if source:
        tree = cKDTree(registered)
        for _ in range(12):
            along = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
            along /= np.linalg.norm(along, axis=1, keepdims=True)
            nxt = np.roll(along, -1, axis=0)
            k = (along[:, 0] * nxt[:, 1] - along[:, 1] * nxt[:, 0]) / np.linalg.norm(
                np.roll(p, -1, axis=0) - p, axis=1
            )
            widths = smooth(a[tree.query(p)[1], 2:], 4.0)
            inside = np.where(k > 0, widths[:, 1], widths[:, 0])
            need = abs(k) * (inside + 4.1) > 0.96
            if not need.any():
                break
            from scipy.ndimage import maximum_filter1d

            weight = smooth(maximum_filter1d(need.astype(float), 7, mode="wrap"), 3.0)
            p = anchored(p + weight[:, None] * (smooth(p, 1.3) - p))
    info.update(start_reference=r["map"], first_bend=r["first_bend"], numbered_turns=r["turns"])
    if source:
        dist, index = cKDTree(registered).query(p)
        w = a[index, 2:].copy()
        if use_ref:
            w[dist > 7] = np.median(w, axis=0)
            info["estimated_width_fraction"] = round(float(np.mean(dist > 7)), 4)
        w = smooth(w, 4.0)
        blob = json.loads((FOLDER / "tum.json").read_text())[source + ".csv"]
    else:
        if key != "qatar":
            raise ValueError("Missing road widths")
        w = np.full((n, 2), 6.0)
        info.update(widths="https://www.lcsc.qa/circuit-and-venue-hire", constant_width_m=12.0)
        blob = hashlib.sha256(json.dumps(ref.tolist()).encode()).hexdigest()
    scale = length / arc(p)[-1]
    info.update(
        latitude=lat + p[0, 1] / metres[1], longitude=lon + p[0, 0] / metres[0], length_scale=scale
    )
    p = (p - p[0]) * [1, -1] * scale
    d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    normal = np.c_[-d[:, 1], d[:, 0]]
    s = arc(p)
    g = np.c_[p, d, s[:-1], np.diff(s), p - normal * w[:, 1:], p + normal * w[:, :1]]
    check_layout(key, g)
    z = profile(key, g, info)
    np.savez_compressed(
        FOLDER / (key + ".npz"), g=g, z=z, source=source + ".csv" if source else code, blob=blob
    )
    print(key, round(s[-1], 1), round(float(np.ptp(z)), 1), round(100 * scale - 100, 2))


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:] or CIRCUITS:
        build(key)
