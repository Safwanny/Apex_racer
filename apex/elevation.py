"""Mapzen Terrarium heights sampled on the original metric centre line."""

import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter

from . import ROOT

SOURCE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14"
HEIGHT_SOURCE = "https://www.formula1.com/en/latest/article/highs-and-lows-which-f1-track-has-the-most-elevation-changes-.7I9JEcBw3R2AqXbnJ6hyvc.7I9JEcBw3R2AqXbnJ6hyvc"
RANGES = {
    "spa": 102.2,
    "austria": 63.5,
    "interlagos": 43.0,
    "suzuka": 40.4,
    "hungary": 34.7,
    "austin": 30.9,
    "barcelona": 29.6,
    "bahrain": 16.9,
    "monza": 12.8,
    "silverstone": 11.3,
    "abudhabi": 10.7,
    "hockenheim": 4.3,
    "mexico": 2.8,
}
DATA = ROOT / "data/circuits"
FOLDER = DATA / "terrain"


@lru_cache(maxsize=12)
def tile(u, v):
    path = ROOT / ".runtime" / f"{u}-{v}.png"
    url = f"{SOURCE}/{u}/{v}.png"
    if not path.exists():
        with urlopen(url, timeout=30) as f:
            path.write_bytes(f.read())
    with Image.open(path) as im:
        h = np.asarray(im.convert("RGB"), float) @ [256.0, 1.0, 1 / 256] - 32768
    if h.shape != (256, 256):
        raise ValueError(f"Bad tile {url}")
    return h, dict(url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def profile(key, g, registration):
    lat0, lon0, a = (registration[k] for k in ("latitude", "longitude", "rotation_rad"))
    # Rotation in east/north axes. No warping or scaling of the course.
    east = (g[:, 0] * np.cos(a) + g[:, 1] * np.sin(a)) / registration["length_scale"]
    north = (g[:, 0] * np.sin(a) - g[:, 1] * np.cos(a)) / registration["length_scale"]
    b = np.deg2rad(lat0)
    lat = lat0 + north / (111132.92 - 559.82 * np.cos(2 * b) + 1.175 * np.cos(4 * b))
    lon = lon0 + east / (111412.84 * np.cos(b) - 93.5 * np.cos(3 * b))
    xy = (
        np.c_[(lon + 180) / 360, (1 - np.arcsinh(np.tan(np.deg2rad(lat))) / np.pi) * 0.5] * 2**22
        - 0.5
    )
    raw = np.zeros(len(g))
    used = {}
    for i, (x, y) in enumerate(xy):
        for u in (int(x), int(x) + 1):
            for v in (int(y), int(y) + 1):
                values, meta = tile(u // 256, v // 256)
                used[meta["url"]] = meta
                raw[i] += values[v % 256, u % 256] * (1 - abs(x - u)) * (1 - abs(y - v))
    length = g[:, 5].sum()
    spacing = length / len(g)
    sigma = 70.0
    filtered = median_filter(raw, 2 * round(15 / spacing) + 1, mode="wrap")
    while True:
        smooth = gaussian_filter1d(filtered, sigma / spacing, mode="wrap")
        grade = np.gradient(np.r_[smooth[-1], smooth, smooth[0]])[1:-1] / spacing
        if abs(grade).max() < 0.16 or sigma >= 160:
            break
        sigma += 10
    z = smooth - smooth.min()
    factor = RANGES.get(key, float(np.ptp(z))) / np.ptp(z)
    z *= factor
    grade *= factor
    summary = dict(
        range_source=HEIGHT_SOURCE if key in RANGES else "terrain",
        height_scale=float(factor),
        provider="Mapzen Terrain Tiles on AWS",
        processed_utc=datetime.now(timezone.utc).isoformat(),
        registration=registration,
        tiles=list(used.values()),
        raw_min_m=float(raw.min()),
        raw_max_m=float(raw.max()),
        smoothing_sigma_m=sigma,
        datum_offset_m=float(smooth.min()),
        range_m=float(np.ptp(z)),
        max_abs_grade_pct=float(100 * abs(grade).max()),
        note="Relative terrain before bridge clearance",
    )
    (FOLDER / f"{key}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return z
