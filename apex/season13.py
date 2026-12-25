"""Static plan proposals for GP13. Compilation uses road geometry and frozen policies only."""
from functools import lru_cache
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ROOT
from .plan11 import basis, plan
from .planning import cem_plan, race_plan, solve
from .search12 import residual

OUT = ROOT / "results/gp13"
MODELS = ROOT / "models/gp13"
RUN = ROOT / "runs/gp13"
# source, objective. Training parameters have no track-specific entries.
FAMILIES = {
    "attack": ("R-271", "pace"),
    "linked": ("R-guard", "chicane"),
    "flow": ("R-42", "smooth"),
    "line": ("cem11", "line"),
    "apex": ("mpc11", "corner"),
    "drive": ("cem10", "exit"),
    "tour": ("mpc08", "margin"),
    "ppo09": ("final09", "pace"),
    "ppo08": ("ppo08", "smooth"),
    "il09": ("il09", "margin"),
}
SEEDS = (42, 137, 271)
NEURAL = ("ppo09", "ppo08", "il09")


def smooth(x, size):
    return gaussian_filter1d(x, size, mode="wrap")


@lru_cache(maxsize=240)
def features(name, role, frozen=False, gains=(.34, .58, 8)):
    parent, _ = FAMILIES[role]
    xy, normals, _, room, apex, exit_, linked, _ = basis(name, 0.)
    if parent.startswith("R-"):
        source = json.loads((ROOT / "models/gp12" / f"{parent}.json").read_text())
        base = residual(name, source["weights"], source.get("guard",False))
    elif parent == "cem10":
        base = cem_plan(name, 0.)
    elif parent == "mpc08":
        base = race_plan(name, 0.)
    elif role in NEURAL:
        from .teachers13 import proposal
        base = proposal(name, role, frozen, gains)
    else:
        base = plan(name, parent, 0.)
    speed = base[:,6]
    k = abs(base[:,5])
    # Overlapping bases distinguish late braking, low-speed bends and acceleration.
    mix = np.stack((np.ones(len(base)), np.clip((43-speed)/25,0,1),
                    np.clip((speed-35)/26,0,1), np.clip(-base[:,7]/12,0,1),
                    np.clip(base[:,7]/8,0,1), np.tanh(k*43),
                    np.tanh((np.roll(speed,-15)-speed)/14)), axis=1)
    offset = np.sum((base[:,:2]-xy)*normals, axis=1)
    mask = smooth(linked, 5)
    return base, mix, offset, mask


def build(name, role, params, frozen=False, gains=(.34, .58, 8)):
    """First seven terms adjust speeds, last three tune placement and linked-turn pace."""
    base, mix, offset, mask = features(name, role, frozen, gains)
    xy, normals, _, room, apex, exit_, _, _ = basis(name, 0.)
    p = np.asarray(params)
    if p.shape != (10,) or not np.isfinite(p).all():
        raise ValueError("Invalid GP13 weights")
    if not p.any():
        return base.copy()
    # Transition smoothly back to the previously successful line through linked turns.
    shift = p[7]*apex+p[8]*exit_
    guard = 1.-mask
    lateral = np.clip(offset+shift*guard, -room[:,0], room[:,1])
    path = solve(xy+normals*lateral[:,None], base[:,8], True) if p[7] or p[8] else base.copy()
    delta = smooth(mix @ p[:7], 5)
    path[:,6] = np.clip(base[:,6]+guard*delta+mask*p[9], 4., 94.)
    path[:,7] = (np.roll(path[:,6],-1)**2-path[:,6]**2)/(2*path[:,4])
    return path


def deploy(name, record):
    role = record.get("base_role",record["role"])
    params = np.array(record["params"], dtype=float)
    scale = record.get("scale", 1.)
    params[7:9] *= record.get("line_scale",scale)
    frozen = record.get("use_parent",False)
    gains = tuple(record.get("gains",(.34, .58, 8)))
    path = build(name,role,params,frozen,gains)
    base, _, _, mask = features(name, role, frozen, gains)
    taper = np.clip((base[:,6]-33)/15,0,1)
    delta = path[:,6]-base[:,6]
    gain = scale*(1.-record.get("fast_relief",0.)*taper)
    path[:,6] = base[:,6]+gain*delta-mask*record.get("chicane_relief",0.)
    path[:,7] = (np.roll(path[:,6],-1)**2-path[:,6]**2)/(2*path[:,4])
    return path
