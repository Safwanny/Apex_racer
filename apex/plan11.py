"""Smooth bounded line displacement followed by a fresh braking and traction pass."""
import json
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from . import ROOT
from .onboard import survey
from .planning import geometry, envelope, race_plan, room_for, solve
from .control import corridor

OUT = ROOT / "results/gp11"
MODELS = ROOT / "models/gp11"
# apex bias, exit bias in metres, lateral/braking envelope, slow corner bonus, brake relief
INITIAL = (0.0, 0.0, 1.8, 1.0, .8, -.2)
DEFAULT = (0.0, 0.0, 3.0, 1.0, .6, -.2)


@lru_cache(maxsize=40)
def basis(name, error):
    road = corridor(name, error)
    atlas = survey(name, error)
    xy = atlas.xy
    normals = geometry(xy)[1]
    ref = race_plan(name, error)
    offsets = np.sum((ref[:, :2] - xy)*normals, axis=1)
    k = road[:, 5]
    positive, negative = [maximum_filter1d(sign*k, 31, mode="wrap") for sign in (1, -1)]
    linked = maximum_filter1d((np.minimum(positive, negative) > .035).astype(float), 35, mode="wrap")
    # Smooth corrections across the turn. Use a downstream straight as an exit cue.
    bias = gaussian_filter1d(np.tanh(k*48), 9, mode="wrap")
    clear = np.exp(-gaussian_filter1d(abs(k), 12, mode="wrap")*70)
    exit_bias = (np.roll(bias, 7)-np.roll(bias, -7))*np.roll(clear, -25)
    return xy, normals, offsets, room_for(atlas, 1.37), bias, exit_bias, linked, ref


def generate(name, params, error=0.):
    xy, normals, offset, room, apex, exit_bias, linked, ref = basis(name, error)
    a, b, lateral, brake, bonus, easing = params
    # Attenuate both lateral displacement and speed changes with survey uncertainty.
    trust = max(0., 1-14*error)
    if not trust:
        return ref.copy()
    shift = np.clip(offset + trust*(a*apex + b*exit_bias), -room[:,0], room[:,1])
    path = solve(xy + shift[:,None]*normals, ref[:,8], True)
    v = envelope(path[:,4], path[:,5], path[:,8], True, .65+trust*(lateral-.65), .32+trust*(brake-.32))
    correction = bonus*np.clip((45-v)/25, 0, 1) + easing*np.clip(-path[:,7]/10, 0, 1)
    blend = gaussian_filter1d(linked, 5, mode="wrap")
    path[:,6] = (1-blend)*gaussian_filter1d(v+trust*correction, 1.2, mode="wrap")+blend*ref[:,6]
    if error:
        # Keep the reference line for uncertain maps. Smoothly withdraw the
        # speed bonus before high-speed sweepers, where small errors matter.
        weight = np.clip((42.-ref[:,6])/12., 0., 1.)
        delta = gaussian_filter1d(weight*(path[:,6]-ref[:,6]), 4, mode="wrap")
        path = ref.copy()
        path[:,6] += trust*delta
    path[:,7] = (np.roll(path[:,6],-1)**2-path[:,6]**2)/(2*path[:,4])
    return path


@lru_cache(maxsize=36)
def plan(name, kind, error):
    params = DEFAULT if kind == "mpc11" else json.loads((MODELS/"cem11.json").read_text())["params"]
    return generate(name, params, error)
