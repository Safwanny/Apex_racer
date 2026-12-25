"""Extend three matched direct policies and measure the cost of different levels of support."""
import json

import numpy as np
from scipy.ndimage import maximum_filter1d
import torch

from . import ROOT, rl11
from .car import STEER
from .circuits import TRAIN08, VALID08
from .control import corridor
from .data12 import WEIGHTS, sha
from .direct11 import controls, observe, load, save
from .planner08 import nav_state
from .plan11 import basis
from .policy12 import restore
from .qualify13 import ALL, clean, replay, tables
from .school11 import course
from .search11 import store
from .season13 import MODELS, OUT, RUN, smooth
from .transfer12 import export_actor

KINDS = {"td3":"td311","sac":"sac11","ppo":"ppo11"}


class Correction:
    """Blend the actor's wheel and pedal targets before the physical steering rate limit."""
    def __init__(self, name, spec):
        self.road = corridor(name,0.)
        role = spec["role"]
        self.mode = spec["actor"]
        self.model = load(KINDS[role], MODELS/f"{role}.pt")
        # Ramp assistance up before tight changes of direction, then taper it at exit.
        linked = maximum_filter1d(basis(name,0.)[6],55,mode="wrap")
        self.gate = smooth(np.maximum(linked,np.roll(linked,-22)), 8)

    @torch.no_grad()
    def command(self, nav, base):
        x = observe(nav_state(nav),self.road,nav.segment)
        raw = self.model(torch.from_numpy(x)).numpy()
        proposed = np.array(controls(raw,nav.steer/STEER))
        if self.mode == "direct":
            return proposed
        trust = 1.-self.gate[nav.segment]
        if self.mode == "linked":
            return base + trust*(proposed-base)
        if self.mode == "bounded":
            return base + trust*np.clip(.10*(proposed-base),[-.004,-.055],[.004,.055])
        raise ValueError("Unknown assistance setting")


def extend(role, train, val):
    kind = KINDS[role]
    name = f"gp13-{role}-137"
    log = OUT/"rl"
    folder = RUN/"rl"
    for path in (log,folder,MODELS):
        path.mkdir(parents=True,exist_ok=True)
    master = WEIGHTS/"E-42.pt"
    frozen = folder/"il11.pt"
    source = export_actor(restore(master))
    if not frozen.exists():
        save(source,frozen,"il11",42,0)
    else:
        for k,v in load("il11", frozen).state_dict().items():
            torch.testing.assert_close(v,source.state_dict()[k],atol=0,rtol=0)
    dest = MODELS/f"{role}.pt"
    note = log/f"{role}.json"
    if note.exists():
        saved = json.loads(note.read_text())
        if saved["start"]!=sha(master) or saved["model"]!=sha(dest):
            raise ValueError("Input or output of direct training changed")
        return
    mode = "masked" if role=="ppo" else None
    rl11.train(kind,137,1000,train,val,transfer=(name,log,folder,mode))
    history = json.loads((log/f"{name}.json").read_text())
    old = json.loads((ROOT/f"results/gp12/rl/{role.upper()}-137.json").read_text())
    matched = [a["validation"]==b["validation"] for a,b in zip(history["history"],old["history"])]
    model = load(kind, folder/f"{name}.pt")
    save(model,dest,kind,137,history["selected"])
    store(note,dict(start=sha(master), model=sha(dest), matched=matched,
                    selected=history["selected"], trained=history["history"][-1]["ticks"]))


def compare(role):
    source = json.loads((MODELS/"linked.json").read_text())
    source.pop("record")
    for mode in ("direct","linked","bounded"):
        spec = dict(source, base_role="linked", role=role, actor=mode, model=sha(MODELS/f"{role}.pt"))
        key = f"{role}-{mode}"
        laps = replay(key,spec,ALL)
        if clean(laps):
            store(MODELS/f"{role}.json",dict(spec,record=key))
            print("qualified",key,flush=True)
            break
    tables()


if __name__=="__main__":
    torch.set_num_threads(1)
    train = {n:course(n) for n in TRAIN08}
    val = {n:course(n) for n in VALID08}
    for role in KINDS:
        extend(role,train,val)
        compare(role)
