"""Frozen MuJoCo replay. Never train from these rows or rank an invalid lap on pace."""
import csv
import json
from statistics import mean

import numpy as np
from scipy.signal import welch

from . import ROOT
from .car import CONTROL
from .circuits import TRAIN08, UNSEEN08, VALID08
from .data12 import OUT, WEIGHTS, sha
from .pedal11 import crossings
from .search11 import store
from .steering import high_speed
from .trial import Trial, CHANNELS

TRACES = OUT / "traces"
REPLAYS = OUT / "replay"


def write(name, rows):
    if not rows:
        return
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def reference():
    with (ROOT / "results/gp11/laps.csv").open() as stream:
        return {r["track"]:float(r["seconds"]) for r in csv.DictReader(stream)
                if r["driver"] == "cem11" and r["outcome"] == "lap"}


def measure(trial, key, ref):
    f = np.asarray(trial.frames)
    r = trial.results[0]
    ok = r["outcome"] == "lap"
    rates = np.diff(f[:,5:7], axis=0)/CONTROL
    hz,power = welch(np.degrees(rates[:,0]), fs=1/CONTROL, nperseg=min(500,len(rates)))
    fast = high_speed(f)
    invalid = np.flatnonzero(f[:,CHANNELS.index("invalid")])
    fraction = f[invalid[0],7]/trial.t.length if invalid.size else r["progress"]
    return dict(model=key, track=trial.name, outcome=r["outcome"],
                legal_s=r["seconds"] if ok else "", cuts=r["violations"],
                progress=round(100*max(0., min(1., fraction)), 3),
                gap=round(100*(r["seconds"]/ref-1), 5) if ok else "",
                steer=round(fast["fast_rate_deg_s"], 4),
                reversals=round(fast["fast_reversals_s"], 5),
                pedal=round(float(np.sqrt(np.mean(rates[:,1]**2))), 4),
                band5=round(float(power[abs(hz-5)<=.201].sum()/max(power.sum(),1e-10)),5),
                fast_s=round(fast["fast_s"], 3), lock_s=r["lock_s"], spin_s=r["spin_s"])


def summary(rows):
    times = [r["gap"] for r in rows if r["legal_s"] != ""]
    return dict(model=rows[0]["model"], legal=len(times), attempts=len(rows),
                cuts=sum(r["cuts"] for r in rows),
                walls=sum(r["outcome"] == "wall" for r in rows),
                wins=sum(v<0 for v in times), gap=round(mean(times), 4) if times else "",
                **{k:round(mean(r[k] for r in rows), 5)
                   for k in ("progress","steer","reversals","pedal","band5")})


def report():
    rows, faults, standings, full = [], [], [], []
    for path in sorted(REPLAYS.glob("*.json")):
        results = json.loads(path.read_text())["results"]
        laps = [v["lap"] for v in results.values()]
        rows.extend(laps)
        faults.extend(f for v in results.values() for f in v["crossings"])
        if set(VALID08) <= results.keys():
            standings.append(summary([results[n]["lap"] for n in VALID08]))
        if len(laps) == 15:
            full.append(summary(laps))
    standings.sort(key=lambda r:(-r["legal"],r["walls"],r["cuts"],-r["progress"],
                                 r["gap"] if r["gap"] != "" else 0))
    write("validation.csv", standings)
    write("challenge.csv", full)
    write("laps.csv", rows)
    write("crossings.csv", faults)


def replay(key, kind="apex12", path=None, challenge=False):
    if path is None:
        path = WEIGHTS / (key + (".json" if kind == "apex12r" else ".pt"))
    TRACES.mkdir(exist_ok=True)
    REPLAYS.mkdir(exist_ok=True)
    dest = REPLAYS / f"{key}.json"
    record = (json.loads(dest.read_text()) if dest.exists() else
              dict(source=str(path.relative_to(ROOT)), model=sha(path), driver=kind, seed=42, results={}))
    if record["model"] != sha(path) or record["driver"] != kind:
        raise ValueError(f"{key} checkpoint differs from recorded experiment")
    rows = record["results"]
    ref = reference()
    for n in VALID08 + (TRAIN08 + UNSEEN08 if challenge else ()):
        if n not in VALID08 and any(rows[v]["lap"]["outcome"] != "lap" for v in VALID08):
            break
        if n in rows:
            continue
        t = Trial(n, kind, clean=True, seed=42, checkpoint=path)
        while not t.outcome:
            t.step()
        f = np.asarray(t.frames)
        row = measure(t, key, ref[n])
        rows[n] = dict(lap=row, crossings=list(crossings(t.t, f, key, n)))
        for event in rows[n]["crossings"]:
            event["turn"] = int(event["turn"]) if event["turn"] != "" else ""
        np.savez_compressed(TRACES/f"{key}-{n}.npz", frames=f, columns=CHANNELS,
                            track=n, driver=kind, outcome=t.outcome)
        store(dest, record)
        print(key, n, t.outcome, row["cuts"], row["legal_s"], flush=True)
    report()
    return summary([rows[n]["lap"] for n in VALID08])
