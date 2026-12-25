"""Recompute the research dashboard data from clean MuJoCo telemetry."""
import csv
import json
from statistics import mean

import numpy as np
from scipy.signal import welch

from . import ROOT
from .car import CONTROL
from .corners import measure
from .drivers import DIRECT
from .plan11 import OUT
from .steering import high_speed
from .track import track
from .rules import outside
from .circuits import TRAIN08, VALID08


def write(name, rows):
    with (OUT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def sources():
    yield "mpc08", ROOT/"results/gp09/mpc08", "mpc08"
    yield "ppo08", ROOT/"results/gp08/trained", "ppo08"
    yield "final08", ROOT/"results/gp08/final", "ppo08"
    yield "il09", ROOT/"results/gp09/post/il", "il09"
    yield "final09", ROOT/"results/gp09/post/final", "ppo09"
    yield "cem10", ROOT/"results/gp10/deployed", "cem10"
    for driver in ("mpc11", "cem11", *DIRECT):
        yield driver, OUT/driver, driver


def build():
    laps, bends, faults = [], [], []
    for kind,folder,driver in sources():
        with (folder/"suite.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            if r["driver"] != driver or r["scenario"]!="clean" or r["seed"]!="42":
                continue
            n = r["track"]
            with np.load(folder/"traces"/f"{driver}-{n}.npz") as data:
                f = data["frames"]
            t = track(n)
            ok = r["outcome"]=="lap"
            rates = np.diff(f[:,5:7],axis=0)/CONTROL
            frequency,power = welch(np.degrees(rates[:,0]),fs=25,nperseg=min(500,len(rates)))
            fast = high_speed(f)
            laps.append(dict(driver=kind,track=n,split="train" if n in TRAIN08 else "validation" if n in VALID08 else "test",
                             outcome=r["outcome"],seconds=r["seconds"] if ok else "",violations=r["violations"],
                             high_speed_s=round(fast["fast_s"],2),steer=round(fast["fast_rate_deg_s"],4),
                             reversals=round(fast["fast_reversals_s"],5),pedal=round(float(np.sqrt(np.mean(rates[:,1]**2))),4),
                             band5=round(float(power[abs(frequency-5)<=.201].sum()/max(power.sum(),1e-10)),5)))
            if not ok:
                off = np.array([outside(t.g,int(x[61]),x[1:4]) for x in f])
                for x in f[off & ~np.r_[False,off[:-1]]]:
                    faults.append(dict(driver=kind,track=n,at_m=round(x[7]),kmh=round(x[4]*3.6),offset=round(x[8],2)))
                continue
            for b in measure(t,f):
                s = b["at_m"]
                near = f[(f[:,7]>=s-30)&(f[:,7]<=s+30)]
                approach = f[(f[:,7]>=s-160)&(f[:,7]<=s)&(f[:,6]<-.1)]
                if len(near):
                    bends.append(dict(driver=kind,track=n,**b,min_kmh=round(float(near[:,4].min()*3.6),1),
                                      first_brake_m=round(float(s-approach[0,7]),1) if len(approach) else ""))
    write("laps.csv",laps)
    write("corners.csv",bends)
    write("excursions.csv",faults)
    write("standings.csv",standings(laps))
    pilots = []
    for path in sorted(OUT.glob("*11-*-100.json")):
        d = json.loads(path.read_text())
        for row in d["history"]:
            result = list(row["validation"].values())
            pilots.append(dict(driver=d["algorithm"],seed=d["seed"],ticks=row["ticks"],
                               selected=int(d["selected"]==row["ticks"]),seconds=round(row["elapsed"],2),
                               legal=sum(r["legal"] for r in result),
                               progress=round(100*mean(r["fraction"] for r in result),2)))
    write("pilots.csv",pilots)


def standings(laps):
    base = {r["track"]:float(r["seconds"]) for r in laps if r["driver"]=="cem10" and r["seconds"]}
    rows = []
    for driver in dict.fromkeys(r["driver"] for r in laps):
        group = [r for r in laps if r["driver"]==driver]
        gaps = [100*(float(r["seconds"])/base[r["track"]]-1) for r in group
                if r["seconds"] and r["track"] in base]
        rows.append(dict(driver=driver,legal=len(gaps),attempts=len(group),wins=sum(g<0 for g in gaps),
                         gap=round(mean(gaps),4) if gaps else "",
                         cuts=sum(int(r["violations"]) for r in group),
                         **{key:round(mean(float(r[key]) for r in group),4)
                            for key in ("steer","reversals","pedal","band5")}))
    return sorted(rows,key=lambda r:(-r["legal"],r["cuts"],r["gap"] if r["gap"]!="" else 999))


if __name__=="__main__":
    build()
