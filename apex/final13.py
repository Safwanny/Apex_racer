"""Refine each distinct finalist, audit before promotion and publish the local seven."""
import json
from statistics import mean

import torch

from .circuits import VALID08
from .data12 import sha
from .polish13 import tune
from .qualify13 import ALL, clean, replay, tables, write
from .report13 import old_results, paired, read
from .season13 import MODELS, OUT
from .search11 import store
from .stress13 import run, scenarios


def passes(row, laps, checks):
    if not clean(laps) or len(checks)!=16 or any(r["outcome"]!="lap" for r in checks):
        return False
    if mean(r["gap"] for r in laps)>=row["gap"]-.0001:
        return False
    if min(r["min_room"] for r in laps)<min(.1,row["clean_room"]-.005):
        return False
    if min(r["room"] for r in checks if r["test"]!="stint")<min(.1,row["kick_room"]-.005):
        return False
    return all(mean(r[m] for r in laps)<=row[m]+limit
               for m,limit in zip(("steer","reversals","pedal"),(.015,.004,.01)))


def refine(row):
    key = row["model"]
    folder = OUT/"polish"/key
    fit = tune(key,folder)
    if not fit["accepted"]:
        return None, "Retained after fast simulation"
    path = folder/"candidate.json"
    rec = json.loads(path.read_text())
    tag = key+"-refined"
    laps = replay(tag,rec,ALL)
    if not clean(laps):
        return None, "Retained after lap failures"
    evidence = folder/"challenges.json"
    checks = json.loads(evidence.read_text()) if evidence.exists() else {}
    for name,test,push in scenarios():
        case = f"{name}-{test}-{push}"
        if case not in checks:
            checks[case] = run(key,name,test,push,checkpoint=path)
            store(evidence,checks)
    stress = [r for s in checks.values() for r in s]
    if not passes(row,laps,stress):
        return None, "Retained after full audit"
    return dict(rec,record=tag),"Promoted"


def publish():
    refs = old_results()
    output, audit, pairs, stress = [],[],[],[]
    windows = {(r["track"],int(r["turn"])):r for r in read(OUT.parent/"gp12/turns.csv") if r["model"]=="cem11"}
    for row in json.loads((OUT/"qualified.json").read_text()):
        key = row["model"]
        new, decision = refine(row)
        base = MODELS/f"{key}.json"
        choice = new or json.loads(base.read_text())
        folder = OUT/"polish"/key
        meta = json.loads((folder/"refinement.json").read_text())
        episode = json.loads((OUT/"replay"/(choice["record"]+".json")).read_text())
        laps = [v["lap"] for v in episode["results"].values()]
        check = json.loads((folder/"challenges.json").read_text()) if new else json.loads(
            (OUT/"challenges"/f"{key}.json").read_text())["results"]
        checks = [r for rows in check.values() for r in rows]
        assert clean(laps) and len(checks)==16 and all(r["outcome"]=="lap" for r in checks)
        stress.extend(checks)
        for k in ("ppo08","final08","final09","cem11","R-271","R-guard","il09","mpc11","cem10","mpc08"):
            pairs.append(paired(key,laps,k,refs[k]))
        final = dict(row,record=choice["record"],gap=paired(key,laps,"cem11",refs["cem11"])["gap"],
                     ticks=row["ticks"]+meta["ticks"],clean_room=min(r["min_room"] for r in laps),
                     kick_room=min(r["room"] for r in checks if r["test"]!="stint"))
        for metric in ("steer","pedal","reversals","band5"):
            final[metric] = round(mean(r[metric] for r in laps),6)
        sectors = {"slow":[],"fast":[]}
        for name in VALID08:
            for t in episode["results"][name]["turns"]:
                ref = windows[name,t["turn"]]
                group = "slow" if float(ref["marker_kmh"])<130 else "fast"
                sectors[group].append(100*(t["segment_s"]/float(ref["segment_s"])-1))
        final.update({k:round(mean(v),5) for k,v in sectors.items()})
        dest = MODELS/"selected"/f"{key}.json"
        dest.parent.mkdir(exist_ok=True)
        store(dest,choice)
        final["sha256"] = sha(dest)
        output.append(final)
        audit.append(dict(model=key,rounds=len(meta["history"]),ticks=meta["ticks"],
                          train_before=meta["start"]["loss"],train_after=meta["best"]["loss"],
                          val_before=meta["validation"]["seconds"],val_after=meta["after"]["seconds"],
                          old_gap=row["gap"],new_gap=final["gap"],decision=decision))
        print("Decision",key,decision,flush=True)
    tables()
    write("refinement.csv",audit)
    write("finalists.csv",output)
    write("final-paired.csv",pairs)
    write("final-stress.csv",stress)
    store(OUT/"roster.json",output)


if __name__=="__main__":
    torch.set_num_threads(1)
    publish()
