"""Reconstruct GP13 measurements, comparisons and the seven-driver shortlist from saved laps."""
from collections import defaultdict
import csv
import json
from statistics import mean

from . import ROOT
from .circuits import VALID08
from .data12 import sha
from .qualify13 import ALL, clean, write
from .season13 import OUT, MODELS, FAMILIES
from .search11 import store


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def old_results():
    # Keep original benchmark identity for each distinct historic checkpoint.
    records = defaultdict(list)
    for path in sorted((ROOT/"results").glob("gp*/**/suite.csv")):
        if path.is_relative_to(OUT):
            continue
        for row in read(path):
            if (row.get("scenario"),row.get("seed"),row.get("lap"))!=("clean","42","1"):
                continue
            key = row["driver"]
            if key=="ppo08" and path.parent.name=="final":
                key = "final08"
            if key=="ppo09":
                key = path.parent.name+"09"
            records[key].append(dict(track=row["track"],outcome=row["outcome"],
                                     legal_s=row["seconds"] if row["outcome"]=="lap" else "",
                                     cuts=int(row["violations"]),source=str(path.relative_to(ROOT))))
    for row in read(OUT.parent/"gp12/laps.csv"):
        key = row["model"]
        records[key].append(dict(track=row["track"],outcome=row["outcome"],legal_s=row["legal_s"],
                                 cuts=int(row["cuts"]),source="results/gp12/laps.csv"))
    return records


def paired(key, rows, opponent, reference):
    ref = {r["track"]:float(r["legal_s"]) for r in reference if r["outcome"]=="lap"}
    gaps = {r["track"]:100*(float(r["legal_s"])/ref[r["track"]]-1) for r in rows
            if r["outcome"]=="lap" and r["track"] in ref}
    return dict(model=key, opponent=opponent, paired=len(gaps),
                wins=sum(v<0 for v in gaps.values()), ties=sum(v==0 for v in gaps.values()),
                gap=round(mean(gaps.values()),5) if gaps else "")


def history():
    refs = old_results()
    audit = []
    for key,rows in refs.items():
        assert len(rows)==len(set(r["track"] for r in rows))
        vs = paired(key,rows,"cem11",refs["cem11"])
        audit.append(dict(**vs, attempts=len(rows),cuts=sum(r["cuts"] for r in rows),
                          failed=" ".join(r["track"] for r in rows if r["outcome"]!="lap"),
                          source=rows[0]["source"]))
    write("history.csv",audit)
    return refs


def training():
    rows = []
    for key in FAMILIES:
        for path in sorted((OUT/"search").glob(f"{key}-*.json")):
            data = json.loads(path.read_text())
            for stage in data:
                pop = stage["trials"]
                best = min(pop,key=lambda r:(-r["legal"],r["loss"]))
                rows.append(dict(model=key, seed=int(path.stem.split("-")[1]), generation=stage["generation"]+1,
                                 evaluations=len(pop),ticks=sum(r["ticks"] for r in pop),
                                 seconds=stage["seconds"],legal=best["legal"],objective=best["loss"],
                                 mean_s=best["time"] if best["legal"]==8 else ""))
    write("training.csv",rows)
    return rows


def metrics():
    refs = history()
    counts = training()
    turns = read(OUT.parent/"gp12/turns.csv")
    windows = {(r["track"],int(r["turn"])):r for r in turns if r["model"]=="cem11"}
    assert len(windows)==57
    standings, pairs = [], []
    for path in sorted(MODELS.glob("*.json")):
        key = path.stem
        spec = json.loads(path.read_text())
        record = spec.pop("record")
        result = json.loads((OUT/"replay"/f"{record}.json").read_text())
        assert spec == result["spec"]
        g = result["results"]
        laps = [v["lap"] for v in g.values()]
        assert set(g)==set(ALL) and clean(laps)
        checks = OUT/"challenges"/f"{key}.json"
        stress = []
        if checks.exists():
            evidence = json.loads(checks.read_text())
            assert evidence["model"]==sha(path)
            stress = [r for s in evidence["results"].values() for r in s]
        kicks = [r for r in stress if r["test"]!="stint"]
        flying = [r for r in stress if r["lap"]==2]
        for r in stress:
            if r["test"]=="stint" and r["lap"]==1:
                assert r["legal_s"]==g[r["track"]]["lap"]["legal_s"]
        for opponent in ("cem11","R-271","R-guard","ppo08","final08","final09","il09","mpc08","mpc11","cem10"):
            pairs.append(paired(key,laps,opponent,refs[opponent]))
        sectors = [[],[]]
        for name in VALID08:
            for t in g[name]["turns"]:
                ref = windows[name,t["turn"]]
                if not t["segment_s"] or not ref["segment_s"]:
                    continue
                group = int(float(ref["marker_kmh"])>=130)
                sectors[group].append(100*(t["segment_s"]/float(ref["segment_s"])-1))
        assert sum(map(len,sectors))==len(windows)
        role = spec.get("base_role",key)
        stats = dict(model=key,record=record, parent=FAMILIES[role][0] if role==key else role,
                     legal=len(laps),gap=paired(key,laps,"cem11",refs["cem11"])["gap"],
                     slow=round(mean(sectors[0]),5),fast=round(mean(sectors[1]),5),
                     **{m:round(mean(r[m] for r in laps),6) for m in ("steer","reversals","pedal","band5")},
                     clean_room=min(r["min_room"] for r in laps),
                     fly=sum(r["outcome"]=="lap" for r in flying),
                     kicks=sum(r["outcome"]=="lap" for r in kicks),
                     kick_room=min((r["room"] for r in kicks),default=""),
                     stress_rows=len(stress), ticks=sum(r["ticks"] for r in counts if r["model"]==role))
        standings.append(stats)
    write("standings.csv",sorted(standings,key=lambda r:r["gap"]))
    write("paired.csv",pairs)
    return standings


def shortlist(rows):
    eligible = [r for r in rows if r["legal"]==15 and r["fly"]==4 and r["kicks"]==8 and r["stress_rows"]==16]
    if len(eligible)<7:
        raise ValueError(f"Only {len(eligible)} eligible. Complete checks or repair failures first.")
    # Keep one representative for each tuned plan. E.g. three residuals over linked
    # compete with that plan, unless there is independent evidence of a new niche.
    ranked = sorted(eligible,key=lambda r:r["gap"])
    unique = {}
    for r in ranked:
        source = r["parent"] if r["model"] not in FAMILIES else r["model"]
        unique.setdefault(source,r)
    if len(unique)<7:
        raise ValueError("Too few independent clean plans")
    threshold = max(ranked[0]["gap"]+1.25, list(unique.values())[6]["gap"])
    pool = [r for r in unique.values() if r["gap"]<=threshold]
    winners = []
    for name, criterion in (
            ("Pace",lambda r:r["gap"]),
            ("Balance",lambda r:(r["steer"]>3 or r["pedal"]>1.6 or r["reversals"]>.1,r["gap"])),
            ("Steering",lambda r:r["steer"]),
            ("Recovery",lambda r:-r["kick_room"]),
            ("Pedals",lambda r:r["pedal"]),
            ("Slow bends",lambda r:r["slow"]),
            ("Fast bends",lambda r:r["fast"])):
        winner = min(pool,key=criterion)
        winners.append(dict(slot=name, **winner))
        pool.remove(winner)
    return winners


if __name__=="__main__":
    standings = metrics()
    for r in sorted(standings,key=lambda r:r["gap"]):
        print(*(r[k] for k in ("model","gap","steer","pedal","slow","fast","fly","kicks","kick_room")))
    if all(r["stress_rows"]==16 for r in standings):
        winners = shortlist(standings)
        store(OUT/"qualified.json",winners)
        if not (OUT/"finalists.csv").exists():
            store(OUT/"roster.json",winners)
        print("Selected", [r["model"] for r in winners])
