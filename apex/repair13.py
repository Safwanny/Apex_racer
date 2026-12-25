"""Test whether the remaining CEM-10 disturbance failure can be repaired globally."""
import json
from statistics import mean

import torch

from .qualify13 import ALL, clean, replay, tables, write
from .search11 import store
from .season13 import MODELS, OUT, RUN
from .stress13 import run, scenarios


def investigate():
    baseline = json.loads((MODELS/"drive.json").read_text())
    baseline.pop("record")
    evidence = OUT/"drive-repair.json"
    records = json.loads(evidence.read_text()) if evidence.exists() else {}
    for i, reduction in enumerate((.5, 1., 2., 4.), 1):
        # The high-speed basis tapers to zero in slow corners. Keep the line fixed.
        params = baseline["params"].copy()
        params[2] -= reduction
        spec = dict(baseline, params=params)
        tag = f"drive-repair{i}"
        path = RUN/(tag+".json")
        RUN.mkdir(exist_ok=True,parents=True)
        store(path,spec)
        check = records.setdefault(tag,dict(spec=spec,stress={}))
        assert check["spec"] == spec
        tests = sorted(scenarios(),key=lambda x:x!=("zandvoort","corner",.7))
        for name,test,push in tests:
            key = f"{name}-{test}-{push}"
            if key not in check["stress"]:
                check["stress"][key] = run("drive",name,test,push,checkpoint=path)
                store(evidence,records)
            if any(r["outcome"]!="lap" for r in check["stress"][key]):
                print(tag,"failed",check["stress"][key],flush=True)
                break
        else:
            laps = replay(tag,spec,ALL)
            tables()
            if clean(laps):
                check["gap"] = round(mean(r["gap"] for r in laps),5)
                store(evidence,records)
                print(tag,"repaired",check["gap"],flush=True)
                break
    write("drive-repair.csv",[dict(candidate=tag,**r) for tag,item in records.items()
                              for rows in item["stress"].values() for r in rows])


if __name__=="__main__":
    torch.set_num_threads(1)
    investigate()
