"""Measure the weight contribution after selection. Never update a driver here."""
import json
from statistics import mean

import torch

from .data12 import sha
from .qualify13 import ALL, replay, tables, write
from .report13 import old_results, paired
from .season13 import MODELS, NEURAL, OUT


def audit():
    refs = old_results()
    summary = []
    for key in NEURAL:
        spec = json.loads((MODELS/"selected"/f"{key}.json").read_text())
        record = spec.pop("record")
        parent = sha(MODELS/"parents"/f"{key}.pt")
        assert parent == json.loads((OUT/f"fit-{key}.json").read_text())["parent"]
        assert spec["network"] == sha(MODELS/f"{key}.pt")
        for mode, name, test in (
            ("fitted", record, spec),
            ("parent", key+"-frozen", dict(spec, use_parent=True, network=parent)),
            ("removed", key+"-removed", dict(spec, base_role="line", network=None)),
        ):
            laps = replay(name,test,ALL)
            legal = [r for r in laps if r["outcome"]=="lap"]
            row = paired(key,laps,"cem11",refs["cem11"])
            row.update(mode=mode,record=name,attempts=len(laps),
                       failed=" ".join(r["track"] for r in laps if r["outcome"]!="lap"),
                       min_room=min(r["min_room"] for r in laps))
            for metric in ("steer","reversals","pedal"):
                row[metric] = round(mean(r[metric] for r in legal),6) if legal else ""
            summary.append(row)
        write("ablation.csv",summary)
        tables()


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
