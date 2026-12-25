"""One serial, idempotent round. Restart through python -m apex.quiet --shared apex.campaign12."""
import argparse
import json

import torch

from . import ROOT
from .circuits import TRAIN08, VALID08
from .data12 import OUT, WEIGHTS, dataset
from .fit12 import fit, rank
from .legacy12 import SOURCES, sequences, train
from .policy12 import WARM, SCRATCH
from .review12 import replay, write
from .school11 import course
from .search12 import search

STAGES = ("screen", "search", "validate", "repeat", "legacy", "replicate", "challenge")


def selected(record):
    return record["history"][record["selected"]-1]["validation"]


def screens():
    completed = {}
    rows = []
    for path in sorted(OUT.glob("*.json")):
        record = json.loads(path.read_text())
        if not record.get("finished") or "history" not in record:
            continue
        completed[path.stem] = record
        score = rank(selected(record))
        rows.append(dict(model=path.stem, epoch=record["selected"], legal=score[0],
                         progress=round(100*score[1]/len(VALID08), 3),
                         seconds=record["history"][-1]["elapsed"],
                         actor=record["actor_parameters"], trainable=record["parameters"]))
    write("screen.csv", rows)
    return completed


def qualifiers(completed):
    keys = [v for v in WARM+SCRATCH if f"{v}-42" in completed]
    if len(keys) != len(WARM+SCRATCH):
        raise RuntimeError("Run screen before selection")
    return sorted(keys, key=lambda v:rank(selected(completed[f"{v}-42"])), reverse=True)[:2]


def main(stages):
    torch.set_num_threads(1)
    if "screen" in stages or "repeat" in stages:
        data = dataset()
        val = {n:course(n) for n in VALID08}
    if "screen" in stages:
        for variant in WARM + SCRATCH:
            fit(variant, 42, data, val)
            screens()
    if "search" in stages:
        training = {n:course(n) for n in TRAIN08}
        valid = {n:course(n) for n in VALID08}
        for v in ("R","E"):
            search(v, 42, training, valid)
    if "validate" in stages:
        top = qualifiers(screens())
        for v in dict.fromkeys(["R", *top, "E", *WARM, *SCRATCH]):
            replay(f"{v}-42", "apex12r" if v=="R" else "apex12")
    if "repeat" in stages:
        winners = qualifiers(screens())
        for seed in (137,271):
            for variant in winners:
                fit(variant, seed, data, val)
                screens()
                replay(f"{variant}-{seed}")
    if "legacy" in stages:
        samples = sequences()
        for kind, source in SOURCES.items():
            train(kind, source, samples)
            replay(f"base-{kind}", kind, ROOT / "runs" / source)
            key = f"legacy-{kind}-42"
            replay(key, kind, WEIGHTS/f"{key}.pt")
    if "replicate" in stages:
        training = {n:course(n) for n in TRAIN08}
        valid = {n:course(n) for n in VALID08}
        for seed in (137,271):
            for variant in ("R","E"):
                search(variant, seed, training, valid)
                replay(f"{variant}-{seed}", "apex12r" if variant=="R" else "apex12")
    if "challenge" in stages:
        for path in sorted((OUT/"replay").glob("*.json")):
            record = json.loads(path.read_text())
            if path.stem.startswith("base-"):
                continue
            if all(record["results"].get(n, {}).get("lap", {}).get("outcome") == "lap"
                   for n in VALID08):
                replay(path.stem, record["driver"], ROOT/record["source"], challenge=True)
    print("Completed", *stages, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    main(parser.parse_args().stages)
