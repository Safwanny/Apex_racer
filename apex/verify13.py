"""Cross-check the normal CLI against published lap times and optionally restore local traces."""
import argparse
from pathlib import Path
import shutil

from .data12 import sha
from .drivers import SEVEN, checkpoints
from .qualify13 import ALL, TRACES, write
from .report13 import read
from .season13 import OUT


def check(folder, install=False):
    drivers = {"g13"+r["model"]:r for r in SEVEN}
    expected = {(k,t) for k in drivers for t in ALL}
    times = {(r["model"],r["track"]):r["legal_s"] for r in read(OUT/"laps.csv")}
    rows = []
    for r in read(folder/"suite.csv"):
        key, name = r["driver"],r["track"]
        expected.remove((key,name))
        driver = drivers[key]
        path, = checkpoints(key).values()
        if sha(path)!=driver["sha256"]:
            raise ValueError(f"{key} checkpoint mismatch")
        if (r["scenario"],r["seed"],r["lap"],r["outcome"],r["violations"])!=("clean","42","1","lap","0"):
            raise ValueError(f"Unexpected result for {key} {name}")
        record = driver["record"]
        if float(r["seconds"])!=float(times[record,name]):
            raise ValueError(f"Timing mismatch on {name} for {key}")
        rows.append(dict(driver=key,track=name,record=record,seconds=r["seconds"],cuts=r["violations"]))
    if expected or len(rows)!=105:
        raise ValueError("Incomplete replay")
    if install:
        TRACES.mkdir(exist_ok=True,parents=True)
        for r in rows:
            dest = TRACES/f'{r["record"]}-{r["track"]}.npz'
            if not dest.exists():
                shutil.copyfile(folder/"traces"/f'{r["driver"]}-{r["track"]}.npz',dest)
    write("verified.csv",rows)
    print(f"{len(rows)} exact legal lap matches")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--restore-traces",action="store_true")
    args = parser.parse_args()
    check(args.folder,args.restore_traces)
