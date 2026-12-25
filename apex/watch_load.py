"""One-second total machine samples shared across build/training subprocesses."""

import csv
from datetime import datetime

import psutil

from . import ROOT

if __name__ == "__main__":
    folder = ROOT / "results" / "gp"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "machine.csv").open("a", newline="") as stream:
        w = csv.writer(stream)
        if not stream.tell():
            w.writerow(["time", "cpu_pct", "available_mib"])
        for _ in range(14400):
            if (ROOT / ".runtime" / "end-samples").exists():
                break
            w.writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    psutil.cpu_percent(1),
                    round(psutil.virtual_memory().available / 2**20, 1),
                ]
            )
            stream.flush()
