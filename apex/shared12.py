"""Linux host guard for a single research job. Run through apex.quiet --shared."""
import csv
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

import psutil

from .load import low_priority

from . import ROOT

RUN = ROOT / "runs/gp12"


def decision(cpu, free, temp, ram, paused):
    # Operating margins for this workstation, not vendor shutdown limits.
    if free < 2048:
        return "release"
    if (temp is None or temp >= (86 if paused else 91)
            or (ram is not None and ram >= (70 if paused else 75))
            or cpu > (80 if paused else 94) or free < (4608 if paused else 3584)):
        return "pause"
    return "run"


def choose_core(allowed, load):
    """Use one allowed logical CPU, leaving busier workers alone."""
    return min(allowed, key=lambda core: (load[core], core))


def readings():
    groups = psutil.sensors_temperatures()
    def hottest(*names):
        return max((s.current for name in names for s in groups.get(name, [])
                    if 0 < s.current < 130), default=None)
    return hottest("k10temp", "coretemp"), hottest("spd5118")


def run(args):
    import fcntl
    from .quiet import pause_job

    if not args:
        raise SystemExit("Supply a module after --shared")
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "worker.lock").open("a") as lock, (RUN / "resources.csv").open("a") as log:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A research worker is already active")
        parent = psutil.Process()
        allowed = parent.cpu_affinity()
        low_priority(15)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        writer = csv.writer(log)
        if log.tell() == 0:
            writer.writerow(["time", "module", "action", "cpu_pct", "free_mib", "cpu_c", "ram_c", "rss_mib"])
        child = None
        previous = None
        paused = False
        last = 0
        def stop(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM, stop)
        try:
            while child is None or child.poll() is None:
                cpu = psutil.cpu_percent(1)
                if child is not None and child.poll() is not None:
                    break
                free = int(psutil.virtual_memory().available / 2**20)
                temp, ram = readings()
                action = decision(cpu, free, temp, ram, paused)
                # A fresh worker needs launch headroom. Once hot, wait for the lower restart limit.
                if child is None and (free < 4608 or cpu > 80 or (temp is not None and temp >= 90)):
                    if action != "release":
                        action = "pause"
                if (RUN / "STOP").exists():
                    return 130
                try:
                    rss = int(child.memory_info().rss / 2**20) if child else 0
                except psutil.NoSuchProcess:
                    break
                if action != previous or time.monotonic() - last >= 20:
                    writer.writerow([datetime.now().isoformat(timespec="seconds"), args[0],
                                     action, cpu, free, temp, ram, rss])
                    log.flush()
                    last = time.monotonic()
                if action != previous:
                    print(action, cpu, free, temp, ram, flush=True)
                previous = action
                if action == "release":
                    return 75
                if child is None and action == "run":
                    core = choose_core(allowed, psutil.cpu_percent(.4, percpu=True))
                    parent.cpu_affinity([core])
                    print("Logical CPU", core, flush=True)
                    child = psutil.Popen([sys.executable, "-u", "-m", *args], env=env,
                                         start_new_session=True, pass_fds=(lock.fileno(),))
                elif child is not None and (action == "pause") != paused:
                    pause_job(child, action == "pause")
                paused = action == "pause"
            return child.wait()
        finally:
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    pause_job(child, False)
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    pass
