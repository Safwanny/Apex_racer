"""Run one headless research job on one CPU, yielding during host pressure."""
import os
import signal
import sys
import time

import psutil

from .load import low_priority


def should_pause(cpu, available_mib, paused):
    return cpu > (50 if paused else 65) or available_mib < (3072 if paused else 2048)


def pause_job(child, pause):
    """Include process-pool workers in the pause on Linux."""
    if os.name == "posix":
        try:
            os.killpg(child.pid, signal.SIGSTOP if pause else signal.SIGCONT)
        except ProcessLookupError:
            pass
    elif pause:
        child.suspend()
    else:
        child.resume()


def run(args):
    if args and args[0] == "--shared":
        from .shared12 import run as shared_run
        return shared_run(args[1:])
    parent = psutil.Process()
    if hasattr(parent, "cpu_affinity"):
        parent.cpu_affinity([parent.cpu_affinity()[0]])
    low_priority()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    paused = False
    while should_pause(psutil.cpu_percent(1), psutil.virtual_memory().available / 2**20, paused):
        paused = True
        time.sleep(3)
    child = psutil.Popen([sys.executable, "-u", "-m", *args], env=env, start_new_session=os.name == "posix")
    paused = False
    try:
        while child.poll() is None:
            cpu = psutil.cpu_percent(2)
            free = psutil.virtual_memory().available / 2**20
            pause = should_pause(cpu, free, paused)
            if pause != paused and child.poll() is None:
                pause_job(child, pause)
                paused = pause
                print(f"{'Paused' if pause else 'Resumed'} at {cpu}% CPU, {free:.0f} MiB free", flush=True)
    finally:
        if child.poll() is None:
            if paused:
                pause_job(child, False)
            if os.name == "posix":
                os.killpg(child.pid, signal.SIGTERM)
            else:
                child.terminate()
            child.wait()
    return child.returncode


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Supply the module and its arguments")
    raise SystemExit(run(sys.argv[1:]))
