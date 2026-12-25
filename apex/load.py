"""Sample process load and total machine pressure independently of simulation time."""

import csv
import threading
import time

import psutil


class Load:
    def __init__(self, label, directory):
        self.label = label
        self.directory = directory
        self.done = threading.Event()

    def __enter__(self):
        self.directory.mkdir(exist_ok=True, parents=True)
        self.stream = (self.directory / (self.label + "-load.csv")).open("w", newline="")
        self.csv = csv.writer(self.stream)
        self.csv.writerow(
            ["elapsed_s", "process_cpu_pct", "system_cpu_pct", "rss_mib", "available_mib"]
        )
        self.proc = psutil.Process()
        self.start = time.monotonic()
        self.proc.cpu_percent()
        psutil.cpu_percent()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while True:
            stop = self.done.wait(0.5)
            self.csv.writerow(
                [
                    round(time.monotonic() - self.start, 3),
                    round(self.proc.cpu_percent() / psutil.cpu_count(), 2),
                    psutil.cpu_percent(),
                    round(self.proc.memory_info().rss / 2**20, 1),
                    round(psutil.virtual_memory().available / 2**20, 1),
                ]
            )
            self.stream.flush()
            if stop:
                break

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.stream.close()


def memory_guard(reserve_mib=1024):
    # Allow other applications to reclaim RAM. Avoid endless waits on a busy machine.
    if psutil.virtual_memory().available < reserve_mib * 2**20:
        print("Low memory, pausing training", flush=True)
        resume_mib = reserve_mib + (128 if reserve_mib < 1024 else 410)
        for _ in range(60):
            time.sleep(2)
            if psutil.virtual_memory().available > resume_mib * 2**20:
                return
        raise MemoryError("Free RAM remained below the restart threshold for two minutes.")


def low_priority(niceness=10):
    """Preserve a lower priority already inherited from a Linux supervisor."""
    process = psutil.Process()
    if psutil.WINDOWS:
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    elif process.nice() < niceness:
        process.nice(niceness)
