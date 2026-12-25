"""Apex GP • CPU racing simulator. Keep large runtime caches disposable."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for key, directory in [
    ("NUMBA_CACHE_DIR", "numba"),
    ("TORCH_HOME", "torch"),
    ("XDG_CACHE_HOME", "cache"),
]:
    os.environ[key] = str(ROOT / ".runtime" / directory)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
