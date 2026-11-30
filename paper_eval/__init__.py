"""Paper Evaluation Suite — Brutal Sim2Real Gauntlet & Official LIBERO vs Pi0.5 Benchmark.

100% standalone evaluation & benchmarking suite (zero edits to existing workspace repos).
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
