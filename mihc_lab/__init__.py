"""Standalone Measure-Valued Impulse-Harmonic Control (MIHC) experimental lab.

Implements and stress-tests all three MIHC formulations in MuJoCo + NumPy:
1. Weak-Form Measure-Valued Action-Momentum Fields (zero q_ddot, Dirac + friction)
2. Anisotropic Hodge-Harmonic Committor Fields (zero local minima, Maximum Principle)
3. Spectral Fused Gromov-Wasserstein (FGW) Optimal Transport (zero-shot 3D affordance)
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
