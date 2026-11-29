"""Standalone Variational Measure-Field Learning (VMFL) experimental lab.

Combines:
  1. Differentiable Soft-Dirichlet Harmonic PDE + Implicit Adjoint backprop
  2. NeuralFieldPredictor outputting sink/source fields rho(x) and SPD Cholesky
     stiffness tensors K(x)
  3. Inverse-Measure Self-Supervised training stripping human demo jitter via
     MIHC's weak-form momentum observer
  4. Compositional committor switching triggered by live Radon contact measures
  5. Head-to-head MuJoCo benchmark vs standard Behavior Cloning / Action-Chunking
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
