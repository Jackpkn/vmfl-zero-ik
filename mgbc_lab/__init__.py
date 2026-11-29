"""MGBC Lab — Standalone Material-Gauge Braid Control Experimental Benchmark Suite.

100% isolated from ``vmfl_v2/``, ``vmfl_stack/``, ``learning/``, and ``ros2_ws/``.
Implements and benchmarks all 3 Fixed MGBC pillars in real MuJoCo physics:
  1. ``algo1_material_gauge_cloth.py`` — Intrinsic Strain-Metric Isometric Cloth
     Folding + Principal-Eigenvector Tension Guard on a real 5x5 deformable MuJoCo towel.
  2. ``algo2_gauss_braid_cable.py`` — Open-Curve Gauss Linking Integral (Writhe)
     Gradient + Anti-Tighten Braid Unlooping on a real 16-link flexible MuJoCo cable.
  3. ``algo3_broyden_wasserstein_vis.py`` — Online Broyden Visual-Jacobian Pullback
     + Feature-Space 2D Sinkhorn/Wasserstein Servoing on a 7-DoF Franka Panda under
     live camera bump (+9 cm, +22 deg) and shadow shift!
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
