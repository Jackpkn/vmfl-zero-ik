"""Unified VLM + 3D VMFL + 7-DoF MIHC + Zero-IK 7-DoF RPFC Manipulation Stack.

Standalone full-stack architecture combining:
  Layer 1 (1-5 Hz):   Pluggable VLM / RGB-D Semantic Grounder (Gemini / PaliGemma / RGB-D)
  Layer 2 (20-50 Hz): 3D Differentiable Harmonic PDE (Stencil PCG + Implicit Adjoint) & SPD K(x)
  Layer 3 (1 kHz):    7-DoF MIHC Weak-Form Radon Momentum Observer & Contact Switcher (zero q_ddot)
  Layer 4 (1 kHz):    Zero-IK 7-DoF Franka Panda Riemannian Geodesic Torque Controller
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
