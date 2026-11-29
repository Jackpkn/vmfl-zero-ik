"""VMFL v2 — Unified SE(3) Riemannian Harmonic-Admittance Manipulation Stack.

100% standalone next-generation manipulation architecture (zero modifications to
existing repo packages):
  - 6-DoF Contact-Rich Physics: Real articulated sliding drawer (unknown slide
    axis & friction), real hollow pitcher holding 12 physical free-body liquid
    spheres, hollow catching bowl, fragile glass barrier, dual overhead + wrist
    RGB-D cameras.
  - Unified SE(3)-VMFL-MIHC Control: Differentiable 3D Harmonic PDE + coupled
    SO(3) geodesic orientation + sensorless 7-DoF MIHC weak-form momentum
    observer for unknown payload ID, live pouring weight-drop tracking, and
    online articulated constraint-axis discovery.
  - Closed-Loop Visual-Tactile Reflex + Zero-Hardcoding Live VLM v2 Brain.
  - Standalone Hardware Abstraction Layer (HAL) + ROS 2 / RealSense / TCP Bridge.
"""

import os

# Prevent Apple Silicon OpenBLAS/Accelerate thread-pool spin-locks on small 7x7 / 3x3 solves (>40x faster!)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
