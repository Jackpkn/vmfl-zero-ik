"""VMFL v2 — Unified SE(3) Riemannian Harmonic-Admittance Manipulation Stack.

Zero-hardcode, sensor-boundary-enforced manipulation architecture:
  - ``sensor_boundary.py``: Strict ``RealRobotSensorBoundary`` stripping ``geom_ids``
    and blocking simulator ground-truth coordinates structurally.
  - ``rgbd_affordance.py``: Pure raw RGB-D RANSAC plane estimation, raw-depth 3D
    obstacle clustering, and PCA/surface-normal 6-DoF affordance synthesis.
  - ``se3_field_net.py``: 3D Harmonic PDE + 3D Voxel ConvNet + 1 kHz MIHC Force
    Observer + Online Constraint-Manifold Axis Discovery + Zero-IK RPFC + Broyden
    Optical-Mechanical Pullback.
  - ``universal_primitives.py``: 4 Universal Parametric SE(3) Force-Motion Primitives
    (``approach_and_grasp``, ``constrained_slide``, ``guarded_transport_and_place``,
    ``pivot_and_pour``) with 1 kHz MIHC physical interrupts.
  - ``vlm_reasoner.py`` & ``closed_loop_agent.py``: Pluggable ``VLMReasonerBackend``
    (Vertex AI, Gemini API, Local Qwen2.5-VL, Mock) + closed-loop VLM <-> MIHC
    physical causal re-reasoning.
"""

import os

# Prevent Apple Silicon OpenBLAS/Accelerate thread-pool spin-locks on small 7x7 / 3x3 solves (>40x faster!)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
