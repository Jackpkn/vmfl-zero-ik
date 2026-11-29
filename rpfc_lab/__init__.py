"""Standalone Riemannian Potential-Field Control (RPFC) experimental lab.

Implements and verifies all three RPFC algorithms without inverse kinematics:
1. Geodesic Flow on the Constraint Manifold (Riemannian covariant gradient flow)
2. Symplectic Contact Identification (Port-Hamiltonian online convex least-squares)
3. Spectral Operator Compression (Koopman lifting + analytical Riccati control)
"""

import os

# Prevent BLAS thread-pool contention on small (3x3, 7x7, 48x48) control matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
