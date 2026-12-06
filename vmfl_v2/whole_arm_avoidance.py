"""Whole-Arm Null-Space Collision Avoidance (Khatib Artificial Potential + Link Jacobians).

Computes smooth 3D repulsive forces on elbow and forearm arm links (e.g., Panda
``link3``..``link6``) relative to perceived 3D scene obstacles (``ObstacleBox3D``),
maps them into joint space via each link's 3x7 translational Jacobian
``tau_rep = sum(J_link^T F_rep)``, and returns the bounded torque vector for
projection through the dynamically consistent 6-DoF Khatib null-space projector
``N(q) = I - J_ee^T J_bar^T`` inside ``SE3OperationalSpaceController``.

Because ``N(q)`` removes any component that would accelerate the 6-DoF end-effector,
the arm smoothly swivels its elbow away from obstacles without disturbing the hand's
harmonic-field trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from vmfl_v2.se3_field_net import ObstacleBox3D


@dataclass(frozen=True)
class WholeArmAvoidanceConfig:
    """Parameters for smooth Khatib repulsive potential on arm links."""

    influence_dist_m: float = 0.10   # start repelling when link surface clearance < 10 cm
    min_dist_clamp_m: float = 0.012  # numerical floor to prevent force blow-up on grazing contact
    repulsive_gain: float = 0.018    # potential scaling constant
    max_link_force_n: float = 32.0   # per-link repulsive force saturation (N)
    max_joint_torque_nm: float = 12.0  # total null-space repulsive torque clamp (N*m)


def closest_point_on_aabb(
    point: np.ndarray,
    box: ObstacleBox3D,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return ``(closest_pt, distance_m, unit_dir_from_box_to_point)`` for an ``ObstacleBox3D``."""
    cx, cy, cz, hx, hy, hz, _ = box
    center = np.array([cx, cy, cz], dtype=np.float64)
    half = np.array([hx, hy, hz], dtype=np.float64)
    p = np.asarray(point, dtype=np.float64)
    lo = center - half
    hi = center + half
    closest = np.clip(p, lo, hi)
    diff = p - closest
    dist = float(np.linalg.norm(diff))
    if dist > 1e-9:
        return closest, dist, diff / dist

    # Point is inside AABB -> push out along nearest face normal
    d_lo = p - lo
    d_hi = hi - p
    margins = np.concatenate([d_lo, d_hi])
    idx = int(np.argmin(margins))
    axis = idx % 3
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = -1.0 if idx < 3 else 1.0
    return closest, 0.0, normal


def compute_whole_arm_repulsive_torque(
    arm_link_jacobians: Sequence[tuple[np.ndarray, float, np.ndarray]],
    obstacles: Sequence[ObstacleBox3D],
    config: WholeArmAvoidanceConfig = WholeArmAvoidanceConfig(),
) -> np.ndarray:
    """Compute bounded joint-space repulsive torque ``sum(J_link^T F_rep)`` for null-space projection.

    Args:
        arm_link_jacobians: Sequence of ``(link_pos_world, link_radius_m, Jp_3x7)``
            computed strictly from nominal robot FK (typically links 3..6).
        obstacles: Perceived 3D obstacle AABBs from ``RGBDAffordanceSynthesizer``.
        config: Smooth potential parameters and saturation bounds.

    Returns:
        ``(7,)`` joint torque vector (N*m) ready to be passed as ``tau_null_extra`` into
        ``SE3OperationalSpaceController.compute_torque(...)``.
    """
    tau_rep = np.zeros(7, dtype=np.float64)
    if not arm_link_jacobians or not obstacles:
        return tau_rep

    d0 = float(config.influence_dist_m)
    d_min = float(config.min_dist_clamp_m)
    k_rep = float(config.repulsive_gain)
    f_max = float(config.max_link_force_n)

    for link_pos, link_rad, J_link in arm_link_jacobians:
        f_link = np.zeros(3, dtype=np.float64)
        for obs in obstacles:
            _, dist_center, away_dir = closest_point_on_aabb(link_pos, obs)
            clearance = dist_center - float(link_rad)
            if clearance >= d0:
                continue
            d_eff = max(clearance, d_min)
            # Khatib artificial potential gradient: k * (1/d - 1/d0) / d^2
            mag = k_rep * (1.0 / d_eff - 1.0 / d0) / (d_eff * d_eff)
            f_link = f_link + min(mag, f_max) * away_dir

        f_norm = float(np.linalg.norm(f_link))
        if f_norm > 1e-9:
            if f_norm > f_max:
                f_link = f_link * (f_max / f_norm)
            tau_rep = tau_rep + (np.asarray(J_link, dtype=np.float64).T @ f_link)

    return np.clip(tau_rep, -config.max_joint_torque_nm, config.max_joint_torque_nm)
