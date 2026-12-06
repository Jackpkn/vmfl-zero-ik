"""3D Gripper Swept-Volume Collision Check & Collision-Free Yaw Refinement.

Given a candidate 6-DoF grasp pose ``(position, R_grasp, gripper_width_m)`` and the
surrounding non-target RGB-D scene point cloud, checks whether the open parallel-jaw
fingers or palm housing collide with neighboring clutter along the approach volume.

If the nominal PCA jaw orientation collides with nearby obstacles, searches rotated
jaw orientations around the approach axis and selects the collision-free yaw closest
to the nominal pinch axis — pure NumPy, zero training data, zero ground-truth labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class GripperGeometrySpec:
    """Franka Panda parallel-jaw gripper bounding geometry in the ``ee_tip`` frame.

    Frame convention (matches ``_orthonormal_grasp_frame``):
      - ``col 0`` (+X): finger thickness / out-of-pinch-plane axis
      - ``col 1`` (+Y): jaw opening / closing axis (fingers sit at ``+/- 0.5 * open_width``)
      - ``col 2`` (+Z): approach axis pointing from wrist toward fingertips (``ee_tip`` at ``z = 0``)
    """

    finger_thickness_x: float = 0.022   # finger width along X (m)
    finger_thickness_y: float = 0.014   # single finger jaw thickness along Y (m)
    finger_z_min: float = -0.052        # back of finger toward palm (m)
    finger_z_max: float = 0.014         # slight margin past ee_tip (m)
    palm_half_x: float = 0.036          # palm half-width along X (m)
    palm_half_y: float = 0.095          # palm half-width along Y (m)
    palm_z_min: float = -0.115          # wrist/palm upper extent (m)
    palm_z_max: float = -0.052          # palm bottom face where fingers attach (m)
    safety_margin_m: float = 0.005      # inflation margin on finger/palm boxes (m)


@dataclass(frozen=True)
class SweptVolumeResult:
    """Outcome of 3D swept-volume collision evaluation and yaw refinement."""

    rotation: np.ndarray        # (3, 3) selected collision-minimizing grasp frame
    yaw_adjusted_deg: float     # rotation applied around approach axis (deg)
    collision_points: int       # surrounding scene points inside swept gripper volume
    nominal_collision_points: int  # points that collided at nominal 0-deg yaw
    min_clearance_m: float      # minimum distance from clutter to finger/palm boxes


def _rot_about_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix about unit ``axis`` by ``angle_rad``."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    ux, uy, uz = u
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def _signed_box_distance(pts_local: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance from points to an axis-aligned box ``[lo, hi]`` (negative inside)."""
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    q = np.abs(pts_local - center[None, :]) - half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def evaluate_gripper_swept_volume(
    grasp_pos: np.ndarray,
    grasp_rot: np.ndarray,
    open_width_m: float,
    clutter_pts_world: np.ndarray,
    spec: GripperGeometrySpec = GripperGeometrySpec(),
) -> tuple[int, float]:
    """Count clutter points inside the swept finger + palm volume and return min clearance."""
    if clutter_pts_world.size == 0:
        return 0, float("inf")

    p0 = np.asarray(grasp_pos, dtype=np.float64)
    R = np.asarray(grasp_rot, dtype=np.float64)
    pts_local = (clutter_pts_world - p0[None, :]) @ R

    # Fast broadphase filter around gripper workspace
    keep = (
        (np.abs(pts_local[:, 0]) <= 0.14)
        & (np.abs(pts_local[:, 1]) <= 0.14)
        & (pts_local[:, 2] >= spec.palm_z_min - 0.04)
        & (pts_local[:, 2] <= spec.finger_z_max + 0.04)
    )
    pts_local = pts_local[keep]
    if pts_local.shape[0] == 0:
        return 0, float("inf")

    m = spec.safety_margin_m
    half_open = 0.5 * float(np.clip(open_width_m, 0.025, 0.082))
    fx = 0.5 * spec.finger_thickness_x + m

    # Left finger sits at [-half_open - finger_thickness_y, -half_open]
    left_lo = np.array([-fx, -(half_open + spec.finger_thickness_y + m), spec.finger_z_min - m])
    left_hi = np.array([fx, -(half_open - m), spec.finger_z_max + m])

    # Right finger sits at [+half_open, +half_open + finger_thickness_y]
    right_lo = np.array([-fx, half_open - m, spec.finger_z_min - m])
    right_hi = np.array([fx, half_open + spec.finger_thickness_y + m, spec.finger_z_max + m])

    # Palm housing sits above fingers along -Z
    palm_lo = np.array([-(spec.palm_half_x + m), -(spec.palm_half_y + m), spec.palm_z_min - m])
    palm_hi = np.array([spec.palm_half_x + m, spec.palm_half_y + m, spec.palm_z_max + m])

    d_left = _signed_box_distance(pts_local, left_lo, left_hi)
    d_right = _signed_box_distance(pts_local, right_lo, right_hi)
    d_palm = _signed_box_distance(pts_local, palm_lo, palm_hi)
    d_min_per_pt = np.minimum(np.minimum(d_left, d_right), d_palm)

    n_coll = int(np.sum(d_min_per_pt < 0.0))
    min_clr = float(np.min(d_min_per_pt))
    return n_coll, min_clr


def extract_surrounding_clutter_points(
    all_non_arm_pts: np.ndarray,
    obj_pts: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
    *,
    table_clearance_m: float = 0.014,
    target_exclude_pad_m: float = 0.008,
    search_radius_m: float = 0.16,
) -> np.ndarray:
    """Isolate surrounding non-table, non-target 3D points near the candidate grasp."""
    if all_non_arm_pts.size == 0 or obj_pts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    center = np.median(obj_pts, axis=0)
    # 1. Local neighborhood around target object
    d2 = np.sum((all_non_arm_pts - center[None, :]) ** 2, axis=1)
    local = all_non_arm_pts[d2 <= search_radius_m ** 2]
    if local.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    # 2. Remove support table plane
    heights = local @ plane_normal + plane_offset
    local = local[heights > table_clearance_m]
    if local.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    # 3. Exclude points inside the target object's slightly padded AABB
    lo = np.percentile(obj_pts, 2, axis=0) - target_exclude_pad_m
    hi = np.percentile(obj_pts, 98, axis=0) + target_exclude_pad_m
    inside_target = np.all((local >= lo[None, :]) & (local <= hi[None, :]), axis=1)
    return local[~inside_target]


def refine_grasp_yaw_swept_volume(
    grasp_pos: np.ndarray,
    nominal_rot: np.ndarray,
    open_width_m: float,
    clutter_pts_world: np.ndarray,
    *,
    obj_pts: np.ndarray | None = None,
    max_jaw_width_m: float = 0.076,
    candidate_yaws_deg: Sequence[float] = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0),
    spec: GripperGeometrySpec = GripperGeometrySpec(),
) -> SweptVolumeResult:
    """Select the collision-free jaw yaw closest to ``nominal_rot`` around its approach axis."""
    R0 = np.asarray(nominal_rot, dtype=np.float64)
    approach_axis = R0[:, 2]

    nom_coll, nom_clr = evaluate_gripper_swept_volume(
        grasp_pos, R0, open_width_m, clutter_pts_world, spec=spec
    )
    if nom_coll == 0:
        return SweptVolumeResult(
            rotation=R0,
            yaw_adjusted_deg=0.0,
            collision_points=0,
            nominal_collision_points=0,
            min_clearance_m=nom_clr,
        )

    obj_centered = None
    if obj_pts is not None and obj_pts.shape[0] >= 4:
        obj_centered = obj_pts - np.median(obj_pts, axis=0)[None, :]

    best_R = R0
    best_yaw = 0.0
    best_coll = nom_coll
    best_clr = nom_clr
    # Lexicographic objective: minimize collision points first, then prefer positive clearance & small yaw delta
    best_score = (nom_coll, -nom_clr, 0.0)

    for yaw_deg in candidate_yaws_deg:
        if abs(float(yaw_deg)) < 1e-6:
            continue
        R_cand = _rot_about_axis(approach_axis, float(np.deg2rad(yaw_deg))) @ R0
        cand_width = open_width_m
        if obj_centered is not None:
            proj = obj_centered @ R_cand[:, 1]
            span = float(np.percentile(proj, 96) - np.percentile(proj, 4))
            if span > max_jaw_width_m - 0.010:
                continue  # Object is too wide along this rotated jaw axis to fit inside the fingers
            cand_width = float(np.clip(max(open_width_m, span + 0.024), 0.040, 0.080))
        n_coll, min_clr = evaluate_gripper_swept_volume(
            grasp_pos, R_cand, cand_width, clutter_pts_world, spec=spec
        )
        # Among collision-free angles, prefer smallest angular deviation from PCA pinch axis
        # (with a tiny preference for extra clearance only if clearance < 10 mm)
        clr_term = -min(min_clr, 0.010) if n_coll == 0 else -min_clr
        score = (n_coll, clr_term, abs(float(yaw_deg)) / 90.0)
        if score < best_score:
            best_score = score
            best_R = R_cand
            best_yaw = float(yaw_deg)
            best_coll = n_coll
            best_clr = min_clr

    return SweptVolumeResult(
        rotation=best_R,
        yaw_adjusted_deg=best_yaw,
        collision_points=best_coll,
        nominal_collision_points=nom_coll,
        min_clearance_m=best_clr,
    )
