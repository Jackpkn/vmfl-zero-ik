"""Local 6-DoF Antipodal Grasp Sampler & Pretrained Proposal Hook for Arbitrary Shapes.

Solves non-convex and asymmetric shapes (L-brackets, C-shapes, T-bars, hammers/mallets,
tilted tools) where global object centroids lie in empty air or global bounding extents
exceed the gripper's maximum opening width:

1. ``GraspProposalBackend`` — Pluggable protocol for external pretrained 6-DoF grasp
   networks (Contact-GraspNet, GraspGen, etc.) returning scored ``GraspCandidate6D``s.
2. ``AntipodalGeometricGraspSampler`` — Zero-training pure-NumPy (~8-15 ms) local 6-DoF
   antipodal sampler:
     - Samples spatially diverse points across limbs/ridges of the object point cloud.
     - Computes local neighborhood 3D PCA (local limb tangent, thin pinch axis, surface normal).
     - Evaluates both overhead and surface-normal-aligned approach vectors.
     - Verifies solid target points sit inside the inter-finger closing corridor.
     - Runs 3D swept-volume finger + palm collision checking against BOTH surrounding
       clutter AND the non-grasped branches of the object itself (self-collision).
     - Scores antipodal surface-normal alignment (force closure), jaw fit, CoM proximity,
       and swept clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from vmfl_v2.swept_grasp_check import GripperGeometrySpec, evaluate_gripper_swept_volume


@dataclass(frozen=True)
class GraspCandidate6D:
    """Scored 6-DoF grasp candidate from any geometric or learned proposal backend."""

    position: np.ndarray
    rotation: np.ndarray
    gripper_width_m: float
    score: float
    corridor_points: int
    collision_points: int
    antipodal_score: float


class GraspProposalBackend(Protocol):
    """Protocol for pluggable 6-DoF grasp proposal generators (e.g. Contact-GraspNet)."""

    def propose(
        self,
        obj_pts: np.ndarray,
        plane_normal: np.ndarray,
        *,
        clutter_pts: np.ndarray | None = None,
        ref_ee_rot: np.ndarray | None = None,
        cam_pos: np.ndarray | None = None,
    ) -> list[GraspCandidate6D]:
        """Return candidate 6-DoF grasps sorted descending by quality score."""
        ...


def _orthonormal_frame(
    z_ee: np.ndarray,
    y_hint: np.ndarray,
    ref_ee_rot: np.ndarray | None = None,
) -> np.ndarray:
    """Construct right-handed grasp rotation matrix (col 1 = jaw axis, col 2 = approach)."""
    z = np.asarray(z_ee, dtype=np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    y_ref = np.array([0.0, -1.0, 0.0], dtype=np.float64) if ref_ee_rot is None else ref_ee_rot[:, 1]
    y = y_hint - float(np.dot(y_hint, z)) * z
    yn = float(np.linalg.norm(y))
    if yn < 1e-6:
        y = y_ref - float(np.dot(y_ref, z)) * z
        yn = float(np.linalg.norm(y))
    if yn < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(float(z[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        y = fallback - float(np.dot(fallback, z)) * z
        yn = float(np.linalg.norm(y))
    y = y / max(yn, 1e-9)
    if float(np.dot(y, y_ref)) < 0.0:
        y = -y
    x = np.cross(y, z)
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(z, x)
    y = y / max(float(np.linalg.norm(y)), 1e-9)
    return np.column_stack([x, y, z])


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / max(float(np.linalg.norm(axis)), 1e-12)
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def estimate_point_normals(
    pts: np.ndarray,
    *,
    view_origin: np.ndarray | None = None,
    k_neighbors: int = 10,
) -> np.ndarray:
    """Fast k-NN PCA surface normals oriented toward ``view_origin`` (or +Z)."""
    n = pts.shape[0]
    if n < 4:
        out = np.zeros_like(pts)
        out[:, 2] = 1.0
        return out
    k = min(max(3, int(k_neighbors)), n)
    diff = pts[:, None, :] - pts[None, :, :]  # (N, N, 3)
    d2 = np.sum(diff * diff, axis=-1)
    nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    normals = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        nbrs = pts[nn_idx[i]]
        c = nbrs - np.mean(nbrs, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        nrm = vt[-1]
        orient_ref = (view_origin - pts[i]) if view_origin is not None else np.array([0.0, 0.0, 1.0])
        if float(np.dot(nrm, orient_ref)) < 0.0:
            nrm = -nrm
        normals[i] = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
    return normals


def count_pinch_corridor_points(
    grasp_pos: np.ndarray,
    grasp_rot: np.ndarray,
    open_width_m: float,
    obj_pts: np.ndarray,
    *,
    spec: GripperGeometrySpec = GripperGeometrySpec(),
) -> tuple[int, float]:
    """Count target points solidly inside the inter-finger closing corridor and measure width."""
    if obj_pts.shape[0] == 0:
        return 0, 0.0
    loc = (obj_pts - grasp_pos[None, :]) @ grasp_rot
    half_gap = max(0.010, 0.5 * float(open_width_m) - 0.002)
    in_corridor = (
        (np.abs(loc[:, 0]) <= 0.5 * spec.finger_thickness_x + 0.004)
        & (np.abs(loc[:, 1]) <= half_gap)
        & (loc[:, 2] >= -0.044)
        & (loc[:, 2] <= 0.020)
    )
    cnt = int(np.sum(in_corridor))
    if cnt < 2:
        return cnt, 0.0
    ys = loc[in_corridor, 1]
    # Require material near pinch center unless opposite hollow walls straddle jaws symmetrically
    if float(np.min(np.abs(ys))) > 0.016:
        straddles = bool(np.any(ys < -0.010) and np.any(ys > 0.010))
        outer_span = float(np.percentile(ys, 94) - np.percentile(ys, 6))
        if not (straddles and outer_span <= 0.076 and float(np.percentile(np.abs(ys), 94)) <= 0.039):
            return 0, float(np.max(ys) - np.min(ys))
    span_y = float(np.percentile(ys, 96) - np.percentile(ys, 4))
    return cnt, span_y


def needs_antipodal_fallback(
    grasp_pos: np.ndarray,
    grasp_rot: np.ndarray,
    open_width_m: float,
    obj_pts: np.ndarray,
    clutter_pts: np.ndarray,
    *,
    nominal_swept_collisions: int = 0,
    max_graspable_span_m: float = 0.076,
) -> bool:
    """Detect whether a global-PCA grasp has empty air, excess width, or collision."""
    if nominal_swept_collisions > 0:
        return True
    corridor_cnt, corridor_span = count_pinch_corridor_points(
        grasp_pos, grasp_rot, open_width_m, obj_pts
    )
    min_req = 3
    if corridor_cnt < min_req:
        return True
    if corridor_span > max_graspable_span_m:
        return True
    # Check clutter collision with full 5 mm safety margin, and self-collision with tight 1.5 mm
    # finger clearance so valid 70-76 mm cups/mugs fit cleanly inside 80 mm open jaws.
    if clutter_pts.size > 0:
        clutter_coll, _ = evaluate_gripper_swept_volume(
            grasp_pos, grasp_rot, open_width_m + 0.004, clutter_pts
        )
        if clutter_coll > 0:
            return True
    self_spec = GripperGeometrySpec(safety_margin_m=0.0015)
    self_coll, _ = evaluate_gripper_swept_volume(
        grasp_pos, grasp_rot, open_width_m + 0.004, obj_pts, spec=self_spec
    )
    return self_coll > 0


class AntipodalGeometricGraspSampler:
    """Zero-training local 6-DoF antipodal grasp generator on raw 3D point clouds."""

    def __init__(
        self,
        *,
        max_samples: int = 24,
        local_radius_m: float = 0.038,
        max_graspable_span_m: float = 0.068,
        max_jaw_width_m: float = 0.080,
        spec: GripperGeometrySpec = GripperGeometrySpec(),
    ) -> None:
        self.max_samples = int(max_samples)
        self.local_radius_m = float(local_radius_m)
        self.max_graspable_span_m = float(max_graspable_span_m)
        self.max_jaw_width_m = float(max_jaw_width_m)
        self.spec = spec

    @staticmethod
    def _subsample_pts(pts: np.ndarray, limit: int = 220) -> np.ndarray:
        if pts.shape[0] <= limit:
            return pts
        return pts[np.linspace(0, pts.shape[0] - 1, limit, dtype=int)]

    @staticmethod
    def _farthest_point_indices(pts: np.ndarray, k: int) -> list[int]:
        n = pts.shape[0]
        if n <= k:
            return list(range(n))
        com = np.median(pts, axis=0)
        start = int(np.argmin(np.linalg.norm(pts - com[None, :], axis=1)))
        chosen = [start]
        min_d2 = np.sum((pts - pts[start][None, :]) ** 2, axis=1)
        for _ in range(1, k):
            nxt = int(np.argmax(min_d2))
            chosen.append(nxt)
            d2_new = np.sum((pts - pts[nxt][None, :]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2_new)
        return chosen

    def propose(
        self,
        obj_pts: np.ndarray,
        plane_normal: np.ndarray,
        *,
        clutter_pts: np.ndarray | None = None,
        ref_ee_rot: np.ndarray | None = None,
        cam_pos: np.ndarray | None = None,
    ) -> list[GraspCandidate6D]:
        """Generate and score collision-free 6-DoF antipodal grasps across object limbs."""
        pts_full = np.asarray(obj_pts, dtype=np.float64)
        if pts_full.shape[0] < 6:
            return []

        pts = self._subsample_pts(pts_full, limit=220)
        pts_corridor = self._subsample_pts(pts_full, limit=360)
        normals = estimate_point_normals(pts, view_origin=cam_pos, k_neighbors=10)
        clutter = (
            np.zeros((0, 3), dtype=np.float64)
            if clutter_pts is None
            else self._subsample_pts(np.asarray(clutter_pts, dtype=np.float64), limit=260)
        )
        env_pts = pts_corridor if clutter.size == 0 else np.vstack([clutter, pts_corridor])

        def _pct_sorted(sorted_1d: np.ndarray, q: float) -> float:
            n_s = sorted_1d.size
            if n_s == 1:
                return float(sorted_1d[0])
            pos = (q / 100.0) * (n_s - 1)
            lo_idx = int(pos)
            hi_idx = min(lo_idx + 1, n_s - 1)
            frac = pos - lo_idx
            return float(sorted_1d[lo_idx] * (1.0 - frac) + sorted_1d[hi_idx] * frac)

        def _pct(arr_1d: np.ndarray, q: float) -> float:
            return _pct_sorted(np.sort(arr_1d), q)

        com = np.median(pts_full, axis=0)
        scale_obj = max(float(np.linalg.norm(np.ptp(pts_full, axis=0))), 0.05)
        n_plane = plane_normal / max(float(np.linalg.norm(plane_normal)), 1e-9)
        top_down = -n_plane

        cand_indices = self._farthest_point_indices(pts, min(self.max_samples, pts.shape[0]))
        candidates: list[GraspCandidate6D] = []

        for idx in cand_indices:
            p_seed = pts[idx]
            dists = np.linalg.norm(pts - p_seed[None, :], axis=1)
            nbrs = pts[dists <= self.local_radius_m]
            if nbrs.shape[0] < 5:
                continue

            nbr_center = np.median(nbrs, axis=0)
            rel = nbrs - nbr_center[None, :]
            cov = (rel.T @ rel) / max(nbrs.shape[0] - 1, 1)
            _, evecs = np.linalg.eigh(cov)
            v_thin_3d = evecs[:, 0]
            v_mid_3d = evecs[:, 1]
            v_long_3d = evecs[:, 2]

            # Local height-aware grasp elevation inside limb neighborhood
            h_nbr_sorted = np.sort(nbrs @ n_plane)
            h_hi = _pct_sorted(h_nbr_sorted, 92.0)
            h_lo = _pct_sorted(h_nbr_sorted, 8.0)
            h_span = h_hi - h_lo
            drop = min(0.020, 0.45 * max(h_span, 0.012))
            grasp_pos = nbr_center + (h_hi - drop - float(np.dot(nbr_center, n_plane))) * n_plane

            # Candidate approach axes: overhead + tilted local normal (for pitched tool ridges)
            n_loc = normals[idx]
            if float(np.dot(n_loc, n_plane)) < 0.0:
                n_loc = -n_loc
            approaches = [top_down]
            tilt = float(np.arccos(np.clip(np.dot(-n_loc, top_down), -1.0, 1.0)))
            if 0.22 <= tilt <= 0.95:  # 12 deg .. 55 deg tilted ridge
                tilted_ax = -(0.35 * n_plane + 0.65 * n_loc)
                tilted_ax /= max(float(np.linalg.norm(tilted_ax)), 1e-9)
                approaches.append(tilted_ax)

            for app_ax in approaches:
                # Orthogonally prefer jaw axis perpendicular to local longest axis v_long_3d
                jaw_orth = np.cross(app_ax, v_long_3d)
                if float(np.linalg.norm(jaw_orth)) < 1e-4:
                    jaw_orth = v_thin_3d if float(np.linalg.norm(v_thin_3d)) > 1e-4 else v_mid_3d
                R_base = _orthonormal_frame(app_ax, jaw_orth, ref_ee_rot=ref_ee_rot)

                for yaw_deg in (0.0, 30.0, -30.0, 90.0):
                    R = (
                        _rot_axis_angle(app_ax, float(np.deg2rad(yaw_deg))) @ R_base
                        if abs(yaw_deg) > 1e-3
                        else R_base
                    )
                    R = _orthonormal_frame(app_ax, R[:, 1], ref_ee_rot=ref_ee_rot)

                    # Measure true target span inside inter-finger height & X window
                    loc_sub = (pts - grasp_pos[None, :]) @ R
                    slab = (
                        (np.abs(loc_sub[:, 0]) <= 0.014)
                        & (loc_sub[:, 2] >= -0.044)
                        & (loc_sub[:, 2] <= 0.020)
                        & (np.abs(loc_sub[:, 1]) <= 0.044)
                    )
                    if int(np.sum(slab)) < 4:
                        continue
                    ys_slab = loc_sub[slab, 1]
                    # Keep connected cluster near y = 0 (ignore second parallel prong across empty air!)
                    ys_sorted = np.sort(ys_slab)
                    nearest_i = int(np.argmin(np.abs(ys_sorted)))
                    if abs(float(ys_sorted[nearest_i])) > 0.014:
                        continue
                    # Keep only the contiguous limb cross-section around y=0 (never bridge air gaps!)
                    lo_i, hi_i = nearest_i, nearest_i
                    while lo_i > 0 and (ys_sorted[lo_i] - ys_sorted[lo_i - 1]) <= 0.014:
                        lo_i -= 1
                    while hi_i + 1 < ys_sorted.size and (ys_sorted[hi_i + 1] - ys_sorted[hi_i]) <= 0.014:
                        hi_i += 1
                    ys_limb = ys_sorted[lo_i : hi_i + 1]
                    if ys_limb.size < 4:
                        continue
                    span_y = _pct_sorted(ys_limb, 96.0) - _pct_sorted(ys_limb, 4.0)
                    limb_y_center = 0.5 * (float(ys_limb[0]) + float(ys_limb[-1]))
                    cand_pos = grasp_pos + limb_y_center * R[:, 1]
                    if span_y > self.max_graspable_span_m:
                        continue

                    open_w = float(np.clip(span_y + 0.024, 0.036, self.max_jaw_width_m))
                    corridor_cnt, _ = count_pinch_corridor_points(
                        cand_pos, R, open_w, pts_corridor, spec=self.spec
                    )
                    if corridor_cnt < 4:
                        continue

                    n_coll, min_clr = evaluate_gripper_swept_volume(
                        cand_pos, R, open_w + 0.002, env_pts, spec=self.spec
                    )

                    # Antipodal normal alignment score on sampled sub-cloud
                    jaw_y = R[:, 1]
                    n_loc_pts = normals[slab]
                    proj_n = np.abs(n_loc_pts @ jaw_y)
                    side_pos = ys_slab > 0.002
                    side_neg = ys_slab < -0.002
                    antipodal = 0.0
                    if np.any(side_pos) and np.any(side_neg):
                        left_align = _pct(-n_loc_pts[side_neg] @ jaw_y, 75.0)
                        right_align = _pct(n_loc_pts[side_pos] @ jaw_y, 75.0)
                        antipodal = 0.5 * (max(0.0, left_align) + max(0.0, right_align))
                    elif proj_n.size > 0:
                        antipodal = float(np.mean(proj_n))

                    # CoM proximity (normalized) + clearance + overhead preference
                    com_pen = float(np.linalg.norm(cand_pos[:2] - com[:2]) / scale_obj)
                    clr_bonus = min(min_clr, 0.025) * 40.0 if n_coll == 0 else -5.0 * n_coll
                    vert_bonus = 0.6 * float(np.dot(app_ax, top_down))
                    width_fit_bonus = 1.0 - (span_y / self.max_graspable_span_m)
                    score = (
                        3.0 * antipodal
                        + 1.5 * width_fit_bonus
                        + 1.2 * clr_bonus
                        + vert_bonus
                        + 0.02 * min(corridor_cnt, 40)
                        - 0.8 * com_pen
                    )
                    candidates.append(
                        GraspCandidate6D(
                            position=cand_pos,
                            rotation=R,
                            gripper_width_m=open_w,
                            score=float(score),
                            corridor_points=corridor_cnt,
                            collision_points=n_coll,
                            antipodal_score=float(antipodal),
                        )
                    )

        # Rank collision-free candidates above colliding ones, then by score
        candidates.sort(key=lambda c: (0 if c.collision_points == 0 else 1, -c.score))
        return candidates
