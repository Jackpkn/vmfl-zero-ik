"""Multi-Finger Dexterous Grasp Synthesis (Force Closure) & Tactile Friction-Cone Pre-Slip Guard.

Generalizes manipulation architecture beyond 1-DoF parallel-jaw grippers toward
K-fingered dexterous hands (3-5 fingers) with fingertip tactile/3D-force sensing:

1. ``MultiFingerGraspSynthesizer`` — Synthesizes K-finger tripod/precision/power
   contact constellations on raw RGB-D object point clouds and evaluates true 6-DoF
   Grasp Wrench Space (GWS) force closure (linearized 4-edge Coulomb friction pyramid,
   min singular value rank robustness, net wrench balance, and aperture constraints).
2. ``TactileFrictionConeGuard`` — Monitors per-fingertip normal & tangential shear
   forces ``(F_n, F_t)`` against Coulomb cones ``||F_t|| <= mu * F_n`` and computes
   preventive normal squeeze commands BEFORE gross object slip occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from vmfl_v2.antipodal_grasp import estimate_point_normals


@dataclass(frozen=True)
class MultiFingerGraspPlan:
    """Synthesized K-finger force-closure grasp in world coordinates."""

    contact_points: np.ndarray     # (K, 3) fingertip world XYZ contact locations
    inward_normals: np.ndarray     # (K, 3) unit push directions from finger into object
    object_center: np.ndarray      # (3,) reference wrench origin
    gws_min_sv: float              # min singular value of linearized grasp wrench matrix W
    wrench_balance_err: float      # min positive friction-cone internal force cancellation residual
    force_closure: bool            # True when K contacts span 6D wrench space under positive cone
    quality_score: float


@dataclass(frozen=True)
class TactileSlipStatus:
    """Per-finger Coulomb friction-cone margin & pre-slip preventive grip adjustment."""

    normal_forces_n: np.ndarray       # (K,) inward normal loads (N)
    shear_forces_n: np.ndarray        # (K,) tangential shear magnitudes (N)
    friction_margins_n: np.ndarray    # (K,) mu * F_n - safety * ||F_t|| (N; < 0 => incipient slip)
    delta_squeeze_forces_n: np.ndarray  # (K,) extra normal force needed right now to hold cone
    incipient_slip: bool


def _friction_cone_edges(inward_n: np.ndarray, mu: float, n_edges: int = 4) -> np.ndarray:
    """Build ``(n_edges, 3)`` unit cone generator rays pointing into the object surface."""
    n = np.asarray(inward_n, dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    t1 = ref - float(np.dot(ref, n)) * n
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-9)

    rays = []
    for k in range(int(n_edges)):
        ang = 2.0 * np.pi * k / float(n_edges)
        ray = n + mu * (np.cos(ang) * t1 + np.sin(ang) * t2)
        rays.append(ray / max(float(np.linalg.norm(ray)), 1e-9))
    return np.asarray(rays, dtype=np.float64)


def evaluate_grasp_wrench_closure(
    contact_points: np.ndarray,
    inward_normals: np.ndarray,
    object_center: np.ndarray,
    *,
    mu: float = 0.65,
    torque_scale_m: float = 0.04,
) -> tuple[float, float, bool]:
    """Evaluate 6-DoF Grasp Wrench Space controllability & positive internal force balance."""
    pts = np.asarray(contact_points, dtype=np.float64)
    nrms = np.asarray(inward_normals, dtype=np.float64)
    c0 = np.asarray(object_center, dtype=np.float64)
    k = pts.shape[0]
    if k < 3:
        return 0.0, 1.0, False

    wrenches: list[np.ndarray] = []
    for i in range(k):
        r = (pts[i] - c0) / max(float(torque_scale_m), 1e-4)
        rays = _friction_cone_edges(nrms[i], mu=mu, n_edges=4)
        for ray in rays:
            tau = np.cross(r, ray)
            wrenches.append(np.concatenate([ray, tau]))

    W = np.column_stack(wrenches)  # (6, 4*K)
    sv = np.linalg.svd(W, compute_uv=False)
    min_sv = float(sv[-1]) if sv.size == 6 else 0.0

    # Check if positive cone combination balances total wrench (projected PGD solving min ||W a||^2, a >= 0.08)
    m = W.shape[1]
    a = np.full(m, 1.0 / m, dtype=np.float64)
    WtW = W.T @ W
    lip = max(float(np.linalg.norm(WtW, ord=2)), 1e-6)
    step = 1.0 / lip
    for _ in range(45):
        a = a - step * (WtW @ a)
        a = np.maximum(a, 0.02)
        a /= max(float(np.sum(a)), 1e-9)

    bal_err = float(np.linalg.norm(W @ a))
    # True 3D force closure requires full-rank 6D GWS AND strictly interior positive balance
    is_fc = (min_sv > 0.12) and (bal_err < 0.28)
    return min_sv, bal_err, is_fc


class MultiFingerGraspSynthesizer:
    """Zero-training K-finger force-closure constellation synthesizer from raw RGB-D."""

    def __init__(
        self,
        *,
        n_fingers: int = 3,
        mu: float = 0.65,
        min_finger_sep_m: float = 0.016,
        max_finger_span_m: float = 0.135,
    ) -> None:
        self.n_fingers = max(3, int(n_fingers))
        self.mu = float(mu)
        self.min_finger_sep_m = float(min_finger_sep_m)
        self.max_finger_span_m = float(max_finger_span_m)

    def synthesize(
        self,
        obj_pts: np.ndarray,
        plane_normal: np.ndarray,
        *,
        cam_pos: np.ndarray | None = None,
        n_candidates: int = 24,
    ) -> MultiFingerGraspPlan | None:
        """Select optimal force-closure K-finger contacts around the graspable upper band."""
        pts = np.asarray(obj_pts, dtype=np.float64)
        if pts.shape[0] < 8:
            return None
        if pts.shape[0] > 180:
            pts = pts[np.linspace(0, pts.shape[0] - 1, 180, dtype=int)]

        n_up = plane_normal / max(float(np.linalg.norm(plane_normal)), 1e-9)
        h = pts @ n_up
        h_lo, h_hi = float(np.percentile(h, 25)), float(np.percentile(h, 90))
        band = pts[(h >= h_lo) & (h <= h_hi)]
        if band.shape[0] < self.n_fingers * 2:
            band = pts

        normals_out = estimate_point_normals(band, view_origin=cam_pos, k_neighbors=8)
        center = np.median(band, axis=0)

        # Compute azimuth angles of candidate contact points in support plane
        ref_x = np.array([1.0, 0.0, 0.0]) - float(n_up[0]) * n_up
        ref_x /= max(float(np.linalg.norm(ref_x)), 1e-9)
        ref_y = np.cross(n_up, ref_x)
        rel = band - center[None, :]
        # Prefer perimeter side points for finger placement
        rad_xy = np.hypot(rel @ ref_x, rel @ ref_y)
        r_thresh = float(np.percentile(rad_xy, 40))
        rim_idx = np.where(rad_xy >= r_thresh)[0]
        if rim_idx.size < self.n_fingers:
            rim_idx = np.arange(band.shape[0])

        angles = np.arctan2(rel[rim_idx] @ ref_y, rel[rim_idx] @ ref_x)
        k = self.n_fingers

        best_plan: MultiFingerGraspPlan | None = None
        best_score = -1e9
        phase_offsets = np.linspace(0.0, 2.0 * np.pi / k, n_candidates, endpoint=False)

        for phi0 in phase_offsets:
            chosen_idx: list[int] = []
            for f in range(k):
                target_ang = phi0 + 2.0 * np.pi * f / k
                ang_diff = np.abs(np.arctan2(np.sin(angles - target_ang), np.cos(angles - target_ang)))
                # Pick outer perimeter point closest to desired angular slot
                slot_score = ang_diff - 2.0 * rad_xy[rim_idx]
                pick = int(rim_idx[int(np.argmin(slot_score))])
                if pick not in chosen_idx:
                    chosen_idx.append(pick)
            if len(chosen_idx) < k:
                continue

            c_pts = band[chosen_idx]
            pair_d = np.linalg.norm(c_pts[:, None, :] - c_pts[None, :, :], axis=-1)
            mask_offdiag = ~np.eye(k, dtype=bool)
            if float(np.min(pair_d[mask_offdiag])) < self.min_finger_sep_m:
                continue
            if float(np.max(pair_d)) > self.max_finger_span_m:
                continue

            # Inward normals point from boundary toward interior/opposite fingers
            in_nrms = np.zeros_like(c_pts)
            for idx_i, pt_idx in enumerate(chosen_idx):
                to_center = center - c_pts[idx_i]
                to_center_xy = to_center - float(np.dot(to_center, n_up)) * n_up
                # Blend geometric inward direction with local surface normal oriented inward
                s_nrm = -normals_out[pt_idx]
                if float(np.dot(s_nrm, to_center)) < 0.0:
                    s_nrm = -s_nrm
                comb = 0.65 * to_center_xy + 0.35 * s_nrm
                in_nrms[idx_i] = comb / max(float(np.linalg.norm(comb)), 1e-9)

            min_sv, bal_err, is_fc = evaluate_grasp_wrench_closure(
                c_pts, in_nrms, center, mu=self.mu
            )
            score = (3.0 if is_fc else 0.0) + 2.5 * min_sv - 2.0 * bal_err
            if score > best_score:
                best_score = score
                best_plan = MultiFingerGraspPlan(
                    contact_points=c_pts.copy(),
                    inward_normals=in_nrms.copy(),
                    object_center=center.copy(),
                    gws_min_sv=min_sv,
                    wrench_balance_err=bal_err,
                    force_closure=is_fc,
                    quality_score=float(score),
                )

        return best_plan


class TactileFrictionConeGuard:
    """Real-time Coulomb friction-cone monitor & pre-slip normal force controller."""

    def __init__(
        self,
        *,
        mu: float = 0.55,
        safety_factor: float = 1.35,
        min_normal_force_n: float = 1.2,
    ) -> None:
        self.mu = float(mu)
        self.safety_factor = float(safety_factor)
        self.min_normal_force_n = float(min_normal_force_n)

    def evaluate(
        self,
        contact_forces_on_obj: np.ndarray,
        inward_normals: np.ndarray,
    ) -> TactileSlipStatus:
        """Compute friction-cone margins and preventive squeeze boosts before gross slip."""
        F = np.asarray(contact_forces_on_obj, dtype=np.float64)
        N = np.asarray(inward_normals, dtype=np.float64)
        N_unit = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

        fn = np.maximum(0.0, np.sum(F * N_unit, axis=1))
        f_tan_vec = F - fn[:, None] * N_unit
        ft = np.linalg.norm(f_tan_vec, axis=1)

        req_fn = np.maximum(self.min_normal_force_n, (self.safety_factor * ft) / max(self.mu, 1e-4))
        margins = self.mu * fn - self.safety_factor * ft
        delta_squeeze = np.maximum(0.0, req_fn - fn)
        incipient = bool(np.any((margins < 0.0) & (ft > 0.15)))
        return TactileSlipStatus(
            normal_forces_n=fn,
            shear_forces_n=ft,
            friction_margins_n=margins,
            delta_squeeze_forces_n=delta_squeeze,
            incipient_slip=incipient,
        )
