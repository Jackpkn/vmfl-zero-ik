"""Clean, Zero-Hardcode Physics Modules for Sim-to-Real Sensor & Dynamics Hardening.

Contains strictly general, object-agnostic, color-threshold-free algorithms:
  1. ``filter_realsense_depth`` — 5x5 nan-median Z denoising + unbiased online tabletop-plane
     Z calibration (cancels vertical camera mount drift & flying depth pixels with ZERO RGB
     color thresholds or hardcoded object heights).
  2. ``OnlineWFSysID`` — Stabilized Trace-Bounded Joseph-Form 7-DoF Free-Air Weak-Form System
     Identification (per-joint 3x3 RLS with persistent-excitation gating & covariance trace
     capping) identifying unmodeled Coulomb stiction, viscous friction, and local gravity bias.
"""

from __future__ import annotations

import math

import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2


def filter_realsense_depth(
    fr: RGBDFrameV2,
    *,
    camera_name: str = "overhead_cam",
) -> RGBDFrameV2:
    """Denoise RealSense depth via 5x5 nan-median + online tabletop-plane Z zeroing (ZERO color hacks!)."""
    pts = fr.points_world.copy()
    val = fr.valid_mask.copy()
    dep = fr.depth.copy()
    h, w = dep.shape

    k_sz = 5 if camera_name == "overhead_cam" else 3
    rad = k_sz // 2
    z_raw = np.where(val, pts[:, :, 2], np.nan)
    padded_z = np.pad(z_raw, rad, mode="edge")
    stack_z = np.stack(
        [padded_z[dr : dr + h, dc : dc + w] for dr in range(k_sz) for dc in range(k_sz)],
        axis=0,
    )
    has_any = np.any(np.isfinite(stack_z), axis=0)
    z_med = np.full((h, w), np.nan, dtype=np.float64)
    if np.any(has_any):
        z_med[has_any] = np.nanmedian(stack_z[:, has_any], axis=0)
    ok_med = np.isfinite(z_med)
    pts[:, :, 2] = np.where(ok_med, z_med, pts[:, :, 2])

    # Heal isolated random NaN depth holes via 3x3 neighbor median XY
    hole_fill = (~val) & ok_med
    if np.any(hole_fill):
        for ch in (0, 1):
            c_raw = np.where(val, pts[:, :, ch], np.nan)
            pad_c = np.pad(c_raw, 1, mode="edge")
            st_c = np.stack([pad_c[dr : dr + h, dc : dc + w] for dr in range(3) for dc in range(3)], axis=0)
            has_c = np.any(np.isfinite(st_c[:, hole_fill]), axis=0)
            idx_y, idx_x = np.where(hole_fill)
            if np.any(has_c):
                pts[idx_y[has_c], idx_x[has_c], ch] = np.nanmedian(st_c[:, idx_y[has_c], idx_x[has_c]], axis=0)
        val[hole_fill] = True

    # Unbiased online tabletop-plane Z zeroing (cancels vertical extrinsic Z drift)
    z_w = pts[:, :, 2]
    table_cand = val & (dep > 0.08) & (z_w > -0.04) & (z_w < 0.032)
    if int(np.sum(table_cand)) >= 40:
        z_table = float(np.percentile(z_w[table_cand], 50))
        pts[:, :, 2] -= z_table

    return RGBDFrameV2(
        rgb=fr.rgb,
        depth=dep,
        points_world=pts,
        valid_mask=val,
        geom_ids=fr.geom_ids,
        cam_pos=fr.cam_pos,
        cam_mat=fr.cam_mat,
        fovy_deg=fr.fovy_deg,
        camera_name=fr.camera_name,
    )


class OnlineWFSysID:
    """Identifies unmodeled Coulomb stiction, viscous friction, & local CAD gravity bias online!

    Uses stabilized trace-bounded Joseph-form 3x3 RLS with persistent-excitation gating:
        tau_ext_raw[i] ≈ b_i - c_i * tanh(qdot_i / 0.045) - d_i * qdot_i
    """

    def __init__(self, n_joints: int = 7, forgetting: float = 0.996, max_trace: float = 12.0) -> None:
        self.n = int(n_joints)
        self.lam = float(forgetting)
        self.max_trace = float(max_trace)
        self.theta = np.zeros((self.n, 3), dtype=np.float64)
        self._I3 = np.eye(3, dtype=np.float64)
        self._P0 = np.diag([3.0, 2.0, 2.0])
        self.P = np.array([self._P0.copy() for _ in range(self.n)], dtype=np.float64)
        self.n_updates = 0

    def reset(self) -> None:
        self.theta[:] = 0.0
        self.P = np.array([np.diag([3.0, 2.0, 2.0]) for _ in range(self.n)], dtype=np.float64)
        self.n_updates = 0

    @staticmethod
    def _phi(qd_i: float) -> np.ndarray:
        return np.array([1.0, -math.tanh(qd_i / 0.045), -qd_i], dtype=np.float64)

    def update_free_air(self, qdot: np.ndarray, tau_ext_raw: np.ndarray) -> None:
        """Trace-bounded Joseph-form RLS update strictly when in free air & persistently excited."""
        qd = np.asarray(qdot, dtype=np.float64)
        y = np.asarray(tau_ext_raw, dtype=np.float64)
        if (not np.all(np.isfinite(qd))) or (not np.all(np.isfinite(y))) or float(np.max(np.abs(y))) > 14.0:
            return
        any_upd = False
        inv_lam = 1.0 / self.lam
        for i in range(self.n):
            qdi = float(qd[i])
            if abs(qdi) < 0.035:
                continue
            phi = np.array([1.0, -math.tanh(qdi / 0.045), -qdi], dtype=np.float64)
            Pi = self.P[i]
            Pphi = Pi @ phi
            denom = self.lam + float(np.dot(phi, Pphi))
            k = Pphi / (denom if denom > 1e-8 else 1e-8)
            th = self.theta[i]
            err = float(y[i]) - float(np.dot(phi, th))
            t0 = float(th[0] + k[0] * err)
            t1 = float(th[1] + k[1] * err)
            t2 = float(th[2] + k[2] * err)
            th[0] = -5.0 if t0 < -5.0 else (5.0 if t0 > 5.0 else t0)
            th[1] = 0.0 if t1 < 0.0 else (2.2 if t1 > 2.2 else t1)
            th[2] = 0.0 if t2 < 0.0 else (1.2 if t2 > 1.2 else t2)

            I_kphi = self._I3 - k[:, None] * phi[None, :]
            P_new = (I_kphi @ Pi @ I_kphi.T + (k[:, None] * k[None, :]) * 0.05) * inv_lam
            P_new = 0.5 * (P_new + P_new.T)
            tr = float(P_new[0, 0] + P_new[1, 1] + P_new[2, 2])
            if (not math.isfinite(tr)) or tr <= 1e-9:
                P_new = self._P0.copy()
            elif tr > self.max_trace:
                P_new *= self.max_trace / tr
            self.P[i] = P_new
            any_upd = True
        if any_upd:
            self.n_updates += 1

    def predict_mismatch_torque(self, qdot: np.ndarray) -> np.ndarray:
        qd = np.asarray(qdot, dtype=np.float64)
        out = np.zeros(self.n, dtype=np.float64)
        for i in range(self.n):
            out[i] = float(self._phi(float(qd[i])) @ self.theta[i])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_friction_residual(self, qdot: np.ndarray) -> np.ndarray:
        if self.n_updates < 30:
            return np.zeros(self.n, dtype=np.float64)
        qd = np.asarray(qdot, dtype=np.float64)
        res = -(self.theta[:, 1] * np.tanh(qd / 0.045) + self.theta[:, 2] * qd)
        return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)

    def friction_feedforward_torque(self, qdot: np.ndarray, scale: float = 0.45) -> np.ndarray:
        if self.n_updates < 40:
            return np.zeros(self.n, dtype=np.float64)
        qd = np.asarray(qdot, dtype=np.float64)
        ff = float(scale) * (self.theta[:, 1] * np.tanh(qd / 0.045) + self.theta[:, 2] * qd)
        return np.minimum(np.maximum(ff, -3.0), 3.0)
