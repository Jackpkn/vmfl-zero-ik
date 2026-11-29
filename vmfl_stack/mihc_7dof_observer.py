"""Layer 3 (1 kHz): 7-DoF MIHC Weak-Form Radon Momentum Observer & Contact Switcher.

Estimates 7-DoF external contact torques and dynamically consistent 3D end-effector
contact forces directly from noisy joint encoders and motor torques — WITHOUT
differentiating velocities to get q_ddot and WITHOUT a wrist force/torque sensor.

Uses the exact Euler-Lagrange momentum balance in weak variational form over a
sliding window [t - Delta, t] with vanishing dual test functions (psi1, psi2):
    integral( p(s) dpsi/ds + [tau_motor + Mdot qdot - h(q, qdot)] psi(s) ) ds
        = -integral( psi(s) dmu_contact(s) )
and projects joint contact torques to operational-space fingertip wrench via the
kinetic-energy metric M(q)^{-1}:
    f_ext = (J M^{-1} J^T + reg I)^{-1} J M^{-1} tau_ext.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mihc_lab.algo1_weak_momentum import WeakMomentumEstimator


@dataclass
class ContactObserverOutput7DoF:
    """Live 1 kHz output of the 7-DoF MIHC Weak-Form Radon Momentum Observer."""

    ready_fast: bool
    ready_smooth: bool
    tau_ext_sustained: np.ndarray   # (7,) N*m
    tau_ext_impulse: np.ndarray     # (7,) antisymmetric impulse channel
    ee_force_sustained: np.ndarray  # (3,) N at end-effector tip
    ee_impulse_metric: np.ndarray   # (3,) antisymmetric operational-space impact signal
    qdot_enc: np.ndarray            # (7,) phase-aligned 3-step encoder velocity (rad/s)


class MIHC7DoFObserver:
    """Dual-timescale 7-DoF weak-form Radon contact observer with phase alignment."""

    def __init__(
        self,
        dt: float = 0.001,
        fast_window_sec: float = 0.012,
        smooth_window_sec: float = 0.044,
        lambda_reg: float = 1e-4,
    ) -> None:
        self.dt = float(dt)
        self.lambda_reg = float(lambda_reg)
        self.obs_fast = WeakMomentumEstimator(dof=7, window_sec=fast_window_sec, dt=dt)
        self.obs_smooth = WeakMomentumEstimator(dof=7, window_sec=smooth_window_sec, dt=dt)
        self.reset()

    def reset(self, q_init: np.ndarray | None = None, M_init: np.ndarray | None = None) -> None:
        self.obs_fast.reset()
        self.obs_smooth.reset()
        q0 = np.zeros(7, dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64)
        self._q_hist = np.tile(q0, (5, 1))
        self._tau_hist = np.zeros((4, 7), dtype=np.float64)
        m0 = np.eye(7, dtype=np.float64) if M_init is None else np.asarray(M_init, dtype=np.float64)
        self._M_hist = np.tile(m0[None, :, :], (4, 1, 1))
        self._step = 0

    def project_torque_to_ee_force(
        self, tau_ext: np.ndarray, Jp: np.ndarray, M: np.ndarray
    ) -> np.ndarray:
        """Dynamically consistent projection f_ext = (J M^{-1} J^T + reg I)^{-1} J M^{-1} tau_ext."""
        # Solve M X = [Jp^T | tau_ext] cleanly via single 7x7 solve
        rhs = np.column_stack([Jp.T, tau_ext])
        sol = np.linalg.solve(M + 1e-6 * np.eye(7), rhs)
        Minv_Jt = sol[:, :3]      # (7, 3)
        Minv_tau = sol[:, 3]      # (7,)
        A_op = Jp @ Minv_Jt + self.lambda_reg * np.eye(3)
        return np.linalg.solve(A_op, Jp @ Minv_tau)

    def update_from_env(
        self,
        *,
        q_meas: np.ndarray,
        tau_applied: np.ndarray,
        compute_arm_dynamics,
    ) -> ContactObserverOutput7DoF:
        """Phase-aligned 1 kHz update evaluating (M, h, Jp) at exact centered (q_mid, qdot_enc)."""
        self._q_hist[:-1] = self._q_hist[1:]
        self._q_hist[-1] = q_meas
        self._tau_hist[:-1] = self._tau_hist[1:]
        self._tau_hist[-1] = tau_applied

        if self._step >= 3:
            q_mid = 0.5 * (self._q_hist[-1] + self._q_hist[-4])
            qdot_enc = (self._q_hist[-1] - self._q_hist[-4]) / (3.0 * self.dt)
            tau_aligned = np.mean(self._tau_hist[-3:], axis=0)
        elif self._step >= 1:
            q_mid = 0.5 * (self._q_hist[-1] + self._q_hist[-2])
            qdot_enc = (self._q_hist[-1] - self._q_hist[-2]) / self.dt
            tau_aligned = tau_applied
        else:
            q_mid = q_meas
            qdot_enc = np.zeros(7, dtype=np.float64)
            tau_aligned = tau_applied

        _, _, Jp, _, M, h_bias = compute_arm_dynamics(q_mid, qdot_enc)
        self._M_hist[:-1] = self._M_hist[1:]
        self._M_hist[-1] = M

        if self._step >= 3:
            Mdot = (self._M_hist[-1] - self._M_hist[-4]) / (3.0 * self.dt)
        elif self._step >= 1:
            Mdot = (self._M_hist[-1] - self._M_hist[-2]) / self.dt
        else:
            Mdot = np.zeros((7, 7), dtype=np.float64)

        self._step += 1

        p = M @ qdot_enc
        rhs_known = tau_aligned + (Mdot @ qdot_enc) - h_bias

        out_f = self.obs_fast.update(p=p, rhs_known=rhs_known)
        out_s = self.obs_smooth.update(p=p, rhs_known=rhs_known)

        tau_imp = out_f.antisymmetric_metric if out_f.ready else np.zeros(7, dtype=np.float64)
        tau_sus = out_s.sustained_force if out_s.ready else np.zeros(7, dtype=np.float64)

        f_imp = self.project_torque_to_ee_force(tau_imp, Jp, M) if out_f.ready else np.zeros(3)
        f_sus = self.project_torque_to_ee_force(tau_sus, Jp, M) if out_s.ready else np.zeros(3)

        return ContactObserverOutput7DoF(
            ready_fast=out_f.ready,
            ready_smooth=out_s.ready,
            tau_ext_sustained=tau_sus,
            tau_ext_impulse=tau_imp,
            ee_force_sustained=f_sus,
            ee_impulse_metric=f_imp,
            qdot_enc=qdot_enc,
        )

    def update(
        self,
        *,
        q_meas: np.ndarray,
        tau_applied: np.ndarray,
        Jp: np.ndarray,
        M: np.ndarray,
        h_bias: np.ndarray,
    ) -> ContactObserverOutput7DoF:
        """Ingest one 1 kHz noisy encoder sample + applied motor torque (zero q_ddot!)."""
        self._q_hist[:-1] = self._q_hist[1:]
        self._q_hist[-1] = q_meas
        self._tau_hist[:-1] = self._tau_hist[1:]
        self._tau_hist[-1] = tau_applied
        self._M_hist[:-1] = self._M_hist[1:]
        self._M_hist[-1] = M

        if self._step >= 3:
            qdot_enc = (self._q_hist[-1] - self._q_hist[-4]) / (3.0 * self.dt)
            tau_aligned = np.mean(self._tau_hist[-3:], axis=0)
            Mdot = (self._M_hist[-1] - self._M_hist[-4]) / (3.0 * self.dt)
        elif self._step >= 1:
            qdot_enc = (self._q_hist[-1] - self._q_hist[-2]) / self.dt
            tau_aligned = tau_applied
            Mdot = (self._M_hist[-1] - self._M_hist[-2]) / self.dt
        else:
            qdot_enc = np.zeros(7, dtype=np.float64)
            tau_aligned = tau_applied
            Mdot = np.zeros((7, 7), dtype=np.float64)

        self._step += 1

        # Exact skew-symmetric generalized momentum balance:
        #   dp/dt = tau_motor + Mdot qdot - h(q, qdot) + tau_ext
        p = M @ qdot_enc
        rhs_known = tau_aligned + (Mdot @ qdot_enc) - h_bias

        out_f = self.obs_fast.update(p=p, rhs_known=rhs_known)
        out_s = self.obs_smooth.update(p=p, rhs_known=rhs_known)

        tau_imp = out_f.antisymmetric_metric if out_f.ready else np.zeros(7, dtype=np.float64)
        tau_sus = out_s.sustained_force if out_s.ready else np.zeros(7, dtype=np.float64)

        f_imp = self.project_torque_to_ee_force(tau_imp, Jp, M) if out_f.ready else np.zeros(3)
        f_sus = self.project_torque_to_ee_force(tau_sus, Jp, M) if out_s.ready else np.zeros(3)

        return ContactObserverOutput7DoF(
            ready_fast=out_f.ready,
            ready_smooth=out_s.ready,
            tau_ext_sustained=tau_sus,
            tau_ext_impulse=tau_imp,
            ee_force_sustained=f_sus,
            ee_impulse_metric=f_imp,
            qdot_enc=qdot_enc,
        )
