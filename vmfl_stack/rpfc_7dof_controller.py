"""Layer 4 (1 kHz): Zero-IK 7-DoF Franka Panda Riemannian Geodesic Controller.

Computes unique, smooth 7-DoF joint torques directly on the Franka Panda
configuration manifold (Q, M(q)) WITHOUT EVER SOLVING INVERSE KINEMATICS:
  1. Operational-space VMFL impedance force:
         f_task = K_vmfl(x) (v_des - xdot) + f_comp
     driven by the 3D Harmonic PDE flow direction and learned VLM-conditioned
     3x3 SPD stiffness tensor K_vmfl(x).
  2. Gimbal-lock-free SO(3) downward stylus orientation stabilization.
  3. Logarithmic joint-limit + manipulability Barrier gradient grad_q B(q).
  4. Dynamically consistent Riemannian null-space posture regularization:
         P_ker(J) = I_7 - J_p^T Lambda J_p M^{-1}
  5. Exact gravity & Coriolis compensation h(q, qdot).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RPFC7DoFGains:
    """Controller parameters for the 7-DoF Zero-IK Riemannian Geodesic Controller."""

    kp_ori: float = 28.0
    kd_ori: float = 5.5
    k_null_pos: float = 8.0
    k_null_vel: float = 3.2
    k_limit_barrier: float = 0.08
    k_joint_damp: float = 0.35
    lambda_reg: float = 1e-4
    max_task_force_n: float = 75.0


class RPFC7DoFController:
    """Zero-IK 7-DoF Riemannian operational-space + geodesic torque controller."""

    def __init__(
        self,
        q_min: np.ndarray,
        q_max: np.ndarray,
        q_home: np.ndarray,
        torque_limit: np.ndarray,
        gains: RPFC7DoFGains | None = None,
    ) -> None:
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)
        self.q_home = np.asarray(q_home, dtype=np.float64)
        self.torque_limit = np.asarray(torque_limit, dtype=np.float64)
        self.gains = gains or RPFC7DoFGains()
        self._target_z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def compute_barrier_gradient(self, q: np.ndarray) -> np.ndarray:
        """Logarithmic joint-limit repulsion gradient grad_q B_lim(q)."""
        margin = 0.08
        d_low = np.maximum(q - self.q_min, 0.02)
        d_high = np.maximum(self.q_max - q, 0.02)
        # Active near boundaries, smooth zero-bias in interior
        grad = np.zeros(7, dtype=np.float64)
        near_low = d_low < 0.35
        near_high = d_high < 0.35
        grad[near_low] -= self.gains.k_limit_barrier * (1.0 / (d_low[near_low] + margin) - 1.0 / (0.35 + margin))
        grad[near_high] += self.gains.k_limit_barrier * (1.0 / (d_high[near_high] + margin) - 1.0 / (0.35 + margin))
        return grad

    def compute_torque(
        self,
        *,
        q: np.ndarray,
        qdot: np.ndarray,
        ee_rot: np.ndarray,
        Jp: np.ndarray,
        Jr: np.ndarray,
        M: np.ndarray,
        h_bias: np.ndarray,
        v_des: np.ndarray,
        K_spd: np.ndarray,
        f_comp: np.ndarray | None = None,
        pos_correction: np.ndarray | None = None,
        R_des: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute unique 7-DoF torque command (N*m) with zero inverse kinematics."""
        g = self.gains
        v_ee = Jp @ qdot
        w_ee = Jr @ qdot

        # 1. Operational-space VMFL SPD impedance force + MIHC live contact feedforward
        f_task = K_spd @ (v_des - v_ee)
        if pos_correction is not None:
            f_task = f_task + pos_correction
        if f_comp is not None:
            f_task = f_task + f_comp
        f_norm = float(np.linalg.norm(f_task))
        if f_norm > g.max_task_force_n:
            f_task = f_task * (g.max_task_force_n / f_norm)
        tau_task = Jp.T @ f_task

        # 2. Gimbal-lock-free SO(3) full 3D orientation alignment (keeps paddle flat & aligned to push axis!)
        if R_des is None:
            R_des = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, -1.0],
                ],
                dtype=np.float64,
            )
        ori_err = 0.5 * (
            np.cross(ee_rot[:, 0], R_des[:, 0])
            + np.cross(ee_rot[:, 1], R_des[:, 1])
            + np.cross(ee_rot[:, 2], R_des[:, 2])
        )
        tau_ori = Jr.T @ (g.kp_ori * ori_err - g.kd_ori * w_ee)

        # 3. Dynamically consistent Riemannian null-space projector:
        #    P_ker(J)^T = I - Jp^T Lambda Jp M^{-1}  (maps joint torques strictly into task nullspace!)
        tau_posture = -g.k_null_pos * (q - self.q_home) - g.k_null_vel * qdot
        # Single 7x7 solve for both Jp^T and tau_posture + direct 3x3 solve (avoids explicit matrix inverse)
        M_reg = M.copy()
        M_reg[0, 0] += 1e-6
        M_reg[1, 1] += 1e-6
        M_reg[2, 2] += 1e-6
        M_reg[3, 3] += 1e-6
        M_reg[4, 4] += 1e-6
        M_reg[5, 5] += 1e-6
        M_reg[6, 6] += 1e-6
        sol = np.linalg.solve(M_reg, np.column_stack([Jp.T, tau_posture]))
        Minv_Jt = sol[:, :3]
        Minv_tau_p = sol[:, 3]
        A_op = Jp @ Minv_Jt
        A_op[0, 0] += g.lambda_reg
        A_op[1, 1] += g.lambda_reg
        A_op[2, 2] += g.lambda_reg
        tau_null = tau_posture - Jp.T @ np.linalg.solve(A_op, Jp @ Minv_tau_p)

        # 4. Joint-limit barrier + mild viscous passivity damping + exact gravity/Coriolis h(q, qdot)
        grad_B = self.compute_barrier_gradient(q)
        tau = h_bias + tau_task + tau_ori + tau_null - grad_B - g.k_joint_damp * qdot
        return np.clip(tau, -self.torque_limit, self.torque_limit)
