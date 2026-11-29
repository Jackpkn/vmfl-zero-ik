"""Algorithm 1: Geodesic Flow on the Constraint Manifold (Zero Inverse Kinematics).

Computes unique joint velocities via covariant gradient flow on the robot's
Riemannian configuration manifold (Q, M(q)):

    q_dot = -M(q)^{-1} ( J(q)^T grad_x Phi(x(q)) + grad_q B(q) )
            - alpha * P_{ker(J)} grad_q H(q)

where:
  - M(q) is the symmetric positive-definite kinetic-energy inertia matrix,
  - Phi(x) is a smooth scalar task potential with minimum at x_target,
  - B(q) is a smooth logarithmic barrier potential repelling joint limits and
    kinematic singularities (det(J J^T) -> 0),
  - P_{ker(J)} = I - J_bar J is the dynamically consistent inertia-weighted
    nullspace projector draining motion along posture energy H(q).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rpfc_lab.panda_kinematics import PandaDynamics


@dataclass
class GeodesicVerificationResult:
    """Quantitative metrics and trajectory traces from the Lissajous benchmark."""

    times: np.ndarray
    x_hist: np.ndarray
    x_ref_hist: np.ndarray
    q_hist: np.ndarray
    qdot_hist: np.ndarray
    qddot_hist: np.ndarray
    err_hist_m: np.ndarray
    manip_hist: np.ndarray
    steady_mean_err_mm: float
    steady_max_err_mm: float
    peak_joint_acc: float
    peak_joint_vel: float
    min_limit_margin: float
    min_manipulability: float
    use_feedforward: bool


class RiemannianGeodesicController:
    """Covariant gradient flow controller on the 7-DoF Riemannian manifold."""

    def __init__(
        self,
        dynamics: PandaDynamics,
        *,
        kp_task: float = 55.0,
        k_barrier: float = 0.08,
        limit_buffer: float = 0.45,
        k_sing: float = 0.15,
        manip_threshold: float = 0.08,
        alpha_null: float = 1.5,
        max_qdot: float = 2.0,
        metric_reg: float = 0.02,
        lambda_reg: float = 1e-5,
    ) -> None:
        self.dynamics = dynamics
        self.nq = dynamics.nq
        self.q_min = dynamics.q_min
        self.q_max = dynamics.q_max
        self.q_mid = dynamics.q_neutral.copy()

        self.kp_task = kp_task
        self.k_barrier = k_barrier
        self.limit_buffer = limit_buffer
        self.k_sing = k_sing
        self.manip_threshold = manip_threshold
        self.alpha_null = alpha_null
        self.max_qdot = max_qdot
        self.metric_reg = metric_reg
        self.lambda_reg = lambda_reg

    @staticmethod
    def _log_manipulability(J: np.ndarray) -> float:
        """Compute log(sqrt(det(J J^T + eps I))) = 0.5 * log(det(J J^T + eps I))."""
        A = J @ J.T
        a00, a01, a02 = A[0, 0] + 1e-12, A[0, 1], A[0, 2]
        a10, a11, a12 = A[1, 0], A[1, 1] + 1e-12, A[1, 2]
        a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2] + 1e-12
        det = (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )
        return 0.5 * float(np.log(max(det, 1e-18)))

    def compute_barrier_gradient(self, q: np.ndarray, J: np.ndarray) -> np.ndarray:
        """Compute C^1 barrier gradient grad_q B(q) repelling limits & singularities.

        Approaches +infinity as q -> q_min/q_max or det(J J^T) -> 0, while
        vanishing smoothly inside the safe workspace interior so task tracking
        has zero artificial bias away from boundaries.
        """
        # 1. C^1 smooth interior-point joint-limit barrier:
        #    B_lim(m) = 0.5 * k_b * (1/m - 1/buf)^2 for m < buf, else 0
        inv_buf = 1.0 / self.limit_buffer
        margin_low = np.maximum(q - self.q_min, 1e-3)
        margin_high = np.maximum(self.q_max - q, 1e-3)

        grad_low = np.where(
            margin_low < self.limit_buffer,
            -self.k_barrier * (1.0 / margin_low - inv_buf) / (margin_low**2),
            0.0,
        )
        grad_high = np.where(
            margin_high < self.limit_buffer,
            self.k_barrier * (1.0 / margin_high - inv_buf) / (margin_high**2),
            0.0,
        )
        grad_limits = grad_low + grad_high

        # 2. C^1 smooth singularity barrier activating when sqrt(det(J J^T)) < manip_threshold
        grad_sing = np.zeros(self.nq, dtype=np.float64)
        log_manip0 = self._log_manipulability(J)
        log_thresh = float(np.log(self.manip_threshold))
        if log_manip0 < log_thresh:
            eps = 1e-5
            scale = self.k_sing * (log_thresh - log_manip0)
            for i in range(self.nq):
                q_pert = q.copy()
                q_pert[i] += eps
                J_pert = self.dynamics.jacobian_position(q_pert, use_scratch=True)
                log_manip_pert = self._log_manipulability(J_pert)
                grad_sing[i] = -scale * (log_manip_pert - log_manip0) / eps

        return grad_limits + grad_sing

    def compute_nullspace_projector(self, J: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Compute dynamically consistent inertia-weighted projector P_ker(J) = I - J_bar J."""
        M_reg = M + self.metric_reg * np.eye(self.nq)
        M_inv = np.linalg.inv(M_reg)
        Lambda = np.linalg.inv(J @ M_inv @ J.T + self.lambda_reg * np.eye(J.shape[0]))
        J_bar = M_inv @ J.T @ Lambda
        return np.eye(self.nq) - J_bar @ J

    def step(
        self,
        q: np.ndarray,
        x_target: np.ndarray,
        *,
        x_dot_target: np.ndarray | None = None,
        external_task_grad: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute unique joint velocity q_dot via Riemannian covariant gradient flow.

        Args:
            q: Current 7-DoF joint configuration.
            x_target: Desired 3D Cartesian position.
            x_dot_target: Optional target Cartesian velocity for covariant
                feedforward lag cancellation (still zero IK).
            external_task_grad: Optional task potential gradient override
                (used when Algorithm 3 Koopman-Riccati supplies task force/gradient).

        Returns:
            (q_dot, position_error_m)
        """
        x_curr, J, M = self.dynamics.state_kinematics_and_inertia(q)

        # Kinetic-energy Riemannian metric M(q) and its inverse
        M_reg = M + self.metric_reg * np.eye(self.nq)
        M_inv = np.linalg.inv(M_reg)

        # Operational-space inertia Lambda = (J M^{-1} J^T)^{-1}
        Lambda = np.linalg.inv(J @ M_inv @ J.T + self.lambda_reg * np.eye(3))

        # Task potential gradient grad_x Phi(x)
        err = x_curr - x_target
        if external_task_grad is not None:
            grad_phi_x = external_task_grad
        else:
            grad_phi_x = self.kp_task * err
            if x_dot_target is not None:
                # Exact covariant feedforward: J (-M^{-1} J^T (-Lambda x_dot_ref)) = x_dot_ref
                grad_phi_x = grad_phi_x - Lambda @ x_dot_target

        # Barrier potential gradient grad_q B(q)
        grad_B = self.compute_barrier_gradient(q, J)

        # Covariant gradient flow on the Riemannian manifold
        q_dot_task = -M_inv @ (J.T @ grad_phi_x + grad_B)

        # Dynamically consistent nullspace projection draining posture energy H(q)
        J_bar = M_inv @ J.T @ Lambda
        P_null = np.eye(self.nq) - J_bar @ J
        grad_H = q - self.q_mid
        q_dot_null = -self.alpha_null * (P_null @ grad_H)

        q_dot = np.clip(q_dot_task + q_dot_null, -self.max_qdot, self.max_qdot)
        return q_dot, float(np.linalg.norm(err))


def lissajous_waypoint(
    x0: np.ndarray, t: float
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 3D figure-eight Cartesian trajectory and analytical velocity."""
    pos = x0 + np.array(
        [
            0.12 * np.sin(1.2 * t),
            0.18 * np.sin(0.6 * t),
            0.08 * np.cos(1.2 * t) - 0.08,
        ],
        dtype=np.float64,
    )
    vel = np.array(
        [
            0.12 * 1.2 * np.cos(1.2 * t),
            0.18 * 0.6 * np.cos(0.6 * t),
            -0.08 * 1.2 * np.sin(1.2 * t),
        ],
        dtype=np.float64,
    )
    return pos, vel


def run_lissajous_verification(
    *,
    duration: float = 10.0,
    dt: float = 0.002,
    use_feedforward: bool = False,
) -> GeodesicVerificationResult:
    """Run the 500 Hz 7-DoF Franka Panda figure-8 tracking verification."""
    dynamics = PandaDynamics()
    controller = RiemannianGeodesicController(dynamics)
    q = dynamics.q_neutral.copy()
    x0 = dynamics.fk_position(q)

    steps = int(round(duration / dt))
    times = np.linspace(0.0, duration, steps, endpoint=False)

    q_hist = np.zeros((steps, 7), dtype=np.float64)
    qdot_hist = np.zeros((steps, 7), dtype=np.float64)
    qddot_hist = np.zeros((steps, 7), dtype=np.float64)
    err_hist_m = np.zeros(steps, dtype=np.float64)
    manip_hist = np.zeros(steps, dtype=np.float64)
    x_hist = np.zeros((steps, 3), dtype=np.float64)
    x_ref_hist = np.zeros((steps, 3), dtype=np.float64)

    prev_qdot = np.zeros(7, dtype=np.float64)

    for k, t in enumerate(times):
        x_target, x_dot_target = lissajous_waypoint(x0, float(t))
        q_dot, err = controller.step(
            q,
            x_target,
            x_dot_target=x_dot_target if use_feedforward else None,
        )

        # Semi-implicit Euler integration on configuration manifold
        q = q + q_dot * dt

        x_now, J_now, _ = dynamics.state_kinematics_and_inertia(q)
        _, sv, _ = np.linalg.svd(J_now, full_matrices=False)
        manip_hist[k] = float(np.prod(sv))

        x_hist[k] = x_now
        x_ref_hist[k] = x_target
        q_hist[k] = q
        qdot_hist[k] = q_dot
        qddot_hist[k] = (q_dot - prev_qdot) / dt
        err_hist_m[k] = err
        prev_qdot = q_dot.copy()

    steady_start = min(500, steps // 5)
    steady_mean_err_mm = float(np.mean(err_hist_m[steady_start:]) * 1000.0)
    steady_max_err_mm = float(np.max(err_hist_m[steady_start:]) * 1000.0)
    peak_joint_acc = float(np.max(np.abs(qddot_hist[10:])))
    peak_joint_vel = float(np.max(np.abs(qdot_hist)))
    min_margin_low = float(np.min(q_hist - dynamics.q_min))
    min_margin_high = float(np.min(dynamics.q_max - q_hist))
    min_limit_margin = min(min_margin_low, min_margin_high)
    min_manipulability = float(np.min(manip_hist))

    return GeodesicVerificationResult(
        times=times,
        x_hist=x_hist,
        x_ref_hist=x_ref_hist,
        q_hist=q_hist,
        qdot_hist=qdot_hist,
        qddot_hist=qddot_hist,
        err_hist_m=err_hist_m,
        manip_hist=manip_hist,
        steady_mean_err_mm=steady_mean_err_mm,
        steady_max_err_mm=steady_max_err_mm,
        peak_joint_acc=peak_joint_acc,
        peak_joint_vel=peak_joint_vel,
        min_limit_margin=min_limit_margin,
        min_manipulability=min_manipulability,
        use_feedforward=use_feedforward,
    )


def run_naive_ik_jump_comparison(
    *,
    duration: float = 10.0,
    dt: float = 0.02,
    seed: int = 0,
) -> dict[str, float]:
    """Compare against a memoryless numerical IK solver to quantify branch jumps.

    Solves x = f(q) independently per waypoint using Gauss-Newton IK from a
    perturbed seed (demonstrating the multi-solution elbow-flip ambiguity of IK).
    """
    rng = np.random.default_rng(seed)
    dynamics = PandaDynamics()
    q0 = dynamics.q_neutral.copy()
    x0 = dynamics.fk_position(q0)

    steps = int(round(duration / dt))
    times = np.linspace(0.0, duration, steps, endpoint=False)
    q_sols = np.zeros((steps, 7), dtype=np.float64)
    err_mm = np.zeros(steps, dtype=np.float64)

    for k, t in enumerate(times):
        x_target, _ = lissajous_waypoint(x0, float(t))
        # Independent IK solve per waypoint with mild initial guess variation
        q_iter = np.clip(
            q0 + rng.normal(0.0, 0.35, size=7),
            dynamics.q_min + 0.05,
            dynamics.q_max - 0.05,
        )
        for _ in range(30):
            x_cur = dynamics.fk_position(q_iter)
            e = x_target - x_cur
            if np.linalg.norm(e) < 1e-4:
                break
            J = dynamics.jacobian_position(q_iter)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            q_iter = np.clip(q_iter + dq, dynamics.q_min, dynamics.q_max)
        q_sols[k] = q_iter
        err_mm[k] = float(np.linalg.norm(x_target - dynamics.fk_position(q_iter)) * 1000.0)

    qdot = np.diff(q_sols, axis=0) / dt
    qddot = np.diff(qdot, axis=0) / dt
    return {
        "mean_err_mm": float(np.mean(err_mm)),
        "peak_joint_vel": float(np.max(np.abs(qdot))),
        "peak_joint_acc": float(np.max(np.abs(qddot))),
    }
