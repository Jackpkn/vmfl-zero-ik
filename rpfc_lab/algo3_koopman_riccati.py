"""Algorithm 3: Spectral Operator Compression (Koopman Lifting + Analytical Riccati).

Compresses perception-to-control into a compact Koopman-Spectral Operator
(< 50,000 parameters / < 200 KB in float32) capable of running at >= 2,000 Hz:

1. Topological Keypoint Lifting:
   Extracts geometric invariants z = [e_goal, v] from object/goal landmarks and
   lifts them into an RKHS observable space psi(z) in R^d with psi(0) = 0.

2. Linearized Evolution in Lifted Space (EDMDc):
       psi(z_{t+1}) = K(theta_hat) psi(z_t) + B(theta_hat) u_t
   fitted directly from the Port-Hamiltonian model parameterized by theta_hat
   from Algorithm 2 (zero teleoperated demonstrations required).

3. Closed-Form Analytical Riccati Optimal Control:
   Solves the discrete-time Algebraic Riccati Equation via the quadratically
   convergent Structure-Preserving Doubling Algorithm (SDA) in pure NumPy:
       P = Q + K^T P K - K^T P B (R + B^T P B)^{-1} B^T P K
   yielding single-matvec optimal feedback:
       u_t^* = -(R + B^T P B)^{-1} B^T P K psi(z_t) = -G(theta_hat) psi(z_t)
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from rpfc_lab.algo2_symplectic_contact_id import (
    GRAVITY,
    ContactPhysicalParams,
    PortHamiltonianContactPlant,
)


def solve_dare_sda(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    *,
    max_iter: int = 40,
    tol: float = 1e-13,
) -> tuple[np.ndarray, float]:
    """Solve discrete-time Algebraic Riccati Equation via Structure-Preserving Doubling.

    Solves: P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A

    Returns:
        (P, frobenius_residual)
    """
    n = A.shape[0]
    eye_n = np.eye(n, dtype=np.float64)

    A_k = A.astype(np.float64, copy=True)
    G_k = B @ np.linalg.solve(R, B.T)
    G_k = 0.5 * (G_k + G_k.T)
    H_k = 0.5 * (Q + Q.T)

    for _ in range(max_iter):
        W = eye_n + G_k @ H_k
        # Solve W X = A_k and W Y = G_k
        W_inv_A = np.linalg.solve(W, A_k)
        W_inv_G = np.linalg.solve(W, G_k)

        A_next = A_k @ W_inv_A
        G_next = G_k + A_k @ W_inv_G @ A_k.T
        H_next = H_k + A_k.T @ H_k @ W_inv_A
        G_next = 0.5 * (G_next + G_next.T)
        H_next = 0.5 * (H_next + H_next.T)

        rel_diff = float(np.linalg.norm(H_next - H_k, ord="fro")) / (
            1.0 + float(np.linalg.norm(H_next, ord="fro"))
        )
        A_k, G_k, H_k = A_next, G_next, H_next
        if rel_diff < tol:
            break

    P = H_k
    S = R + B.T @ P @ B
    rhs = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A)
    residual = float(np.linalg.norm(P - rhs, ord="fro"))
    return P, residual


class TopologicalKeypointLifter:
    """Maps compact 3D geometric invariants z = [e, v] into RKHS observables psi(z).

    Guarantees psi(0) = 0 so the goal state e = 0, v = 0 is an exact equilibrium
    of the linear Koopman dynamics and Riccati feedback law.
    """

    def __init__(
        self,
        *,
        num_rbf: int = 39,
        gamma: float = 0.5,
        v_smooth: float = 0.03,
        seed: int = 0,
    ) -> None:
        self.num_rbf = num_rbf
        self.gamma = gamma
        self.v_smooth = v_smooth
        rng = np.random.default_rng(seed)

        # Compact RKHS centers spanning task displacement [-0.45, 0.45] m and velocity [-1.0, 1.0] m/s
        pos_centers = rng.uniform(-0.45, 0.45, size=(num_rbf, 3))
        vel_centers = rng.uniform(-1.0, 1.0, size=(num_rbf, 3))
        self.centers = np.hstack([pos_centers, vel_centers]).astype(np.float64)
        self._zero_offset = np.exp(-self.gamma * np.sum(self.centers**2, axis=1))
        self.dim = 9 + num_rbf  # 3 (e) + 3 (v) + 3 (smooth friction invariants) + num_rbf

    def lift(self, z: np.ndarray) -> np.ndarray:
        """Lift a single 6D geometric invariant state z = [e_x, e_y, e_z, v_x, v_y, v_z]."""
        e = z[:3]
        v = z[3:6]
        friction_obs = np.tanh(v / self.v_smooth)
        diff = self.centers - z
        rbf = np.exp(-self.gamma * np.einsum("ij,ij->i", diff, diff)) - self._zero_offset
        return np.concatenate([e, v, friction_obs, rbf])

    def lift_batch(self, Z: np.ndarray) -> np.ndarray:
        """Lift a batch Z of shape (N, 6) -> (N, dim)."""
        e = Z[:, :3]
        v = Z[:, 3:6]
        friction_obs = np.tanh(v / self.v_smooth)
        # Squared Euclidean distance ||z_i - c_j||^2
        z_sq = np.sum(Z**2, axis=1, keepdims=True)
        c_sq = np.sum(self.centers**2, axis=1, keepdims=True).T
        dist_sq = np.maximum(z_sq + c_sq - 2.0 * (Z @ self.centers.T), 0.0)
        rbf = np.exp(-self.gamma * dist_sq) - self._zero_offset
        return np.hstack([e, v, friction_obs, rbf])

    @property
    def num_parameters(self) -> int:
        return int(self.centers.size + self._zero_offset.size)


class KoopmanRiccatiController:
    """Compressed Koopman-Spectral Operator + Analytical Riccati Optimal Controller."""

    def __init__(
        self,
        *,
        num_rbf: int = 39,
        dt: float = 0.01,
        q_pos: float = 800.0,
        q_vel: float = 40.0,
        q_lifted: float = 0.0,
        r_ctrl: float = 0.12,
        seed: int = 0,
    ) -> None:
        self.dt = dt
        self.lifter = TopologicalKeypointLifter(num_rbf=num_rbf, seed=seed)
        self.dim = self.lifter.dim
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.q_lifted = q_lifted
        self.r_ctrl = r_ctrl

        self.K = np.eye(self.dim, dtype=np.float64)
        self.B = np.zeros((self.dim, 3), dtype=np.float64)
        self.P = np.eye(self.dim, dtype=np.float64)
        self.G = np.zeros((3, self.dim), dtype=np.float64)
        self.f_eq = np.zeros(3, dtype=np.float64)
        self.riccati_residual = float("inf")
        self.closed_loop_spectral_radius = float("inf")
        self.one_step_r2 = 0.0
        self.synthesis_wall_ms = 0.0

    def synthesize_from_params(
        self,
        theta_hat: ContactPhysicalParams,
        *,
        x_goal: np.ndarray,
        x_eq: np.ndarray | None = None,
        n_samples: int = 800,
        seed: int = 0,
    ) -> None:
        """Fit K(theta_hat), B(theta_hat) via EDMDc and solve Riccati P(theta_hat)."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        x_eq_vec = np.zeros(3, dtype=np.float64) if x_eq is None else np.asarray(x_eq, dtype=np.float64)
        x_goal_vec = np.asarray(x_goal, dtype=np.float64)

        plant = PortHamiltonianContactPlant(params=theta_hat, x_eq=x_eq_vec)
        # Static equilibrium compensation force at goal pose
        self.f_eq = theta_hat.stiffness * (x_goal_vec - x_eq_vec) + np.array(
            [0.0, 0.0, theta_hat.mass * GRAVITY], dtype=np.float64
        )

        # Sample one-step transitions directly from the identified Port-Hamiltonian model
        n_samples = max(n_samples, 1200)
        e_samples = rng.uniform(-0.35, 0.35, size=(n_samples, 3))
        v_samples = rng.uniform(-0.80, 0.80, size=(n_samples, 3))
        u_samples = rng.uniform(-25.0, 25.0, size=(n_samples, 3))

        Z = np.hstack([e_samples, v_samples])
        Z_next = np.zeros_like(Z)
        substeps = max(1, int(round(self.dt / 0.002)))
        sub_dt = self.dt / substeps

        for i in range(n_samples):
            x = x_goal_vec + e_samples[i]
            p = theta_hat.mass * v_samples[i]
            f_total = self.f_eq + u_samples[i]
            for _ in range(substeps):
                x, p = plant.step_symplectic(x, p, f_total, sub_dt)
            Z_next[i, :3] = x - x_goal_vec
            Z_next[i, 3:6] = p / theta_hat.mass

        # Split train / held-out validation for honest R^2 verification
        n_train = int(0.8 * n_samples)
        Psi_tr = self.lifter.lift_batch(Z[:n_train])       # (N_tr, d)
        Psi_next_tr = self.lifter.lift_batch(Z_next[:n_train])
        U_tr = u_samples[:n_train]                         # (N_tr, 3)

        # Well-conditioned ridge-regularized EDMDc:
        # Keep physical + friction invariants sharp (1e-6) while damping collinear RBF modes
        Xi = np.hstack([Psi_tr, U_tr])  # (N_tr, d + 3)
        gram = Xi.T @ Xi
        reg_diag = np.concatenate(
            [
                np.full(9, 1e-6, dtype=np.float64),
                np.full(self.dim - 9, 2.0, dtype=np.float64),
                np.full(3, 1e-6, dtype=np.float64),
            ]
        )
        W = np.linalg.solve(gram + np.diag(reg_diag), Xi.T @ Psi_next_tr)  # (d + 3, d)
        KB = W.T  # (d, d + 3)
        self.K = KB[:, : self.dim]
        self.B = KB[:, self.dim :]

        # Enforce passivity / spectral non-expansiveness if finite-sample regression
        # produces any spurious eigenvalue slightly outside the unit disk
        max_eig = float(np.max(np.abs(np.linalg.eigvals(self.K))))
        if max_eig >= 0.995:
            self.K *= 0.992 / max_eig

        # Held-out one-step prediction R^2 on physical state z = [e, v]
        Psi_val = self.lifter.lift_batch(Z[n_train:])
        U_val = u_samples[n_train:]
        Psi_pred_val = Psi_val @ self.K.T + U_val @ self.B.T
        z_pred_val = Psi_pred_val[:, :6]
        z_true_val = Z_next[n_train:]
        ss_res = float(np.sum((z_true_val - z_pred_val) ** 2))
        ss_tot = float(np.sum((z_true_val - np.mean(z_true_val, axis=0)) ** 2))
        self.one_step_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

        # Solve discrete-time Algebraic Riccati Equation analytically via SDA
        q_diag = np.full(self.dim, self.q_lifted, dtype=np.float64)
        q_diag[0:3] = self.q_pos
        q_diag[3:6] = self.q_vel
        Q = np.diag(q_diag)
        R = self.r_ctrl * np.eye(3, dtype=np.float64)

        self.P, self.riccati_residual = solve_dare_sda(self.K, self.B, Q, R)
        S = R + self.B.T @ self.P @ self.B
        self.G = np.linalg.solve(S, self.B.T @ self.P @ self.K)

        cl_eigs = np.linalg.eigvals(self.K - self.B @ self.G)
        self.closed_loop_spectral_radius = float(np.max(np.abs(cl_eigs)))
        self.synthesis_wall_ms = (time.perf_counter() - t0) * 1000.0

    def act(self, x_obj: np.ndarray, v_obj: np.ndarray, x_goal: np.ndarray) -> np.ndarray:
        """Compute closed-form optimal Cartesian control force f_control = f_eq - G psi(z)."""
        z = np.empty(6, dtype=np.float64)
        z[:3] = x_obj - x_goal
        z[3:6] = v_obj
        psi = self.lifter.lift(z)
        u_star = -(self.G @ psi)
        return self.f_eq + u_star

    @property
    def num_parameters(self) -> int:
        """Total scalar weights across K, B, P, G, and RKHS lifter."""
        return int(
            self.K.size
            + self.B.size
            + self.P.size
            + self.G.size
            + self.f_eq.size
            + self.lifter.num_parameters
        )

    @property
    def memory_bytes_f32(self) -> int:
        """Footprint in float32 bytes (4 bytes per parameter)."""
        return self.num_parameters * 4


@dataclass
class KoopmanRiccatiResult:
    """Verification metrics and rollout traces for Algorithm 3."""

    times: np.ndarray
    x_hist: np.ndarray
    v_hist: np.ndarray
    f_hist: np.ndarray
    err_hist_m: np.ndarray
    num_parameters: int
    memory_bytes_f32: int
    riccati_residual: float
    closed_loop_spectral_radius: float
    one_step_prediction_r2: float
    final_goal_error_m: float
    control_frequency_hz: float
    synthesis_wall_ms: float


def run_koopman_riccati_benchmark(
    *,
    params: ContactPhysicalParams,
    dt: float = 0.01,
    duration: float = 2.5,
    seed: int = 7,
) -> KoopmanRiccatiResult:
    """Train compressed Koopman operator, solve Riccati, and benchmark speed & control."""
    x_eq = np.zeros(3, dtype=np.float64)
    x_goal = np.array([0.18, -0.14, 0.05], dtype=np.float64)
    x_start = np.array([-0.10, 0.12, -0.02], dtype=np.float64)

    ctrl = KoopmanRiccatiController(num_rbf=39, dt=dt, seed=seed)
    ctrl.synthesize_from_params(params, x_goal=x_goal, x_eq=x_eq, n_samples=800, seed=seed)

    # Closed-loop rollout on the true nonlinear Port-Hamiltonian plant
    plant = PortHamiltonianContactPlant(params=params, x_eq=x_eq)
    steps = int(round(duration / dt))
    times = np.linspace(0.0, duration, steps, endpoint=False)
    x_hist = np.zeros((steps, 3), dtype=np.float64)
    v_hist = np.zeros((steps, 3), dtype=np.float64)
    f_hist = np.zeros((steps, 3), dtype=np.float64)
    err_hist_m = np.zeros(steps, dtype=np.float64)

    x = x_start.copy()
    p = np.zeros(3, dtype=np.float64)
    substeps = max(1, int(round(dt / 0.002)))
    sub_dt = dt / substeps

    for k in range(steps):
        v = plant.grad_p_H(p)
        f_ctrl = ctrl.act(x, v, x_goal)
        f_ctrl = np.clip(f_ctrl, -60.0, 60.0)

        x_hist[k] = x
        v_hist[k] = v
        f_hist[k] = f_ctrl
        err_hist_m[k] = float(np.linalg.norm(x - x_goal))

        for _ in range(substeps):
            x, p = plant.step_symplectic(x, p, f_ctrl, sub_dt)

    # Benchmark pure control-law throughput over 10,000 ticks
    n_bench = 10_000
    x_b = x_start.copy()
    v_b = np.array([0.1, -0.2, 0.05], dtype=np.float64)
    t_b0 = time.perf_counter()
    for _ in range(n_bench):
        _ = ctrl.act(x_b, v_b, x_goal)
    bench_s = time.perf_counter() - t_b0
    freq_hz = n_bench / max(bench_s, 1e-9)

    return KoopmanRiccatiResult(
        times=times,
        x_hist=x_hist,
        v_hist=v_hist,
        f_hist=f_hist,
        err_hist_m=err_hist_m,
        num_parameters=ctrl.num_parameters,
        memory_bytes_f32=ctrl.memory_bytes_f32,
        riccati_residual=ctrl.riccati_residual,
        closed_loop_spectral_radius=ctrl.closed_loop_spectral_radius,
        one_step_prediction_r2=ctrl.one_step_r2,
        final_goal_error_m=float(err_hist_m[-1]),
        control_frequency_hz=float(freq_hz),
        synthesis_wall_ms=ctrl.synthesis_wall_ms,
    )
