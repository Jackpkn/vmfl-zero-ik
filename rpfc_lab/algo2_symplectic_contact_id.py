"""Algorithm 2: Symplectic Contact Identification (Port-Hamiltonian System).

Models robot-object physical interaction as a passive Port-Hamiltonian system:

    [ x_dot ]   [  0   I    ] [ grad_x H(x, p; theta) ]   [    0      ]
    [ p_dot ] = [ -I  -D(t) ] [ grad_p H(x, p; theta) ] + [ f_control ]

with unknown physical parameter vector theta = (m, c_v, mu_c, k_s) in R^4
(k < 10: object mass, viscous damping, Coulomb friction coefficient, and
contact compliance stiffness).

Because the dynamics are linear in phi = [m, c_v, mu_c*m*g, k_s]^T:

    f_measured = Y(x, x_dot, x_ddot) @ phi

online convex least-squares (both first-order projected gradient and
second-order Recursive Least-Squares) identifies all physical parameters in
1 to 3 short contact probes (milliseconds of compute) and immediately
generalizes zero-shot to unseen trajectories and orientations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

GRAVITY = 9.81


@dataclass
class ContactPhysicalParams:
    """Compact unknown physical parameters theta in R^4 (k < 10)."""

    mass: float              # kg
    viscous_damping: float   # N*s/m
    coulomb_friction: float  # dimensionless mu_c (tangential friction = mu_c * m * g)
    stiffness: float         # N/m (contact/environment elastic compliance)

    def to_linear_vector(self) -> np.ndarray:
        """Return parameter vector phi = [m, c_v, f_c, k_s] in which dynamics are linear."""
        f_coulomb = self.coulomb_friction * self.mass * GRAVITY
        return np.array(
            [self.mass, self.viscous_damping, f_coulomb, self.stiffness],
            dtype=np.float64,
        )

    def to_vector(self) -> np.ndarray:
        """Return physical parameter vector theta = [m, c_v, mu_c, k_s]."""
        return np.array(
            [self.mass, self.viscous_damping, self.coulomb_friction, self.stiffness],
            dtype=np.float64,
        )

    @classmethod
    def from_linear_vector(cls, phi: np.ndarray) -> ContactPhysicalParams:
        m = max(float(phi[0]), 1e-3)
        c_v = max(float(phi[1]), 0.0)
        f_c = max(float(phi[2]), 0.0)
        k_s = max(float(phi[3]), 0.0)
        mu_c = f_c / (m * GRAVITY)
        return cls(mass=m, viscous_damping=c_v, coulomb_friction=mu_c, stiffness=k_s)


def contact_regressor(
    x: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    x_eq: np.ndarray,
    v_smooth: float = 0.03,
) -> np.ndarray:
    """Build 3x4 Port-Hamiltonian regressor matrix Y(x, v, a).

    Satisfies: f_applied = Y(x, v, a) @ [m, c_v, mu_c * m * g, k_s]^T.
    """
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    col_mass = a + GRAVITY * e_z
    col_viscous = v
    col_coulomb = np.array(
        [np.tanh(v[0] / v_smooth), np.tanh(v[1] / v_smooth), 0.0],
        dtype=np.float64,
    )
    col_stiffness = x - x_eq
    return np.column_stack([col_mass, col_viscous, col_coulomb, col_stiffness])


class PortHamiltonianContactPlant:
    """Passive 3D Port-Hamiltonian contact plant with Störmer-Verlet symplectic integration."""

    def __init__(
        self,
        params: ContactPhysicalParams,
        *,
        x_eq: np.ndarray | None = None,
        v_smooth: float = 0.03,
    ) -> None:
        self.params = params
        self.x_eq = np.zeros(3, dtype=np.float64) if x_eq is None else np.asarray(x_eq, dtype=np.float64)
        self.v_smooth = v_smooth
        self._e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def hamiltonian(self, x: np.ndarray, p: np.ndarray) -> float:
        """Total mechanical energy H(x, p; theta) = T(p) + V_elastic(x) + V_gravity(x)."""
        m = self.params.mass
        k_s = self.params.stiffness
        dx = x - self.x_eq
        kinetic = 0.5 * float(np.dot(p, p)) / m
        elastic = 0.5 * k_s * float(np.dot(dx, dx))
        gravity = m * GRAVITY * float(dx[2])
        return kinetic + elastic + gravity

    def grad_x_H(self, x: np.ndarray) -> np.ndarray:
        """Potential force gradient grad_x H(x, p; theta)."""
        return self.params.stiffness * (x - self.x_eq) + self.params.mass * GRAVITY * self._e_z

    def grad_p_H(self, p: np.ndarray) -> np.ndarray:
        """Velocity grad_p H(x, p; theta) = p / m."""
        return p / self.params.mass

    def dissipation_force(self, v: np.ndarray) -> np.ndarray:
        """Passive dissipative force D(theta, v) v (viscous + smooth Coulomb friction)."""
        f_visc = self.params.viscous_damping * v
        f_coul = self.params.coulomb_friction * self.params.mass * GRAVITY * np.array(
            [np.tanh(v[0] / self.v_smooth), np.tanh(v[1] / self.v_smooth), 0.0],
            dtype=np.float64,
        )
        return f_visc + f_coul

    def dynamics(
        self, x: np.ndarray, p: np.ndarray, f_control: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Port-Hamiltonian equations of motion (x_dot, p_dot)."""
        v = self.grad_p_H(p)
        x_dot = v
        p_dot = -self.grad_x_H(x) - self.dissipation_force(v) + f_control
        return x_dot, p_dot

    def power_balance(
        self, x: np.ndarray, p: np.ndarray, f_control: np.ndarray
    ) -> tuple[float, float, float]:
        """Return (H_dot, supply_rate, dissipation) verifying H_dot = supply - dissipation."""
        v = self.grad_p_H(p)
        gx = self.grad_x_H(x)
        f_diss = self.dissipation_force(v)
        x_dot = v
        p_dot = -gx - f_diss + f_control
        h_dot = float(np.dot(gx, x_dot) + np.dot(v, p_dot))
        supply_rate = float(np.dot(v, f_control))
        dissipation = float(np.dot(v, f_diss))
        return h_dot, supply_rate, dissipation

    def step_symplectic(
        self, x: np.ndarray, p: np.ndarray, f_control: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance (x, p) via Störmer-Verlet (kick-drift-kick) symplectic splitting."""
        v0 = self.grad_p_H(p)
        p_half = p + 0.5 * dt * (-self.grad_x_H(x) - self.dissipation_force(v0) + f_control)
        v_half = self.grad_p_H(p_half)
        x_next = x + dt * v_half
        p_next = p_half + 0.5 * dt * (-self.grad_x_H(x_next) - self.dissipation_force(v_half) + f_control)
        return x_next, p_next


class OnlineSymplecticIdentifier:
    """Online convex least-squares identifier for Port-Hamiltonian contact parameters.

    Supports both:
      - method='rls': exact second-order Recursive Least-Squares (Newton step on
        the online convex quadratic loss, converging in 1-3 brief probes)
      - method='sgd': first-order online projected gradient step
        phi_{t+1} = Pi(phi_t - eta * Y^T (Y phi_t - f_measured))
    """

    def __init__(
        self,
        *,
        x_eq: np.ndarray | None = None,
        method: str = "rls",
        prior_phi: np.ndarray | None = None,
        init_cov: float = 1e4,
        forgetting: float = 0.999,
        step_size: float = 5e-4,
        v_smooth: float = 0.03,
    ) -> None:
        self.x_eq = np.zeros(3, dtype=np.float64) if x_eq is None else np.asarray(x_eq, dtype=np.float64)
        self.method = method
        self.v_smooth = v_smooth
        self.forgetting = forgetting
        self.step_size = step_size

        # Initial uninformed guess (completely different from true object)
        self.phi = (
            np.array([1.0, 1.0, 1.0, 20.0], dtype=np.float64)
            if prior_phi is None
            else np.asarray(prior_phi, dtype=np.float64).copy()
        )
        self.P = init_cov * np.eye(4, dtype=np.float64)
        self._G = (1.0 / init_cov) * np.eye(4, dtype=np.float64)
        self._b = self._G @ self.phi
        self._min_bounds = np.array([0.05, 0.0, 0.0, 0.0], dtype=np.float64)
        self._col_energy = np.ones(4, dtype=np.float64) * 1e-3
        self._Y_buf = np.zeros((3, 4), dtype=np.float64)
        self._YtY_buf = np.zeros((4, 4), dtype=np.float64)
        self._Ytf_buf = np.zeros(4, dtype=np.float64)

    def _fill_regressor(self, x: np.ndarray, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        Y = self._Y_buf
        Y[0, 0] = a[0]
        Y[1, 0] = a[1]
        Y[2, 0] = a[2] + GRAVITY
        Y[0, 1] = v[0]
        Y[1, 1] = v[1]
        Y[2, 1] = v[2]
        inv_vs = 1.0 / self.v_smooth
        Y[0, 2] = math.tanh(float(v[0]) * inv_vs)
        Y[1, 2] = math.tanh(float(v[1]) * inv_vs)
        Y[2, 2] = 0.0
        Y[0, 3] = x[0] - self.x_eq[0]
        Y[1, 3] = x[1] - self.x_eq[1]
        Y[2, 3] = x[2] - self.x_eq[2]
        return Y

    @staticmethod
    def _solve_spd_4x4(G: np.ndarray, b: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Exact 4x4 SPD Cholesky solve (L L^T x = b) with zero LAPACK dispatch overhead."""
        g00 = float(G[0, 0])
        l00 = math.sqrt(g00)
        inv00 = 1.0 / l00
        l10 = float(G[1, 0]) * inv00
        l20 = float(G[2, 0]) * inv00
        l30 = float(G[3, 0]) * inv00

        l11 = math.sqrt(max(float(G[1, 1]) - l10 * l10, 1e-18))
        inv11 = 1.0 / l11
        l21 = (float(G[2, 1]) - l20 * l10) * inv11
        l31 = (float(G[3, 1]) - l30 * l10) * inv11

        l22 = math.sqrt(max(float(G[2, 2]) - l20 * l20 - l21 * l21, 1e-18))
        inv22 = 1.0 / l22
        l32 = (float(G[3, 2]) - l30 * l20 - l31 * l21) * inv22

        l33 = math.sqrt(max(float(G[3, 3]) - l30 * l30 - l31 * l31 - l32 * l32, 1e-18))
        inv33 = 1.0 / l33

        # Forward substitution: L y = b
        y0 = float(b[0]) * inv00
        y1 = (float(b[1]) - l10 * y0) * inv11
        y2 = (float(b[2]) - l20 * y0 - l21 * y1) * inv22
        y3 = (float(b[3]) - l30 * y0 - l31 * y1 - l32 * y2) * inv33

        # Backward substitution: L^T x = y
        x3 = y3 * inv33
        x2 = (y2 - l32 * x3) * inv22
        x1 = (y1 - l21 * x2 - l31 * x3) * inv11
        x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) * inv00

        out[0] = x0 if x0 > 0.05 else 0.05
        out[1] = x1 if x1 > 0.0 else 0.0
        out[2] = x2 if x2 > 0.0 else 0.0
        out[3] = x3 if x3 > 0.0 else 0.0
        return out

    def update(
        self,
        x: np.ndarray,
        v: np.ndarray,
        a: np.ndarray,
        f_measured: np.ndarray,
    ) -> ContactPhysicalParams:
        """Ingest one contact sample (x, v, a, f_measured) and update theta_hat."""
        Y = self._fill_regressor(x, v, a)

        if self.method == "rls":
            # Information-form Recursive Least-Squares (exact online convex least-squares):
            # G_t = lambda G_{t-1} + Y_t^T Y_t,  b_t = lambda b_{t-1} + Y_t^T f_t
            np.matmul(Y.T, Y, out=self._YtY_buf)
            np.matmul(Y.T, f_measured, out=self._Ytf_buf)
            self._G *= self.forgetting
            self._G += self._YtY_buf
            self._b *= self.forgetting
            self._b += self._Ytf_buf
            self._solve_spd_4x4(self._G, self._b, self.phi)
        elif self.method == "sgd":
            # Unit-normalized online convex gradient step (true EMA column scaling):
            # phi_{t+1} = Pi(phi_t - eta * diag(E[Y^2])^{-1} Y^T (Y phi_t - f_measured))
            residual = f_measured - Y @ self.phi
            grad = Y.T @ (-residual)
            col_sq = np.sum(Y * Y, axis=0)
            self._col_energy = 0.95 * self._col_energy + 0.05 * col_sq
            self.phi = np.maximum(
                self.phi - self.step_size * (grad / (self._col_energy + 1e-4)),
                self._min_bounds,
            )
        else:
            raise ValueError(f"Unknown identification method: {self.method}")

        return self.estimated_params

    @property
    def estimated_params(self) -> ContactPhysicalParams:
        return ContactPhysicalParams.from_linear_vector(self.phi)


@dataclass
class ContactIdentificationResult:
    """Verification metrics and convergence histories from contact probing."""

    true_params: ContactPhysicalParams
    estimated_params: ContactPhysicalParams
    param_history: np.ndarray         # (T, 4) trajectory of [m, c_v, mu_c, k_s]
    times: np.ndarray                 # (T,)
    probe_end_errors: list[float]     # max relative param error after each probe
    max_rel_param_error: float
    rel_errors_by_param: dict[str, float]
    unseen_force_r2: float
    unseen_energy_rate_r2: float
    identification_wall_ms: float
    energy_conservation_drift: float


def _probe_force_profile(probe_idx: int, tau: float) -> np.ndarray:
    """Short, safe excitation force signals across 1-3 contact touches."""
    if probe_idx == 0:
        # Probe 1: tangential chirp push along X/Y + gentle vertical preload
        return np.array(
            [
                12.0 * np.sin(2.0 * np.pi * 2.5 * tau) + 5.0 * np.cos(2.0 * np.pi * 6.0 * tau),
                9.0 * np.cos(2.0 * np.pi * 3.0 * tau),
                18.0 + 4.0 * np.sin(2.0 * np.pi * 4.0 * tau),
            ],
            dtype=np.float64,
        )
    if probe_idx == 1:
        # Probe 2: orthogonal push-pull + vertical bounce to decouple mass, stiffness, gravity
        return np.array(
            [
                -10.0 * np.cos(2.0 * np.pi * 4.0 * tau),
                14.0 * np.sin(2.0 * np.pi * 2.0 * tau) - 4.0 * np.sin(2.0 * np.pi * 7.0 * tau),
                24.0 + 10.0 * np.cos(2.0 * np.pi * 3.5 * tau),
            ],
            dtype=np.float64,
        )
    # Probe 3: high-bandwidth micro-tap refining friction & compliance under noise
    return np.array(
        [
            8.0 * np.sin(2.0 * np.pi * 5.0 * tau) - 6.0 * np.cos(2.0 * np.pi * 1.5 * tau),
            -8.0 * np.sin(2.0 * np.pi * 4.5 * tau) + 5.0 * np.cos(2.0 * np.pi * 8.0 * tau),
            20.0 + 8.0 * np.sin(2.0 * np.pi * 5.5 * tau),
        ],
        dtype=np.float64,
    )


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def run_contact_identification_experiment(
    *,
    true_params: ContactPhysicalParams,
    num_probes: int = 3,
    probe_duration: float = 0.25,
    dt: float = 0.002,
    noise_std: float = 0.05,
    seed: int = 42,
) -> ContactIdentificationResult:
    """Identify an unseen object's Port-Hamiltonian parameters in 1-3 brief probes."""
    rng = np.random.default_rng(seed)
    x_eq = np.zeros(3, dtype=np.float64)
    plant = PortHamiltonianContactPlant(params=true_params, x_eq=x_eq)
    identifier = OnlineSymplecticIdentifier(x_eq=x_eq, method="rls")

    steps_per_probe = int(round(probe_duration / dt))
    total_steps = num_probes * steps_per_probe
    param_history = np.zeros((total_steps, 4), dtype=np.float64)
    times = np.zeros(total_steps, dtype=np.float64)
    probe_end_errors: list[float] = []

    true_vec = true_params.to_vector()

    x = np.zeros(3, dtype=np.float64)
    p = np.zeros(3, dtype=np.float64)

    id_elapsed_s = 0.0
    idx = 0
    for probe_idx in range(num_probes):
        for k in range(steps_per_probe):
            tau = k * dt
            f_ctrl = _probe_force_profile(probe_idx, tau)

            # Exact instantaneous state derivatives from Port-Hamiltonian dynamics
            v = plant.grad_p_H(p)
            _, p_dot = plant.dynamics(x, p, f_ctrl)
            a = p_dot / true_params.mass
            f_meas = f_ctrl + rng.normal(0.0, noise_std, size=3)

            t0 = time.perf_counter()
            est = identifier.update(x, v, a, f_meas)
            id_elapsed_s += time.perf_counter() - t0

            param_history[idx] = est.to_vector()
            times[idx] = idx * dt
            idx += 1

            x, p = plant.step_symplectic(x, p, f_ctrl, dt)

        rel_err = float(np.max(np.abs(identifier.estimated_params.to_vector() - true_vec) / np.maximum(true_vec, 1e-6)))
        probe_end_errors.append(rel_err)

    est_params = identifier.estimated_params
    est_vec = est_params.to_vector()
    rel_vec = np.abs(est_vec - true_vec) / np.maximum(true_vec, 1e-6)
    rel_errors_by_param = {
        "mass": float(rel_vec[0]),
        "viscous_damping": float(rel_vec[1]),
        "coulomb_friction": float(rel_vec[2]),
        "stiffness": float(rel_vec[3]),
    }

    # Zero-shot generalization test on a completely unseen rotated 3D spiral trajectory
    est_plant = PortHamiltonianContactPlant(params=est_params, x_eq=x_eq)
    rot_angle = 1.1  # rad (~63 deg rotated orientation never seen during probing)
    R_rot = np.array(
        [
            [np.cos(rot_angle), -np.sin(rot_angle), 0.0],
            [np.sin(rot_angle), np.cos(rot_angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    x_u = np.array([0.03, -0.02, 0.01], dtype=np.float64)
    p_u = np.zeros(3, dtype=np.float64)
    unseen_steps = 400
    f_true_list = np.zeros((unseen_steps, 3), dtype=np.float64)
    f_pred_list = np.zeros((unseen_steps, 3), dtype=np.float64)
    hdot_true = np.zeros(unseen_steps, dtype=np.float64)
    hdot_pred = np.zeros(unseen_steps, dtype=np.float64)

    for k in range(unseen_steps):
        t_u = k * dt
        f_base = np.array(
            [
                11.0 * np.sin(3.3 * t_u + 0.7),
                -7.5 * np.cos(5.1 * t_u),
                19.0 + 6.0 * np.sin(2.1 * t_u),
            ],
            dtype=np.float64,
        )
        f_u = R_rot @ f_base
        v_u = plant.grad_p_H(p_u)
        _, p_dot_u = plant.dynamics(x_u, p_u, f_u)
        a_u = p_dot_u / true_params.mass

        Y_u = contact_regressor(x_u, v_u, a_u, x_eq=x_eq)
        f_true_list[k] = f_u
        f_pred_list[k] = Y_u @ est_params.to_linear_vector()

        hdot_true[k], _, _ = plant.power_balance(x_u, p_u, f_u)
        p_est_u = est_params.mass * v_u
        hdot_pred[k], _, _ = est_plant.power_balance(x_u, p_est_u, f_u)

        x_u, p_u = plant.step_symplectic(x_u, p_u, f_u, dt)

    unseen_force_r2 = _r2_score(f_true_list, f_pred_list)
    unseen_energy_rate_r2 = _r2_score(hdot_true, hdot_pred)

    # Verify symplectic energy conservation on the conservative counterpart (D=0, f=0)
    cons_params = ContactPhysicalParams(
        mass=true_params.mass, viscous_damping=0.0, coulomb_friction=0.0, stiffness=true_params.stiffness
    )
    cons_plant = PortHamiltonianContactPlant(params=cons_params, x_eq=x_eq)
    xc = np.array([0.06, -0.04, 0.02], dtype=np.float64)
    pc = np.array([0.15, 0.1, -0.1], dtype=np.float64)
    e0 = cons_plant.hamiltonian(xc, pc)
    max_drift = 0.0
    for _ in range(1000):
        xc, pc = cons_plant.step_symplectic(xc, pc, np.zeros(3), dt=0.001)
        max_drift = max(max_drift, abs(cons_plant.hamiltonian(xc, pc) - e0) / max(abs(e0), 1e-9))

    return ContactIdentificationResult(
        true_params=true_params,
        estimated_params=est_params,
        param_history=param_history,
        times=times,
        probe_end_errors=probe_end_errors,
        max_rel_param_error=float(np.max(rel_vec)),
        rel_errors_by_param=rel_errors_by_param,
        unseen_force_r2=unseen_force_r2,
        unseen_energy_rate_r2=unseen_energy_rate_r2,
        identification_wall_ms=id_elapsed_s * 1000.0,
        energy_conservation_drift=float(max_drift),
    )
