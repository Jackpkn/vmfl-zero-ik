"""MIHC Algorithm 1: Weak-Form Measure-Valued Action-Momentum Fields.

Replaces pointwise acceleration differentiation (which explodes under encoder
noise and does not exist at velocity-jumping impacts) with weak-form integration
against compactly supported smooth test functions psi(s) vanishing at the edges
of a sliding window [t - Delta, t]:

    int_{t-Delta}^{t} ( p(s) * psi_dot(s) + [C^T(q,qdot)qdot - g(q) + tau_motor(s)] * psi(s) ) ds
        = - int_{t-Delta}^{t} psi(s) dmu_contact(s)

Two orthogonal test functions over the same window:
  - Symmetric psi1(u) = sin^2(pi u)              -> sustained contact force / sliding friction
  - Antisymmetric psi2(u) = sin(pi u) sin(2pi u) -> Dirac impacts & sudden breakaway transitions
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_PANDA_XML = (
    Path(__file__).resolve().parent.parent
    / "learning"
    / "assets"
    / "franka_emika_panda"
    / "panda.xml"
)
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
PANDA_HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64)


def build_orthogonal_test_functions(
    window_steps: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct endpoint-vanishing orthogonal test functions and exact derivatives.

    Returns:
        (psi1, dpsi1_ds, psi2, dpsi2_ds) on [0, Delta] with Delta = (window_steps - 1) * dt.
    """
    if window_steps < 5:
        raise ValueError("window_steps must be >= 5")
    delta = (window_steps - 1) * dt
    u = np.linspace(0.0, 1.0, window_steps, dtype=np.float64)

    # Symmetric positive bump: psi1(u) = sin^2(pi u)
    psi1 = np.sin(np.pi * u) ** 2
    dpsi1 = (np.pi / delta) * np.sin(2.0 * np.pi * u)

    # Antisymmetric orthogonal wave: psi2(u) = sin(pi u) * sin(2 pi u)
    # Satisfies psi2(0)=psi2(1)=0 AND dpsi2(0)=dpsi2(1)=0 (annihilates boundary encoder noise!)
    psi2 = np.sin(np.pi * u) * np.sin(2.0 * np.pi * u)
    dpsi2 = (np.pi / delta) * (
        np.cos(np.pi * u) * np.sin(2.0 * np.pi * u)
        + 2.0 * np.sin(np.pi * u) * np.cos(2.0 * np.pi * u)
    )
    # Enforce exact boundary zeros against float rounding at u = 1
    psi1[0] = psi1[-1] = 0.0
    psi2[0] = psi2[-1] = 0.0
    return psi1, dpsi1, psi2, dpsi2


@dataclass
class WeakContactEstimate:
    """Output of one weak-form sliding-window contact measure evaluation."""

    ready: bool
    pairing_sym: np.ndarray          # <psi1, dmu_contact>  (N*s)
    pairing_antisym: np.ndarray      # <psi2, dmu_contact>  (N*s)
    sustained_force: np.ndarray      # F_slide ≈ <psi1, dmu> / int(psi1)  (N or N*m)
    antisymmetric_metric: np.ndarray # Impulse / transition index (N*s scaled by peak |psi2|)


class WeakMomentumEstimator:
    """Sliding-window weak-form Radon contact-measure estimator (zero q_ddot)."""

    def __init__(self, *, dof: int, window_sec: float = 0.024, dt: float = 0.001) -> None:
        self.dof = dof
        self.dt = dt
        # Ensure odd step count so u = 0.5 falls cleanly on a sample
        n_steps = max(7, int(round(window_sec / dt)) + 1)
        if n_steps % 2 == 0:
            n_steps += 1
        self.window_steps = n_steps
        self.window_sec = (n_steps - 1) * dt

        self.psi1, self.dpsi1, self.psi2, self.dpsi2 = build_orthogonal_test_functions(
            n_steps, dt
        )
        # Trapezoidal quadrature weights on [0, Delta]
        trap_w = np.full(n_steps, dt, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5

        self._w_p1 = trap_w * self.dpsi1
        self._w_r1 = trap_w * self.psi1
        self._w_p2 = trap_w * self.dpsi2
        self._w_r2 = trap_w * self.psi2

        self.int_psi1 = float(np.sum(self._w_r1))
        self.peak_psi2 = float(np.max(np.abs(self.psi2)))

        self._p_buf = np.zeros((n_steps, dof), dtype=np.float64)
        self._r_buf = np.zeros((n_steps, dof), dtype=np.float64)
        self._count = 0

    def reset(self) -> None:
        self._p_buf.fill(0.0)
        self._r_buf.fill(0.0)
        self._count = 0

    def update(self, *, p: np.ndarray, rhs_known: np.ndarray) -> WeakContactEstimate:
        """Append (p(t), rhs_known(t)) and evaluate <psi1, dmu> and <psi2, dmu>.

        Args:
            p: Generalized momentum M(q) qdot at current time t.
            rhs_known: Known non-contact generalized force C^T(q,qdot)qdot - g(q) + tau_motor.
        """
        if self._count < self.window_steps:
            self._p_buf[self._count] = p
            self._r_buf[self._count] = rhs_known
            self._count += 1
        else:
            self._p_buf[:-1] = self._p_buf[1:]
            self._r_buf[:-1] = self._r_buf[1:]
            self._p_buf[-1] = p
            self._r_buf[-1] = rhs_known

        if self._count < self.window_steps:
            z = np.zeros(self.dof, dtype=np.float64)
            return WeakContactEstimate(
                ready=False,
                pairing_sym=z,
                pairing_antisym=z.copy(),
                sustained_force=z.copy(),
                antisymmetric_metric=z.copy(),
            )

        # Weak-form identity:
        # <psi, dmu_contact> = - int ( p * psi_dot + rhs_known * psi ) ds
        i1 = -(self._w_p1 @ self._p_buf + self._w_r1 @ self._r_buf)
        i2 = -(self._w_p2 @ self._p_buf + self._w_r2 @ self._r_buf)

        sustained = i1 / self.int_psi1
        antisym = i2 / self.peak_psi2

        return WeakContactEstimate(
            ready=True,
            pairing_sym=i1,
            pairing_antisym=i2,
            sustained_force=sustained,
            antisymmetric_metric=antisym,
        )

    def decompose_2x2(
        self,
        pairing_sym: np.ndarray,
        pairing_antisym: np.ndarray,
        *,
        impact_u: float = 0.78,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the 2x2 algebraic system for (sustained_force F0, impulse J).

        Models dmu = F0 ds + J delta(s - s_imp):
            [ int(psi1)   psi1(u) ] [ F0 ]   [ I1 ]
            [    0        psi2(u) ] [ J  ] = [ I2 ]
        """
        psi1_u = float(np.sin(np.pi * impact_u) ** 2)
        psi2_u = float(np.sin(np.pi * impact_u) * np.sin(2.0 * np.pi * impact_u))
        if abs(psi2_u) < 1e-6:
            psi2_u = -1e-6
        J_hat = pairing_antisym / psi2_u
        F0_hat = (pairing_sym - psi1_u * J_hat) / self.int_psi1
        return F0_hat, J_hat


def _panda_momentum_and_coriolis_rhs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scratch: mujoco.MjData,
    qpos_ids: np.ndarray,
    dof_ids: np.ndarray,
    q: np.ndarray,
    qdot: np.ndarray,
    tau_motor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (p = M qdot, rhs = C^T qdot - g + tau_motor, M, bias) using ONLY (q, qdot).

    Uses the exact rigid-body identity M_dot qdot - (C qdot + g) = C^T qdot - g,
    evaluating M_dot qdot via directional derivative of M(q) qdot along qdot (zero q_ddot!).
    """
    m_buf = np.zeros((model.nv, model.nv), dtype=np.float64)

    def _mass_matrix(q_vec: np.ndarray) -> np.ndarray:
        scratch.qpos[:] = 0.0
        scratch.qpos[qpos_ids] = q_vec
        scratch.qvel[:] = 0.0
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_crb(model, scratch)
        m_buf.fill(0.0)
        mujoco.mj_fullM(model, scratch, m_buf)
        M_sub = m_buf[np.ix_(dof_ids, dof_ids)]
        return 0.5 * (M_sub + M_sub.T)

    # Current M(q) and qfrc_bias = C(q,qdot)qdot + g(q)
    # Note: mj_comVel is REQUIRED before mj_rne so body velocities cvel are up to date!
    data.qpos[:] = 0.0
    data.qpos[qpos_ids] = q
    data.qvel[:] = 0.0
    data.qvel[dof_ids] = qdot
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_crb(model, data)
    mujoco.mj_rne(model, data, 0, data.qfrc_bias)
    m_buf.fill(0.0)
    mujoco.mj_fullM(model, data, m_buf)
    M = 0.5 * (m_buf[np.ix_(dof_ids, dof_ids)] + m_buf[np.ix_(dof_ids, dof_ids)].T)
    bias = data.qfrc_bias[dof_ids].copy()

    # Directional derivative M_dot qdot = d/deps [ M(q + eps qdot) qdot ]|_{eps=0}
    eps = 1e-5
    speed = float(np.linalg.norm(qdot))
    if speed > 1e-9:
        step_dir = qdot / speed
        M_plus = _mass_matrix(q + eps * step_dir)
        M_minus = _mass_matrix(q - eps * step_dir)
        mdot_qdot = ((M_plus - M_minus) @ qdot) * (speed / (2.0 * eps))
    else:
        mdot_qdot = np.zeros(7, dtype=np.float64)

    p = M @ qdot
    # Exact identity: C^T qdot - g + tau_motor = M_dot qdot - (C qdot + g) + tau_motor
    rhs = mdot_qdot - bias + tau_motor
    return p, rhs, M, bias


def verify_panda_7dof_weak_identity(
    *,
    noise_std_q: float = 1e-4,
    seed: int = 7,
) -> dict[str, float]:
    """Verify the nonlinear 7-DoF Franka Panda weak-form momentum identity in MuJoCo.

    Simulates the 7-DoF Panda with real Coriolis + gravity dynamics (`mj_step`),
    zero actuator damping/passive drag on the dynamics model, noisy encoders, and
    both (a) free nonlinear swing and (b) injected steady torque + Dirac impulse.
    """
    rng = np.random.default_rng(seed)
    # Use pure 7-DoF Panda model (no unactuated finger DoFs) with RK4 integrator
    panda_nohand = DEFAULT_PANDA_XML.with_name("panda_nohand.xml")
    model = mujoco.MjModel.from_xml_path(str(panda_nohand))
    # Remove passive joint damping so Euler-Lagrange equation is pure M qdd + C qd + g = tau
    dof_ids = np.array([model.joint(n).dofadr[0] for n in ARM_JOINTS], dtype=int)
    qpos_ids = np.array([model.joint(n).qposadr[0] for n in ARM_JOINTS], dtype=int)
    model.dof_damping[dof_ids] = 0.0
    model.actuator_gainprm[:] = 0.0
    model.actuator_biasprm[:] = 0.0
    dt = 0.001
    model.opt.timestep = dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4

    sim_data = mujoco.MjData(model)
    eval_data = mujoco.MjData(model)
    scratch_data = mujoco.MjData(model)

    sim_data.qpos[:] = 0.0
    sim_data.qpos[qpos_ids] = PANDA_HOME_Q
    sim_data.qvel[:] = 0.0
    mujoco.mj_forward(model, sim_data)

    estimator = WeakMomentumEstimator(dof=7, window_sec=0.040, dt=dt)

    n_steps = 450
    weak_free_norms: list[float] = []
    fd_free_norms: list[float] = []
    steady_samples: list[float] = []
    impulse_pairings: list[float] = []

    true_steady_tau_j1 = 4.0       # N*m injected on joint 1 for k in [180, 320)
    true_impulse_j1 = 0.30         # N*m*s Dirac impulse on joint 1 at k = 360

    prev_q_noisy = PANDA_HOME_Q.copy()
    prev_qdot_noisy = np.zeros(7, dtype=np.float64)

    for k in range(n_steps):
        t = k * dt
        q_true = sim_data.qpos[qpos_ids].copy()
        qdot_true = sim_data.qvel[dof_ids].copy()

        # Smooth motor torque keeping arm swinging vigorously (nonzero Coriolis + gravity)
        mujoco.mj_rne(model, sim_data, 0, sim_data.qfrc_bias)
        g_comp = sim_data.qfrc_bias[dof_ids].copy()
        tau_motor = g_comp + np.array(
            [
                6.0 * np.sin(8.0 * t),
                5.0 * np.cos(7.0 * t),
                3.0 * np.sin(9.0 * t),
                4.0 * np.cos(6.0 * t),
                1.5 * np.sin(10.0 * t),
                1.5 * np.cos(10.0 * t),
                0.8 * np.sin(11.0 * t),
            ],
            dtype=np.float64,
        )

        # Injected external contact measure on joint 1
        tau_contact = np.zeros(7, dtype=np.float64)
        if 180 <= k < 320:
            tau_contact[0] = true_steady_tau_j1
        if k == 360:
            # Apply Dirac impulse as a 1-step force J / dt
            tau_contact[0] = true_impulse_j1 / dt

        # Noisy encoder position + velocity (velocity has mild encoder diff noise)
        q_noisy = q_true + rng.normal(0.0, noise_std_q, size=7)
        qdot_noisy = qdot_true + rng.normal(0.0, noise_std_q * 12.0, size=7)
        qddot_fd = (qdot_noisy - prev_qdot_noisy) / dt
        prev_q_noisy = q_noisy
        prev_qdot_noisy = qdot_noisy

        p_est, rhs_est, M_est, bias_est = _panda_momentum_and_coriolis_rhs(
            model, eval_data, scratch_data, qpos_ids, dof_ids, q_noisy, qdot_noisy, tau_motor
        )
        out = estimator.update(p=p_est, rhs_known=rhs_est)

        # Compare against naive finite-difference pointwise residual: M qddot + C qdot + g - tau_motor
        fd_res = M_est @ qddot_fd + bias_est - tau_motor

        if out.ready and 55 <= k < 170:
            weak_free_norms.append(float(np.linalg.norm(out.sustained_force)))
            fd_free_norms.append(float(np.linalg.norm(fd_res)))
        if out.ready and 230 <= k < 310:
            steady_samples.append(float(out.sustained_force[0]))
        if out.ready and 360 <= k <= 400:
            # Peak of <psi1, J delta(s - s_imp)> occurs at center of window where psi1(0.5) = 1.0
            impulse_pairings.append(float(out.pairing_sym[0]))

        # Advance true MuJoCo 7-DoF dynamics
        sim_data.qfrc_applied[:] = 0.0
        sim_data.qfrc_applied[dof_ids] = tau_motor + tau_contact
        mujoco.mj_step(model, sim_data)

    weak_free = float(np.mean(weak_free_norms))
    fd_free = float(np.mean(fd_free_norms))
    recovered_steady = float(np.mean(steady_samples))
    recovered_impulse = float(np.max(impulse_pairings))

    return {
        "weak_free_residual_nm": weak_free,
        "fd_free_residual_nm": fd_free,
        "fd_noise_ratio": fd_free / max(weak_free, 1e-9),
        "recovered_steady_nm": recovered_steady,
        "recovered_steady_rel_err": abs(recovered_steady - true_steady_tau_j1) / true_steady_tau_j1,
        "recovered_impulse_nms": recovered_impulse,
        "recovered_impulse_rel_err": abs(recovered_impulse - true_impulse_j1) / true_impulse_j1,
    }
