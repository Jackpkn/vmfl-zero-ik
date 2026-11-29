"""Coupled End-to-End RPFC Pipeline: Algorithms 1 + 2 + 3 Running Together.

Zero inverse kinematics. Zero teleoperated training datasets. Zero 7B VLA.

Flow:
  1. Algorithm 2 (Symplectic Contact Identification):
     Identifies unknown physical parameters theta_hat = (m, c_v, mu_c, k_s)
     of an unseen object in 3 short contact probes (milliseconds of compute).
  2. Algorithm 3 (Koopman-Spectral Operator + Analytical Riccati):
     Uses theta_hat to lift geometric invariants into a <50K-parameter RKHS
     operator and analytically solves the Algebraic Riccati Equation for the
     optimal Cartesian force law u^* = -G(theta_hat) psi(z).
  3. Algorithm 1 (Riemannian Geodesic Flow on 7-DoF Franka Panda):
     Executes the resulting object-manipulation trajectory on the 7-DoF arm via
     unique covariant gradient flow on the kinetic-energy manifold (Q, M(q)).
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from rpfc_lab.algo1_riemannian_geodesic import RiemannianGeodesicController
from rpfc_lab.algo2_symplectic_contact_id import (
    ContactIdentificationResult,
    ContactPhysicalParams,
    PortHamiltonianContactPlant,
    run_contact_identification_experiment,
)
from rpfc_lab.algo3_koopman_riccati import KoopmanRiccatiController
from rpfc_lab.panda_kinematics import PandaDynamics


@dataclass
class EndToEndRPFCResult:
    """Full metrics and traces from the coupled 3-algorithm RPFC pipeline."""

    contact_id: ContactIdentificationResult
    times: np.ndarray
    x_obj_hist: np.ndarray
    x_ee_hist: np.ndarray
    x_goal: np.ndarray
    q_hist: np.ndarray
    qdot_hist: np.ndarray
    qddot_hist: np.ndarray
    f_ctrl_hist: np.ndarray
    obj_err_hist_m: np.ndarray
    ee_tracking_err_mm: np.ndarray
    num_parameters: int
    memory_bytes_f32: int
    riccati_residual: float
    closed_loop_spectral_radius: float
    control_frequency_hz: float
    synthesis_wall_ms: float
    final_object_goal_error_m: float
    steady_ee_tracking_err_mm: float
    peak_joint_acc: float
    min_limit_margin: float
    min_manipulability: float


def run_rpfc_end_to_end(
    *,
    true_object: ContactPhysicalParams,
    goal_offset: np.ndarray | None = None,
    duration: float = 3.0,
    dt: float = 0.002,
    seed: int = 123,
) -> EndToEndRPFCResult:
    """Run all three RPFC algorithms end-to-end on the 7-DoF Franka Panda."""
    # Stage 1: Algorithm 2 — Symplectic Contact Identification (1-3 probes)
    contact_id = run_contact_identification_experiment(
        true_params=true_object,
        num_probes=3,
        probe_duration=0.25,
        dt=dt,
        noise_std=0.05,
        seed=seed,
    )
    theta_hat = contact_id.estimated_params

    # Setup 7-DoF Franka Panda manifold & object workspace
    dynamics = PandaDynamics()
    geodesic_ctrl = RiemannianGeodesicController(dynamics, kp_task=55.0)
    q = dynamics.q_neutral.copy()
    x_start = dynamics.fk_position(q)

    offset = (
        np.array([0.14, -0.16, 0.06], dtype=np.float64)
        if goal_offset is None
        else np.asarray(goal_offset, dtype=np.float64)
    )
    x_goal = x_start + offset

    # Stage 2: Algorithm 3 — Koopman Lifting + Analytical Riccati Synthesis using theta_hat
    koopman_dt = 0.01
    koopman_ctrl = KoopmanRiccatiController(num_rbf=39, dt=koopman_dt, seed=seed)
    koopman_ctrl.synthesize_from_params(
        theta_hat,
        x_goal=x_goal,
        x_eq=x_start,
        n_samples=800,
        seed=seed,
    )

    # Benchmark pure Koopman-Riccati inference speed
    n_bench = 5_000
    v_dummy = np.array([0.08, -0.05, 0.02], dtype=np.float64)
    t_b0 = time.perf_counter()
    for _ in range(n_bench):
        _ = koopman_ctrl.act(x_start, v_dummy, x_goal)
    control_frequency_hz = n_bench / max(time.perf_counter() - t_b0, 1e-9)

    # Stage 3: Coupled Closed-Loop Execution (Algo 3 force law -> True Plant -> Algo 1 Panda flow)
    true_plant = PortHamiltonianContactPlant(params=true_object, x_eq=x_start)
    steps = int(round(duration / dt))
    times = np.linspace(0.0, duration, steps, endpoint=False)

    x_obj_hist = np.zeros((steps, 3), dtype=np.float64)
    x_ee_hist = np.zeros((steps, 3), dtype=np.float64)
    q_hist = np.zeros((steps, 7), dtype=np.float64)
    qdot_hist = np.zeros((steps, 7), dtype=np.float64)
    qddot_hist = np.zeros((steps, 7), dtype=np.float64)
    f_ctrl_hist = np.zeros((steps, 3), dtype=np.float64)
    obj_err_hist_m = np.zeros(steps, dtype=np.float64)
    ee_tracking_err_mm = np.zeros(steps, dtype=np.float64)
    manip_hist = np.zeros(steps, dtype=np.float64)

    x_obj = x_start.copy()
    p_obj = np.zeros(3, dtype=np.float64)
    prev_qdot = np.zeros(7, dtype=np.float64)

    for k in range(steps):
        v_obj = true_plant.grad_p_H(p_obj)
        # Algorithm 3: closed-form Riccati optimal Cartesian force
        f_opt = np.clip(koopman_ctrl.act(x_obj, v_obj, x_goal), -60.0, 60.0)

        # Advance true unknown object physics symplectically
        x_obj, p_obj = true_plant.step_symplectic(x_obj, p_obj, f_opt, dt)
        v_obj_next = true_plant.grad_p_H(p_obj)

        # Algorithm 1: unique Riemannian geodesic flow on 7-DoF Panda (zero IK)
        q_dot, ee_err_m = geodesic_ctrl.step(q, x_obj, x_dot_target=v_obj_next)
        q = q + q_dot * dt

        x_ee, J_ee, _ = dynamics.state_kinematics_and_inertia(q)
        A = J_ee @ J_ee.T
        manip_hist[k] = float(np.sqrt(max(np.linalg.det(A), 0.0)))

        x_obj_hist[k] = x_obj
        x_ee_hist[k] = x_ee
        q_hist[k] = q
        qdot_hist[k] = q_dot
        qddot_hist[k] = (q_dot - prev_qdot) / dt
        f_ctrl_hist[k] = f_opt
        obj_err_hist_m[k] = float(np.linalg.norm(x_obj - x_goal))
        ee_tracking_err_mm[k] = ee_err_m * 1000.0
        prev_qdot = q_dot.copy()

    min_margin = min(
        float(np.min(q_hist - dynamics.q_min)),
        float(np.min(dynamics.q_max - q_hist)),
    )

    return EndToEndRPFCResult(
        contact_id=contact_id,
        times=times,
        x_obj_hist=x_obj_hist,
        x_ee_hist=x_ee_hist,
        x_goal=x_goal,
        q_hist=q_hist,
        qdot_hist=qdot_hist,
        qddot_hist=qddot_hist,
        f_ctrl_hist=f_ctrl_hist,
        obj_err_hist_m=obj_err_hist_m,
        ee_tracking_err_mm=ee_tracking_err_mm,
        num_parameters=koopman_ctrl.num_parameters,
        memory_bytes_f32=koopman_ctrl.memory_bytes_f32,
        riccati_residual=koopman_ctrl.riccati_residual,
        closed_loop_spectral_radius=koopman_ctrl.closed_loop_spectral_radius,
        control_frequency_hz=float(control_frequency_hz),
        synthesis_wall_ms=koopman_ctrl.synthesis_wall_ms,
        final_object_goal_error_m=float(obj_err_hist_m[-1]),
        steady_ee_tracking_err_mm=float(np.mean(ee_tracking_err_mm[200:])),
        peak_joint_acc=float(np.max(np.abs(qddot_hist[10:]))),
        min_limit_margin=min_margin,
        min_manipulability=float(np.min(manip_hist)),
    )
