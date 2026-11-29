"""TDD test suite for Riemannian Potential-Field Control (RPFC).

Tests all three standalone algorithms and their closed-loop coupling:
1. Riemannian Geodesic Flow on the 7-DoF Franka Panda manifold (zero IK)
2. Port-Hamiltonian Symplectic Contact Identification (online convex least-squares)
3. Koopman-Spectral Operator Compression + Analytical Riccati Control (<50K params, >=2kHz)
4. Coupled end-to-end RPFC pipeline
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Algorithm 1: Geodesic Flow on the Constraint Manifold (7-DoF Franka Panda)
# ---------------------------------------------------------------------------


def test_panda_dynamics_exposes_spd_inertia_and_jacobian() -> None:
    from rpfc_lab.panda_kinematics import PandaDynamics

    panda = PandaDynamics()
    q = panda.q_neutral.copy()

    x = panda.fk_position(q)
    J = panda.jacobian_position(q)
    M = panda.inertia_matrix(q)

    assert x.shape == (3,)
    assert J.shape == (3, 7)
    assert M.shape == (7, 7)
    # Kinetic-energy Riemannian metric M(q) must be symmetric positive-definite
    np.testing.assert_allclose(M, M.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(M)
    assert np.all(eigvals > 0.0), f"Inertia matrix not SPD: min eig={eigvals.min()}"

    # Finite-difference check that J(q) matches d(fk)/dq
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for i in range(7):
        qp = q.copy()
        qp[i] += eps
        qm = q.copy()
        qm[i] -= eps
        J_fd[:, i] = (panda.fk_position(qp) - panda.fk_position(qm)) / (2 * eps)
    np.testing.assert_allclose(J, J_fd, atol=1e-4)


def test_riemannian_nullspace_projection_is_orthogonal_to_task_jacobian() -> None:
    from rpfc_lab.algo1_riemannian_geodesic import RiemannianGeodesicController
    from rpfc_lab.panda_kinematics import PandaDynamics

    panda = PandaDynamics()
    ctrl = RiemannianGeodesicController(panda)
    q = panda.q_neutral.copy()

    J = panda.jacobian_position(q)
    M = panda.inertia_matrix(q)
    P_null = ctrl.compute_nullspace_projector(J, M)

    # P_null maps into ker(J), so J @ P_null ≈ 0 (up to tiny damping regularization)
    residual = np.linalg.norm(J @ P_null, ord=np.inf)
    assert residual < 1e-3, f"Nullspace projector leaked into task space: {residual}"


def test_riemannian_geodesic_tracks_lissajous_smoothly_without_ik_jumps() -> None:
    from rpfc_lab.algo1_riemannian_geodesic import run_lissajous_verification

    result = run_lissajous_verification(duration=10.0, dt=0.002, use_feedforward=False)
    result_ff = run_lissajous_verification(duration=10.0, dt=0.002, use_feedforward=True)

    # Pure gradient flow: steady-state lag error within expected ~5-20 mm band, zero jumps
    assert result.steady_mean_err_mm < 20.0
    assert result.steady_max_err_mm < 35.0
    assert result.peak_joint_acc < 40.0, f"Detected IK-like jump: {result.peak_joint_acc:.2f} rad/s^2"
    assert result.min_limit_margin > 0.0, "Joint limits violated!"
    assert result.min_manipulability > 1e-3, "Robot hit singularity!"

    # Feedforward velocity drops tracking error below 2 mm while staying smooth
    assert result_ff.steady_mean_err_mm < 2.0
    assert result_ff.peak_joint_acc < 40.0


def test_riemannian_flow_is_unique_and_deterministic() -> None:
    from rpfc_lab.algo1_riemannian_geodesic import RiemannianGeodesicController
    from rpfc_lab.panda_kinematics import PandaDynamics

    panda = PandaDynamics()
    ctrl = RiemannianGeodesicController(panda)
    q = panda.q_neutral.copy()
    x0 = panda.fk_position(q)
    x_target = x0 + np.array([0.1, -0.1, 0.05])

    qdot1, err1 = ctrl.step(q, x_target)
    qdot2, err2 = ctrl.step(q, x_target)
    np.testing.assert_array_equal(qdot1, qdot2)
    assert err1 == err2


def test_barrier_potential_actively_repels_joint_limits_and_singularities() -> None:
    from rpfc_lab.algo1_riemannian_geodesic import RiemannianGeodesicController
    from rpfc_lab.panda_kinematics import PandaDynamics

    panda = PandaDynamics()
    ctrl = RiemannianGeodesicController(panda)

    # 1. Push joint 1 close to its upper limit: -grad_B[0] must push strictly inward (< 0)
    q_near_max = panda.q_neutral.copy()
    q_near_max[0] = panda.q_max[0] - 0.05
    J_max = panda.jacobian_position(q_near_max)
    grad_B_lim = ctrl.compute_barrier_gradient(q_near_max, J_max)
    assert grad_B_lim[0] > 1.0, f"Expected strong positive barrier gradient near q_max, got {grad_B_lim[0]}"

    # 2. Isolate singularity barrier near elbow extension (det(J J^T) small):
    #    stepping along -grad_B_sing must strictly increase manipulability
    ctrl_sing_only = RiemannianGeodesicController(panda, k_barrier=0.0, manip_threshold=0.15)
    q_near_sing = np.array([0.0, 0.0, 0.0, -0.20, 0.0, 0.25, 0.0], dtype=np.float64)
    J_sing = panda.jacobian_position(q_near_sing)
    m0 = ctrl_sing_only._log_manipulability(J_sing)
    grad_B_sing = ctrl_sing_only.compute_barrier_gradient(q_near_sing, J_sing)
    assert np.linalg.norm(grad_B_sing) > 1e-4, "Singularity barrier did not activate!"
    q_nudged = q_near_sing - 1e-2 * grad_B_sing
    m1 = ctrl_sing_only._log_manipulability(panda.jacobian_position(q_nudged))
    assert m1 > m0, f"Barrier failed to increase manipulability near singularity: {m0:.4f} -> {m1:.4f}"


# ---------------------------------------------------------------------------
# Algorithm 2: Symplectic Contact Identification (Port-Hamiltonian System)
# ---------------------------------------------------------------------------


def test_port_hamiltonian_symplectic_conserves_energy_when_undamped() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import (
        ContactPhysicalParams,
        PortHamiltonianContactPlant,
    )

    # Conservative system: D=0 (viscous=0, coulomb=0), no external control force
    params = ContactPhysicalParams(mass=1.8, viscous_damping=0.0, coulomb_friction=0.0, stiffness=120.0)
    plant = PortHamiltonianContactPlant(params=params, x_eq=np.zeros(3))
    x0 = np.array([0.08, -0.05, 0.03])
    p0 = np.array([0.2, 0.1, -0.15])

    dt = 0.001
    energies = []
    x, p = x0.copy(), p0.copy()
    for _ in range(2000):
        energies.append(plant.hamiltonian(x, p))
        x, p = plant.step_symplectic(x, p, f_control=np.zeros(3), dt=dt)

    e0 = energies[0]
    rel_drift = np.max(np.abs(np.array(energies) - e0)) / max(abs(e0), 1e-9)
    assert rel_drift < 1e-3, f"Symplectic energy drift too large: {rel_drift:.6f}"


def test_port_hamiltonian_passivity_and_power_balance() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import (
        ContactPhysicalParams,
        PortHamiltonianContactPlant,
    )

    params = ContactPhysicalParams(mass=1.5, viscous_damping=4.0, coulomb_friction=0.25, stiffness=80.0)
    plant = PortHamiltonianContactPlant(params=params, x_eq=np.zeros(3))
    x = np.array([0.04, 0.02, 0.0])
    p = np.array([0.5, -0.3, 0.1])
    f_ctrl = np.array([2.0, -1.0, 0.5])

    h_dot, supply_rate, dissipation = plant.power_balance(x, p, f_ctrl)
    assert dissipation >= 0.0
    np.testing.assert_allclose(h_dot, supply_rate - dissipation, atol=1e-10)


def test_symplectic_contact_id_identifies_unknown_object_in_1_to_3_probes() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import (
        ContactPhysicalParams,
        run_contact_identification_experiment,
    )

    # Test two completely different unseen physical objects
    heavy_stiff = ContactPhysicalParams(mass=2.4, viscous_damping=6.5, coulomb_friction=0.35, stiffness=150.0)
    light_soft = ContactPhysicalParams(mass=0.6, viscous_damping=1.8, coulomb_friction=0.15, stiffness=45.0)

    for true_params in (heavy_stiff, light_soft):
        res = run_contact_identification_experiment(
            true_params=true_params,
            num_probes=3,
            noise_std=0.05,
            seed=42,
        )
        # Every parameter identified within 5% relative error in <= 3 probes
        assert res.max_rel_param_error < 0.05, (
            f"Identification error too high: {res.max_rel_param_error:.3f}, "
            f"true={true_params.to_vector()}, est={res.estimated_params.to_vector()}"
        )
        # Zero-shot generalization to a brand-new unseen trajectory & orientation
        assert res.unseen_force_r2 > 0.99, f"Poor unseen-trajectory generalization R^2={res.unseen_force_r2:.4f}"
        # 375 online RLS updates well under 120 ms (< 0.32 ms/step -> > 3 kHz, with OS jitter margin)
        assert res.identification_wall_ms < 120.0, f"ID took too long: {res.identification_wall_ms:.2f} ms"


def test_symplectic_sgd_identifier_reduces_parameter_error() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import (
        ContactPhysicalParams,
        OnlineSymplecticIdentifier,
        PortHamiltonianContactPlant,
    )

    true_p = ContactPhysicalParams(mass=1.6, viscous_damping=3.5, coulomb_friction=0.22, stiffness=60.0)
    plant = PortHamiltonianContactPlant(params=true_p, x_eq=np.zeros(3))
    ident = OnlineSymplecticIdentifier(x_eq=np.zeros(3), method="sgd", step_size=0.04)

    phi_true = true_p.to_linear_vector()
    initial_err = float(np.linalg.norm(ident.phi - phi_true))

    x = np.zeros(3)
    p = np.zeros(3)
    dt = 0.002
    for k in range(300):
        t = k * dt
        f_ctrl = np.array([10.0 * np.sin(15.0 * t), 8.0 * np.cos(19.0 * t), 16.0 + 5.0 * np.sin(11.0 * t)])
        v = plant.grad_p_H(p)
        _, p_dot = plant.dynamics(x, p, f_ctrl)
        a = p_dot / true_p.mass
        ident.update(x, v, a, f_ctrl)
        x, p = plant.step_symplectic(x, p, f_ctrl, dt)

    final_err = float(np.linalg.norm(ident.phi - phi_true))
    assert final_err < 0.25 * initial_err, f"SGD did not converge: {initial_err:.2f} -> {final_err:.2f}"


# ---------------------------------------------------------------------------
# Algorithm 3: Spectral Operator Compression (Koopman + Analytical Riccati)
# ---------------------------------------------------------------------------


def test_koopman_riccati_size_stability_and_2khz_speed() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import ContactPhysicalParams
    from rpfc_lab.algo3_koopman_riccati import run_koopman_riccati_benchmark

    params = ContactPhysicalParams(mass=1.8, viscous_damping=5.0, coulomb_friction=0.25, stiffness=90.0)
    res = run_koopman_riccati_benchmark(params=params, dt=0.01, seed=7)

    # Strictly < 50,000 parameters and < 200 KB in float32
    assert res.num_parameters < 50_000, f"Too many parameters: {res.num_parameters}"
    assert res.memory_bytes_f32 < 200_000, f"Model exceeds 200 KB: {res.memory_bytes_f32} bytes"

    # Algebraic Riccati equation solved to high precision & closed loop strictly stable
    assert res.riccati_residual < 1e-8, f"Riccati residual too large: {res.riccati_residual}"
    assert res.closed_loop_spectral_radius < 1.0, f"Unstable closed loop: rho={res.closed_loop_spectral_radius}"

    # Nonlinear lifted dynamics accurately approximated & goal reached
    assert res.one_step_prediction_r2 > 0.99
    assert res.final_goal_error_m < 0.01

    # Runs at >= 2,000 Hz on CPU
    assert res.control_frequency_hz >= 2_000.0, f"Too slow: {res.control_frequency_hz:.1f} Hz"


# ---------------------------------------------------------------------------
# Integrated End-to-End RPFC Pipeline (Algorithms 1 + 2 + 3 Coupled)
# ---------------------------------------------------------------------------


def test_end_to_end_rpfc_pipeline_identifies_synthesizes_and_executes_without_ik() -> None:
    from rpfc_lab.algo2_symplectic_contact_id import ContactPhysicalParams
    from rpfc_lab.pipeline_end_to_end import run_rpfc_end_to_end

    unseen_object = ContactPhysicalParams(mass=2.1, viscous_damping=4.8, coulomb_friction=0.30, stiffness=110.0)
    res = run_rpfc_end_to_end(true_object=unseen_object, seed=123)

    assert res.contact_id.max_rel_param_error < 0.05
    assert res.riccati_residual < 1e-8
    assert res.num_parameters < 50_000
    assert res.memory_bytes_f32 < 200_000
    assert res.final_object_goal_error_m < 0.015
    assert res.peak_joint_acc < 40.0
    assert res.min_limit_margin > 0.0
    assert res.control_frequency_hz >= 2_000.0
