"""TDD verification suite for Variational Measure-Field Learning (VMFL).

Tests:
1. Differentiable Soft-Dirichlet Harmonic PDE + exact Implicit Adjoint gradients
   verified against central finite differences (< 1e-5 error) + Maximum Principle.
2. NeuralFieldPredictor: Cholesky SPD stiffness tensor K(x) and trainable
   density field rho(x) via Implicit Adjoint backprop.
3. Inverse-Measure Self-Supervised Extraction: strips human jitter/hesitation
   from messy demos using MIHC weak-form momentum integral.
4. Head-to-head MuJoCo Benchmark (VMFL vs Behavior Cloning / Action-Chunking):
   - Nominal in-distribution task (both succeed; VMFL is smoother than BC)
   - Unseen 5x heavier mass + high friction shift (VMFL succeeds, BC fails)
   - Unseen cluttered obstacles placed in training path (VMFL succeeds, BC collides/fails)
   - 3-stage compositional committor switching driven purely by live dmu_contact
   - CPU execution rate >= 500 Hz
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 1. Differentiable Harmonic PDE + Exact Implicit Adjoint Gradients
# ---------------------------------------------------------------------------


def test_differentiable_harmonic_pde_adjoint_matches_finite_differences() -> None:
    from vmfl_lab.differentiable_field_net import DifferentiableHarmonicPDE2D

    rng = np.random.default_rng(7)
    pde = DifferentiableHarmonicPDE2D(bounds=((-0.4, 0.8), (-0.35, 0.35)), shape=(13, 11))

    obs_density = rng.uniform(0.0, 0.4, size=pde.shape)
    obs_density[4:6, 4:7] = 2.0
    goal_density = np.zeros(pde.shape, dtype=np.float64)
    goal_density[10:12, 4:7] = 2.5

    u = pde.solve(obs_density=obs_density, goal_density=goal_density)

    # Exact discrete Maximum Principle: u strictly bounded in [0, 1]
    assert float(np.min(u)) >= -1e-9
    assert float(np.max(u)) <= 1.0 + 1e-9

    # Random scalar loss L(u) = 0.5 * ||u - target||^2
    u_target = rng.uniform(0.0, 1.0, size=pde.shape)
    g_u = u - u_target
    grad_obs, grad_goal = pde.adjoint_backward(
        u=u, obs_density=obs_density, goal_density=goal_density, grad_u=g_u
    )

    # Verify analytic Implicit Adjoint gradient against finite differences on random probes
    eps = 1e-6
    for idx in [(2, 3), (5, 5), (10, 5), (7, 8)]:
        obs_p = obs_density.copy()
        obs_p[idx] += eps
        obs_m = obs_density.copy()
        obs_m[idx] -= eps
        lp = 0.5 * float(np.sum((pde.solve(obs_density=obs_p, goal_density=goal_density) - u_target) ** 2))
        lm = 0.5 * float(np.sum((pde.solve(obs_density=obs_m, goal_density=goal_density) - u_target) ** 2))
        fd_obs = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grad_obs[idx], fd_obs, rtol=1e-4, atol=1e-6)

        goal_p = goal_density.copy()
        goal_p[idx] += eps
        goal_m = goal_density.copy()
        goal_m[idx] -= eps
        lp2 = 0.5 * float(np.sum((pde.solve(obs_density=obs_density, goal_density=goal_p) - u_target) ** 2))
        lm2 = 0.5 * float(np.sum((pde.solve(obs_density=obs_density, goal_density=goal_m) - u_target) ** 2))
        fd_goal = (lp2 - lm2) / (2.0 * eps)
        np.testing.assert_allclose(grad_goal[idx], fd_goal, rtol=1e-4, atol=1e-6)


def test_neural_field_predictor_outputs_spd_stiffness_and_trains_via_adjoint() -> None:
    from vmfl_lab.differentiable_field_net import (
        DifferentiableHarmonicPDE2D,
        NeuralFieldPredictor,
    )

    pde = DifferentiableHarmonicPDE2D(bounds=((-0.4, 0.8), (-0.35, 0.35)), shape=(15, 11))
    net = NeuralFieldPredictor(pde=pde, hidden_dim=32, seed=42)

    goal_xy = np.array([0.65, 0.0], dtype=np.float64)
    obstacles = [(-0.10, 0.0, 0.04, 0.12)]

    # Check Cholesky-parameterized stiffness tensor K(x) is strictly SPD everywhere
    for pt in [np.array([-0.25, 0.0]), np.array([-0.10, 0.16]), np.array([0.30, 0.0])]:
        K = net.predict_stiffness(pt=pt, goal_xy=goal_xy, obstacles=obstacles)
        assert K.shape == (2, 2)
        np.testing.assert_allclose(K, K.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(K)
        assert np.all(eigvals > 0.0), f"Stiffness tensor not SPD: {eigvals}"

    # Verify training via Implicit Adjoint strictly reduces Hamiltonian Action-Residual loss
    sample_pts = np.array([[-0.25, 0.02], [-0.10, 0.20], [0.15, 0.05], [0.40, 0.0]], dtype=np.float64)
    desired_dirs = np.array([[0.3, 0.95], [1.0, 0.0], [0.98, -0.20], [1.0, 0.0]], dtype=np.float64)
    desired_dirs /= np.linalg.norm(desired_dirs, axis=1, keepdims=True)

    loss_before = net.action_residual_step(
        goal_xy=goal_xy,
        obstacles=obstacles,
        sample_pts=sample_pts,
        desired_dirs=desired_dirs,
        lr=0.0,
    )
    loss_after = loss_before
    for _ in range(35):
        loss_after = net.action_residual_step(
            goal_xy=goal_xy,
            obstacles=obstacles,
            sample_pts=sample_pts,
            desired_dirs=desired_dirs,
            lr=1.5e-2,
        )
    assert loss_after < 0.35 * loss_before, (
        f"Adjoint training failed to reduce action-residual loss: {loss_before:.4f} -> {loss_after:.4f}"
    )


# ---------------------------------------------------------------------------
# 2. Inverse-Measure Self-Supervised Demo Denoising
# ---------------------------------------------------------------------------


def test_inverse_measure_extracts_clean_contact_events_and_strips_demo_jitter() -> None:
    from vmfl_lab.inverse_measure_trainer import (
        collect_noisy_human_demos,
        extract_inverse_measure_supervision,
    )

    demos = collect_noisy_human_demos(num_demos=4, seed=11)
    assert len(demos) == 4

    sup = extract_inverse_measure_supervision(demos)
    # Inverse-measure weak-form filter detects real physical contact onset on every demo
    assert len(sup.contact_positions) == 4
    # Extracted clean waypoints have much lower jitter/jerk than raw hesitant demos
    assert sup.clean_path_jerk_rms < 0.35 * sup.raw_demo_jerk_rms, (
        f"Inverse-measure did not strip demo jitter: raw={sup.raw_demo_jerk_rms:.2f}, clean={sup.clean_path_jerk_rms:.2f}"
    )


# ---------------------------------------------------------------------------
# 3. Head-to-Head MuJoCo Benchmark: VMFL vs Behavior Cloning / Action-Chunking
# ---------------------------------------------------------------------------


def test_vmfl_beats_behavior_cloning_on_mass_shift_unseen_obstacles_and_compositional_switching() -> None:
    from vmfl_lab.vmfl_benchmark_suite import run_vmfl_vs_bc_benchmark

    res = run_vmfl_vs_bc_benchmark(seed=42)

    # 1. In-distribution nominal task: fair baseline — BOTH succeed, VMFL is smoother!
    assert res.nominal_bc.reached_goal, "BC baseline failed nominal in-distribution task (unfair baseline!)"
    assert res.nominal_vmfl.reached_goal, "VMFL failed nominal in-distribution task!"
    assert res.nominal_vmfl.path_jerk_rms < res.nominal_bc.path_jerk_rms, (
        f"Expected VMFL smoother than jitter-copying BC: vmfl={res.nominal_vmfl.path_jerk_rms:.2f}, bc={res.nominal_bc.path_jerk_rms:.2f}"
    )

    # 2. Unseen 5x heavier mass + high friction shift (9x higher resistance force!):
    #    Standard position-chunk BC stalls/fails; VMFL adapts live via weak-form momentum!
    assert not res.heavy_shift_bc.reached_goal, "BC unexpectedly passed 5x heavy shift!"
    assert res.heavy_shift_vmfl.reached_goal, (
        f"VMFL failed 5x heavy shift: cube_x={res.heavy_shift_vmfl.final_cube_x:.3f}"
    )

    # 3. Unseen cluttered obstacles placed mid-path at test time:
    #    Standard BC blindly collides/stalls; VMFL reroutes via Harmonic PDE + soft lateral K(x)!
    assert not res.unseen_clutter_bc.reached_goal or res.unseen_clutter_bc.collided_with_obstacle, (
        "BC unexpectedly cleared unseen mid-path obstacle!"
    )
    assert res.unseen_clutter_vmfl.reached_goal and (not res.unseen_clutter_vmfl.collided_with_obstacle), (
        f"VMFL failed unseen clutter: reached={res.unseen_clutter_vmfl.reached_goal}, hit={res.unseen_clutter_vmfl.collided_with_obstacle}"
    )

    # 4. 3-Stage Compositional Committor Switching via live Radon contact measure dmu_contact:
    #    Stage 1 (Approach -> Impact) -> Stage 2 (Slide -> Breakaway) -> Stage 3 (Retract Home)
    assert res.compositional_vmfl.stage1_impact_triggered
    assert res.compositional_vmfl.stage2_breakaway_triggered
    assert res.compositional_vmfl.stage3_retracted_home
    assert res.compositional_vmfl.impact_latency_ms <= 5.0

    # 5. Compute & Latency: VMFL low-level execution runs >= 500 Hz on CPU
    assert res.vmfl_exec_hz >= 500.0
