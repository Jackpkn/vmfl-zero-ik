"""TDD verification suite for Measure-Valued Impulse-Harmonic Control (MIHC).

Verifies all three MIHC mathematical formulations plus the MuJoCo free-sliding-cube
3-regime stress test (free approach -> sudden impact -> sliding -> edge breakaway):
1. Weak-Form Measure-Valued Action-Momentum Fields (zero q_ddot, noise immunity,
   unifies Dirac impacts & continuous friction via orthogonal test functions).
2. Anisotropic Hodge-Harmonic Committor Fields (Maximum Principle, zero local
   minima in U-shaped obstacle traps where potential fields stall).
3. Spectral Fused Gromov-Wasserstein (FGW) Transport (zero-shot 3D affordance
   localization under SO(3) rotation, noise, and partial occlusion).
4. Full MuJoCo Rigid-Body Free Sliding Cube Stress Test (all 3 coupled together).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# MIHC Algorithm 1: Weak-Form Measure-Valued Action-Momentum Fields
# ---------------------------------------------------------------------------


def test_dual_test_functions_vanish_at_endpoints_and_are_orthogonal() -> None:
    from mihc_lab.algo1_weak_momentum import build_orthogonal_test_functions

    psi1, dpsi1, psi2, dpsi2 = build_orthogonal_test_functions(window_steps=41, dt=0.001)

    # Boundary vanishing: psi(t - Delta) = psi(t) = 0
    assert abs(psi1[0]) < 1e-12 and abs(psi1[-1]) < 1e-12
    assert abs(psi2[0]) < 1e-12 and abs(psi2[-1]) < 1e-12

    # Symmetry / antisymmetry
    np.testing.assert_allclose(psi1, psi1[::-1], atol=1e-12)
    np.testing.assert_allclose(psi2, -psi2[::-1], atol=1e-12)

    # Orthogonality: integral psi1 * psi2 ds = 0
    inner = float(np.trapz(psi1 * psi2, dx=0.001))
    assert abs(inner) < 1e-10, f"Test functions not orthogonal: inner={inner}"

    # Verify analytic derivatives match central difference on a fine grid (O(dt^2))
    p1_f, dp1_f, p2_f, dp2_f = build_orthogonal_test_functions(window_steps=401, dt=0.0001)
    np.testing.assert_allclose(dp1_f[2:-2], np.gradient(p1_f, 0.0001)[2:-2], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(dp2_f[2:-2], np.gradient(p2_f, 0.0001)[2:-2], rtol=1e-3, atol=1e-2)


def test_weak_form_momentum_identity_holds_on_7dof_panda_without_qddot() -> None:
    from mihc_lab.algo1_weak_momentum import verify_panda_7dof_weak_identity

    res = verify_panda_7dof_weak_identity(noise_std_q=1e-4, seed=7)
    # In free motion with noisy encoders (zero contact), weak-form residual is tiny
    # while naive finite-difference q_ddot explodes
    assert res["weak_free_residual_nm"] < 0.35
    assert res["fd_noise_ratio"] > 5.0, (
        f"Expected weak form to strongly beat finite-difference q_ddot: {res}"
    )
    # With known injected contact impulse + steady torque, weak form recovers both accurately
    assert res["recovered_steady_rel_err"] < 0.05
    assert res["recovered_impulse_rel_err"] < 0.08


def test_weak_form_recovers_dirac_impulse_and_sliding_friction_under_encoder_noise() -> None:
    from mihc_lab.algo1_weak_momentum import WeakMomentumEstimator

    dt = 0.001
    mass = 2.0
    true_friction = -6.0  # N opposing +x sliding
    true_impulse = -1.2   # N*s sudden impact impulse at t = 0.200 s
    rng = np.random.default_rng(42)

    est = WeakMomentumEstimator(dof=1, window_sec=0.030, dt=dt)

    # Simulate 1D mass: free -> sudden impact at k=200 -> constant sliding friction -> breakaway at k=350
    v = 0.8
    q = 0.0
    f_motor = 6.0
    impulse_spikes = []
    sliding_est = []

    for k in range(450):
        # True contact measure dmu
        if k == 200:
            # Instantaneous velocity jump dv = J / m (Dirac delta impact!)
            v += true_impulse / mass
        f_cont = true_friction if 200 < k < 350 else 0.0
        v_next = v + ((f_motor + f_cont) / mass) * dt
        q_next = q + 0.5 * (v + v_next) * dt

        # Realistic quantized/noisy velocity sensor (NO q_ddot computed!)
        v_noisy = v + rng.normal(0.0, 0.015)
        p_noisy = np.array([mass * v_noisy])
        out = est.update(p=p_noisy, rhs_known=np.array([f_motor]))

        if 200 <= k <= 235:
            impulse_spikes.append(float(abs(out.antisymmetric_metric[0])))
        if 250 <= k <= 320:
            sliding_est.append(float(out.sustained_force[0]))

        q, v = q_next, v_next

    # Impact triggers large antisymmetric spike; sliding force matches true friction within 10%
    assert max(impulse_spikes) > 0.4, f"Missed Dirac impact spike: {max(impulse_spikes)}"
    mean_slide = float(np.mean(sliding_est))
    assert abs(mean_slide - true_friction) / abs(true_friction) < 0.10, (
        f"Expected ~{true_friction} N, got {mean_slide:.2f} N"
    )


# ---------------------------------------------------------------------------
# MIHC Algorithm 2: Anisotropic Hodge-Harmonic Committor Fields
# ---------------------------------------------------------------------------


def test_harmonic_committor_obeys_maximum_principle_and_escapes_u_trap() -> None:
    from mihc_lab.algo2_harmonic_committor import run_u_trap_comparison

    res = run_u_trap_comparison()

    # Discrete Maximum Principle: zero interior local minima anywhere in free space
    assert res.interior_local_minima_count == 0
    assert res.max_pde_residual < 1e-5

    # Standard artificial potential field gets trapped inside the U-shaped cabinet wall
    assert not res.potential_field_reached_goal, "Test trap was too easy—PF did not stall!"

    # Harmonic committor streamline escapes the U-trap and reaches the goal cleanly
    assert res.harmonic_reached_goal, "Harmonic committor failed to reach goal!"
    assert res.harmonic_min_obstacle_clearance > 0.0


def test_anisotropic_mobility_tensor_bends_committor_streamlines() -> None:
    from mihc_lab.algo2_harmonic_committor import HarmonicCommittorField2D

    # Solve same domain with isotropic vs anisotropic mobility Sigma
    obs = np.zeros((25, 25), dtype=bool)
    obs[10:15, 11:14] = True
    goal = np.zeros((25, 25), dtype=bool)
    goal[20:22, 11:14] = True

    iso = HarmonicCommittorField2D(bounds=((0.0, 1.0), (0.0, 1.0)), shape=(25, 25))
    iso.solve(obstacle_mask=obs, goal_mask=goal, sigma_tensor=np.eye(2))

    aniso = HarmonicCommittorField2D(bounds=((0.0, 1.0), (0.0, 1.0)), shape=(25, 25))
    aniso.solve(obstacle_mask=obs, goal_mask=goal, sigma_tensor=np.diag([4.0, 0.5]))

    assert iso.count_interior_local_minima() == 0
    assert aniso.count_interior_local_minima() == 0
    # Anisotropic mobility genuinely changes the committor solution
    diff = float(np.max(np.abs(iso.u - aniso.u)))
    assert diff > 0.02, f"Anisotropy had negligible effect: max diff={diff}"


# ---------------------------------------------------------------------------
# MIHC Algorithm 3: Spectral Fused Gromov-Wasserstein (FGW) Optimal Transport
# ---------------------------------------------------------------------------


def test_fgw_localizes_affordance_under_rotation_noise_and_occlusion() -> None:
    from mihc_lab.algo3_spectral_fgw import run_fgw_affordance_benchmark

    res = run_fgw_affordance_benchmark(
        occlusion_fraction=0.20,
        noise_std=0.002,
        seed=11,
    )

    # Valid transport coupling marginals
    np.testing.assert_allclose(res.transport_plan.sum(axis=1), res.nu_scene, atol=1e-3)
    np.testing.assert_allclose(res.transport_plan.sum(axis=0), res.nu_template, atol=1e-3)

    # Affordance target localized accurately despite arbitrary 3D rotation + noise + occlusion
    assert res.affordance_centroid_error_m < 0.025, (
        f"FGW affordance error too high: {res.affordance_centroid_error_m*1000:.1f} mm"
    )
    assert res.fgw_wall_ms < 200.0


# ---------------------------------------------------------------------------
# Full MuJoCo Stress Test: Free Sliding Cube (Approach -> Impact -> Slide -> Breakaway)
# ---------------------------------------------------------------------------


def test_mujoco_free_sliding_cube_three_regimes_without_qddot_or_mode_switches() -> None:
    from mihc_lab.mujoco_sliding_cube_stress_test import run_mujoco_sliding_cube_stress_test

    # Realistic 50 um noisy optical encoder at 1 kHz (FD q_ddot blows up to ~124 N RMS!)
    res = run_mujoco_sliding_cube_stress_test(
        cube_mass=1.4,
        cube_friction=0.35,
        encoder_noise_std=5e-5,
        seed=42,
    )

    # Regime 0 (Perception + Global Path): FGW finds cube target & harmonic field clears wall
    assert res.fgw_localization_err_m < 0.025
    assert res.harmonic_cleared_obstacle

    # Regime 1 (Free Approach): near-zero estimated contact force prior to impact
    assert res.free_space_force_rms_n < 0.6, (
        f"Excessive false contact force in free space: {res.free_space_force_rms_n:.2f} N"
    )

    # Regime 2 (Sudden Impact): detected within < 5 ms of true MuJoCo contact onset!
    assert res.impact_detected, "Failed to detect cube impact!"
    assert 0.0 <= res.impact_detection_latency_ms <= 5.0, (
        f"Impact detection too slow: {res.impact_detection_latency_ms:.2f} ms"
    )

    # Regime 3 (Sliding Push -> Edge Breakaway): recovers Coulomb sliding force AND detects drop-off
    assert res.sliding_friction_rel_err < 0.15, (
        f"Sliding friction error too high: true={res.true_sliding_force_n:.2f} N, "
        f"est={res.estimated_sliding_force_n:.2f} N (rel={res.sliding_friction_rel_err:.2%})"
    )
    assert res.cube_fell_off_edge, "Cube did not reach breakaway over table edge!"
    assert res.breakaway_detected, "Failed to detect breakaway when cube slipped off edge!"
    assert res.post_breakaway_force_rms_n < 0.6
    # Weak-form dramatically outperforms finite-difference acceleration under encoder noise
    assert res.noise_rejection_gain > 5.0
