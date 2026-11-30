"""Unit tests for the Sim-to-Real Hardening & Paper Evaluation package (paper_eval/)."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import paper_eval  # noqa: F401  (sets single-thread BLAS before NumPy!)
import numpy as np
from mgbc_lab.algo3_broyden_wasserstein_vis import BumpedCamConfig
from paper_eval.sim2real_gauntlet import HardwareGapProfile, Sim2RealPerturbedKitchenEnv
from paper_eval.sim2real_hardening import OnlineWFSysID, run_bumped_cam_sim2real
from vmfl_v2.kitchen_env import SE3KitchenConfig
from vmfl_v2.se3_skills import extract_depth_obstacles_v2


def test_realsense_rgbd_filter_cancels_drift_and_recovers_glass() -> None:
    """Verify filter_realsense_rgbd eliminates tabletop Z-drift blob collapse & heals 85% glass dropout."""
    gap = HardwareGapProfile()
    env_raw = Sim2RealPerturbedKitchenEnv(SE3KitchenConfig(), gap=gap, enable_rgb_glass_recovery=False, seed=77)
    ov_raw = env_raw.capture_rgbd("overhead_cam", width=240, height=180, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))
    obs_raw = extract_depth_obstacles_v2(ov_raw)

    env_hard = Sim2RealPerturbedKitchenEnv(SE3KitchenConfig(), gap=gap, enable_rgb_glass_recovery=True, seed=77)
    ov_hard = env_hard.capture_rgbd("overhead_cam", width=240, height=180, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))
    obs_hard = extract_depth_obstacles_v2(ov_hard)

    # Raw fails by merging entire tabletop into 1 giant blob; hardened cleanly segments >= 4 objects!
    assert len(obs_raw) <= 2
    assert len(obs_hard) >= 4
    # Transparent glass divider pixels should be >95% valid after chromatic + sparse-IR recovery
    m_div = ov_hard.geom_ids == env_hard.divider_geom_id
    assert int(np.sum(m_div)) > 100
    assert float(np.mean(ov_hard.valid_mask[m_div])) > 0.95
    # Tabletop median height drift (+8mm raw) should be cancelled to within ±3mm
    z_h = ov_hard.points_world[:, :, 2]
    tbl = ov_hard.valid_mask & (z_h > -0.03) & (z_h < 0.025)
    assert abs(float(np.median(z_h[tbl]))) < 0.003


def test_online_wf_sysid_recovers_unmodeled_stiction_and_gravity_bias() -> None:
    """Verify 7-DoF per-joint 3x3 RLS identifies unmodeled Coulomb + viscous friction & gravity bias."""
    rng = np.random.default_rng(11)
    true_b = np.array([1.5, -2.1, 0.8, -1.4, 0.3, -0.4, 0.2])
    true_c = np.array([1.2, 1.4, 1.0, 1.1, 0.35, 0.30, 0.25])
    true_d = np.array([0.45, 0.50, 0.35, 0.40, 0.12, 0.10, 0.08])

    sysid = OnlineWFSysID(n_joints=7)
    for k in range(450):
        t = k * 0.01
        qd = np.sin(2.5 * t + np.arange(7) * 0.6) * 0.65
        tau_raw = true_b - true_c * np.tanh(qd / 0.045) - true_d * qd + rng.normal(0.0, 0.03, size=7)
        sysid.update_free_air(qd, tau_raw)

    assert np.max(np.abs(sysid.theta[:, 0] - true_b)) < 0.12
    assert np.max(np.abs(sysid.theta[:, 1] - true_c)) < 0.12
    assert np.max(np.abs(sysid.theta[:, 2] - true_d)) < 0.10
    # Feedforward prediction matches true mismatch residual accurately
    qd_test = np.array([0.3, -0.4, 0.2, -0.25, 0.5, -0.3, 0.15])
    pred = sysid.predict_mismatch_torque(qd_test)
    gt = true_b - true_c * np.tanh(qd_test / 0.045) - true_d * qd_test
    assert float(np.max(np.abs(pred - gt))) < 0.12


def test_perturbed_env_separates_true_plant_from_nominal_cad() -> None:
    """Ensure true MuJoCo plant differs from nominal dynamics model used by controller/MIHC."""
    env = Sim2RealPerturbedKitchenEnv(SE3KitchenConfig(), gap=HardwareGapProfile(), seed=5)
    assert not np.allclose(env.model.body_mass, env.nom_model.body_mass)
    assert float(np.sum(env.model.dof_frictionloss)) > float(np.sum(env.nom_model.dof_frictionloss)) + 4.0


def test_mgbc_bumped_cam_survives_full_hardware_gap() -> None:
    """Verify MGBC +110 deg bumped camera survives ±8% CAD + 1.4Nm stiction + 8ms latency + RGB noise."""
    res = run_bumped_cam_sim2real(
        BumpedCamConfig(cam_bump_yaw_deg=110.0, cam_bump_pitch_deg=8.0, add_moving_shadow=True),
        gap=HardwareGapProfile(),
        hardened=True,
        seed=127,
    )
    assert res.success, f"Expected S4 hardened pass, got {res}"
    assert res.final_xy_err_cm < 1.8
    assert res.broyden_jacobian_err_deg < 5.0


def test_log_sinkhorn_2d_transport_overflow_free() -> None:
    """Verify log-domain Sinkhorn 2D transport is exact and finite even at large pixel separations."""
    from paper_eval.run_libero_physood import _log_sinkhorn_2d_transport

    src = np.array([[5.0, 5.0], [6.0, 5.0], [5.0, 6.0], [6.0, 6.0]], dtype=np.float64)
    dst = src + np.array([180.0, -95.0], dtype=np.float64)
    delta, w2 = _log_sinkhorn_2d_transport(src, dst, reg=20.0, n_iters=25)
    assert np.all(np.isfinite(delta)) and np.isfinite(w2)
    assert np.allclose(delta, np.array([180.0, -95.0]), atol=1e-2)
    assert abs(w2 - float(np.hypot(180.0, 95.0))) < 0.2
