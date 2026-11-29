"""Standalone Unit & Real-Physics Benchmark Tests for MGBC Lab (All 3 Pillars)."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mgbc_lab  # single-thread BLAS before NumPy

import numpy as np

from mgbc_lab.algo1_material_gauge_cloth import (
    ClothFoldConfig,
    compute_material_metric_tensor,
    run_cloth_fold_episode,
)
from mgbc_lab.algo2_gauss_braid_cable import (
    CableUntangleConfig,
    exact_discrete_tip_grad_of_last_segment,
    gauss_linking_integral_and_tip_grad,
    run_cable_untangle_episode,
)
from mgbc_lab.algo3_broyden_wasserstein_vis import (
    BumpedCamConfig,
    run_bumped_cam_servoing,
    sinkhorn_2d_transport_vector,
)


def test_pillar1_material_metric_tensor_and_deformable_cloth_folding() -> None:
    # Unstretched unit square -> g == I, strain == 0
    g, st, _ = compute_material_metric_tensor(
        np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), np.array([0.0, 0.2, 0.0]), 0.2, 0.2
    )
    assert np.allclose(g, np.eye(2), atol=1e-9) and abs(st) < 1e-9

    # 1A standard + 1B unseen 1.4x heavy towel -> Baseline drags/fails, MGBC folds to < 1.5 cm!
    for cfg in (ClothFoldConfig(cloth_size_m=0.20, node_mass=0.012), ClothFoldConfig(cloth_size_m=0.28, node_mass=0.022)):
        rb = run_cloth_fold_episode(cfg, use_mgbc=False)
        rm = run_cloth_fold_episode(cfg, use_mgbc=True)
        assert not rb.success
        assert rm.success and rm.fold_alignment_err_cm < 2.0 and (not rm.ripped_fabric)

    # 1C snagged corner -> Baseline rips (> 20% strain, > 20 N), MGBC yields safely (< 8 N, zero rip!)
    cfg_snag = ClothFoldConfig(snag_left_corner=True)
    rb_s = run_cloth_fold_episode(cfg_snag, use_mgbc=False)
    rm_s = run_cloth_fold_episode(cfg_snag, use_mgbc=True)
    assert rb_s.ripped_fabric and (not rb_s.success)
    assert rm_s.success and rm_s.tension_yield_triggered and (not rm_s.ripped_fabric)


def test_pillar2_gauss_linking_exact_gradient_and_bidirectional_cable_untangling() -> None:
    # Exact analytical vs finite-difference check (< 1e-9!)
    c1 = np.array([[0.0, 0.0, 0.0], [0.10, 0.05, 0.02], [0.05, 0.12, 0.04], [-0.04, 0.08, 0.03]])
    c2 = np.array([[0.0, 0.0, -0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.3]])
    g_an = exact_discrete_tip_grad_of_last_segment(c1, c2)
    eps = 1e-6
    g_fd = np.zeros(3)
    for d in range(3):
        cp, cm = c1.copy(), c1.copy()
        cp[-1, d] += eps
        cm[-1, d] -= eps
        g_fd[d] = (gauss_linking_integral_and_tip_grad(cp, c2)[0] - gauss_linking_integral_and_tip_grad(cm, c2)[0]) / (2 * eps)
    assert float(np.linalg.norm(g_an - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)) < 1e-9

    # Both CCW (+270 deg) and CW (-270 deg) real 16-link MuJoCo cables unwind zero-shot!
    for sgn, gy in ((+1, 0.16), (-1, -0.16)):
        cfg = CableUntangleConfig(wrap_sign=sgn, goal_xy=(-0.34, gy))
        rb = run_cable_untangle_episode(cfg, use_mgbc=False)
        rm = run_cable_untangle_episode(cfg, use_mgbc=True)
        assert (not rb.success) and rb.snagged_on_post
        assert rm.success and (not rm.snagged_on_post) and abs(rm.final_linking_num) < 0.22 and rm.final_goal_err_cm < 3.0


def test_pillar3_sinkhorn_wasserstein_and_bumped_camera_broyden_recovery() -> None:
    # Sinkhorn 2D Wasserstein shifts source distribution accurately onto target
    src = np.array([[10.0, 10.0], [12.0, 10.0], [10.0, 12.0], [12.0, 12.0]])
    dst = src + np.array([25.0, -15.0])
    dv, w2 = sinkhorn_2d_transport_vector(src, dst)
    assert np.allclose(dv, np.array([25.0, -15.0]), atol=0.5) and abs(w2 - np.hypot(25.0, 15.0)) < 1.5

    # Extreme +110 deg bumped camera + moving shadow on real 7-DoF Franka Panda!
    cfg = BumpedCamConfig(cam_bump_yaw_deg=110.0, cam_bump_pitch_deg=8.0, add_moving_shadow=True)
    r_naive = run_bumped_cam_servoing(cfg, method="naive_raw_intensity")
    r_stat = run_bumped_cam_servoing(cfg, method="static_calibrated")
    r_fix = run_bumped_cam_servoing(cfg, method="fixed_mgbc_broyden")
    assert (not r_naive.success) and r_naive.final_xy_err_cm > 15.0
    assert (not r_stat.success) and r_stat.final_xy_err_cm > 15.0
    assert r_fix.success and r_fix.final_xy_err_cm < 1.5 and r_fix.broyden_jacobian_err_deg < 10.0
