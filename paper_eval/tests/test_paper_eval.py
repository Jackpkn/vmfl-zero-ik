"""Unit tests for the clean, zero-hardcode modules in paper_eval/."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import paper_eval  # noqa: F401
import numpy as np
from paper_eval.sim2real_hardening import OnlineWFSysID, filter_realsense_depth
from vmfl_v2.kitchen_env import RGBDFrameV2


def test_filter_realsense_depth_removes_drift_and_noise_without_color_hacks() -> None:
    """Verify pure depth median + table-plane Z zeroing cancels +8mm drift and random NaN holes."""
    rng = np.random.default_rng(7)
    h, w = 48, 48
    pts = np.zeros((h, w, 3), dtype=np.float64)
    pts[:, :, 0] = np.linspace(0.25, 0.70, w)[None, :]
    pts[:, :, 1] = np.linspace(-0.25, 0.25, h)[:, None]
    pts[:, :, 2] = 0.008 + rng.normal(0.0, 0.005, size=(h, w))  # +8mm vertical drift + 5mm jitter
    val = rng.random((h, w)) > 0.08
    dep = np.full((h, w), 0.90, dtype=np.float64)
    fr = RGBDFrameV2(
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        depth=dep,
        points_world=pts,
        valid_mask=val,
        geom_ids=np.zeros((h, w), dtype=np.int32),
        cam_pos=np.array([0.45, 0.0, 0.95]),
        cam_mat=np.eye(3),
        fovy_deg=50.0,
        camera_name="overhead_cam",
    )
    out = filter_realsense_depth(fr)
    assert float(np.mean(out.valid_mask)) > 0.98
    assert abs(float(np.median(out.points_world[out.valid_mask, 2]))) < 0.002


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


def test_libero_physood_latency_fifo_and_regimes() -> None:
    """Verify LiberoPhysOODController applies exact 3-step (150ms) FIFO action delay cleanly."""
    from paper_eval.run_libero_physood import REGIMES, LiberoPhysOODController

    assert tuple(REGIMES) == ("R0_Nominal", "R1_CamBump", "R2_MassStiction", "R3_LatencyCAD", "R4_MidShift")
    ood = LiberoPhysOODController(regime="R3_LatencyCAD", seed=42)
    init_a = np.zeros(7, dtype=np.float64)
    a1 = np.ones(7, dtype=np.float64)
    a2 = np.full(7, 2.0, dtype=np.float64)
    assert np.allclose(ood.filter_action(a1, init_action=init_a), init_a)
    assert np.allclose(ood.filter_action(a2, init_action=init_a), init_a)
    assert np.allclose(ood.filter_action(a2, init_action=init_a), init_a)
    assert np.allclose(ood.filter_action(a2, init_action=init_a), a1)
