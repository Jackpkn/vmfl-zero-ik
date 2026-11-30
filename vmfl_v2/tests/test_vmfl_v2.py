"""Clean Unit & Physics Verification Suite for VMFL v2 Core (PDE, 3D ConvNet, HAL Bridge)."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # single-thread BLAS before NumPy

import numpy as np

from vmfl_v2.kitchen_env import SE3KitchenEnv
from vmfl_v2.ros2_bridge.hal import (
    MuJoCoKitchenHAL,
    RobotTorqueCommand,
    TCPBridgeHAL,
    TCPBridgeServer,
    deproject_realsense_depth,
)
from vmfl_v2.se3_field_net import (
    OnlineBroydenVisualPullback,
    SE3HarmonicPDE3D,
    SE3VoxelFieldNet3D,
)


_KAGGLE_WEIGHTS = Path(__file__).resolve().parent.parent / "kaggle_outputs" / "se3_voxel_weights_v2.npz"


def test_se3_harmonic_pde_adjoint_and_kaggle_3d_voxel_convnet() -> None:
    pde = SE3HarmonicPDE3D()
    rng = np.random.default_rng(7)
    rho = rng.uniform(0.0, 20.0, size=(pde.nx, pde.ny, pde.nz))
    goal = np.array([0.52, 0.14, 0.18], dtype=np.float64)
    u, A = pde.solve(rho, goal)
    w = rng.normal(size=u.shape)
    adj = pde.adjoint_grad_rho(u, A, w, goal)

    eps = 1e-3
    strong_flat = [int(i) for i in np.argsort(-u.reshape(-1)) if abs(adj.reshape(-1)[i]) > 1e-5][:4]
    for flat_i in strong_flat:
        idx = np.unravel_index(flat_i, u.shape)
        rp, rm = rho.copy(), rho.copy()
        rp[idx] += eps
        rm[idx] -= eps
        up, _ = pde.solve(rp, goal)
        um, _ = pde.solve(rm, goal)
        fd = float(np.sum(w * (up - um)) / (2.0 * eps))
        rel = abs(fd - adj[idx]) / max(abs(fd), 1e-12)
        assert rel < 1e-6, f"Adjoint mismatch at {idx}: rel={rel:.2e}"

    net = SE3VoxelFieldNet3D(pde, weights_npz=_KAGGLE_WEIGHTS if _KAGGLE_WEIGHTS.is_file() else None)
    obs = [(0.51, -0.03, 0.055, 0.08, 0.04, 0.08, "fragile")]
    rho_p, K_grid, gam_grid, u_grid = net.predict_fields(goal, obs, is_heavy=True)
    assert rho_p.shape == (pde.nx, pde.ny, pde.nz)
    assert np.all(rho_p >= 0.0) and np.all(np.isfinite(u_grid))
    K_frag = net.stiffness_at(np.array([0.51, -0.01, 0.07]), K_grid, obs)
    K_open = net.stiffness_at(np.array([0.34, -0.22, 0.28]), K_grid, obs)
    assert float(np.min(np.linalg.eigvalsh(K_frag))) > 20.0
    assert float(np.trace(K_frag)) < float(np.trace(K_open))
    assert float(np.min(gam_grid)) >= 25.0


def test_standalone_realsense_deprojection_and_tcp_hal_bridge() -> None:
    h, w = 40, 50
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    depth_mm = np.full((h, w), 1000, dtype=np.uint16)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, 3] = np.array([0.5, 0.0, 1.2])
    T_wc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    fr = deproject_realsense_depth(rgb, depth_mm, fx=200.0, fy=200.0, cx=25.0, cy=20.0, T_world_cam=T_wc)
    assert fr.valid_mask.all()
    assert np.allclose(fr.points_world[20, 25], np.array([0.5, 0.0, 0.2]), atol=1e-6)

    import socket
    import threading

    env = SE3KitchenEnv()
    local_hal = MuJoCoKitchenHAL(env)
    srv: TCPBridgeServer | None = None
    client: TCPBridgeHAL | None = None
    srv_thread: threading.Thread | None = None
    try:
        try:
            srv = TCPBridgeServer(local_hal, host="127.0.0.1", port=0)
            client = TCPBridgeHAL(host=srv.host, port=srv.port)
        except PermissionError:
            if srv is not None:
                srv.close()
                srv = None
            s_srv, s_cli = socket.socketpair()
            dummy_srv = object.__new__(TCPBridgeServer)
            dummy_srv.hal = local_hal
            dummy_srv._stop = threading.Event()
            srv_thread = threading.Thread(target=TCPBridgeServer._handle_client, args=(dummy_srv, s_srv), daemon=True)
            srv_thread.start()
            client = TCPBridgeHAL(sock=s_cli)

        st = client.get_state()
        assert st.q.shape == (7,) and np.allclose(st.q, env.q, atol=1e-6)
        info = client.send_command(RobotTorqueCommand(tau_arm=np.zeros(7), gripper_half_m=0.04))
        assert "arm_hit_divider" in info
        rgbd_tcp = client.capture_rgbd("wrist_cam", width=64, height=48)
        assert rgbd_tcp.rgb.shape == (48, 64, 3) and rgbd_tcp.valid_mask.mean() > 0.95
    finally:
        if client is not None:
            client.close()
        if srv is not None:
            srv.close()
        if srv_thread is not None:
            srv_thread.join(timeout=1.0)


def test_online_broyden_visual_pullback_and_smith_predictor() -> None:
    """Verify zero-calibration Broyden pullback converges under +110 deg camera rotation + visual lag."""
    # True unknown rotated + scaled camera Jacobian (+110 deg yaw knock, 320 px/m scale)
    th = np.deg2rad(110.0)
    J_true = 320.0 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)

    pb = OnlineBroydenVisualPullback(action_dim=2, reg=15.0, broyden_beta=0.35)
    # 1. Self-identify J_hat from 2 small orthogonal proprioceptive probes (zero camera matrix!)
    dp1 = np.array([0.02, 0.0])
    dp2 = np.array([0.0, 0.02])
    pb.fit_from_probes([dp1, dp2], [J_true @ dp1, J_true @ dp2])
    assert np.allclose(pb.J_hat, J_true, atol=1e-2)

    # 2. Simulate mild camera drift (+12 deg) mid-motion -> rank-1 Broyden adapts online and converges!
    th2 = np.deg2rad(122.0)
    J_drifted = 320.0 * np.array([[np.cos(th2), -np.sin(th2)], [np.sin(th2), np.cos(th2)]], dtype=np.float64)
    p = np.array([0.0, 0.0], dtype=np.float64)
    p_goal = np.array([0.15, -0.10], dtype=np.float64)
    u_goal = J_drifted @ p_goal
    dt = 0.05
    for _ in range(80):
        u_cur = J_drifted @ p
        v = pb.compute_velocity(u_goal - u_cur, gain=2.5, max_speed=0.30)
        dp = v * dt
        p = p + dp
        pb.update(dp, J_drifted @ dp)
    assert float(np.linalg.norm(p - p_goal)) < 0.002

    # 3. Verify Visual Smith Predictor cancels delayed feature lag accurately
    p_old = np.array([0.05, 0.02])
    p_now = np.array([0.08, -0.01])
    y_pred = pb.predict_visual_feature(J_drifted @ p_old, p_now, p_old)
    assert float(np.linalg.norm(y_pred - J_drifted @ p_now)) < 2.0
