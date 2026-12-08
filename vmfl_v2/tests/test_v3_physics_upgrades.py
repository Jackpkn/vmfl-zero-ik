"""Tests for v3 Core Physics Upgrades:
  1. 3D Gripper Swept-Volume Collision Check & Collision-Free Yaw Selection
  2. Whole-Arm Null-Space Collision Avoidance (Khatib Projector + Link Jacobians)
"""

from __future__ import annotations

import numpy as np

from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.se3_field_net import ObstacleBox3D, SE3RiemannianController
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.swept_grasp_check import (
    evaluate_gripper_swept_volume,
    refine_grasp_yaw_swept_volume,
)
from vmfl_v2.whole_arm_avoidance import compute_whole_arm_repulsive_torque


def test_swept_volume_detects_finger_collision_and_rotates_yaw() -> None:
    """Clutter beside the nominal jaw axis should trigger a collision-free yaw rotation."""
    grasp_pos = np.array([0.40, 0.00, 0.025], dtype=np.float64)
    # Canonical top-down grasp frame: col 0 = +X, col 1 = -Y (jaw axis), col 2 = -Z (approach)
    R_nom = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    # 40 mm cube point cloud
    rng = np.random.default_rng(7)
    obj_pts = grasp_pos + rng.uniform(-0.018, 0.018, size=(120, 3))

    # Place a tall obstacle right where the right open finger lands (+Y = +0.036 m)
    xs = np.linspace(0.385, 0.415, 6)
    ys = np.linspace(0.030, 0.048, 5)
    zs = np.linspace(0.015, 0.070, 6)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    clutter_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    n_nom, _ = evaluate_gripper_swept_volume(grasp_pos, R_nom, 0.064, clutter_pts)
    assert n_nom > 10, f"Expected nominal finger collision with clutter, got {n_nom}"

    res = refine_grasp_yaw_swept_volume(
        grasp_pos,
        R_nom,
        0.064,
        clutter_pts,
        obj_pts=obj_pts,
    )
    assert res.nominal_collision_points == n_nom
    assert res.collision_points == 0, f"Expected collision-free rotated grasp, got {res.collision_points}"
    assert abs(res.yaw_adjusted_deg) >= 30.0
    assert res.min_clearance_m > 0.0


def test_swept_volume_respects_elongated_object_jaw_limit() -> None:
    """Checker must not rotate into an object axis wider than the parallel gripper max width."""
    grasp_pos = np.array([0.40, 0.00, 0.025], dtype=np.float64)
    R_nom = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    # Long bar: 96 mm along X (ungraspable), 32 mm along Y (graspable)
    rng = np.random.default_rng(11)
    obj_pts = grasp_pos + np.column_stack(
        [
            rng.uniform(-0.048, 0.048, 150),
            rng.uniform(-0.016, 0.016, 150),
            rng.uniform(-0.012, 0.012, 150),
        ]
    )
    # Clutter along +Y finger
    clutter_pts = np.array([[0.40, 0.036, 0.030], [0.40, 0.038, 0.035]], dtype=np.float64)
    res = refine_grasp_yaw_swept_volume(
        grasp_pos,
        R_nom,
        0.060,
        clutter_pts,
        obj_pts=obj_pts,
        max_jaw_width_m=0.076,
    )
    # Must NOT rotate near 90 deg where the 96 mm X-span exceeds max_jaw_width_m
    assert abs(res.yaw_adjusted_deg) < 70.0


def test_whole_arm_repulsive_torque_and_nullspace_orthogonality_in_mujoco() -> None:
    """Verify link Jacobians, repulsive torque bounds, and Khatib null-space task invariance."""
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0))
    env.reset(settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    st = boundary.get_proprioception()

    assert len(st.arm_link_jacobians) == 4, "Expected link3..link6 Jacobians from nominal URDF FK"
    for pos, rad, J_link in st.arm_link_jacobians:
        assert pos.shape == (3,)
        assert rad > 0.05
        assert J_link.shape == (3, 7)

    # Place an obstacle 3.5 cm beside link4 (elbow) in +Y
    elbow_pos, elbow_rad, _ = st.arm_link_jacobians[1]
    obs_center = elbow_pos + np.array([0.0, elbow_rad + 0.035 + 0.03, 0.0], dtype=np.float64)
    obs: ObstacleBox3D = (
        float(obs_center[0]),
        float(obs_center[1]),
        float(obs_center[2]),
        0.03,
        0.03,
        0.08,
        "rigid",
    )

    tau_rep = compute_whole_arm_repulsive_torque(st.arm_link_jacobians, [obs])
    assert float(np.linalg.norm(tau_rep)) > 0.25, f"Expected non-zero elbow repulsive torque, got {tau_rep}"
    assert float(np.max(np.abs(tau_rep))) <= 12.0 + 1e-9

    ctrl = SE3RiemannianController(
        q_home=boundary.q_home,
        q_min=boundary.q_min,
        q_max=boundary.q_max,
        torque_limit=boundary.torque_limit,
    )
    common = dict(
        q=st.q,
        qdot=st.qdot,
        ee_rot=st.ee_rot,
        Jp=st.Jp,
        Jr=st.Jr,
        M=st.M,
        h_bias=st.h_bias,
        v_des=np.zeros(3),
        K_spd=np.diag([60.0, 60.0, 60.0]),
        R_des=st.ee_rot,
    )
    tau_base = ctrl.compute_torque(**common)
    tau_avoid = ctrl.compute_torque(**common, tau_null_extra=tau_rep)
    delta_tau = tau_avoid - tau_base
    assert float(np.linalg.norm(delta_tau)) > 0.05

    # Dynamically consistent Khatib null-space property: J @ M^{-1} @ delta_tau ~= 0
    J = np.vstack([st.Jp, st.Jr])
    M_inv = np.linalg.inv(st.M + 1e-4 * np.eye(7))
    ee_accel_leak = J @ M_inv @ delta_tau
    assert float(np.linalg.norm(ee_accel_leak)) < 0.05, (
        f"Null-space torque leaked into 6-DoF end-effector acceleration: {ee_accel_leak}"
    )


def test_whole_arm_nullspace_increases_elbow_clearance_in_live_mujoco() -> None:
    """Live 1 kHz MuJoCo rollout: elbow moves away from obstacle while EE stays locked on target."""
    def _rollout(enable_avoidance: bool) -> tuple[float, float]:
        env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0))
        env.reset(settle_steps=30)
        boundary = RealRobotSensorBoundary(env)
        st = boundary.get_proprioception()
        p_hold = st.ee_pos.copy()
        R_hold = st.ee_rot.copy()
        elbow_pos0, elbow_rad0, _ = st.arm_link_jacobians[1]
        obs_c = elbow_pos0 + np.array([0.0, elbow_rad0 + 0.055, 0.0], dtype=np.float64)
        obs: ObstacleBox3D = (
            float(obs_c[0]),
            float(obs_c[1]),
            float(obs_c[2]),
            0.03,
            0.03,
            0.08,
            "rigid",
        )
        ctrl = SE3RiemannianController(
            q_home=boundary.q_home,
            q_min=boundary.q_min,
            q_max=boundary.q_max,
            torque_limit=boundary.torque_limit,
        )
        for _ in range(450):
            v_des = np.clip(4.0 * (p_hold - st.ee_pos), -0.08, 0.08)
            tau_extra = (
                compute_whole_arm_repulsive_torque(st.arm_link_jacobians, [obs])
                if enable_avoidance
                else None
            )
            tau = ctrl.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=np.diag([90.0, 90.0, 90.0]),
                R_des=R_hold,
                tau_null_extra=tau_extra,
            )
            boundary.step_torque(tau, 0.04)
            st = boundary.get_proprioception()

        elbow_end = st.arm_link_jacobians[1][0]
        elbow_dist = float(np.linalg.norm(elbow_end - obs_c))
        ee_err = float(np.linalg.norm(st.ee_pos - p_hold))
        return elbow_dist, ee_err

    dist_base, ee_err_base = _rollout(enable_avoidance=False)
    dist_avoid, ee_err_avoid = _rollout(enable_avoidance=True)

    assert dist_avoid > dist_base + 0.008, (
        f"Expected elbow to swivel away from obstacle (base={dist_base:.4f}m, avoid={dist_avoid:.4f}m)"
    )
    assert ee_err_avoid < 0.015, f"End-effector drifted during null-space swivel: {ee_err_avoid:.4f}m"
