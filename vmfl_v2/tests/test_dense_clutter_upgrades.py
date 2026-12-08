"""Dedicated Verification Tests for All 5 Dense-Clutter Robustness Upgrades."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import mujoco
import numpy as np
import pytest

from sim2real.object_zoo import Sim2RealWorkcellEnv, ZooPlacement
from sim2real.sensor_noise import SensorNoiseConfig
from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.esdf_grid import (
    ObstacleOBB3D,
    VoxelESDF3D,
    box_or_obb_sdf_and_normal,
    extract_obb_obstacles_from_points,
    find_free_placement_slot,
)
from vmfl_v2.hand_eye_cal import (
    calibrate_overhead_extrinsics,
    measure_ee_visual_residual,
    select_safe_calibration_probes,
)
from vmfl_v2.pixel_mask_segmenter import ExternalMaskSegmenter
from vmfl_v2.rgbd_affordance import RGBDAffordanceSynthesizer, TablePlane, _non_arm_point_mask
from vmfl_v2.se3_field_net import ObstacleBox3D, SE3HarmonicPDE3D, SE3VoxelFieldNet3D
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary, SanitizedRGBDFrame
from vmfl_v2.universal_primitives import (
    PhysicalEvent,
    UniversalSE3Primitives,
    fit_payload_local_spheres,
)
from vmfl_v2.vlm_reasoner import VLMPlanDecision, create_vlm_backend
from vmfl_v2.whole_arm_avoidance import compute_whole_arm_repulsive_torque
from vmfl_v2.whole_arm_planner import WholeArmRRTPlanner, whole_arm_min_clearance


def _home_env() -> tuple[Sim2RealWorkcellEnv, RealRobotSensorBoundary]:
    env = Sim2RealWorkcellEnv([ZooPlacement("heavy_vs_hollow_box", "b_", (0.55, 0.25, 0.0))], seed=42)
    return env, RealRobotSensorBoundary(env)


def test_upgrade1_oriented_payload_spheres_and_rrt_clearance() -> None:
    """Oriented multi-sphere OBB decomposition catches asymmetric payload tip collisions missed by ee_rad=0.048."""
    _, boundary = _home_env()
    st = boundary.get_proprioception()
    ee_pos, ee_rot = st.ee_pos.copy(), st.ee_rot.copy()

    # Build an elongated held bottle/tool extending 14 cm along local +X and +4 cm along local +Z
    xs = np.linspace(-0.02, 0.14, 16)
    ys = np.linspace(-0.018, 0.018, 5)
    zs = np.linspace(0.01, 0.06, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    pts_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts_world = ee_pos[None, :] + pts_local @ ee_rot.T

    local_spheres = fit_payload_local_spheres(pts_world, ee_pos, ee_rot, safety_scale=1.10)
    assert 3 <= len(local_spheres) <= 5
    max_local_x = max(abs(float(c[0])) for c, _ in local_spheres)
    assert max_local_x > 0.055, f"Expected oriented spheres spanning elongated axis, got max |x|={max_local_x:.3f}"

    # Place an obstacle touching ONLY the extended payload tip (far from a 4.8 cm EE sphere at ee_pos!)
    tip_world = ee_pos + ee_rot @ np.array([0.125, 0.0, 0.035], dtype=np.float64)
    obs_tip: ObstacleBox3D = (
        float(tip_world[0]),
        float(tip_world[1]),
        float(tip_world[2]),
        0.025,
        0.025,
        0.025,
        "obstacle",
    )

    clr_naive = whole_arm_min_clearance(st.q, [obs_tip], boundary, ee_radius_m=0.048, payload_local_spheres=())
    clr_oriented = whole_arm_min_clearance(
        st.q,
        [obs_tip],
        boundary,
        ee_radius_m=0.024,
        payload_local_spheres=local_spheres,
    )
    assert clr_naive > 0.025, f"Single 4.8 cm EE sphere should falsely appear clear at tip, got {clr_naive:.3f}"
    assert clr_oriented < 0.0, f"Oriented payload spheres must detect tip collision, got {clr_oriented:.3f}"

    rrt = WholeArmRRTPlanner(boundary)
    assert not rrt.is_config_free(st.q, [obs_tip], payload_local_spheres=local_spheres)


def test_upgrade2_esdf_1p5cm_and_yaw_obb_preserve_diagonal_gaps() -> None:
    """Fine 1.5 cm VoxelESDF3D + yaw-aligned OBBs (8 mm pad) preserve narrow curved diagonal corridors."""
    rng = np.random.default_rng(7)
    pts_list = []
    for cx, cy in ((0.40, -0.05), (0.49, 0.04)):
        ang = rng.uniform(0.0, 2.0 * np.pi, 320)
        z = rng.uniform(0.01, 0.13, 320)
        r = 0.028
        pts_list.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang), z]))
    pts = np.vstack(pts_list)

    obbs, esdf = extract_obb_obstacles_from_points(pts, resolution=0.015, pad_m=0.008)
    assert len(obbs) == 2, f"Curved diagonal cylinders must remain separate components, got {len(obbs)}"
    assert all(isinstance(o, ObstacleOBB3D) for o in obbs)
    assert abs(esdf.resolution - 0.015) < 1e-6

    mid = np.array([[0.445, -0.005, 0.065]], dtype=np.float64)
    sd_esdf, _ = esdf.query(mid)
    sd_obb, _, _ = box_or_obb_sdf_and_normal(mid, obbs)
    assert float(sd_esdf[0]) > 0.025, f"1.5 cm ESDF should keep diagonal corridor open, got {sd_esdf[0]:.4f}"
    assert float(sd_obb[0]) > 0.010, f"OBB 8 mm pad should keep corridor open, got {sd_obb[0]:.4f}"
    assert float(sd_esdf[0]) > float(sd_obb[0]), "1.5 cm ESDF must preserve curved gap tighter than OBB box corners"

    net = SE3VoxelFieldNet3D(SE3HarmonicPDE3D())
    rho, K_iso, gamma_ori, u_grid = net.predict_fields(
        np.array([0.48, 0.12, 0.07]),
        obbs,
        esdf=esdf,
        payload_dilation_m=0.02,
    )
    assert np.all(np.isfinite(u_grid)) and float(np.max(rho)) > 0.0

    _, boundary = _home_env()
    st = boundary.get_proprioception()
    tau = compute_whole_arm_repulsive_torque(st.arm_link_jacobians, obbs, esdf=esdf)
    assert tau.shape == (7,) and np.all(np.isfinite(tau))


def test_upgrade3_esdf_escape_gradient_and_obstacle_aware_lift_in_mujoco() -> None:
    """Obstacle-aware lifts blend horizontal 1.5 cm ESDF escape gradient to steer cleanly around neighbors."""
    # Synthetic overhang/wall directly on +X side of grasp [0.45, 0.0, 0.05] inside 12 cm cylinder
    xs = np.linspace(0.505, 0.56, 5)
    ys = np.linspace(-0.04, 0.04, 6)
    zs = np.linspace(0.05, 0.16, 8)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    wall_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    esdf = VoxelESDF3D.from_points(wall_pts, resolution=0.015)

    esc = esdf.sample_cylinder_escape_gradient(np.array([0.45, 0.0, 0.05]), radius_m=0.12, height_m=0.12)
    assert esc.shape == (2,)
    assert float(esc[0]) < -0.05, f"Expected negative-X horizontal escape vector away from +X wall, got {esc}"

    # Live MuJoCo test: pick box beside a tall heavy neighbor without tipping neighbor on lift/transit
    placements = [
        ZooPlacement("heavy_vs_hollow_box", "tgt_", (0.45, -0.10, 0.0), params={"mass_kg": 0.16, "half_extents": (0.028, 0.028, 0.048)}),
        ZooPlacement(
            "heavy_vs_hollow_box",
            "wall_",
            (0.545, -0.06, 0.0),
            params={"mass_kg": 1.40, "half_extents": (0.032, 0.032, 0.095), "rgba": (0.85, 0.25, 0.22, 1.0)},
        ),
    ]
    env = Sim2RealWorkcellEnv(placements, seed=9)
    boundary = RealRobotSensorBoundary(env)
    pr = UniversalSE3Primitives(boundary)
    synth = RGBDAffordanceSynthesizer()
    pr.release_and_clear_view()
    fr = boundary.capture_rgbd("overhead_cam", 240, 180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(fr, proprio)
    table_z = -(float(plane.offset) + float(plane.normal[0]) * 0.42) / max(float(plane.normal[2]), 0.5)
    pr.set_table_z(table_z)

    fg_pts, _ = synth.extract_foreground_points(fr, proprio, plane)
    tgt_pts = fg_pts[np.linalg.norm(fg_pts[:, :2] - np.array([0.45, -0.10]), axis=1) < 0.055]
    assert tgt_pts.shape[0] >= 10
    obs, scene_esdf = synth.extract_scene_obbs_and_esdf(
        fr, proprio, plane, exclude_centers=[np.array([0.45, -0.10, 0.06])], exclude_radius_m=0.02, exclude_cluster_points=tgt_pts
    )
    # Derive VLM 2D box over tgt_box directly from overhead depth projection (brown box at [0.45, -0.10])
    d_tgt_img = np.linalg.norm(fr.points_world[:, :, :2] - np.array([0.45, -0.10]), axis=-1)
    rows_t, cols_t = np.where((d_tgt_img < 0.04) & (fr.points_world[:, :, 2] > 0.02))
    box_t = (
        max(0.0, 1000.0 * float(rows_t.min()) / 180.0 - 15.0),
        max(0.0, 1000.0 * float(cols_t.min()) / 240.0 - 15.0),
        min(1000.0, 1000.0 * float(rows_t.max()) / 180.0 + 15.0),
        min(1000.0, 1000.0 * float(cols_t.max()) / 240.0 + 15.0),
    )
    wall_p0 = env.body_pos("wall_box")
    tgt_p0 = env.body_pos("tgt_box")
    pose_g = synth.synthesize_pose_from_2d_box(
        fr,
        box_yxyx=box_t,
        affordance_type="body_pinch",
        proprio=proprio,
        table_plane=plane,
    )
    res_g = pr.approach_and_grasp(pose_g, max_grip_force=70.0, obstacles=obs, esdf=scene_esdf)
    assert res_g.event == PhysicalEvent.SUCCESS, res_g.message

    drop_pose = synth.synthesize_pose_from_2d_box(
        fr,
        box_yxyx=(350.0, 610.0, 440.0, 710.0),
        affordance_type="flat_surface",
        proprio=boundary.get_proprioception(),
        table_plane=plane,
    )
    res_t = pr.guarded_transport_and_place(drop_pose, obstacles=obs, esdf=scene_esdf, release_on_place=True)
    assert res_t.event == PhysicalEvent.SUCCESS, res_t.message
    assert float(np.linalg.norm(env.body_pos("tgt_box")[:2] - tgt_p0[:2])) >= 0.12
    R_w = env.data.xmat[env.model.body("wall_box").id].reshape(3, 3)
    wall_tilt = float(np.rad2deg(np.arccos(np.clip(R_w[2, 2], -1.0, 1.0))))
    assert wall_tilt < 15.0, f"Neighbor wall tipped to {wall_tilt:.1f} deg!"
    assert float(np.linalg.norm(env.body_pos("wall_box")[:2] - wall_p0[:2])) < 0.035


def test_upgrade4_adaptive_probes_and_mid_episode_residual_recal() -> None:
    """Adaptive probes route around tall center pillars, and >12 mm residual triggers Turn-1 recalibration."""
    placements = [
        ZooPlacement(
            "heavy_vs_hollow_box",
            "pillar_",
            (0.42, 0.0, 0.0),
            params={"mass_kg": 1.20, "half_extents": (0.035, 0.035, 0.11), "rgba": (0.85, 0.25, 0.22, 1.0)},
        ),
        ZooPlacement("tall_glass", "glass_", (0.46, -0.18, 0.0), params={"mass_kg": 0.28}),
    ]
    env = Sim2RealWorkcellEnv(placements, seed=5)
    boundary = RealRobotSensorBoundary(env)
    pr = UniversalSE3Primitives(boundary)
    synth = RGBDAffordanceSynthesizer()

    pr.release_and_clear_view()
    fr = boundary.capture_rgbd("overhead_cam", 240, 180)
    p0 = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(fr, p0)

    probes = select_safe_calibration_probes(
        fr.points_world,
        fr.valid_mask,
        plane,
        boundary.workspace_bounds,
        arm_link_spheres=p0.arm_link_spheres,
        table_z_robot=0.0,
        min_clearance_m=0.14,
        n_probes=5,
    )
    assert len(probes) == 5
    for idx, pt in enumerate(probes):
        d_pillar = float(np.linalg.norm(pt[:2] - np.array([0.42, 0.0])))
        assert d_pillar >= 0.135 or pt[2] >= 0.26, f"Probe {idx} too close/low near tall pillar: {pt}"
    for i in range(len(probes)):
        for j in range(i + 1, len(probes)):
            assert float(np.linalg.norm(probes[i][:2] - probes[j][:2])) >= 0.075

    corr = calibrate_overhead_extrinsics(pr, synth)
    assert corr.reproj_error_m < 0.015
    assert float(np.linalg.norm(env.body_pos("pillar_box")[:2] - np.array([0.42, 0.0]))) < 0.02

    # Continuous visual-proprioceptive residual monitor on unbumped vs bumped camera
    fr_post = boundary.capture_rgbd("overhead_cam", 240, 180)
    p_post = boundary.get_proprioception()
    plane_post = synth.estimate_table_plane_ransac(fr_post, p_post)
    res_clean = measure_ee_visual_residual(fr_post, p_post, plane_post)
    assert res_clean <= 0.012, f"Expected <= 12 mm residual when calibrated, got {res_clean:.4f}"

    # Inject -12 deg camera knock and confirm Turn-1 monitor detects > 12 mm and triggers recalibration!
    env_bumped = Sim2RealWorkcellEnv(
        [ZooPlacement("tall_glass", "g_", (0.46, -0.14, 0.0))],
        sensor_noise=SensorNoiseConfig(extrinsic_yaw_deg=-12.0, stale_calibration=True),
        seed=5,
    )
    b_bumped = RealRobotSensorBoundary(env_bumped)
    fr_b = b_bumped.capture_rgbd("overhead_cam", 240, 180)
    p_b = b_bumped.get_proprioception()
    pl_b = synth.estimate_table_plane_ransac(fr_b, p_b)
    assert measure_ee_visual_residual(fr_b, p_b, pl_b) > 0.012

    # Start clean -> Turn 0 sees <= 12 mm residual & skips calibration -> inject -12 deg bump
    # after Turn 0 -> Turn 1 monitor detects > 12 mm and triggers immediate recalibration!
    env_mid = Sim2RealWorkcellEnv([ZooPlacement("tall_glass", "g_", (0.46, -0.14, 0.0))], seed=6)
    b_mid = RealRobotSensorBoundary(env_mid)
    bump_applied = [False]
    saw_uncalibrated_turn0 = [False]

    def _plan_bumped(step_idx, rgb, _prompt, _last_tel, _hist):
        if step_idx == 0:
            return VLMPlanDecision(reasoning="Hold initially before camera knock.", primitive="release_and_clear")
        return VLMPlanDecision(reasoning="Done after mid-episode recalibration.", primitive="DONE")

    reasoner = ClosedLoopPhysicalReasoner(b_mid, create_vlm_backend("mock", mock_fn=_plan_bumped))
    cam_id = mujoco.mj_name2id(env_mid.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    orig_exec_fn = reasoner.primitives.release_and_clear_view

    def _release_then_knock(*args, **kwargs):
        orig_exec_fn(*args, **kwargs)
        if not bump_applied[0]:
            saw_uncalibrated_turn0[0] = "overhead_cam" not in reasoner._extrinsic_corr
            # Apply -12 deg yaw knock to physical overhead_cam mount while reporting stale nominal frame
            q_yaw = np.array([np.cos(np.deg2rad(-6.0)), 0.0, 0.0, np.sin(np.deg2rad(-6.0))], dtype=np.float64)
            q_new = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_new, q_yaw, env_mid.model.cam_quat[cam_id].copy())
            env_mid.model.cam_quat[cam_id] = q_new
            env_mid.sensor_noise = SensorNoiseConfig(stale_calibration=True)
            mujoco.mj_forward(env_mid.model, env_mid.data)
            bump_applied[0] = True

    reasoner.primitives.release_and_clear_view = _release_then_knock  # type: ignore[method-assign]
    trace = reasoner.run_task("Inspect glass and recover from mid-episode bump.", max_turns=4)
    assert trace.status == "DONE"
    assert saw_uncalibrated_turn0[0], "Turn 0 unbumped camera should NOT trigger unnecessary calibration"
    assert "overhead_cam" in reasoner._extrinsic_corr, "Turn 1 residual > 12 mm must trigger immediate recalibration"
    assert reasoner._extrinsic_corr["overhead_cam"].reproj_error_m < 0.015


def test_upgrade5_dual_view_fusion_mobilesam_and_free_slot() -> None:
    """Verify dual-view shadow fusion, MobileSAM ONNX + geodesic fallback, and edge slot planner."""
    placements = [
        ZooPlacement("heavy_vs_hollow_box", "u1_", (0.43, -0.05, 0.0), params={"rgba": (0.58, 0.30, 0.72, 1.0), "half_extents": (0.026, 0.026, 0.05)}),
        ZooPlacement("heavy_vs_hollow_box", "u2_", (0.43, 0.02, 0.0), params={"rgba": (0.58, 0.30, 0.72, 1.0), "half_extents": (0.026, 0.026, 0.05)}),
    ]
    env = Sim2RealWorkcellEnv(placements, seed=21)
    boundary = RealRobotSensorBoundary(env)
    UniversalSE3Primitives(boundary).release_and_clear_view()
    fr_ov = boundary.capture_rgbd("overhead_cam", 240, 180)
    fr_aux = boundary.capture_rgbd("front_cam", 240, 180)
    proprio = boundary.get_proprioception()
    synth = RGBDAffordanceSynthesizer()
    plane = synth.estimate_table_plane_ransac(fr_ov, proprio)

    # Extract aux foreground points non-arm above tabletop
    m_aux = _non_arm_point_mask(fr_aux.points_world, fr_aux.valid_mask, proprio.arm_link_spheres, inflate_m=0.024)
    aux_pts = fr_aux.points_world[m_aux]
    aux_pl = synth.estimate_table_plane_ransac(fr_aux, proprio)
    aux_fg = aux_pts[aux_pl.signed_height(aux_pts) > 0.012]

    # 1. Dual-view shadow recovery: mask out u1 completely in overhead_cam valid_mask, supply aux_fg!
    d_u1 = np.linalg.norm(fr_ov.points_world[:, :, :2] - np.array([0.43, -0.05]), axis=-1)
    shadowed_valid = fr_ov.valid_mask & (d_u1 > 0.055)
    fr_shadow = SanitizedRGBDFrame(
        rgb=fr_ov.rgb,
        depth=np.where(shadowed_valid, fr_ov.depth, 0.0),
        points_world=np.where(shadowed_valid[:, :, None], fr_ov.points_world, 0.0),
        valid_mask=shadowed_valid,
        cam_pos=fr_ov.cam_pos,
        cam_mat=fr_ov.cam_mat,
        fovy_deg=fr_ov.fovy_deg,
        camera_name=fr_ov.camera_name,
        timestamp_s=fr_ov.timestamp_s,
    )
    # Find u1 pixel box from unmasked overhead points
    rows_u1, cols_u1 = np.where((d_u1 < 0.035) & (fr_ov.points_world[:, :, 2] > 0.02))
    box_u1 = (
        max(0.0, 1000.0 * float(rows_u1.min()) / 180.0 - 15.0),
        max(0.0, 1000.0 * float(cols_u1.min()) / 240.0 - 15.0),
        min(1000.0, 1000.0 * float(rows_u1.max()) / 180.0 + 15.0),
        min(1000.0, 1000.0 * float(cols_u1.max()) / 240.0 + 15.0),
    )
    pose_shadow = synth.synthesize_pose_from_2d_box(
        fr_shadow,
        box_u1,
        affordance_type="body_pinch",
        proprio=proprio,
        table_plane=plane,
        extra_points_world=aux_fg,
    )
    assert float(np.linalg.norm(pose_shadow.position[:2] - np.array([0.43, -0.05]))) < 0.035

    # 2. MobileSAM default isolates one uniform-color box inside an overlapping coarse box, + geodesic fallback
    d_u2 = np.linalg.norm(fr_ov.points_world[:, :, :2] - np.array([0.43, 0.02]), axis=-1)
    rows_u2, cols_u2 = np.where((d_u2 < 0.035) & (fr_ov.points_world[:, :, 2] > 0.02))
    box_sloppy = (
        box_u1[0],
        box_u1[1],
        max(box_u1[2], 1000.0 * float(rows_u2.max()) / 180.0),
        max(box_u1[3], 1000.0 * float(cols_u2.mean()) / 240.0),
    )
    pose_sam = synth.synthesize_pose_from_2d_box(
        fr_ov,
        box_sloppy,
        affordance_type="body_pinch",
        proprio=proprio,
        table_plane=plane,
    )
    assert synth.mask_segmenter.last_backend_used == "mobilesam_onnx"
    assert float(pose_sam.object_extent_xyz[0]) < 0.095, "MobileSAM should isolate one box, not merge both"

    # Verify fallback to RGBDGeodesicSegmenter when MobileSAM returns None
    seg_fb = ExternalMaskSegmenter()
    if seg_fb._mobilesam is not None:
        seg_fb._mobilesam.segment = lambda *a, **kw: None  # type: ignore[method-assign]
    non_arm = _non_arm_point_mask(fr_ov.points_world, fr_ov.valid_mask, proprio.arm_link_spheres)
    fg_mask = non_arm & (plane.signed_height(fr_ov.points_world.reshape(-1, 3)).reshape(180, 240) > 0.012)
    mask_fb = seg_fb.segment(fr_ov, box_u1, fg_mask)
    assert seg_fb.last_backend_used == "rgbd_geodesic_fallback"
    assert int(np.sum(mask_fb)) >= 8

    # 3. Deterministic edge-pocket free placement slot finder
    fg_ov, _ = synth.extract_foreground_points(fr_ov, proprio, plane)
    slot = find_free_placement_slot(fg_ov, table_z=0.0, held_payload_radius=0.045, margin_m=0.03)
    assert slot.is_valid and slot.clearance_m >= 0.075
    assert slot.dist_to_edge_m <= 0.12
