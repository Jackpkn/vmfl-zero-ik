"""End-to-End Live MuJoCo Physics Verification Suite for All 5 Smart v3 Upgrades.

Tests zero-hardcode operation strictly through ``RealRobotSensorBoundary`` across:
  1. Cluttered flush-touching objects (``RGBDGeodesicSegmenter`` + ``ExternalMaskSegmenter``).
  2. Non-convex & multi-part shapes (L-bracket with empty-air centroid, wide-head mallet).
  3. Elevated shelf overhangs + tight whole-arm C-space RRT-Connect collision-free escape.
  4. Mid-flight moving target recovery (``LiveRGBDTargetTracker`` tracking +11.4 cm bowl slide).
  5. Deformable bent cable geodesic end grasp & tension guard + 3-finger force-closure &
     tactile pre-slip friction-cone control + learned policy 1 kHz safety shield.
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import mujoco
import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.deformable_skills import tension_guarded_deformable_route
from vmfl_v2.dexterous_hand import MultiFingerGraspSynthesizer, TactileFrictionConeGuard
from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv, build_se3_kitchen_xml
from vmfl_v2.learned_skill_bridge import SafeSkillShieldExecutor, ShieldConfig
from vmfl_v2.pixel_mask_segmenter import ExternalMaskSegmenter
from vmfl_v2.rgbd_affordance import RGBDAffordanceSynthesizer
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.tests.test_universal_stack import _project_world_point_to_box
from vmfl_v2.universal_primitives import PhysicalEvent, UniversalSE3Primitives
from vmfl_v2.vlm_reasoner import MockVLMBackend, VLMPlanDecision


def _make_extra_env(extra_worldbody_xml: str, config: SE3KitchenConfig | None = None) -> SE3KitchenEnv:
    """Construct an SE3KitchenEnv with extra physical MuJoCo bodies cleanly."""
    cfg = config or SE3KitchenConfig(n_liquid_beads=0, drawer_yaw_deg=0.0)
    env = object.__new__(SE3KitchenEnv)
    env.config = cfg
    base_xml = build_se3_kitchen_xml(cfg)
    marker = "    <!-- Hollow Blue Coffee Pitcher"
    env.xml = base_xml.replace(marker, f"{extra_worldbody_xml}\n{marker}", 1)
    env.model = mujoco.MjModel.from_xml_string(env.xml)
    env.data = mujoco.MjData(env.model)
    env.dyn_data = mujoco.MjData(env.model)

    env.arm_joint_ids = np.array(
        [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)],
        dtype=int,
    )
    env.arm_qpos_adr = np.array([env.model.jnt_qposadr[j] for j in env.arm_joint_ids], dtype=int)
    env.arm_dof_adr = np.array([env.model.jnt_dofadr[j] for j in env.arm_joint_ids], dtype=int)
    env.finger_qpos_adr = np.array(
        [
            env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")],
            env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")],
        ],
        dtype=int,
    )
    env.drawer_jnt_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
    env.drawer_qpos_adr = int(env.model.jnt_qposadr[env.drawer_jnt_id])
    env.drawer_handle_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_handle_site")
    env.drawer_interior_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_interior_site")
    env.q_min = env.model.jnt_range[env.arm_joint_ids, 0].copy()
    env.q_max = env.model.jnt_range[env.arm_joint_ids, 1].copy()
    env.torque_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
    env.ee_site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
    env.arm_geom_ids = env._collect_arm_geom_ids()
    env.divider_geom_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "glass_divider")
    env.pitcher_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "blue_pitcher")
    env.pitcher_geom_ids = env._collect_body_geom_ids("blue_pitcher")
    env.bowl_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "target_bowl")
    env.bowl_mocap_id = int(env.model.body_mocapid[env.bowl_body_id])
    env.red_cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    env.purple_can_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "purple_can")
    env.green_gem_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "green_gem")
    env.liquid_body_ids = []
    env.dt = float(env.model.opt.timestep)
    env._m_full_buf = np.zeros((env.model.nv, env.model.nv), dtype=np.float64)
    env._jacp_buf = np.zeros((3, env.model.nv), dtype=np.float64)
    env._jacr_buf = np.zeros((3, env.model.nv), dtype=np.float64)
    env._rne_buf = np.zeros(env.model.nv, dtype=np.float64)
    env.reset(settle_steps=30)
    return env


def test_cluttered_flush_touching_objects_segmentation_and_grasp_in_mujoco() -> None:
    """Two flush-touching objects inside one coarse box isolate cleanly & grasp ONLY the target."""
    # Place red_cube (half=0.022) and purple_can (r=0.026) literally flush (0 mm air gap: 0.049 m apart!)
    cfg = SE3KitchenConfig(
        n_liquid_beads=0,
        drawer_yaw_deg=0.0,
        red_cube_pos=(0.430, -0.140),
        purple_can_pos=(0.480, -0.140),
    )
    env = SE3KitchenEnv(cfg)
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", width=240, height=180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)

    # Emit an intentionally sloppy box wide enough to cover BOTH the red cube and flush purple can!
    red_gt = env.body_pos("red_cube")
    wide_box = _project_world_point_to_box(rgbd, red_gt, half_box_norm=105.0)

    pose = synth.synthesize_pose_from_2d_box(
        rgbd,
        wide_box,
        affordance_type="top_grasp",
        proprio=proprio,
        table_plane=plane,
    )
    err_xy_mm = float(np.linalg.norm(pose.position[:2] - red_gt[:2]) * 1000.0)
    assert err_xy_mm < 11.0, (
        f"Geodesic segmenter leaked onto flush purple can (error={err_xy_mm:.1f} mm, pos={pose.position})"
    )

    # Execute actual physical grasp + lift in MuJoCo
    obstacles = synth.extract_scene_obstacles(rgbd, proprio, plane, exclude_centers=[pose.position, proprio.ee_pos])
    res_g = prims.approach_and_grasp(pose, obstacles=obstacles)
    assert res_g.success and res_g.event == PhysicalEvent.SUCCESS, res_g.message

    # Lift straight up and verify red_cube lifted off tabletop while purple_can stayed put
    st = boundary.get_proprioception()
    ev_l, _, _, _, _ = prims._harmonic_transit(
        st.ee_pos + np.array([0.0, 0.0, 0.10]),
        st.ee_rot,
        grip_half_m=prims._held_grip_half_m,
        max_steps=900,
    )
    assert ev_l == PhysicalEvent.SUCCESS
    assert float(env.body_pos("red_cube")[2]) > 0.075, "Target red_cube did not lift cleanly!"
    assert float(env.body_pos("purple_can")[2]) < 0.045, "Flush neighbor purple_can was disturbed!"

    # Also verify ExternalMaskSegmenter (SAM2/FastSAM hook) works cleanly
    ext_synth = RGBDAffordanceSynthesizer(
        mask_segmenter=ExternalMaskSegmenter(
            lambda rgb, box: (rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)) > 55
        )
    )
    pose_ext = ext_synth.synthesize_pose_from_2d_box(
        rgbd, wide_box, affordance_type="top_grasp", proprio=proprio, table_plane=plane
    )
    assert float(np.linalg.norm(pose_ext.position[:2] - red_gt[:2]) * 1000.0) < 10.0


def test_nonconvex_l_bracket_and_wide_mallet_antipodal_grasp_in_mujoco() -> None:
    """Awkward shapes (empty-centroid L-bracket & wide-head T-mallet) grasp via local 6-DoF sampler."""
    # L-bracket corner at (0.44, -0.15): legs extend +0.10m in +X and +0.10m in +Y.
    # Global bounding-box midpoint (0.49, -0.10) is COMPLETELY EMPTY AIR!
    # Also add a T-mallet at (0.56, 0.14): fat 11.4 cm head + thin 2.6 cm handle neck!
    l_and_mallet_xml = """
    <body name="l_bracket" pos="0.44 -0.15 0.018">
      <freejoint name="l_bracket_free"/>
      <inertial mass="0.24" pos="0.035 0.035 0.0" diaginertia="0.0005 0.0005 0.0008"/>
      <geom name="l_arm_x" type="box" pos="0.045 0.0 0.0" size="0.055 0.014 0.017"
            rgba="0.18 0.72 0.35 1" friction="0.9 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
      <geom name="l_arm_y" type="box" pos="0.0 0.045 0.0" size="0.014 0.055 0.017"
            rgba="0.18 0.72 0.35 1" friction="0.9 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    </body>
    <body name="t_mallet" pos="0.54 0.12 0.022">
      <freejoint name="t_mallet_free"/>
      <inertial mass="0.28" pos="0.02 0.0 0.0" diaginertia="0.0006 0.0006 0.0009"/>
      <geom name="mallet_head" type="box" pos="0.055 0.0 0.004" size="0.046 0.058 0.021"
            rgba="0.92 0.55 0.12 1" friction="0.9 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
      <geom name="mallet_neck" type="box" pos="-0.025 0.0 -0.006" size="0.056 0.013 0.013"
            rgba="0.92 0.55 0.12 1" friction="0.9 0.04 0.01" condim="4" conaffinity="1" group="1"/>
    </body>
    """
    env = _make_extra_env(
        l_and_mallet_xml,
        SE3KitchenConfig(n_liquid_beads=0, drawer_yaw_deg=0.0, bowl_pos=(0.64, -0.22)),
    )
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=40)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", width=260, height=195)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)

    # 1. Test L-bracket: box centered around empty midpoint (0.48, -0.11) covering whole L
    l_box = _project_world_point_to_box(rgbd, np.array([0.48, -0.11, 0.018]), half_box_norm=95.0)
    pose_l = synth.synthesize_pose_from_2d_box(rgbd, l_box, affordance_type="top_grasp", proprio=proprio, table_plane=plane)
    assert pose_l.antipodal_fallback_used, "Expected antipodal 6-DoF fallback on non-convex L-bracket!"
    assert pose_l.swept_collision_points == 0, f"Expected collision-free grasp, got {pose_l.swept_collision_points}"
    assert pose_l.gripper_width_m < 0.068

    res_g = prims.approach_and_grasp(pose_l, obstacles=())
    assert res_g.success and res_g.event == PhysicalEvent.SUCCESS, res_g.message
    st = boundary.get_proprioception()
    ev_l, _, _, _, _ = prims._harmonic_transit(
        st.ee_pos + np.array([0.0, 0.0, 0.11]),
        st.ee_rot,
        grip_half_m=prims._held_grip_half_m,
        max_steps=900,
    )
    assert ev_l == PhysicalEvent.SUCCESS
    assert float(env.body_pos("l_bracket")[2]) > 0.075, "Robot failed to physically lift the L-bracket!"

    # 2. Test T-mallet (11.6 cm ungraspable head + 2.6 cm graspable neck handle)
    prims.release_and_clear_view()
    rgbd2 = boundary.capture_rgbd("overhead_cam", width=260, height=195)
    proprio2 = boundary.get_proprioception()
    m_box = _project_world_point_to_box(rgbd2, np.array([0.555, 0.12, 0.022]), half_box_norm=105.0)
    pose_m = synth.synthesize_pose_from_2d_box(
        rgbd2, m_box, affordance_type="top_grasp", proprio=proprio2, table_plane=plane
    )
    assert pose_m.antipodal_fallback_used, "Expected antipodal fallback to find mallet handle neck!"
    assert pose_m.gripper_width_m <= 0.065, f"Picked overly wide section w={pose_m.gripper_width_m:.3f}"
    # Verify synthesized X sits along handle neck (x < 0.560), NOT fat 9.2 x 11.6 cm head center (~0.595)
    assert pose_m.position[0] < 0.560, f"Grasp landed on fat mallet head x={pose_m.position[0]:.3f}"


def test_tight_shelf_overhang_and_rrt_escape_in_live_mujoco() -> None:
    """Floating shelf overhang + tall barrier pillar: 3D overhang clustering + RRT-Connect collision-free reach."""
    shelf_xml = """
    <body name="shelf_unit" pos="0.52 0.03 0.0">
      <!-- Tall tabletop barrier pillar blocking direct sweep + elevated shelf overhang (z = 0.27..0.30 m) -->
      <geom name="shelf_pillar_front" type="box" pos="-0.08 -0.08 0.13" size="0.025 0.025 0.13"
            rgba="0.35 0.28 0.22 1" contype="1" conaffinity="1" group="1"/>
      <geom name="shelf_roof" type="box" pos="0.02 0.04 0.285" size="0.09 0.09 0.015"
            rgba="0.45 0.36 0.26 1" contype="1" conaffinity="1" group="1"/>
    </body>
    """
    cfg = SE3KitchenConfig(
        n_liquid_beads=0,
        drawer_yaw_deg=0.0,
        red_cube_pos=(0.68, -0.26),
        purple_can_pos=(0.68, -0.18),
        pitcher_pos=(0.68, 0.24),
        bowl_pos=(0.68, 0.14),
        divider_center=(0.72, 0.0, 0.055),
    )
    env = _make_extra_env(shelf_xml, cfg)
    env.reset(q_init=np.array([0.45, -0.55, 0.10, -2.20, 0.0, 1.75, 0.785], dtype=np.float64), settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", width=240, height=180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)

    # Target point sits inside/beneath the open low shelf clearance (horizontal +Y approach keeps wrist z < 0.22 m!)
    target_pt = np.array([0.55, 0.06, 0.115], dtype=np.float64)
    obstacles = synth.extract_scene_obstacles(rgbd, proprio, plane, exclude_centers=[target_pt, proprio.ee_pos])

    # 1. Verify true 3D voxel clustering preserved elevated shelf overhang (z_lo > 0.18, not collapsed to table!)
    has_floating_roof = any(abs(o[0] - 0.54) < 0.09 and (o[2] - o[5]) > 0.18 for o in obstacles)
    assert has_floating_roof, f"Floating shelf roof collapsed into floor obstacle or was excluded: {obstacles}"

    # 2. Verify RRT-Connect plans and torque-executes a whole-arm collision-free horizontal reach under shelf
    # Approach axis col 2 = +Y (sliding horizontally beneath the z=0.27m shelf roof)
    R_des = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    shelf_gids = env._collect_body_geom_ids("shelf_unit")
    plan = prims.whole_arm_planner.plan_to_pose(proprio.q, target_pt, R_des, obstacles, table_z=0.0)
    assert plan.success and len(plan.waypoints_q) >= 2, plan.message

    ev, st_end, _, _, _ = prims._execute_joint_waypoints_torque(plan.waypoints_q, target_pt, R_des)
    assert ev == PhysicalEvent.SUCCESS
    assert float(np.linalg.norm(st_end.ee_pos - target_pt)) < 0.030

    # Verify ZERO contacts with shelf_unit occurred anywhere along the arm
    hit_shelf = False
    for ci in range(env.data.ncon):
        g1, g2 = int(env.data.contact[ci].geom1), int(env.data.contact[ci].geom2)
        if (g1 in env.arm_geom_ids and g2 in shelf_gids) or (g2 in env.arm_geom_ids and g1 in shelf_gids):
            hit_shelf = True
    assert not hit_shelf, "Robot arm contacted shelf obstacle during C-space RRT execution!"


def test_live_rgbd_tracker_recovers_mid_flight_target_shift_in_mujoco() -> None:
    """Simulate human sliding target bowl +11.4 cm mid-flight (R4_MidShift style) with zero VLM re-call."""
    cfg = SE3KitchenConfig(
        n_liquid_beads=0,
        drawer_yaw_deg=0.0,
        bowl_pos=(0.58, 0.14),
    )
    env = SE3KitchenEnv(cfg)
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    state = {"turn": 0, "disturbed": False}
    moved_bowl_xy = (0.49, 0.21)  # sqrt(0.09^2 + 0.07^2) = +11.4 cm slide!

    # Trigger human disturbance cleanly once cube is lifted into Phase-2 transit toward bowl
    orig_step = boundary._fn_step_torque

    def _disturb_wrapper(tau_arm: np.ndarray, grip_half: float) -> None:
        orig_step(tau_arm, grip_half)
        if (not state["disturbed"]) and state["turn"] >= 2 and float(env.body_pos("red_cube")[2]) > 0.12:
            env.move_bowl_human_disturbance(moved_bowl_xy)
            state["disturbed"] = True

    boundary._fn_step_torque = _disturb_wrapper

    def mock_vlm(step_idx, rgb, task_prompt, last_telemetry, history):
        state["turn"] += 1
        cur_rgbd = boundary.capture_rgbd("overhead_cam", width=240, height=180)
        if step_idx == 0:
            return VLMPlanDecision(
                reasoning="Grasp the red block.",
                primitive="approach_and_grasp",
                box_yxyx=_project_world_point_to_box(cur_rgbd, env.body_pos("red_cube"), half_box_norm=45.0),
                affordance_type="top_grasp",
            )
        if step_idx == 1:
            # Point strictly at OLD initial bowl spot (0.58, 0.14) before carry starts!
            return VLMPlanDecision(
                reasoning="Carry block and place inside target bowl.",
                primitive="guarded_transport_and_place",
                box_yxyx=_project_world_point_to_box(cur_rgbd, env.bowl_pos + np.array([0, 0, 0.015]), half_box_norm=75.0),
                affordance_type="flat_surface",
            )
        return VLMPlanDecision(reasoning="Task complete.", primitive="DONE")

    agent = ClosedLoopPhysicalReasoner(
        boundary,
        MockVLMBackend(planner_fn=mock_vlm),
        img_width=240,
        img_height=180,
        enable_live_tracking=True,
    )
    trace = agent.run_task("Place the red block inside the bowl.", max_turns=5)

    assert state["disturbed"], "Mid-flight bowl shift perturbation did not trigger!"
    assert trace.status == "DONE"
    red_end = env.body_pos("red_cube")
    dist_moved_bowl = float(np.linalg.norm(red_end[:2] - np.array(moved_bowl_xy)))
    dist_old_spot = float(np.linalg.norm(red_end[:2] - np.array([0.58, 0.14])))
    assert dist_moved_bowl < 0.055, (
        f"Tracker failed to follow +11.4 cm mid-flight bowl shift: red_end={red_end.round(3)}, "
        f"dist_moved={dist_moved_bowl*100:.1f} cm, dist_old={dist_old_spot*100:.1f} cm"
    )


def test_deformable_bent_cable_route_and_snag_guard_in_mujoco() -> None:
    """C-bent articulated MuJoCo cable: geodesic endpoint grasp + safe routing + snag tension abort."""
    # Build a 7-link C-shaped soft flexible cable centered near (0.44, -0.14) whose Euclidean
    # centroid (~0.45, -0.14) lies in empty air inside the U/C bend!
    pts = [
        (0.49, -0.18),
        (0.45, -0.18),
        (0.41, -0.16),
        (0.40, -0.13),
        (0.41, -0.10),
        (0.45, -0.08),
        (0.49, -0.08),
    ]
    links_xml = ['    <body name="cable_root" pos="0.49 -0.18 0.013">', '      <freejoint name="cable_free"/>',
                 '      <inertial mass="0.03" pos="0 0 0" diaginertia="2e-6 2e-6 2e-6"/>',
                 '      <geom type="capsule" fromto="0 0 0 -0.04 0 0" size="0.012" rgba="0.1 0.78 0.88 1" friction="0.7 0.03 0.01" condim="4"/>']
    for k in range(1, len(pts) - 1):
        p_prev = pts[k - 1]
        p_cur = pts[k]
        p_nxt = pts[k + 1]
        rel = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
        seg = (p_nxt[0] - p_cur[0], p_nxt[1] - p_cur[1])
        links_xml.append("  " * k + f'<body name="cable_seg_{k}" pos="{rel[0]:.4f} {rel[1]:.4f} 0">')
        links_xml.append("  " * k + '  <joint type="ball" stiffness="0.04" damping="0.05"/>')
        links_xml.append("  " * k + '  <inertial mass="0.03" pos="0 0 0" diaginertia="2e-6 2e-6 2e-6"/>')
        links_xml.append(
            "  " * k
            + f'  <geom type="capsule" fromto="0 0 0 {seg[0]:.4f} {seg[1]:.4f} 0" size="0.012" '
            'rgba="0.1 0.78 0.88 1" friction="0.7 0.03 0.01" condim="4"/>'
        )
    for k in range(len(pts) - 2, 0, -1):
        links_xml.append("  " * k + "</body>")
    links_xml.append("    </body>")

    env = _make_extra_env(
        "\n".join(links_xml),
        SE3KitchenConfig(
            n_liquid_beads=0,
            drawer_yaw_deg=0.0,
            red_cube_pos=(0.64, 0.22),
            purple_can_pos=(0.64, -0.22),
            pitcher_pos=(0.64, 0.08),
            bowl_pos=(0.64, -0.08),
        ),
    )
    # Start arm cleanly tucked at HOME_Q so overhead_cam sees the entire C-bent cable unoccluded
    env.reset(settle_steps=40)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", width=240, height=180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)

    box = _project_world_point_to_box(rgbd, np.array([0.44, -0.13, 0.013]), half_box_norm=115.0)
    pose_end = synth.synthesize_pose_from_2d_box(
        rgbd,
        box,
        affordance_type="deformable_end",
        proprio=proprio,
        table_plane=plane,
        direction_hint="-y",
    )
    assert pose_end.affordance_type == "deformable_end"
    # Verify synthesized grasp point lies cleanly near one physical cable endpoint (NOT hollow empty interior!)
    dist_tip_a = float(np.linalg.norm(pose_end.position[:2] - np.array([0.47, -0.18])))
    dist_tip_b = float(np.linalg.norm(pose_end.position[:2] - np.array([0.47, -0.08])))
    assert min(dist_tip_a, dist_tip_b) < 0.040, f"Endpoint grasp missed real cable ends: pos={pose_end.position}"

    res_g = prims.approach_and_grasp(
        pose_end,
        obstacles=synth.extract_scene_obstacles(rgbd, proprio, plane, exclude_centers=[pose_end.position, proprio.ee_pos]),
        max_grip_force=42.0,
    )
    assert res_g.success and res_g.event == PhysicalEvent.SUCCESS, res_g.message

    res_r = tension_guarded_deformable_route(
        prims,
        np.array([0.42, -0.22, 0.020]),
        max_tension_n=12.0,
        release_on_place=True,
    )
    assert res_r.success and res_r.event == PhysicalEvent.SUCCESS, res_r.message


def test_dexterous_multifinger_force_closure_and_preslip_mujoco() -> None:
    """Verify K-finger GWS force closure synthesis + 3-finger MuJoCo tactile friction-cone pre-slip guard."""
    # 1. Raw point cloud force-closure synthesis (simulated cylinder surface cloud)
    rng = np.random.default_rng(19)
    thetas = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    zs = np.linspace(0.01, 0.07, 4)
    tt, zz = np.meshgrid(thetas, zs)
    cyl_pts = np.column_stack([0.50 + 0.032 * np.cos(tt.ravel()), 0.05 + 0.032 * np.sin(tt.ravel()), zz.ravel()])
    cyl_pts += rng.normal(0.0, 0.0005, size=cyl_pts.shape)

    mf_synth = MultiFingerGraspSynthesizer(n_fingers=3, mu=0.65)
    plan = mf_synth.synthesize(cyl_pts, np.array([0.0, 0.0, 1.0]), cam_pos=np.array([0.50, 0.05, 0.9]))
    assert plan is not None
    assert plan.force_closure, f"Expected valid 3-finger force closure (sv={plan.gws_min_sv:.3f}, err={plan.wrench_balance_err:.3f})"
    assert plan.contact_points.shape == (3, 3)

    # 2. Live MuJoCo 3-finger tripod gripper holding a suspended cylinder with <force site=/> tactile sensors
    hand_xml = """
    <mujoco>
      <option timestep="0.001" gravity="0 0 -9.81" noslip_iterations="5"/>
      <worldbody>
        <light pos="0 0 2" dir="0 0 -1"/>
        <geom name="floor" type="plane" pos="0 0 0" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
        <!-- 3 radial fingertips with flat rubber contact pads pushing radially onto 15 cm cylinder (r=30 mm) -->
        <body name="f0" pos="0.036 0.0 0.25"><joint name="j0" type="slide" axis="-1 0 0" range="-0.03 0.03" damping="0.4"/><geom type="box" size="0.005 0.012 0.024" friction="0.7 0.02 0.01" condim="4" solref="0.004 1.0"/><site name="s0" pos="-0.005 0 0"/></body>
        <body name="f1" pos="-0.018 0.03118 0.25" quat="0.5 0 0 0.866025"><joint name="j1" type="slide" axis="-1 0 0" range="-0.03 0.03" damping="0.4"/><geom type="box" size="0.005 0.012 0.024" friction="0.7 0.02 0.01" condim="4" solref="0.004 1.0"/><site name="s1" pos="-0.005 0 0"/></body>
        <body name="f2" pos="-0.018 -0.03118 0.25" quat="0.5 0 0 -0.866025"><joint name="j2" type="slide" axis="-1 0 0" range="-0.03 0.03" damping="0.4"/><geom type="box" size="0.005 0.012 0.024" friction="0.7 0.02 0.01" condim="4" solref="0.004 1.0"/><site name="s2" pos="-0.005 0 0"/></body>
        <body name="cyl" pos="0 0 0.25">
          <freejoint name="cyl_free"/>
          <inertial mass="0.35" pos="0 0 0" diaginertia="3e-4 3e-4 2e-4"/>
          <geom name="cyl_geom" type="cylinder" size="0.030 0.075" friction="0.7 0.02 0.01" condim="4" solref="0.004 1.0" rgba="0.9 0.3 0.2 1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="a0" joint="j0" ctrllimited="true" ctrlrange="-30 30"/>
        <motor name="a1" joint="j1" ctrllimited="true" ctrlrange="-30 30"/>
        <motor name="a2" joint="j2" ctrllimited="true" ctrlrange="-30 30"/>
      </actuator>
      <sensor>
        <force name="fs0" site="s0"/><force name="fs1" site="s1"/><force name="fs2" site="s2"/>
      </sensor>
    </mujoco>
    """
    inward_normals = np.array(
        [[-1.0, 0.0, 0.0], [0.5, -0.866025, 0.0], [0.5, 0.866025, 0.0]],
        dtype=np.float64,
    )
    guard = TactileFrictionConeGuard(mu=0.60, safety_factor=1.45, min_normal_force_n=1.8)

    def _run_tripod(use_preslip_guard: bool) -> tuple[float, bool]:
        m = mujoco.MjModel.from_xml_string(hand_xml)
        d = mujoco.MjData(m)
        cyl_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cyl")
        f_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"f{i}"): i for i in range(3)
        }
        saw_incipient = False
        squeeze_cmd = np.full(3, 2.7, dtype=np.float64)  # Holds nominal 3.43 N cleanly, slips under +7.5 N surge
        for step in range(900):
            forces_on_obj = np.zeros((3, 3), dtype=np.float64)
            f_tmp = np.zeros(6, dtype=np.float64)
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1 = int(m.geom_bodyid[c.geom1])
                b2 = int(m.geom_bodyid[c.geom2])
                if b1 == cyl_bid and b2 in f_geoms:
                    mujoco.mj_contactForce(m, d, ci, f_tmp)
                    fc_world = c.frame.reshape(3, 3).T @ (-f_tmp[:3])
                    forces_on_obj[f_geoms[b2]] += fc_world
                elif b2 == cyl_bid and b1 in f_geoms:
                    mujoco.mj_contactForce(m, d, ci, f_tmp)
                    fc_world = c.frame.reshape(3, 3).T @ f_tmp[:3]
                    forces_on_obj[f_geoms[b1]] += fc_world

            # Apply sudden downward +7.5 N payload surge at step >= 220
            d.xfrc_applied[cyl_bid, :] = np.array([0.0, 0.0, -7.5, 0.0, 0.0, 0.0]) if step >= 220 else 0.0

            if use_preslip_guard and step >= 30:
                slip_st = guard.evaluate(forces_on_obj, inward_normals)
                if slip_st.incipient_slip:
                    saw_incipient = True
                req_total = (guard.safety_factor * slip_st.shear_forces_n) / max(guard.mu, 1e-4)
                squeeze_cmd = np.maximum(squeeze_cmd, np.maximum(req_total, 2.7))
            d.ctrl[:] = np.clip(squeeze_cmd, 0.0, 28.0)
            mujoco.mj_step(m, d)
        return float(d.xpos[cyl_bid][2]), saw_incipient

    z_unprotected, _ = _run_tripod(use_preslip_guard=False)
    z_protected, saw_slip = _run_tripod(use_preslip_guard=True)
    assert z_unprotected < 0.10, f"Expected baseline weak squeeze to slip & drop under load surge, z={z_unprotected:.3f}"
    assert saw_slip, "TactileFrictionConeGuard did not flag incipient shear near Coulomb cone!"
    assert z_protected > 0.17, f"Pre-slip normal squeeze boost failed to save cylinder, z={z_protected:.3f}"
    assert z_protected - z_unprotected > 0.09, f"Expected pre-slip squeeze boost to hold significantly higher than unprotected baseline ({z_protected:.3f} vs {z_unprotected:.3f})"


def test_learned_skill_safety_shield_in_mujoco() -> None:
    """Verify SafeSkillShieldExecutor clamps out-of-bounds chunks & trips MIHC force ceiling cleanly."""
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0, drawer_yaw_deg=0.0))
    env.reset(settle_steps=30)
    boundary = RealRobotSensorBoundary(env)

    # 1. Workspace safety clamp blocks reckless -0.40 m downward table dive cleanly
    class _OutOfBoundsDivePolicy:
        policy_name = "oob_dive"

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, *, rgbd, proprio, subgoal, context=None) -> np.ndarray:
            return np.tile(np.array([0.0, 0.0, -0.40, 0.0, 0.0, 0.0, 0.04]), (4, 1))

    shield = SafeSkillShieldExecutor(
        boundary,
        config=ShieldConfig(max_step_pos_m=0.025, unexpected_contact_n=10.0),
    )
    res_oob = shield.run_policy_episode(_OutOfBoundsDivePolicy(), "dive down", max_policy_steps=16)
    assert res_oob.success
    assert float(boundary.get_proprioception().ee_pos[2]) >= 0.020

    # 2. MIHC force ceiling trips EVENT_UNEXPECTED_CONTACT when slamming into stationary drawer cabinet inside workspace
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0, drawer_yaw_deg=0.0))
    # Position arm directly facing the rigid cabinet front at y=0.05, z=0.06 inside workspace bounds
    env.reset(q_init=np.array([0.06, 0.42, 0.05, -2.15, 0.0, 2.55, 0.785], dtype=np.float64), settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    # Drive arm steadily downward/forward (+Y) straight into the rigid wooden drawer housing
    p_start_ee = boundary.get_proprioception().ee_pos.copy()

    class _ObstacleRamPolicy:
        policy_name = "ram_cabinet"

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, *, rgbd, proprio, subgoal, context=None) -> np.ndarray:
            return np.tile(np.array([0.0, 0.06, -0.02, 0.0, 0.0, 0.0, 0.04]), (4, 1))

    shield2 = SafeSkillShieldExecutor(
        boundary,
        config=ShieldConfig(max_step_pos_m=0.025, unexpected_contact_n=7.5),
    )
    res_hit = shield2.run_policy_episode(_ObstacleRamPolicy(), "ram forward", max_policy_steps=30)
    assert res_hit.event == PhysicalEvent.EVENT_UNEXPECTED_CONTACT, f"start_ee={p_start_ee.round(3)}, end_ee={res_hit.end_pos.round(3)}, peak={res_hit.peak_force_n:.1f}"
    assert not res_hit.success
    assert res_hit.peak_force_n >= 7.5
