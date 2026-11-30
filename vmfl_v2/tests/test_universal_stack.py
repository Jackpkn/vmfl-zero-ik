"""Milestone 1 & Milestone 2 Fast CI Verification Suite (< 5s, Zero API Keys, Zero Hardcode).

Verifies:
  1. ``RealRobotSensorBoundary`` structurally blocks ``body_pos``, ``geom_ids``, ``drawer_open_m``,
     etc., and generic VLM prompt contains zero hardcoded object/skill names.
  2. ``RGBDAffordanceSynthesizer`` recovers arbitrary tilted/shifted support planes via RANSAC,
     extracts 3D obstacles purely from raw depth, and synthesizes exact 6-DoF PCA grasp poses.
  3. ``UniversalSE3Primitives`` executes all 4 universal parametric primitives purely through
     ``RealRobotSensorBoundary`` — including unknown +15 deg rotated drawer axis refinement!
  4. ``ClosedLoopPhysicalReasoner`` + ``MockVLMBackend`` triggers a REAL MuJoCo physical
     ``EVENT_JAM`` on a cube-blocked drawer, passes fresh RGB + telemetry back to the VLM,
     removes the blocking cube, and closes the drawer cleanly!
  5. ``VLMReasonerBackend`` pluggable backends (Vertex AI, Gemini API, Qwen2.5-VL, Mock),
     PNG encoding, grid overlay, and JSON parsing.
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # single-thread BLAS before NumPy

import mujoco
import numpy as np
import pytest

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.rgbd_affordance import RGBDAffordanceSynthesizer
from vmfl_v2.sensor_boundary import (
    RealRobotSensorBoundary,
    SanitizedRGBDFrame,
    describe_image_world_axes,
)
from vmfl_v2.universal_primitives import PhysicalEvent, UniversalSE3Primitives
from vmfl_v2.vlm_reasoner import (
    GENERIC_PHYSICAL_REASONER_PROMPT,
    GeminiVisionBackend,
    MockVLMBackend,
    Qwen25VLBackend,
    VLMPlanDecision,
    VertexAIGeminiBackend,
    create_vlm_backend,
    draw_coord_grid_overlay,
    parse_vlm_json_decision,
    rgb_to_png_bytes,
)


def _project_world_point_to_box(
    rgbd: SanitizedRGBDFrame,
    world_pt: np.ndarray,
    half_box_norm: float = 42.0,
) -> tuple[float, float, float, float]:
    """Test-harness helper ONLY (projects a 3D target center along camera rays to simulate VLM 2D box)."""
    h, w = rgbd.depth.shape
    vec_tgt = np.asarray(world_pt, dtype=np.float64) - rgbd.cam_pos
    vec_tgt /= max(float(np.linalg.norm(vec_tgt)), 1e-9)
    rays = rgbd.points_world - rgbd.cam_pos[None, None, :]
    ray_n = np.linalg.norm(rays, axis=-1, keepdims=True)
    unit_rays = rays / np.maximum(ray_n, 1e-9)
    cos_sim = np.where(rgbd.valid_mask, np.sum(unit_rays * vec_tgt[None, None, :], axis=-1), -2.0)
    r, c = np.unravel_index(int(np.argmax(cos_sim)), (h, w))
    yc = (r + 0.5) / h * 1000.0
    xc = (c + 0.5) / w * 1000.0
    return (
        float(np.clip(yc - half_box_norm, 0.0, 999.0)),
        float(np.clip(xc - half_box_norm, 0.0, 999.0)),
        float(np.clip(yc + half_box_norm, 1.0, 1000.0)),
        float(np.clip(xc + half_box_norm, 1.0, 1000.0)),
    )


def test_sensor_boundary_blocks_ground_truth_and_prompt_is_generic() -> None:
    env = SE3KitchenEnv()
    boundary = RealRobotSensorBoundary(env)

    # Structurally blocked ground-truth attributes MUST raise PermissionError
    for attr in (
        "env",
        "data",
        "model",
        "body_pos",
        "body_xpos",
        "geom_ids",
        "drawer_open_m",
        "drawer_handle_pos",
        "bowl_pos",
        "count_liquid_states",
    ):
        with pytest.raises(PermissionError):
            getattr(boundary, attr)

    # Sanitized RGB-D frame has ZERO geom_ids field
    rgbd = boundary.capture_rgbd("overhead_cam", width=120, height=90)
    assert not hasattr(rgbd, "geom_ids")
    assert rgbd.rgb.shape == (90, 120, 3)
    assert rgbd.points_world.shape == (90, 120, 3)

    # Primitives & Reasoner reject raw SE3KitchenEnv
    with pytest.raises(TypeError):
        UniversalSE3Primitives(env)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ClosedLoopPhysicalReasoner(env, MockVLMBackend(plan=[]))  # type: ignore[arg-type]

    # Generic prompt contains ZERO scene-specific object names or hardcoded skill names
    low = GENERIC_PHYSICAL_REASONER_PROMPT.lower()
    for forbidden in (
        "orange",
        "yellow",
        "red cube",
        "blue pitcher",
        "green gem",
        "purple can",
        "glass divider",
        "open_drawer",
        "pick_and_place",
    ):
        assert forbidden not in low, f"Hardcoded token {forbidden!r} leaked into generic VLM prompt!"


def test_rgbd_ransac_plane_obstacles_and_pca_6dof_synthesis() -> None:
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=15.0))
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()

    rgbd = boundary.capture_rgbd("overhead_cam", width=240, height=180)
    proprio = boundary.get_proprioception()

    # 1. RANSAC plane recovery on real MuJoCo raw depth
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)
    assert plane.normal[2] > 0.995
    assert abs(plane.offset) < 0.004
    assert plane.inlier_ratio > 0.45

    # 2. Prove ZERO z > 0.015 hardcoding: shift (+7 cm) and tilt (6 deg) the entire point cloud!
    th = np.deg2rad(6.0)
    R_tilt = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
    shift = np.array([0.0, 0.0, 0.072])
    pts_tilted = (rgbd.points_world.reshape(-1, 3) @ R_tilt.T + shift[None, :]).reshape(rgbd.points_world.shape)
    rgbd_tilted = SanitizedRGBDFrame(
        rgb=rgbd.rgb,
        depth=rgbd.depth,
        points_world=pts_tilted,
        valid_mask=rgbd.valid_mask,
        cam_pos=R_tilt @ rgbd.cam_pos + shift,
        cam_mat=R_tilt @ rgbd.cam_mat,
        fovy_deg=rgbd.fovy_deg,
        camera_name=rgbd.camera_name,
        timestamp_s=rgbd.timestamp_s,
    )
    plane_t = synth.estimate_table_plane_ransac(rgbd_tilted, proprio=None)
    expected_n = R_tilt @ np.array([0.0, 0.0, 1.0])
    assert float(np.dot(plane_t.normal, expected_n)) > 0.999
    assert abs(float(plane_t.signed_height(shift))) < 0.004

    # 3. Live 3D obstacle clustering purely from raw depth (zero geom_ids, zero color masks)
    obstacles = synth.extract_scene_obstacles(rgbd, proprio, plane)
    assert len(obstacles) >= 3
    # Verify fragile geometric detection picks up thin tall divider purely by aspect ratio
    divider_pos = np.array(env.config.divider_center[:2])
    assert any(
        np.linalg.norm(np.array(o[:2]) - divider_pos) < 0.05 for o in obstacles
    ), "Raw-depth obstacle clusterer missed the tabletop divider!"

    # 4. PCA 6-DoF grasp synthesis across all affordance types
    # (a) Solid body_pinch on tabletop cube
    cube_gt = env.body_pos("red_cube")
    cube_box = _project_world_point_to_box(rgbd, cube_gt, half_box_norm=50.0)
    pose_cube = synth.synthesize_pose_from_2d_box(rgbd, cube_box, "body_pinch", proprio=proprio, table_plane=plane)
    assert float(np.linalg.norm(pose_cube.position[:2] - cube_gt[:2])) < 0.012
    assert 0.018 <= pose_cube.position[2] <= 0.045
    assert 0.040 <= pose_cube.gripper_width_m <= 0.080

    # (b) Articulated handle_pull on +15 deg rotated handle bar
    handle_gt = env.drawer_handle_pos
    handle_box = _project_world_point_to_box(rgbd, handle_gt, half_box_norm=36.0)
    pose_handle = synth.synthesize_pose_from_2d_box(
        rgbd, handle_box, "handle_pull", proprio=proprio, table_plane=plane, direction_hint="-y"
    )
    assert float(np.linalg.norm(pose_handle.position[:2] - handle_gt[:2])) < 0.015
    assert abs(pose_handle.position[2] - handle_gt[2]) < 0.015
    # Verify jaw opening axis (col 1) aligns across the thin bar axis (~[-sin15, -cos15, 0])
    dyaw = np.deg2rad(15.0)
    true_bar_minor = np.array([np.sin(dyaw), -np.cos(dyaw), 0.0])
    assert abs(float(np.dot(pose_handle.rotation[:, 1], true_bar_minor))) > 0.85

    # (c) Hollow rim_grasp on pitcher AND wide bowl
    pitcher_gt = env.body_pos("blue_pitcher") + np.array([0.0, 0.0, 0.04])
    pitcher_box = _project_world_point_to_box(rgbd, pitcher_gt, half_box_norm=55.0)
    pose_rim = synth.synthesize_pose_from_2d_box(rgbd, pitcher_box, "rim_grasp", proprio=proprio, table_plane=plane)
    assert float(np.linalg.norm(pose_rim.position[:2] - pitcher_gt[:2])) < 0.018
    assert pose_rim.position[2] > 0.035

    bowl_gt = env.bowl_pos + np.array([0.0, 0.0, 0.025])
    bowl_box = _project_world_point_to_box(rgbd, bowl_gt, half_box_norm=90.0)
    pose_bowl_rim = synth.synthesize_pose_from_2d_box(rgbd, bowl_box, "rim_grasp", proprio=proprio, table_plane=plane)
    # Bowl diameter (~13.6 cm) > Panda 8 cm jaws -> radial rim pinch sits on the rim perimeter!
    r_from_center = float(np.linalg.norm(pose_bowl_rim.position[:2] - bowl_gt[:2]))
    assert 0.040 <= r_from_center <= 0.080

    # (d) Flat surface placement
    coaster_pt = np.array([0.34, -0.22, 0.002])
    coaster_box = _project_world_point_to_box(rgbd, coaster_pt, half_box_norm=45.0)
    pose_surf = synth.synthesize_pose_from_2d_box(rgbd, coaster_box, "flat_surface", proprio=proprio, table_plane=plane)
    assert abs(pose_surf.position[2]) < 0.008
    assert pose_surf.approach_vector[2] < -0.95


def test_universal_primitives_angled_drawer_and_pick_place_and_pour() -> None:
    # Unknown +15 deg yaw drawer! Controller receives ONLY coarse -Y direction.
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=15.0))
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", width=200, height=150)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)

    # 1. Primitive 1 + Primitive 2: Approach, grasp handle & slide unknown +15 deg rotated drawer!
    handle_box = _project_world_point_to_box(rgbd, env.drawer_handle_pos, half_box_norm=36.0)
    pose_h = synth.synthesize_pose_from_2d_box(
        rgbd, handle_box, "handle_pull", proprio=proprio, table_plane=plane, direction_hint="-y"
    )
    res_g = prims.approach_and_grasp(pose_h, obstacles=())
    assert res_g.success and res_g.event == PhysicalEvent.SUCCESS

    res_s = prims.constrained_slide(
        axis_vec=[0.0, -1.0, 0.0],  # intentionally 15 deg off true rail!
        distance=0.10,
        max_force=24.0,
        release_at_end=True,
    )
    assert res_s.success and res_s.event == PhysicalEvent.SUCCESS
    assert env.drawer_open_m > 0.075, f"Drawer only opened {env.drawer_open_m*100:.1f} cm"
    # Verify online MIHC axis refinement rotated toward true (+15 deg => [+sin15, -cos15, 0])!
    true_axis = np.array([np.sin(np.deg2rad(15.0)), -np.cos(np.deg2rad(15.0)), 0.0])
    assert res_s.refined_axis is not None
    assert float(np.dot(res_s.refined_axis, true_axis)) > 0.985, (
        f"Refined axis {res_s.refined_axis} did not converge toward true {true_axis}"
    )

    # 2. Primitive 1 + Primitive 3: Pick red cube & guarded transport + 2 N touchdown place on coaster
    prims.release_and_clear_view()
    rgbd2 = boundary.capture_rgbd("overhead_cam", width=200, height=150)
    proprio2 = boundary.get_proprioception()
    plane2 = synth.estimate_table_plane_ransac(rgbd2, proprio2)

    cube_start = env.body_pos("red_cube").copy()
    cube_box = _project_world_point_to_box(rgbd2, cube_start, half_box_norm=48.0)
    pose_c = synth.synthesize_pose_from_2d_box(rgbd2, cube_box, "body_pinch", proprio=proprio2, table_plane=plane2)
    res_gc = prims.approach_and_grasp(pose_c, obstacles=())
    assert res_gc.success and res_gc.event == PhysicalEvent.SUCCESS

    target_xy = np.array([0.34, -0.22, 0.002])
    coaster_box = _project_world_point_to_box(rgbd2, target_xy, half_box_norm=42.0)
    pose_dst = synth.synthesize_pose_from_2d_box(rgbd2, coaster_box, "flat_surface", proprio=proprio2, table_plane=plane2)
    res_tp = prims.guarded_transport_and_place(pose_dst, upright_lock=True, touchdown_force=2.0)
    assert res_tp.success and res_tp.event == PhysicalEvent.SUCCESS
    assert res_tp.estimated_payload_n > 2.0, f"MIHC failed to sense 0.34kg payload: {res_tp.estimated_payload_n:.2f} N"
    cube_end = env.body_pos("red_cube")
    assert float(np.linalg.norm(cube_end[:2] - target_xy[:2])) < 0.055, (
        f"Cube ended at {cube_end[:2]}, expected near {target_xy[:2]}"
    )

    # 3. Primitive 4: pivot_and_pour executes smooth SO(3) tilt cleanly
    res_pour = prims.pivot_and_pour(
        axis_point=np.array([0.46, 0.06, 0.24]),
        angle_rad=1.20,
        rate=1.4,
        hold_time_s=0.12,
    )
    assert res_pour.success and res_pour.event == PhysicalEvent.SUCCESS


def test_closed_loop_real_event_jam_and_vlm_causal_recovery() -> None:
    """Real MuJoCo EVENT_JAM (cube stacked inside open drawer hits cabinet top lip) -> VLM removes it -> closes drawer!"""
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0, n_liquid_beads=0))

    # Set up physical jammed scene: drawer starts open 0.065 m with red_cube sitting on top of
    # green_gem inside the open tray (combined height ~92 mm > 79 mm cabinet top lip).
    # Start arm in camera-clear observation posture so overhead RGB-D sees the full handle unoccluded.
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=20)
    env.data.qpos[env.drawer_qpos_adr] = 0.085
    mujoco.mj_forward(env.model, env.data)
    tray_c = env.drawer_interior_pos.copy()

    gem_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "green_gem_free")
    gem_adr = int(env.model.jnt_qposadr[gem_jnt])
    env.data.qpos[gem_adr : gem_adr + 3] = np.array([tray_c[0], tray_c[1] - 0.015, 0.033])
    env.data.qpos[gem_adr + 3 : gem_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

    red_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    red_adr = int(env.model.jnt_qposadr[red_jnt])
    # Place blocking cube right between drawer_front and cabinet top overhang so closure physically JAMS!
    env.data.qpos[red_adr : red_adr + 3] = np.array([tray_c[0], tray_c[1] - 0.015, 0.080])
    env.data.qpos[red_adr + 3 : red_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    boundary = RealRobotSensorBoundary(env)
    state = {"phase": "try_close_grasp", "saw_jam": False}

    def reactive_mock_vlm(step_idx, rgb, task_prompt, last_telemetry, history):
        # Capture fresh RGB-D geometry box using ONLY current camera view (simulating VLM 2D pointing)
        cur_rgbd = boundary.capture_rgbd("overhead_cam", width=200, height=150)

        # React directly to REAL 1 kHz MIHC EVENT_JAM telemetry on the obstructed drawer!
        if last_telemetry is not None and last_telemetry.get("event") == "EVENT_JAM" and not state["saw_jam"]:
            state["saw_jam"] = True
            state["phase"] = "recover_pull_back"

        ph = state["phase"]
        if ph == "try_close_grasp":
            state["phase"] = "try_close_push"
            return VLMPlanDecision(
                reasoning="Grasp the protruding handle to push the drawer closed.",
                primitive="approach_and_grasp",
                box_yxyx=_project_world_point_to_box(cur_rgbd, env.drawer_handle_pos, half_box_norm=30.0),
                affordance_type="handle_pull",
                direction="+y",
            )
        if ph == "try_close_push":
            state["phase"] = "done"
            return VLMPlanDecision(
                reasoning="Push drawer closed along +Y with 18 N jam ceiling.",
                primitive="constrained_slide",
                direction="+y",
                params={"distance": 0.065, "max_force": 18.0, "release_at_end": False},
            )
        if ph == "recover_pull_back":
            state["phase"] = "recover_release"
            return VLMPlanDecision(
                reasoning="EVENT_JAM occurred because the stacked top block wedged against the cabinet ceiling lip. Pull drawer back 5.5 cm first to free clearance!",
                primitive="constrained_slide",
                direction="-y",
                params={"distance": 0.055, "max_force": 22.0, "release_at_end": True},
            )
        if ph == "recover_release":
            state["phase"] = "recover_grasp_blocker"
            return VLMPlanDecision(
                reasoning="Retract arm to clear overhead view of the exposed blocking block.",
                primitive="release_and_clear",
            )
        if ph == "recover_grasp_blocker":
            state["phase"] = "recover_relocate_blocker"
            return VLMPlanDecision(
                reasoning="Grasp the blocking top block inside the open drawer across its unblocked X faces.",
                primitive="approach_and_grasp",
                box_yxyx=_project_world_point_to_box(cur_rgbd, env.body_pos("red_cube"), half_box_norm=42.0),
                affordance_type="body_pinch",
                direction="+x",
            )
        if ph == "recover_relocate_blocker":
            state["phase"] = "retry_clear_view"
            return VLMPlanDecision(
                reasoning="Move the blocking block onto the clear tabletop area.",
                primitive="guarded_transport_and_place",
                box_yxyx=_project_world_point_to_box(cur_rgbd, np.array([0.36, -0.18, 0.002]), half_box_norm=48.0),
                affordance_type="flat_surface",
                params={"upright_lock": True, "touchdown_force": 2.0, "release_on_place": True},
            )
        if ph == "retry_clear_view":
            state["phase"] = "retry_grasp_handle"
            return VLMPlanDecision(
                reasoning="Retract to clear overhead camera view before re-grasping drawer handle.",
                primitive="release_and_clear",
            )
        if ph == "retry_grasp_handle":
            state["phase"] = "retry_push_closed"
            return VLMPlanDecision(
                reasoning="Obstruction cleared; re-grasp handle to close drawer.",
                primitive="approach_and_grasp",
                box_yxyx=_project_world_point_to_box(cur_rgbd, env.drawer_handle_pos, half_box_norm=30.0),
                affordance_type="handle_pull",
                direction="+y",
            )
        if ph == "retry_push_closed":
            state["phase"] = "done"
            return VLMPlanDecision(
                reasoning="Push drawer smoothly closed along +Y now that ceiling clearance is free.",
                primitive="constrained_slide",
                direction="+y",
                params={"distance": 0.135, "max_force": 22.0, "release_at_end": True},
            )
        return VLMPlanDecision(reasoning="Drawer is visibly closed and obstacle removed.", primitive="DONE")

    backend = MockVLMBackend(planner_fn=reactive_mock_vlm)
    agent = ClosedLoopPhysicalReasoner(boundary, backend, img_width=200, img_height=150)
    trace = agent.run_task("Close the drawer cleanly.", max_turns=12)

    assert state["saw_jam"], "Expected REAL MuJoCo EVENT_JAM from stacked cube hitting cabinet lip!"
    assert "EVENT_JAM" in trace.interrupts_encountered
    assert trace.status == "DONE"
    assert env.drawer_open_m < 0.015, f"Drawer failed to close after recovery: open={env.drawer_open_m*100:.1f} cm"
    assert env.body_pos("red_cube")[1] < 0.0, "Blocking cube was not moved out of drawer!"


def test_vlm_backends_png_overlay_and_json_parser() -> None:
    rgb = np.full((60, 80, 3), 120, dtype=np.uint8)
    grid = draw_coord_grid_overlay(rgb)
    assert grid.shape == rgb.shape and grid.dtype == np.uint8
    png = rgb_to_png_bytes(grid)
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 100

    fenced = """```json
    {
      "reasoning": "Grasp handle bar",
      "primitive": "approach_and_grasp",
      "box_yxyx": [250, 680, 290, 720],
      "affordance_type": "handle_pull",
      "direction": "-y",
      "params": {"max_grip_force": 40.0}
    }
    ```"""
    dec = parse_vlm_json_decision(fenced)
    assert dec.primitive == "approach_and_grasp"
    assert dec.box_yxyx == (250.0, 680.0, 290.0, 720.0)
    assert dec.affordance_type == "handle_pull"
    assert dec.params["max_grip_force"] == 40.0

    # Verify all 4 pluggable backend classes instantiate cleanly via factory
    assert isinstance(create_vlm_backend("vertex"), VertexAIGeminiBackend)
    assert isinstance(create_vlm_backend("gemini"), GeminiVisionBackend)
    assert isinstance(create_vlm_backend("qwen"), Qwen25VLBackend)
    assert isinstance(create_vlm_backend("mock", mock_plan=[]), MockVLMBackend)

    # Verify dynamic camera axis description has no hardcoded angles
    env = SE3KitchenEnv()
    rgbd = RealRobotSensorBoundary(env).capture_rgbd("overhead_cam", width=80, height=60)
    axes = describe_image_world_axes(rgbd)
    assert "DOWN" in axes["+X"] and "RIGHT" in axes["+Y"]
