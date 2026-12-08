"""Comprehensive Tests for System Upgrades (SoM, Scene Memory, Hinge, Spiral Insert, Inspect, Multi-VLM).

Verifies all 6 zero-hardcode system upgrades:
  1. 3D Set-of-Mark (SoM) tagging, non-mutating overlay rendering, and ``target_id`` grasping.
  2. Persistent 3D Scene Memory object permanence across grasp, placement, and occlusion.
  3. ``constrained_hinge`` (real MuJoCo hinged door arc + rotary knob twist + ``EVENT_JAM``).
  4. ``spiral_insert`` (real MuJoCo peg-in-hole with 8 mm initial XY misalignment).
  5. ``inspect_viewpoint`` (real MuJoCo eye-in-hand ``wrist_cam`` capture & next-turn fusion).
  6. Wrist-branch 180-deg symmetry selection + Anthropic Claude & OpenAI-compatible VLM backends.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import mujoco
import numpy as np
import pytest

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.esdf_grid import extract_obb_obstacles_from_points
from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv, build_se3_kitchen_xml
from vmfl_v2.rgbd_affordance import GraspPose6D, RGBDAffordanceSynthesizer
from vmfl_v2.scene_memory import PersistentSceneMemory
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.som_overlay import SoMDetection, build_som_detections, draw_som_overlay
from vmfl_v2.universal_primitives import PhysicalEvent, UniversalSE3Primitives
from vmfl_v2.vlm_reasoner import (
    AmazonBedrockVLMBackend,
    AnthropicClaudeBackend,
    GENERIC_PHYSICAL_REASONER_PROMPT,
    MockVLMBackend,
    OpenAICompatibleVLMBackend,
    VLMPlanDecision,
    create_vlm_backend,
    parse_vlm_json_decision,
)


def _make_augmented_kitchen_env(extra_worldbody_xml: str) -> SE3KitchenEnv:
    """Build a real ``SE3KitchenEnv`` with a clear center test bay + injected MuJoCo fixtures."""
    cfg = SE3KitchenConfig(
        drawer_yaw_deg=0.0,
        pitcher_pos=(0.66, -0.30),
        bowl_pos=(0.66, 0.30),
        drawer_pos=(0.30, 0.34),
        red_cube_pos=(0.66, -0.18),
        purple_can_pos=(0.66, 0.18),
        divider_center=(0.74, -0.34, 0.055),
    )
    xml = build_se3_kitchen_xml(cfg)
    assert "</worldbody>" in xml
    xml_aug = xml.replace("</worldbody>", extra_worldbody_xml + "\n  </worldbody>", 1)
    with patch("vmfl_v2.kitchen_env.build_se3_kitchen_xml", return_value=xml_aug):
        env = SE3KitchenEnv(cfg)
    env.reset(settle_steps=40)
    return env


# ---------------------------------------------------------------------------
# 1. Set-of-Mark (SoM) Overlay & target_id Resolution
# ---------------------------------------------------------------------------

def test_som_overlay_non_mutating_and_target_id_grasp() -> None:
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0))
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=40)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()

    rgbd = boundary.capture_rgbd("overhead_cam", width=320, height=240)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)
    fg_pts, _ = synth.extract_foreground_points(rgbd, proprio, plane)
    obbs, _ = extract_obb_obstacles_from_points(fg_pts, pad_m=0.006)
    dets = build_som_detections(rgbd, obbs)
    assert len(dets) >= 3, f"Expected >= 3 SoM foreground detections, got {len(dets)}"

    raw_copy = rgbd.rgb.copy()
    overlay = draw_som_overlay(rgbd.rgb, dets)
    assert np.array_equal(rgbd.rgb, raw_copy), "draw_som_overlay must NEVER mutate raw rgbd.rgb!"
    assert not np.array_equal(overlay, raw_copy), "draw_som_overlay should render visible numbered badges."

    # Pick the red cube's SoM ID strictly from observed detection position (default red_cube at 0.36, -0.10)
    # and run ClosedLoopPhysicalReasoner emitting ONLY target_id (box_yxyx=None)!
    target_det = min(dets, key=lambda d: float(np.linalg.norm(d.center_xyz[:2] - np.array([0.36, -0.10]))))
    backend = MockVLMBackend(
        plan=[
            VLMPlanDecision(
                reasoning=f"Grasp foreground object [{target_det.mark_id}] by Set-of-Mark ID only.",
                primitive="approach_and_grasp",
                target_id=target_det.mark_id,
                box_yxyx=None,
                affordance_type="top_grasp",
            ),
            VLMPlanDecision(reasoning="Grasp succeeded.", primitive="DONE"),
        ]
    )
    agent = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        img_width=320,
        img_height=240,
        enable_auto_extrinsic_cal=False,
        enable_som_overlay=True,
    )
    trace = agent.run_task("Pick up the marked block.", max_turns=4)
    assert trace.status == "DONE"
    assert len(backend.calls) >= 2
    assert len(backend.calls[0]["som_detections"]) >= 3
    assert trace.turns[0].execution is not None
    assert trace.turns[0].execution.event == PhysicalEvent.SUCCESS
    # Scene memory should record the grasped object as held on turn 1!
    assert any(rec["status"] == "held" for rec in backend.calls[1]["scene_memory"])


# ---------------------------------------------------------------------------
# 2. Persistent 3D Scene Memory (Object Permanence)
# ---------------------------------------------------------------------------

def test_persistent_scene_memory_object_permanence() -> None:
    mem = PersistentSceneMemory()
    det_a = SoMDetection(
        mark_id=1,
        box_yxyx=(300.0, 300.0, 380.0, 380.0),
        center_xyz=np.array([0.48, -0.10, 0.025]),
        extent_xyz=np.array([0.045, 0.045, 0.045]),
        top_z_m=0.048,
        mean_rgb=(210, 40, 40),
        n_points=120,
    )
    det_b = SoMDetection(
        mark_id=2,
        box_yxyx=(500.0, 500.0, 600.0, 600.0),
        center_xyz=np.array([0.52, 0.14, 0.040]),
        extent_xyz=np.array([0.070, 0.070, 0.080]),
        top_z_m=0.080,
        mean_rgb=(30, 90, 220),
        n_points=240,
    )
    ee_home = np.array([0.30, 0.0, 0.35])
    mem.update_from_detections(0, [det_a, det_b], holding_likely=False, ee_pos=ee_home)
    assert len(mem.records) == 2

    # Grasp det_a -> should transition to held
    mid_a = mem.record_grasp(0, det_a.center_xyz)
    assert mid_a is not None
    mem.update_from_detections(1, [det_b], holding_likely=True, ee_pos=np.array([0.45, 0.05, 0.22]))
    summary_held = mem.summarize_for_prompt()
    assert any(r["mem_id"] == mid_a and r["status"] == "held" for r in summary_held)

    # Place det_a inside a drawer at (0.35, 0.24, 0.03), then close drawer so det_a vanishes!
    drawer_xyz = np.array([0.35, 0.24, 0.030])
    mem.record_placement(2, drawer_xyz, context="guarded_transport_and_place")
    mem.update_from_detections(3, [det_b], holding_likely=False, ee_pos=ee_home)
    summary_hidden = mem.summarize_for_prompt()
    hidden = [r for r in summary_hidden if r["mem_id"] == mid_a]
    assert len(hidden) == 1
    assert hidden[0]["status"] == "occluded_or_contained"
    assert np.allclose(hidden[0]["last_xyz_m"], [0.35, 0.24, 0.03], atol=0.002)


# ---------------------------------------------------------------------------
# 3. constrained_hinge (Real MuJoCo Hinged Door Arc + Rotary Knob + EVENT_JAM)
# ---------------------------------------------------------------------------

def test_constrained_hinge_door_arc_and_jam_real_mujoco() -> None:
    # Vertical hinged cabinet door: pivot at (0.36, -0.02), door extends +X by 0.14 m,
    # vertical graspable handle post at local (0.125, -0.018, 0.085).
    # Swinging CCW around +Z (axis="0 0 1") sweeps handle toward +Y (then curving -X) -> wait:
    # Actually pivot at (0.36, 0.08), handle at local (0.13, 0.0, 0.09) -> world (0.49, 0.08, 0.09).
    # Rotating CW around -Z (axis="0 0 -1", range="0 1.45") swings handle toward -Y then -X cleanly inside Panda reach!
    door_xml = """
    <body name="test_hinged_door_frame" pos="0.36 0.08 0.0">
      <geom name="hinge_post" type="cylinder" pos="0 0 0.075" size="0.008 0.075"
            rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0" group="1"/>
      <body name="test_hinged_door" pos="0 0 0">
        <joint name="test_door_hinge" type="hinge" axis="0 0 -1" range="0 1.45"
               damping="0.16" frictionloss="0.04" armature="0.01"/>
        <inertial pos="0.072 0 0.068" mass="0.35" diaginertia="0.0012 0.0012 0.0015"/>
        <geom name="door_leaf" type="box" pos="0.072 0 0.068" size="0.058 0.006 0.060"
              rgba="0.58 0.42 0.26 1" contype="1" conaffinity="1" group="1"/>
        <geom name="door_handle_stem" type="box" pos="0.122 -0.022 0.105" size="0.006 0.016 0.006"
              rgba="0.72 0.38 0.08 1" contype="0" conaffinity="0" group="1"/>
        <geom name="door_handle_bar" type="box" pos="0.122 -0.042 0.105" size="0.010 0.010 0.032"
              friction="2.6 0.08 0.01" condim="4" rgba="0.96 0.48 0.08 1"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>
    """
    env = _make_augmented_kitchen_env(door_xml)
    door_jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "test_door_hinge")
    door_qadr = int(env.model.jnt_qposadr[door_jid])

    boundary = RealRobotSensorBoundary(env)
    prims = UniversalSE3Primitives(boundary)

    # Grasp the protruding vertical handle bar cleanly (clear of door leaf!)
    handle_pos = np.array([0.482, 0.038, 0.112], dtype=np.float64)
    R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    grasp_pose = GraspPose6D(
        position=handle_pos,
        rotation=R_top,
        approach_vector=np.array([0.0, 0.0, -1.0]),
        gripper_width_m=0.056,
        affordance_type="top_grasp",
        object_extent_xyz=np.array([0.020, 0.020, 0.064]),
        object_top_z=0.137,
        n_points=40,
        confidence=1.0,
    )
    res_g = prims.approach_and_grasp(grasp_pose, max_grip_force=50.0)
    assert res_g.event == PhysicalEvent.SUCCESS, f"Failed to grasp door handle: {res_g.message}"

    # Swing the hinged door using an intentionally imperfect radius hint (0.22 m vs true ~0.127 m!)
    res_h = prims.constrained_hinge(
        hinge_axis_world=np.array([0.0, 0.0, -1.0]),
        tangent_hint=np.array([0.0, -1.0, 0.0]),
        sweep_angle_rad=0.90,
        radius_hint_m=0.20,
        max_force=22.0,
        angular_speed=0.65,
    )
    door_angle_rad = float(env.data.qpos[door_qadr])
    assert res_h.event == PhysicalEvent.SUCCESS, f"Expected door hinge SUCCESS, got {res_h.event}: {res_h.message}"
    assert door_angle_rad >= 0.72, f"Door should have swung open > 41 deg, got {math.degrees(door_angle_rad):.1f} deg"

    # Now try pushing PAST the physical 0.0 rad closed hard stop -> must trigger EVENT_JAM!
    # First swing back cleanly to closed (0 rad), then push further into closed stop with low max_force
    res_close = prims.constrained_hinge(
        hinge_axis_world=np.array([0.0, 0.0, 1.0]),
        tangent_hint=np.array([0.4, 0.9, 0.0]),
        sweep_angle_rad=1.55,
        radius_hint_m=0.13,
        max_force=14.0,
        angular_speed=0.70,
    )
    assert res_close.event == PhysicalEvent.EVENT_JAM, (
        f"Pushing past closed hard stop should trigger EVENT_JAM, got {res_close.event}: {res_close.message}"
    )


def test_constrained_hinge_rotary_knob_real_mujoco() -> None:
    knob_xml = """
    <body name="test_knob_base" pos="0.46 -0.02 0.0">
      <geom name="knob_pedestal" type="cylinder" pos="0 0 0.025" size="0.032 0.025"
            rgba="0.35 0.35 0.40 1" contype="1" conaffinity="1" group="1"/>
      <body name="test_knob" pos="0 0 0.052">
        <joint name="test_knob_hinge" type="hinge" axis="0 0 1" range="-2.5 2.5"
               damping="0.06" frictionloss="0.015" armature="0.005"/>
        <inertial pos="0 0 0.022" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="knob_grip" type="box" pos="0 0 0.022" size="0.011 0.022 0.022"
              friction="2.6 0.08 0.01" condim="4" rgba="0.92 0.25 0.25 1"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>
    """
    env = _make_augmented_kitchen_env(knob_xml)
    knob_jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "test_knob_hinge")
    knob_qadr = int(env.model.jnt_qposadr[knob_jid])

    boundary = RealRobotSensorBoundary(env)
    prims = UniversalSE3Primitives(boundary)

    R_top = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    grasp_pose = GraspPose6D(
        position=np.array([0.46, -0.02, 0.076], dtype=np.float64),
        rotation=R_top,
        approach_vector=np.array([0.0, 0.0, -1.0]),
        gripper_width_m=0.058,
        affordance_type="top_grasp",
        object_extent_xyz=np.array([0.022, 0.044, 0.044]),
        object_top_z=0.096,
        n_points=30,
        confidence=1.0,
    )
    res_g = prims.approach_and_grasp(grasp_pose, max_grip_force=50.0)
    assert res_g.event == PhysicalEvent.SUCCESS, f"Failed to grasp knob: {res_g.message}"

    res_t = prims.constrained_hinge(
        hinge_axis_world=np.array([0.0, 0.0, 1.0]),
        sweep_angle_rad=1.05,
        radius_hint_m=0.0,
        max_force=20.0,
        angular_speed=0.75,
        release_at_end=True,
    )
    knob_ang = float(env.data.qpos[knob_qadr])
    assert res_t.event == PhysicalEvent.SUCCESS, f"Rotary twist failed: {res_t.message}"
    assert knob_ang >= 0.85, f"Expected knob twist >= 48 deg, got {math.degrees(knob_ang):.1f} deg"


# ---------------------------------------------------------------------------
# 4. spiral_insert (Real MuJoCo Peg-in-Hole with 8 mm Initial XY Misalignment)
# ---------------------------------------------------------------------------

def test_spiral_insert_misaligned_peg_in_hole_real_mujoco() -> None:
    # Free vertical cylindrical peg (radius=11 mm, height=76 mm) at (0.44, -0.14)
    # and a tight 4-wall square socket (inner width=28 mm -> 3 mm radial clearance, depth=38 mm) at (0.50, 0.04).
    peg_socket_xml = """
    <body name="test_peg" pos="0.44 -0.14 0.038">
      <freejoint name="test_peg_free"/>
      <inertial pos="0 0 0" mass="0.14" diaginertia="0.00009 0.00009 0.00002"/>
      <geom name="test_peg_geom" type="cylinder" size="0.011 0.038"
            friction="0.9 0.04 0.01" condim="4" rgba="0.15 0.72 0.92 1"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>
    <body name="test_socket" pos="0.50 0.04 0.0">
      <!-- 4 walls forming 28 mm x 28 mm inner cavity (inner half=0.014, wall half=0.016, center offset=0.030) -->
      <geom name="sock_w_px" type="box" pos="0.030 0 0.020" size="0.016 0.046 0.020"
            friction="0.18 0.01 0.005" rgba="0.35 0.35 0.38 1" contype="1" conaffinity="1" group="1"/>
      <geom name="sock_w_nx" type="box" pos="-0.030 0 0.020" size="0.016 0.046 0.020"
            friction="0.18 0.01 0.005" rgba="0.35 0.35 0.38 1" contype="1" conaffinity="1" group="1"/>
      <geom name="sock_w_py" type="box" pos="0 0.030 0.020" size="0.014 0.016 0.020"
            friction="0.18 0.01 0.005" rgba="0.35 0.35 0.38 1" contype="1" conaffinity="1" group="1"/>
      <geom name="sock_w_ny" type="box" pos="0 -0.030 0.020" size="0.014 0.016 0.020"
            friction="0.18 0.01 0.005" rgba="0.35 0.35 0.38 1" contype="1" conaffinity="1" group="1"/>
    </body>
    """
    env = _make_augmented_kitchen_env(peg_socket_xml)
    peg_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "test_peg")
    boundary = RealRobotSensorBoundary(env)
    prims = UniversalSE3Primitives(boundary)

    # Grasp upper portion of peg cleanly
    R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    grasp_pose = GraspPose6D(
        position=np.array([0.44, -0.14, 0.056], dtype=np.float64),
        rotation=R_top,
        approach_vector=np.array([0.0, 0.0, -1.0]),
        gripper_width_m=0.056,
        affordance_type="top_grasp",
        object_extent_xyz=np.array([0.022, 0.022, 0.076]),
        object_top_z=0.076,
        n_points=30,
        confidence=1.0,
    )
    res_g = prims.approach_and_grasp(grasp_pose, max_grip_force=55.0)
    assert res_g.event == PhysicalEvent.SUCCESS, f"Failed to grasp peg: {res_g.message}"

    # Intentionally misalign the vision socket estimate by (+8 mm, -5 mm) = 9.4 mm error (wider than 3 mm bore margin!)
    misaligned_socket_pose = GraspPose6D(
        position=np.array([0.508, 0.035, 0.042], dtype=np.float64),
        rotation=R_top,
        approach_vector=np.array([0.0, 0.0, -1.0]),
        gripper_width_m=0.056,
        affordance_type="flat_surface",
        object_extent_xyz=np.array([0.09, 0.09, 0.04]),
        object_top_z=0.040,
        n_points=50,
        confidence=1.0,
    )
    res_ins = prims.spiral_insert(
        misaligned_socket_pose,
        search_radius_m=0.020,
        insert_depth_m=0.020,
        max_force=18.0,
        down_force_n=5.0,
        release_on_insert=True,
    )
    peg_pos = env.data.xpos[peg_bid].copy()
    xy_err = float(np.linalg.norm(peg_pos[:2] - np.array([0.50, 0.04])))
    assert res_ins.event == PhysicalEvent.SUCCESS, f"spiral_insert failed: {res_ins.message}"
    assert xy_err < 0.012, f"Peg did not land inside socket bore (xy_err={xy_err*1000:.1f} mm, pos={peg_pos})"
    assert peg_pos[2] < 0.050, f"Peg did not seat deeply into socket (z={peg_pos[2]*1000:.1f} mm)"


# ---------------------------------------------------------------------------
# 5. inspect_viewpoint (Real MuJoCo Eye-in-Hand wrist_cam + Next-Turn Fusion)
# ---------------------------------------------------------------------------

def test_inspect_viewpoint_eye_in_hand_wrist_cam_fusion() -> None:
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=10.0))
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=40)
    boundary = RealRobotSensorBoundary(env)
    backend = MockVLMBackend(
        plan=[
            VLMPlanDecision(
                reasoning="Move wrist camera closer to inspect the tabletop workspace.",
                primitive="inspect_viewpoint",
                params={"look_at_xyz": [0.46, 0.0, 0.04], "standoff_m": 0.22, "elev_deg": 55.0},
            ),
            VLMPlanDecision(reasoning="Close-up wrist frame inspected.", primitive="DONE"),
        ]
    )
    agent = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        img_width=240,
        img_height=180,
        enable_auto_extrinsic_cal=False,
    )
    trace = agent.run_task("Inspect the center of the table closely.", max_turns=4)
    assert trace.status == "DONE"
    assert trace.turns[0].execution is not None
    assert trace.turns[0].execution.event == PhysicalEvent.SUCCESS
    assert len(backend.calls) == 2
    assert backend.calls[1]["aux_rgb_shape"] == (180, 240, 3)
    assert "WRIST CAMERA CLOSE-UP" in str(backend.calls[1]["aux_label"])


# ---------------------------------------------------------------------------
# 6. Wrist-Branch 180-deg Symmetry + Multi-Provider Frontier VLM Backends
# ---------------------------------------------------------------------------

def test_wrist_branch_symmetry_selects_higher_joint7_margin() -> None:
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0))
    env.reset(settle_steps=20)
    boundary = RealRobotSensorBoundary(env)
    prims = UniversalSE3Primitives(boundary)
    st = boundary.get_proprioception()

    # Construct a top-down grasp orientation rotated 170° away from current ee_rot (near j7 limit)
    # vs its 180° parallel-jaw symmetric twin (almost aligned with current ee_rot!).
    c, s = math.cos(math.radians(170.0)), math.sin(math.radians(170.0))
    R_near_limit = st.ee_rot @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_twin = R_near_limit @ np.diag([-1.0, -1.0, 1.0])

    chosen = prims._select_best_symmetric_wrist_rot(
        np.array([0.48, 0.0, 0.20]),
        R_near_limit,
        st.q,
        st.ee_rot,
    )
    # Chosen rotation should match the 180° symmetric twin (avoiding unnecessary 170° wrist windup!)
    assert np.allclose(chosen, R_twin, atol=1e-6), "Expected symmetry selector to choose lower-windup twin!"


def test_anthropic_and_openai_backends_and_prompt_purity() -> None:
    # 1. Verify updated generic prompt still obeys zero-hardcoding purity invariant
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

    # 2. Verify target_id JSON parsing
    parsed = parse_vlm_json_decision(
        '{"reasoning": "Pick badge 3", "primitive": "approach_and_grasp", "target_id": 3, "box_yxyx": null, "affordance_type": "top_grasp"}'
    )
    assert parsed.target_id == 3
    assert parsed.box_yxyx is None
    assert parsed.primitive == "approach_and_grasp"

    rgb = np.full((64, 80, 3), 120, dtype=np.uint8)
    aux = np.full((64, 80, 3), 80, dtype=np.uint8)
    axes = {"+X": "DOWN", "-X": "UP", "+Y": "RIGHT", "-Y": "LEFT", "+Z": "UP"}
    proprio = {"ee_pos_m": [0.3, 0.0, 0.3], "jaw_width_mm": 80.0, "holding_object_likely": False}
    som = [{"id": 1, "box_yxyx": [200, 200, 350, 350], "center_xyz_m": [0.48, -0.1, 0.03], "size_cm": [4.5, 4.5, 4.5], "top_z_cm": 5.0}]
    mem = [{"mem_id": "M1", "status": "occluded_or_contained", "last_xyz_m": [0.35, 0.24, 0.03], "size_cm": [4.5, 4.5, 4.5]}]

    # 3. Verify AnthropicClaudeBackend payload & response parsing (mocked HTTP)
    mock_anth_resp = MagicMock()
    mock_anth_resp.status_code = 200
    mock_anth_resp.json.return_value = {
        "content": [
            {"type": "thinking", "thinking": "Inspecting badge [1]..."},
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "reasoning": "Use SoM target 1.",
                        "primitive": "approach_and_grasp",
                        "target_id": 1,
                        "box_yxyx": None,
                        "affordance_type": "body_pinch",
                        "direction": None,
                        "params": {},
                    }
                ),
            },
        ]
    }
    anth = AnthropicClaudeBackend(model="claude-opus-4-6", api_key="sk-ant-test")
    assert anth.name == "anthropic:claude-opus-4-6"
    with patch("vmfl_v2.vlm.anthropic.requests.post", return_value=mock_anth_resp) as post_mock:
        dec = anth.decide_next_action(
            rgb=rgb,
            aux_rgb=aux,
            task_prompt="Test task",
            image_axes=axes,
            proprio_summary=proprio,
            som_detections=som,
            scene_memory=mem,
        )
        assert dec.primitive == "approach_and_grasp"
        assert dec.target_id == 1
        call_kwargs = post_mock.call_args.kwargs
        assert call_kwargs["headers"]["x-api-key"] == "sk-ant-test"
        assert call_kwargs["json"]["model"] == "claude-opus-4-6"
        assert any(b.get("type") == "image" for b in call_kwargs["json"]["messages"][0]["content"])

    # 4. Verify OpenAICompatibleVLMBackend payload, 400 fallback, and factory wiring (mocked HTTP)
    mock_400 = MagicMock(status_code=400, text="max_completion_tokens unsupported")
    mock_200 = MagicMock(status_code=200)
    mock_200.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "reasoning": "Insert held peg via spiral search.",
                            "primitive": "spiral_insert",
                            "target_id": 2,
                            "box_yxyx": None,
                            "affordance_type": "flat_surface",
                            "params": {"search_radius_m": 0.018},
                        }
                    )
                }
            }
        ]
    }
    oai = create_vlm_backend("openai", model="astra-vision", base_url="https://example.invalid/v1")
    assert isinstance(oai, OpenAICompatibleVLMBackend)
    oai._api_key = "sk-test"
    with patch("vmfl_v2.vlm.openai_compat.requests.post", side_effect=[mock_400, mock_200]) as post_mock:
        dec2 = oai.decide_next_action(
            rgb=rgb,
            task_prompt="Insert peg",
            image_axes=axes,
            proprio_summary=proprio,
            som_detections=som,
            scene_memory=mem,
        )
        assert dec2.primitive == "spiral_insert"
        assert dec2.target_id == 2
        assert post_mock.call_count == 2
        assert post_mock.call_args.args[0] == "https://example.invalid/v1/chat/completions"
        assert "max_tokens" in post_mock.call_args.kwargs["json"]


def test_amazon_bedrock_vlm_backend_converse_dual_view_and_caching() -> None:
    """Verify AmazonBedrockVLMBackend Converse API payload, binary PNG images, cachePoint, and auth handling."""
    rgb = np.full((64, 80, 3), 120, dtype=np.uint8)
    aux = np.full((64, 80, 3), 80, dtype=np.uint8)
    axes = {"+X": "DOWN", "-X": "UP", "+Y": "RIGHT", "-Y": "LEFT", "+Z": "UP"}
    proprio = {"ee_pos_m": [0.3, 0.0, 0.3], "jaw_width_mm": 80.0, "holding_object_likely": False}
    som = [{"id": 2, "box_yxyx": [200, 200, 350, 350], "center_xyz_m": [0.48, -0.1, 0.03], "size_cm": [4.5, 4.5, 4.5], "top_z_cm": 5.0}]
    mem = [{"mem_id": "M1", "status": "occluded_or_contained", "last_xyz_m": [0.35, 0.24, 0.03], "size_cm": [4.5, 4.5, 4.5]}]

    br = create_vlm_backend("bedrock", model="global.anthropic.claude-sonnet-4-6", region="ap-south-1")
    assert isinstance(br, AmazonBedrockVLMBackend)
    assert br.region == "ap-south-1"
    assert "bedrock:global.anthropic.claude-sonnet-4-6" in br.name

    fake_client = MagicMock()
    fake_client.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "Planning grasp for badge 2..."}}},
                    {
                        "text": json.dumps(
                            {
                                "reasoning": "Grasp SoM badge [2].",
                                "primitive": "approach_and_grasp",
                                "target_id": 2,
                                "box_yxyx": None,
                                "affordance_type": "top_grasp",
                                "direction": None,
                                "params": {},
                            }
                        )
                    },
                ]
            }
        }
    }
    br._client = fake_client

    dec = br.decide_next_action(
        rgb=rgb,
        aux_rgb=aux,
        task_prompt="Pick up badge 2",
        image_axes=axes,
        proprio_summary=proprio,
        som_detections=som,
        scene_memory=mem,
    )
    assert dec.primitive == "approach_and_grasp"
    assert dec.target_id == 2

    call_kw = fake_client.converse.call_args.kwargs
    assert call_kw["modelId"] == "global.anthropic.claude-sonnet-4-6"
    # Verify explicit maxTokens is ALWAYS set (Amazon Bedrock throttling guardrail)
    assert call_kw["inferenceConfig"]["maxTokens"] == 2048
    # Verify explicit prompt cachePoint block for Claude models
    assert any("cachePoint" in blk for blk in call_kw["system"])
    # Verify both primary + auxiliary images are raw PNG bytes
    user_blocks = call_kw["messages"][0]["content"]
    img_blocks = [b["image"] for b in user_blocks if "image" in b]
    assert len(img_blocks) == 2
    assert img_blocks[0]["format"] == "png"
    assert isinstance(img_blocks[0]["source"]["bytes"], bytes)
    assert img_blocks[0]["source"]["bytes"].startswith(b"\x89PNG\r\n\x1a\n")

    # Verify expired token surfaces actionable aws login / AWS_BEARER_TOKEN_BEDROCK message
    class _FakeExpiredError(Exception):
        response = {"Error": {"Code": "ExpiredTokenException", "Message": "The security token included in the request is expired."}}

    fake_client.converse.side_effect = _FakeExpiredError()
    with pytest.raises(RuntimeError, match="aws login"):
        br.decide_next_action(
            rgb=rgb,
            task_prompt="Test expired token",
            image_axes=axes,
            proprio_summary=proprio,
        )

    # Verify real boto3 bedrock-runtime client builds cleanly in isolated bearer-token mode
    br_bearer = AmazonBedrockVLMBackend(
        model="global.anthropic.claude-sonnet-4-6",
        region="ap-south-1",
        bearer_token="test-bearer-token-placeholder",
    )
    client = br_bearer._get_client()
    assert client.meta.service_model.service_name == "bedrock-runtime"
    assert client.meta.region_name == "ap-south-1"

    # Verify automatic temperature-omission retry for models like Kimi K3.1 that reject `temperature`
    class _FakeNoTempError(Exception):
        response = {
            "Error": {
                "Code": "ValidationException",
                "Message": "This model doesn't support the temperature field. Remove temperature and try again.",
            }
        }

    br_kimi = AmazonBedrockVLMBackend(model="global.moonshotai.kimi-k3.1", region="ap-south-1")
    kimi_client = MagicMock()
    kimi_client.converse.side_effect = [
        _FakeNoTempError(),
        {
            "output": {
                "message": {
                    "content": [
                        {"text": json.dumps({"reasoning": "All done.", "primitive": "DONE"})}
                    ]
                }
            }
        },
    ]
    br_kimi._client = kimi_client
    dec_k = br_kimi.decide_next_action(
        rgb=rgb,
        task_prompt="Check status",
        image_axes=axes,
        proprio_summary=proprio,
    )
    assert dec_k.primitive == "DONE"
    assert kimi_client.converse.call_count == 2
    assert "temperature" not in kimi_client.converse.call_args.kwargs["inferenceConfig"]
    assert "global.moonshotai.kimi-k3.1" in br_kimi._no_temp_models



