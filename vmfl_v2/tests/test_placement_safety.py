"""Real-MuJoCo tests for 3D placement occupancy auditing, unstable-rim rejection, and premature-contact abort."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401
import mujoco
import numpy as np

from sim2real.object_zoo import Sim2RealWorkcellEnv, ZooPlacement
from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.placement_safety import (
    audit_placement_footprint,
    filter_non_held_foreground_points,
    project_world_disk_to_box_yxyx,
)
from vmfl_v2.rgbd_affordance import GraspPose6D, RGBDAffordanceSynthesizer
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.universal_primitives import PhysicalEvent, UniversalSE3Primitives
from vmfl_v2.vlm_reasoner import VLMPlanDecision, VLMReasonerBackend


class _TwoCupRecoveryBackend(VLMReasonerBackend):
    """Grasps cup A, attempts to place onto occupied cup B, then recovers using suggested_box_yxyx."""

    def __init__(self, cup_a_xy: tuple[float, float], cup_b_xy: tuple[float, float]) -> None:
        self.cup_a_xy = np.asarray(cup_a_xy, dtype=np.float64)
        self.cup_b_xy = np.asarray(cup_b_xy, dtype=np.float64)
        self.seen_proprio: list[dict[str, Any]] = []
        self.seen_telemetry: list[dict[str, Any] | None] = []
        self._turn = 0

    @property
    def name(self) -> str:
        return "two_cup_recovery_test"

    def decide_next_action(
        self,
        *,
        rgb: np.ndarray,
        task_prompt: str,
        image_axes: dict[str, str],
        proprio_summary: dict[str, Any],
        last_telemetry: dict[str, Any] | None = None,
        history: Sequence[dict[str, Any]] = (),
        step_index: int = 0,
        aux_rgb: np.ndarray | None = None,
        prior_tasks: Sequence[dict[str, Any]] = (),
        som_detections: Sequence[dict[str, Any]] = (),
        scene_memory: Sequence[dict[str, Any]] = (),
        aux_label: str | None = None,
    ) -> VLMPlanDecision:
        self.seen_proprio.append(dict(proprio_summary))
        self.seen_telemetry.append(dict(last_telemetry) if last_telemetry is not None else None)
        t = self._turn
        self._turn += 1

        if t == 0:
            # Pick cup A by matching SoM detection closest to cup_a_xy
            best = min(
                som_detections,
                key=lambda d: float(np.linalg.norm(np.asarray(d["center_xyz_m"][:2]) - self.cup_a_xy)),
            )
            return VLMPlanDecision(
                reasoning="Grasp cup A.",
                primitive="approach_and_grasp",
                target_id=int(best["id"]),
                affordance_type="body_pinch",
            )

        if t == 1:
            # Mistakenly attempt to place cup A right onto cup B (occupied!)
            best_b = min(
                som_detections,
                key=lambda d: float(np.linalg.norm(np.asarray(d["center_xyz_m"][:2]) - self.cup_b_xy)),
            )
            return VLMPlanDecision(
                reasoning="Attempt to set cup A down at cup B's location without checking.",
                primitive="guarded_transport_and_place",
                box_yxyx=tuple(float(v) for v in best_b["box_yxyx"]),
                affordance_type="flat_surface",
            )

        if t == 2:
            # Recover using verified clear suggested_box_yxyx from rejection telemetry
            assert last_telemetry is not None
            extra = last_telemetry.get("extra", {})
            sbox = extra.get("suggested_box_yxyx") or proprio_summary.get("free_placement_box_yxyx")
            assert sbox is not None and len(sbox) == 4, f"Missing suggested_box_yxyx: {last_telemetry}"
            return VLMPlanDecision(
                reasoning="Spot was occupied; place cup A cleanly on verified clear tabletop slot.",
                primitive="guarded_transport_and_place",
                box_yxyx=tuple(float(v) for v in sbox),
                affordance_type="flat_surface",
            )

        return VLMPlanDecision(reasoning="Cup A placed cleanly on empty space.", primitive="DONE")


def test_placement_rejects_occupied_cup_and_recovers_to_verified_free_box() -> None:
    """Attempting to place a held cup onto another cup is blocked pre-release and recovers to a clear slot."""
    cup_a_xy = (0.43, -0.14)
    cup_b_xy = (0.44, 0.10)
    placements = [
        ZooPlacement("tall_glass", "cup_a_", (cup_a_xy[0], cup_a_xy[1], 0.0), params={"mass_kg": 0.22}),
        ZooPlacement("tall_glass", "cup_b_", (cup_b_xy[0], cup_b_xy[1], 0.0), params={"mass_kg": 0.22}),
    ]
    env = Sim2RealWorkcellEnv(placements, seed=11, timestep=0.002)
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=30)
    boundary = RealRobotSensorBoundary(env)
    backend = _TwoCupRecoveryBackend(cup_a_xy, cup_b_xy)
    agent = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        img_width=240,
        img_height=180,
        enable_auto_extrinsic_cal=False,
    )

    cup_b_start = env.body_pos("cup_b_glass").copy()
    trace = agent.run_task("Pick up cup A and set it down on a free spot.", max_turns=6)

    assert trace.status == "DONE"
    # Turn 1 must have been rejected BEFORE moving/dropping onto cup B
    assert PhysicalEvent.EVENT_UNEXPECTED_CONTACT.value in trace.interrupts_encountered
    rej_turn = trace.turns[1]
    assert rej_turn.execution is not None
    assert rej_turn.execution.event == PhysicalEvent.EVENT_UNEXPECTED_CONTACT
    assert rej_turn.execution.steps_taken == 0, "Should reject occupied placement before moving arm!"
    assert rej_turn.execution.telemetry.get("reason_code") in (
        "occupied_by_object",
        "edge_clip_collision",
        "unstable_support_surface",
    )
    assert "free_placement_box_yxyx" in backend.seen_proprio[1]

    # Cup B must remain completely undisturbed and upright; cup A must be placed safely away & upright
    cup_b_end = env.body_pos("cup_b_glass")
    cup_a_end = env.body_pos("cup_a_glass")
    assert float(np.linalg.norm(cup_b_end[:2] - cup_b_start[:2])) < 0.020, "Cup B was disturbed!"
    sep_ab = float(np.linalg.norm(cup_a_end[:2] - cup_b_end[:2]))
    assert sep_ab >= 0.070, f"Cup A landed too close to Cup B: sep={sep_ab*100:.1f} cm"

    # Verify cup A did not tip over / slip flat onto the table
    bid_a = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cup_a_glass")
    R_a = env.data.xmat[bid_a].reshape(3, 3)
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_a[2, 2], -1.0, 1.0))))
    assert tilt_deg < 22.0, f"Cup A tipped over after release (tilt={tilt_deg:.1f} deg)"


def test_placement_audit_rejects_rim_stack_and_allows_hollow_bowl_interior() -> None:
    """3D audit rejects narrow rim stacking / neighbor clipping while allowing empty table and wide bowl cavity."""
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0, timestep=0.002))
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=25)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    rgbd = boundary.capture_rgbd("overhead_cam", 240, 180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)
    fg_pts, _ = synth.extract_foreground_points(rgbd, proprio, plane)
    other_fg = filter_non_held_foreground_points(fg_pts, ee_pos=proprio.ee_pos)

    # 1. Placing a cup onto the blue pitcher (occupied + narrow rim): REJECTED even with allow_stacking=True!
    pitcher_top = np.array([0.45, -0.20, 0.075], dtype=np.float64)
    rep_occ = audit_placement_footprint(
        rgbd,
        pitcher_top,
        plane,
        held_radius_m=0.032,
        other_fg_pts=other_fg,
        proprio=proprio,
        allow_stacking=False,
    )
    assert not rep_occ.is_safe and rep_occ.reason_code == "occupied_by_object"
    assert rep_occ.suggested_box_yxyx is not None

    rep_rim = audit_placement_footprint(
        rgbd,
        pitcher_top,
        plane,
        held_radius_m=0.038,
        other_fg_pts=other_fg,
        proprio=proprio,
        allow_stacking=True,
        targeted_object_id=1,
    )
    assert not rep_rim.is_safe and rep_rim.reason_code == "unstable_support_surface"

    # 2. Placing a cup 3.2 cm from the purple can (edge clip collision): REJECTED!
    near_can = np.array([0.57, -0.17 + 0.032, 0.002], dtype=np.float64)
    rep_clip = audit_placement_footprint(
        rgbd,
        near_can,
        plane,
        held_radius_m=0.032,
        other_fg_pts=other_fg,
        proprio=proprio,
    )
    assert not rep_clip.is_safe and rep_clip.reason_code in ("occupied_by_object", "edge_clip_collision")

    # 3. Placing a small cube (r=2.4 cm) inside the wide hollow target bowl (r=6.8 cm): ALLOWED!
    bowl_floor = np.array([0.58, 0.16, 0.006], dtype=np.float64)
    rep_bowl = audit_placement_footprint(
        rgbd,
        bowl_floor,
        plane,
        held_radius_m=0.024,
        other_fg_pts=other_fg,
        proprio=proprio,
    )
    assert rep_bowl.is_safe, f"Wide hollow bowl floor falsely rejected: {rep_bowl.reason}"

    # 4. Suggested clear slot projects validly into Image 1 and itself passes audit
    assert rep_occ.suggested_slot_xyz is not None
    rep_free = audit_placement_footprint(
        rgbd,
        rep_occ.suggested_slot_xyz,
        plane,
        held_radius_m=0.032,
        other_fg_pts=other_fg,
        proprio=proprio,
    )
    assert rep_free.is_safe, f"Suggested free slot failed safety audit: {rep_free.reason}"
    proj = project_world_disk_to_box_yxyx(rgbd, rep_occ.suggested_slot_xyz, radius_m=0.035)
    assert proj is not None and proj[0] < proj[2] and proj[1] < proj[3]


def test_physical_premature_contact_aborts_release_without_dropping_cup() -> None:
    """If an unseen cup sits underneath during descent, Layer 2 aborts release and keeps holding safely."""
    placements = [
        ZooPlacement("tall_glass", "cup_a_", (0.43, -0.14, 0.0), params={"mass_kg": 0.22}),
        ZooPlacement("tall_glass", "cup_b_", (0.64, 0.28, 0.0), params={"mass_kg": 0.22}),
    ]
    env = Sim2RealWorkcellEnv(placements, seed=19, timestep=0.002)
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=25)
    boundary = RealRobotSensorBoundary(env)
    synth = RGBDAffordanceSynthesizer()
    prims = UniversalSE3Primitives(boundary)

    rgbd = boundary.capture_rgbd("overhead_cam", 240, 180)
    proprio = boundary.get_proprioception()
    plane = synth.estimate_table_plane_ransac(rgbd, proprio)
    box_a = project_world_disk_to_box_yxyx(rgbd, np.array([0.43, -0.14, 0.05]), radius_m=0.038)
    assert box_a is not None
    pose_a = synth.synthesize_pose_from_2d_box(rgbd, box_a, "body_pinch", proprio=proprio, table_plane=plane)
    res_g = prims.approach_and_grasp(pose_a)
    assert res_g.success

    # Dynamically place cup_b directly at the tabletop drop zone (0.45, 0.12) while robot wasn't told!
    drop_xy = (0.45, 0.12)
    jid_b = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_b_free")
    qadr_b = int(env.model.jnt_qposadr[jid_b])
    env.data.qpos[qadr_b : qadr_b + 3] = [drop_xy[0], drop_xy[1], 0.0]
    env.data.qpos[qadr_b + 3 : qadr_b + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(env.model, env.data)

    R_flat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    target_table_pose = GraspPose6D(
        position=np.array([drop_xy[0], drop_xy[1], 0.002], dtype=np.float64),
        rotation=R_flat,
        approach_vector=R_flat[:, 2].copy(),
        gripper_width_m=0.076,
        affordance_type="flat_surface",
        object_extent_xyz=np.array([0.08, 0.08, 0.01]),
        object_top_z=0.002,
        n_points=10,
        confidence=1.0,
    )
    res_p = prims.guarded_transport_and_place(
        target_table_pose,
        upright_lock=True,
        touchdown_force=2.0,
        release_on_place=True,
    )

    assert res_p.event == PhysicalEvent.EVENT_UNEXPECTED_CONTACT
    assert not res_p.success
    assert res_p.telemetry.get("premature_contact_aborted") is True
    # Must STILL be holding cup_a securely elevated above cup_b (never released in mid-air!)
    st_after = boundary.get_proprioception()
    assert st_after.finger_width_m > 0.006, f"Dropped cup_a! jaw_width={st_after.finger_width_m*1000:.1f} mm"
    assert float(env.body_pos("cup_a_glass")[2]) > 0.11, "Cup A should still be lifted safely in gripper!"


def test_tall_green_object_placed_into_yellow_bowl_releases_cleanly() -> None:
    """Tall 11 cm object placed into hollow bowl centers on cavity floor, touches down, and releases cleanly."""
    bowl_xy = (0.56, 0.14)
    src_xy = (0.43, -0.14)
    env = Sim2RealWorkcellEnv(
        [
            ZooPlacement(
                "heavy_vs_hollow_box",
                "green_",
                (src_xy[0], src_xy[1], 0.0),
                params={"rgba": (0.15, 0.72, 0.25, 1.0), "half_extents": (0.024, 0.024, 0.055), "mass_kg": 0.22},
            )
        ],
        include_target_bowl=True,
        target_bowl_pos=bowl_xy,
        seed=42,
        timestep=0.002,
    )
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905]), settle_steps=25)
    boundary = RealRobotSensorBoundary(env)

    class _GreenIntoBowlBackend(VLMReasonerBackend):
        @property
        def name(self) -> str:
            return "green_into_bowl_test"

        def decide_next_action(self, **kw: Any) -> VLMPlanDecision:
            t = int(kw["step_index"])
            soms = kw.get("som_detections", [])
            if t == 0:
                d = min(soms, key=lambda x: float(np.linalg.norm(np.asarray(x["center_xyz_m"][:2]) - np.asarray(src_xy))))
                return VLMPlanDecision(
                    reasoning="Grasp the tall green object.",
                    primitive="approach_and_grasp",
                    target_id=int(d["id"]),
                    affordance_type="body_pinch",
                )
            if t == 1:
                d = min(soms, key=lambda x: float(np.linalg.norm(np.asarray(x["center_xyz_m"][:2]) - np.asarray(bowl_xy))))
                return VLMPlanDecision(
                    reasoning="Place the tall green object inside the yellow bowl.",
                    primitive="guarded_transport_and_place",
                    target_id=int(d["id"]),
                    affordance_type="flat_surface",
                )
            return VLMPlanDecision(reasoning="Placed cleanly inside bowl.", primitive="DONE")

    agent = ClosedLoopPhysicalReasoner(
        boundary,
        _GreenIntoBowlBackend(),
        img_width=240,
        img_height=180,
        enable_auto_extrinsic_cal=False,
    )
    trace = agent.run_task("Pick the green object and put it into the yellow tub.", max_turns=4)

    assert trace.status == "DONE"
    assert trace.interrupts_encountered == []
    place_turn = trace.turns[1]
    assert place_turn.synthesized_pose is not None
    assert float(np.linalg.norm(place_turn.synthesized_pose.position[:2] - np.asarray(bowl_xy))) < 0.020
    assert place_turn.execution is not None and place_turn.execution.success
    assert place_turn.execution.jaw_width_m >= 0.072, "Gripper failed to release object inside bowl!"

    end_pos = env.body_pos("green_box")
    assert float(np.linalg.norm(end_pos[:2] - np.asarray(bowl_xy))) < 0.045


def test_clutter_cyan_glass_into_tight_yellow_tub_under_arm_occlusion() -> None:
    """Placing clutter's cyan glass (r=3.15 cm) into yellow tub (r_inner=4.5 cm) succeeds on Turn 1 despite arm occlusion."""
    from vmfl_v2.interactive_session import SceneSpecOptions, build_interactive_env

    for mode, target_id, box in (
        ("merged_som_id", 1, None),
        ("clipped_box", None, (248.0, 132.0, 388.0, 246.0)),
    ):
        env = build_interactive_env(SceneSpecOptions(scene="clutter", seed=42, timestep=0.002))
        boundary = RealRobotSensorBoundary(env)
        bowl_xy = env.body_pos("bowls_primary")[:2].copy()

        class _ClutterGlassToTubBackend(VLMReasonerBackend):
            @property
            def name(self) -> str:
                return f"clutter_glass_to_tub_{mode}"

            def decide_next_action(self, **kw: Any) -> VLMPlanDecision:
                t = int(kw["step_index"])
                soms = kw.get("som_detections", [])
                if t == 0:
                    d = min(
                        soms,
                        key=lambda x: float(np.linalg.norm(np.asarray(x["center_xyz_m"][:2]) - np.array([0.48, -0.15]))),
                    )
                    return VLMPlanDecision(
                        reasoning="Grasp the cyan tall glass.",
                        primitive="approach_and_grasp",
                        target_id=int(d["id"]),
                        affordance_type="body_pinch",
                    )
                if t == 1:
                    return VLMPlanDecision(
                        reasoning="Place the cyan glass inside the yellow tub.",
                        primitive="guarded_transport_and_place",
                        target_id=target_id,
                        box_yxyx=box,
                        affordance_type="flat_surface",
                    )
                return VLMPlanDecision(reasoning="Placed upright inside the yellow tub.", primitive="DONE")

        agent = ClosedLoopPhysicalReasoner(
            boundary,
            _ClutterGlassToTubBackend(),
            img_width=280,
            img_height=210,
            enable_auto_extrinsic_cal=False,
        )
        trace = agent.run_task("Pick the cyan cylinder and place it in the yellow tub.", max_turns=4)

        assert trace.status == "DONE", f"{mode}: failed status={trace.status}"
        assert trace.interrupts_encountered == [], f"{mode}: unexpected interrupts={trace.interrupts_encountered}"
        place_turn = trace.turns[1]
        assert place_turn.synthesized_pose is not None
        assert float(np.linalg.norm(place_turn.synthesized_pose.position[:2] - bowl_xy)) < 0.015
        assert place_turn.execution is not None and place_turn.execution.success
        assert place_turn.execution.jaw_width_m >= 0.072

        glass_end = env.body_pos("tgt_glass")
        bowl_end = env.body_pos("bowls_primary")
        assert float(np.linalg.norm(glass_end[:2] - bowl_end[:2])) < 0.018
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "tgt_glass")
        R_g = env.data.xmat[bid].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_g[2, 2], -1.0, 1.0))))
        assert tilt_deg < 10.0, f"{mode}: glass tilted {tilt_deg:.1f} deg"


def test_cropped_overhead_projection_and_top_level_param_hoisting() -> None:
    """Cropped overhead_cam projection matches points_world to <2 px, and VLM parser hoists top-level flags."""
    from vmfl_v2.interactive_session import SceneSpecOptions, build_interactive_env
    from vmfl_v2.sensor_boundary import project_world_points_to_image
    from vmfl_v2.vlm.prompt import parse_vlm_json_decision

    env = build_interactive_env(SceneSpecOptions(scene="clutter", seed=42, timestep=0.002))
    boundary = RealRobotSensorBoundary(env)
    rgbd = boundary.capture_rgbd("overhead_cam", 280, 210)
    h, w = rgbd.depth.shape
    probe_xyz = np.array([0.36, -0.24, 0.006], dtype=np.float64)
    d = np.linalg.norm(rgbd.points_world - probe_xyz[None, None, :], axis=-1)
    r_true, c_true = np.unravel_index(int(np.argmin(d)), d.shape)
    pt_true = rgbd.points_world[r_true, c_true]

    v_n, u_n, ok = project_world_points_to_image(rgbd, pt_true[None, :])
    assert bool(ok[0])
    assert abs(float(v_n[0]) * (h - 1) - r_true) < 1.5
    assert abs(float(u_n[0]) * (w - 1) - c_true) < 1.5

    dec = parse_vlm_json_decision(
        '{"reasoning": "stack", "primitive": "guarded_transport_and_place", '
        '"target_id": 1, "affordance_type": "flat_surface", "allow_stacking": true, "params": {}}'
    )
    assert dec.params.get("allow_stacking") is True


