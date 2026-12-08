"""True Closed-Loop Physical Reasoning & Recovery Orchestrator (VLM <-> MIHC Bridge).

Connects:
  - ``RealRobotSensorBoundary``  (raw RGB-D + robot-only proprioception; blocks sim cheats)
  - ``VLMReasonerBackend``       (pluggable Vertex AI / Gemini / Qwen2.5-VL / Mock)
  - ``RGBDAffordanceSynthesizer``(RANSAC plane + raw-depth obstacles + PCA 6-DoF grasp poses)
  - ``UniversalSE3Primitives``   (4 universal force-motion primitives + 1 kHz MIHC interrupts)

Closed-Loop Cycle:
  1. Capture strictly fresh raw RGB-D frame + proprioception from ``RealRobotSensorBoundary``.
  2. Ask ``VLMReasonerBackend`` for the single next universal primitive + (2D box, affordance,
     coarse direction, continuous params).
  3. Synthesize exact millimeter 6-DoF pose & live 3D obstacle map purely from raw RGB-D.
  4. Execute on the 1 kHz Physics/Safety Cerebellum (3D Harmonic PDE + MIHC + Zero-IK RPFC).
  5. If ANY physical interrupt fires (``EVENT_JAM``, ``EVENT_SLIP``, ``EVENT_UNEXPECTED_CONTACT``,
     ``EVENT_GRASP_MISS``), hold compliantly, capture a NEW RGB-D frame, and send BOTH the new
     image and physical telemetry back to the VLM to diagnose WHY it failed and re-plan!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
from typing import Any, Callable, Sequence

import numpy as np

from vmfl_v2.esdf_grid import (
    FreePlacementSlot,
    extract_obb_obstacles_from_points,
    find_free_placement_slot,
    fuse_point_clouds,
)
from vmfl_v2.hand_eye_cal import (
    ExtrinsicCorrection3D,
    calibrate_overhead_extrinsics,
    detect_extrinsic_drift,
    measure_ee_visual_residual,
)
from vmfl_v2.live_target_tracker import LiveRGBDTargetTracker
from vmfl_v2.placement_safety import (
    audit_placement_footprint,
    filter_non_held_foreground_points,
    project_world_disk_to_box_yxyx,
)
from vmfl_v2.rgbd_affordance import (
    GraspPose6D,
    RGBDAffordanceSynthesizer,
    TablePlane,
    _non_arm_point_mask,
    parse_coarse_direction,
)
from vmfl_v2.scene_memory import PersistentSceneMemory
from vmfl_v2.sensor_boundary import (
    RobotSensorBoundary,
    describe_image_world_axes,
    project_world_points_to_image,
)
from vmfl_v2.som_overlay import SoMDetection, build_som_detections, draw_som_overlay
from vmfl_v2.universal_primitives import (
    PhysicalEvent,
    PhysicalExecutionResult,
    UniversalSE3Primitives,
)
from vmfl_v2.vlm_reasoner import VLMPlanDecision, VLMReasonerBackend


@dataclass(frozen=True)
class TurnRecord:
    """Complete audit record of one closed-loop See -> Reason -> Synthesize -> Execute turn."""

    turn_index: int
    decision: VLMPlanDecision
    synthesized_pose: GraspPose6D | None
    n_obstacles_detected: int
    execution: PhysicalExecutionResult | None


@dataclass(frozen=True)
class EpisodeTrace:
    """Full trace of a closed-loop physical reasoning episode."""

    task_prompt: str
    backend_name: str
    status: str  # "DONE" | "FAIL" | "MAX_TURNS"
    turns: list[TurnRecord] = field(default_factory=list)
    interrupts_encountered: list[str] = field(default_factory=list)
    total_sim_steps: int = 0


class ClosedLoopPhysicalReasoner:
    """Zero-hardcode closed-loop VLM <-> RGB-D PCA <-> Universal SE(3) MIHC agent."""

    def __init__(
        self,
        boundary: RobotSensorBoundary,
        backend: VLMReasonerBackend,
        *,
        synthesizer: RGBDAffordanceSynthesizer | None = None,
        primitives: UniversalSE3Primitives | None = None,
        camera_name: str | None = None,
        aux_camera_name: str | None = "AUTO",
        img_width: int = 320,
        img_height: int = 240,
        enable_live_tracking: bool = True,
        enable_auto_extrinsic_cal: bool = True,
        enable_som_overlay: bool = True,
        viz: Any = None,
    ) -> None:
        if not isinstance(boundary, RobotSensorBoundary):
            raise TypeError(
                "ClosedLoopPhysicalReasoner strictly requires a RobotSensorBoundary."
            )
        self.boundary = boundary
        self.backend = backend
        self.synthesizer = synthesizer or RGBDAffordanceSynthesizer(
            workspace_xy_bounds=boundary.workspace_bounds[:2],
        )
        self.primitives = primitives or UniversalSE3Primitives(boundary)
        self.camera_name = str(camera_name or boundary.default_camera_name)
        if aux_camera_name == "AUTO":
            self.aux_camera_name = boundary.default_aux_camera_name
        else:
            self.aux_camera_name = str(aux_camera_name) if aux_camera_name else None
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.enable_live_tracking = bool(enable_live_tracking)
        self.enable_auto_extrinsic_cal = bool(enable_auto_extrinsic_cal)
        self.enable_som_overlay = bool(enable_som_overlay)
        self.scene_memory = PersistentSceneMemory()
        self._extrinsic_corr: dict[str, ExtrinsicCorrection3D] = {}
        self._unoccluded_scene_pts: np.ndarray | None = None
        self.viz = viz
        if viz is not None:
            self.primitives.viz = viz

    def _update_arm_shadow_infill(
        self,
        rgbd: Any,
        proprio: Any,
        aux_fg_pts: np.ndarray | None,
        *,
        holding_likely: bool,
    ) -> np.ndarray | None:
        """Visibility-consistent temporal point-cloud completion strictly inside arm-shadowed rays.

        Live unoccluded RGB-D pixels ALWAYS win (preserving dynamic-scene tracking when objects move).
        Only rays currently blocked by the robot's own arm links or elevated held payload are
        backfilled from the most recent unoccluded observation (excluding the held object).
        """
        h_img, w_img = rgbd.depth.shape
        live_non_arm = _non_arm_point_mask(
            rgbd.points_world,
            rgbd.valid_mask,
            proprio.arm_link_spheres,
            inflate_m=0.022,
        )
        live_bg_mask = live_non_arm.copy()
        held_rad = self.primitives.held_object_centered_radius_m() if holding_likely else 0.0
        if holding_likely and float(proprio.ee_pos[2]) > 0.08:
            pts_w = rgbd.points_world
            d_ee_xy = np.hypot(pts_w[:, :, 0] - proprio.ee_pos[0], pts_w[:, :, 1] - proprio.ee_pos[1])
            near_held = (d_ee_xy <= max(0.045, held_rad + 0.018)) & (pts_w[:, :, 2] >= proprio.ee_pos[2] - 0.13)
            live_bg_mask &= ~near_held

        live_pts = rgbd.points_world[live_bg_mask]
        if aux_fg_pts is not None and aux_fg_pts.shape[0] > 0:
            live_pts = fuse_point_clouds(live_pts, aux_fg_pts, voxel_downsample_m=0.005)
        elif live_pts.shape[0] > 0:
            live_pts = fuse_point_clouds(live_pts, None, voxel_downsample_m=0.005)

        infill_pts: np.ndarray | None = None
        cached = self._unoccluded_scene_pts
        if cached is not None and cached.shape[0] > 0 and float(rgbd.fovy_deg) > 1.0 and h_img > 1 and w_img > 1:
            v_norm, u_norm, in_front = project_world_points_to_image(rgbd, cached, min_depth_m=0.08)
            if np.any(in_front):
                cols = np.rint(u_norm[in_front] * (w_img - 1)).astype(np.int32)
                rows = np.rint(v_norm[in_front] * (h_img - 1)).astype(np.int32)
                in_img = (rows >= 0) & (rows < h_img) & (cols >= 0) & (cols < w_img)
                if np.any(in_img):
                    cand = cached[in_front][in_img]
                    r_in = rows[in_img]
                    c_in = cols[in_img]
                    # Keep ONLY points whose camera ray is currently hidden behind arm / held payload
                    occluded_now = rgbd.valid_mask[r_in, c_in] & (~live_bg_mask[r_in, c_in])
                    if np.any(occluded_now):
                        shadow_pts = cand[occluded_now]
                        if holding_likely:
                            shadow_pts = filter_non_held_foreground_points(
                                shadow_pts,
                                ee_pos=proprio.ee_pos,
                                held_obj_points=self.primitives._held_obj_points_world,
                                held_radius_m=held_rad,
                            )
                        if shadow_pts.shape[0] > 0:
                            infill_pts = shadow_pts

        if live_pts.shape[0] >= 50:
            self._unoccluded_scene_pts = fuse_point_clouds(live_pts, infill_pts, voxel_downsample_m=0.005)
        elif infill_pts is not None and infill_pts.shape[0] > 0:
            self._unoccluded_scene_pts = infill_pts

        if infill_pts is None or infill_pts.shape[0] == 0:
            return aux_fg_pts
        if aux_fg_pts is None or aux_fg_pts.shape[0] == 0:
            return infill_pts
        return fuse_point_clouds(aux_fg_pts, infill_pts, voxel_downsample_m=0.005)

    def _carve_grasped_object_from_cache(
        self,
        pose_6d: GraspPose6D,
        table_plane: TablePlane,
    ) -> None:
        """Remove a freshly grasped object from the arm-shadow infill cache so it never ghosts."""
        cached = self._unoccluded_scene_pts
        if cached is None or cached.shape[0] == 0:
            return
        keep = np.ones(cached.shape[0], dtype=bool)
        h_c = table_plane.signed_height(cached)
        if pose_6d.object_points_world is not None and pose_6d.object_points_world.shape[0] >= 4:
            obj_vox = np.unique(np.round(pose_6d.object_points_world / 0.010).astype(np.int32), axis=0) * 0.010
            r2 = 0.022 ** 2
            for start in range(0, cached.shape[0], 2048):
                sub = cached[start : start + 2048]
                d2 = np.sum((sub[:, None, :] - obj_vox[None, :, :]) ** 2, axis=-1)
                keep[start : start + 2048] &= (np.min(d2, axis=1) > r2) | (h_c[start : start + 2048] <= 0.010)
        rad = max(0.048, self.primitives.held_object_centered_radius_m() + 0.014)
        d_xy = np.hypot(cached[:, 0] - pose_6d.position[0], cached[:, 1] - pose_6d.position[1])
        keep &= ~((d_xy <= rad) & (h_c > 0.012))
        self._unoccluded_scene_pts = cached[keep]

    def find_free_placement_slot(
        self,
        rgbd: Any,
        proprio: Any,
        table_plane: TablePlane,
        *,
        held_payload_radius: float | None = None,
        extra_points_world: np.ndarray | None = None,
        precomputed_fg_pts: np.ndarray | None = None,
        avoid_xy: tuple[float, float] | np.ndarray | None = None,
        avoid_radius_m: float = 0.0,
    ) -> FreePlacementSlot:
        """Query deterministic 2D distance-transform tabletop free placement pocket."""
        if precomputed_fg_pts is not None:
            fg_pts = np.asarray(precomputed_fg_pts, dtype=np.float64).reshape(-1, 3)
        else:
            fg_pts, _ = self.synthesizer.extract_foreground_points(
                rgbd,
                proprio,
                table_plane,
                extra_points_world=extra_points_world,
            )
        est_table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)
        rad = (
            float(held_payload_radius)
            if held_payload_radius is not None
            else self.primitives.held_payload_radius_m()
        )
        (x_lo, x_hi), (y_lo, y_hi) = self.synthesizer.workspace_xy_bounds
        avoid_tup = (float(avoid_xy[0]), float(avoid_xy[1])) if avoid_xy is not None else None
        return find_free_placement_slot(
            fg_pts,
            est_table_z,
            rad,
            workspace_xy_lo=(max(0.26, x_lo + 0.04), y_lo + 0.04),
            workspace_xy_hi=(min(0.66, x_hi - 0.06), y_hi - 0.04),
            avoid_xy=avoid_tup,
            avoid_radius_m=float(avoid_radius_m),
        )

    def run_task(
        self,
        task_prompt: str,
        *,
        max_turns: int = 12,
        clear_view_on_interrupt: bool = False,
        on_turn_status: Any | None = None,
        on_decision: Callable[[int, VLMPlanDecision], None] | None = None,
        prior_tasks: Sequence[dict[str, Any]] = (),
        should_stop: Callable[[], bool] | None = None,
    ) -> EpisodeTrace:
        """Execute an open-ended task closed-loop until VLM verifies DONE or max_turns."""
        turns: list[TurnRecord] = []
        history: list[dict[str, Any]] = []
        interrupts: list[str] = []
        last_telemetry: dict[str, Any] | None = None
        total_steps = 0
        status = "MAX_TURNS"
        drift_checked = False
        consecutive_invalid = 0
        pending_wrist_rgb: np.ndarray | None = None
        pending_wrist_pts: np.ndarray | None = None

        for turn in range(int(max_turns)):
            if should_stop is not None and should_stop():
                status = "STOPPED"
                break
            # 1. Capture fresh sanitized Dual-View RGB-D (overhead + optional aux) + proprioception
            rgbd = self.boundary.capture_rgbd(
                camera_name=self.camera_name,
                width=self.img_width,
                height=self.img_height,
            )
            proprio = self.boundary.get_proprioception()
            corr = self._extrinsic_corr.get(self.camera_name)
            if corr is not None:
                rgbd = corr.apply(rgbd)

            # Continuous per-turn Visual-Proprioceptive Residual Monitor (> 12 mm -> immediate re-cal!)
            table_plane_pre: TablePlane | None = None
            if self.enable_auto_extrinsic_cal:
                plane_chk = self.synthesizer.estimate_table_plane_ransac(rgbd, proprio)
                palm_res_m = measure_ee_visual_residual(rgbd, proprio, plane_chk)
                need_cal = (palm_res_m > 0.012) or (
                    (corr is None) and (not drift_checked) and detect_extrinsic_drift(rgbd, proprio, plane_chk)
                )
                drift_checked = True
                if need_cal:
                    cal_obbs, cal_esdf = self.synthesizer.extract_scene_obbs_and_esdf(rgbd, proprio, plane_chk)
                    corr = calibrate_overhead_extrinsics(
                        self.primitives,
                        self.synthesizer,
                        camera_name=self.camera_name,
                        width=min(self.img_width, 240),
                        height=min(self.img_height, 180),
                        scene_obstacles=cal_obbs,
                        esdf=cal_esdf,
                    )
                    self._extrinsic_corr[self.camera_name] = corr
                    rgbd = corr.apply(
                        self.boundary.capture_rgbd(
                            camera_name=self.camera_name,
                            width=self.img_width,
                            height=self.img_height,
                        )
                    )
                    proprio = self.boundary.get_proprioception()
                else:
                    table_plane_pre = plane_chk

            aux_rgb: np.ndarray | None = None
            aux_fg_pts: np.ndarray | None = None
            if self.aux_camera_name:
                try:
                    aux_frame = self.boundary.capture_rgbd(
                        camera_name=self.aux_camera_name,
                        width=self.img_width,
                        height=self.img_height,
                    )
                    aux_corr = self._extrinsic_corr.get(self.aux_camera_name)
                    if aux_corr is not None:
                        aux_frame = aux_corr.apply(aux_frame)
                    aux_rgb = aux_frame.rgb
                    aux_non_arm = _non_arm_point_mask(
                        aux_frame.points_world,
                        aux_frame.valid_mask,
                        proprio.arm_link_spheres,
                        inflate_m=0.024,
                    )
                    raw_aux = aux_frame.points_world[aux_non_arm]
                    if raw_aux.shape[0] > 0:
                        aux_fg_pts = fuse_point_clouds(raw_aux, None, voxel_downsample_m=0.006)
                except Exception:
                    aux_rgb = None
                    aux_fg_pts = None

            if table_plane_pre is None:
                table_plane_pre = self.synthesizer.estimate_table_plane_ransac(rgbd, proprio)
            est_table_z_pre = -float(table_plane_pre.offset) / max(float(table_plane_pre.normal[2]), 0.5)
            self.primitives.set_table_z(est_table_z_pre)
            holding_likely = self.primitives.is_holding_object(proprio.finger_width_m)

            # Fuse any active eye-in-hand wrist_cam depth captured on the previous inspect_viewpoint turn
            if pending_wrist_pts is not None and pending_wrist_pts.shape[0] > 0:
                aux_fg_pts = (
                    fuse_point_clouds(aux_fg_pts, pending_wrist_pts, voxel_downsample_m=0.005)
                    if aux_fg_pts is not None
                    else pending_wrist_pts
                )
            # Backfill strictly rays occluded by the robot's own arm links / elevated held payload
            aux_fg_pts = self._update_arm_shadow_infill(
                rgbd,
                proprio,
                aux_fg_pts,
                holding_likely=holding_likely,
            )
            aux_label: str | None = None
            vlm_aux_rgb = aux_rgb
            if pending_wrist_rgb is not None:
                vlm_aux_rgb = pending_wrist_rgb
                aux_label = (
                    "Image 2 (EYE-IN-HAND WRIST CAMERA CLOSE-UP captured from inspect_viewpoint — "
                    "inspect interior cavities, hidden objects, and fine geometry):"
                )
            pending_wrist_rgb = None
            pending_wrist_pts = None

            # Pure RGB-D Set-of-Mark (SoM) 3D object tagging + Persistent 3D Scene Memory update
            # (skip redundant ESDF build here; reuse pre_fg_pts across free-slot & primitive planning!)
            pre_fg_pts, _ = self.synthesizer.extract_foreground_points(
                rgbd,
                proprio,
                table_plane_pre,
                extra_points_world=aux_fg_pts,
            )
            pre_obbs = (
                extract_obb_obstacles_from_points(pre_fg_pts, pad_m=0.006, build_esdf=False)[0]
                if pre_fg_pts.shape[0] >= 8
                else []
            )
            som_detections: list[SoMDetection] = build_som_detections(rgbd, pre_obbs)
            som_by_id = {d.mark_id: d for d in som_detections}
            if self.viz is not None and self.viz.enabled:
                self.viz.set_obstacles(pre_obbs)
                self.viz.set_placement_footprint(None)
                self.viz.update_live_state(proprio.ee_pos, None)
            self.scene_memory.update_from_detections(
                turn,
                som_detections,
                holding_likely=holding_likely,
                ee_pos=proprio.ee_pos,
            )
            vlm_rgb = (
                draw_som_overlay(rgbd.rgb, som_detections)
                if (self.enable_som_overlay and som_detections and getattr(self.backend, "draw_grid", False))
                else rgbd.rgb
            )

            image_axes = describe_image_world_axes(rgbd)
            proprio_summary: dict[str, Any] = {
                "ee_pos_m": [round(float(x), 3) for x in proprio.ee_pos],
                "jaw_width_mm": round(float(proprio.finger_width_m) * 1000.0, 1),
                "holding_object_likely": holding_likely,
            }
            non_held_fg_pts = (
                filter_non_held_foreground_points(
                    pre_fg_pts,
                    ee_pos=proprio.ee_pos,
                    held_obj_points=self.primitives._held_obj_points_world,
                    held_radius_m=self.primitives.held_object_centered_radius_m(),
                )
                if holding_likely
                else pre_fg_pts
            )
            if holding_likely:
                held_rad_now = self.primitives.held_object_centered_radius_m()
                slot_hint = self.find_free_placement_slot(
                    rgbd,
                    proprio,
                    table_plane_pre,
                    held_payload_radius=held_rad_now,
                    precomputed_fg_pts=non_held_fg_pts,
                )
                if slot_hint.is_valid:
                    proprio_summary["free_parking_slot_m"] = [round(float(x), 3) for x in slot_hint.world_xyz]
                    free_box = project_world_disk_to_box_yxyx(
                        rgbd,
                        slot_hint.world_xyz,
                        radius_m=max(0.032, held_rad_now),
                    )
                    if free_box is not None:
                        proprio_summary["free_placement_box_yxyx"] = list(free_box)
                    if self.viz is not None and self.viz.enabled:
                        self.viz.set_free_slot(slot_hint.world_xyz, radius_m=max(0.032, held_rad_now))
            elif self.viz is not None and self.viz.enabled:
                self.viz.set_free_slot(None)

            # 2. Ask pluggable VLM backend for next universal primitive (Dual-View + SoM + Scene Memory!)
            if on_turn_status is not None:
                on_turn_status(turn, "THINKING", "WAITING", f"Querying {self.backend.name}...")
            vlm_kwargs: dict[str, Any] = {
                "rgb": vlm_rgb,
                "task_prompt": task_prompt,
                "image_axes": image_axes,
                "proprio_summary": proprio_summary,
                "last_telemetry": last_telemetry,
                "history": history,
                "step_index": turn,
                "aux_rgb": vlm_aux_rgb,
                "som_detections": [d.to_prompt_dict() for d in som_detections],
                "scene_memory": self.scene_memory.summarize_for_prompt(),
                "aux_label": aux_label,
            }
            if prior_tasks:
                vlm_kwargs["prior_tasks"] = prior_tasks
            # Keep backwards-compatibility with custom VLMReasonerBackend subclasses omitting newer kwargs
            try:
                sig = inspect.signature(self.backend.decide_next_action)
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if not accepts_var_kw:
                    vlm_kwargs = {k: v for k, v in vlm_kwargs.items() if k in sig.parameters}
            except (TypeError, ValueError):
                pass

            try:
                decision = self.backend.decide_next_action(**vlm_kwargs)
            except (ValueError, json.JSONDecodeError) as exc:
                consecutive_invalid += 1
                decision = VLMPlanDecision(
                    reasoning=f"Malformed VLM output ({exc})",
                    primitive="INVALID",
                )
                exec_result = PhysicalExecutionResult(
                    primitive="INVALID",
                    event=PhysicalEvent.EVENT_INVALID_ACTION,
                    success=False,
                    message=f"Could not parse VLM JSON decision: {exc}",
                    start_pos=proprio.ee_pos.copy(),
                    end_pos=proprio.ee_pos.copy(),
                    distance_moved_m=0.0,
                    target_distance_m=0.0,
                    peak_force_n=0.0,
                    final_force_vec=np.zeros(3),
                    estimated_payload_n=0.0,
                    refined_axis=None,
                    jaw_width_m=proprio.finger_width_m,
                    steps_taken=0,
                )
                turns.append(TurnRecord(turn, decision, None, 0, exec_result))
                interrupts.append(PhysicalEvent.EVENT_INVALID_ACTION.value)
                last_telemetry = exec_result.to_vlm_telemetry()
                last_telemetry["holding_after"] = holding_likely
                history.append(
                    {
                        "turn": turn,
                        "executed_primitive": "INVALID",
                        "direction": None,
                        "event": exec_result.event.value,
                        "moved_m": 0.0,
                        "peak_force_n": 0.0,
                        "holding_after": holding_likely,
                        "result": exec_result.message[:160],
                    }
                )
                if on_turn_status is not None:
                    on_turn_status(turn, "INVALID", exec_result.event.value, exec_result.message[:100])
                if consecutive_invalid >= 4:
                    status = "FAIL"
                    break
                continue

            if on_decision is not None:
                on_decision(turn, decision)
            prim = decision.primitive.strip()
            if on_turn_status is not None:
                on_turn_status(turn, prim, "RUNNING", decision.reasoning[:80])
            if prim == "DONE":
                turns.append(TurnRecord(turn, decision, None, 0, None))
                status = "DONE"
                if on_turn_status is not None:
                    on_turn_status(turn, prim, "DONE", decision.reasoning[:80])
                break
            if prim == "FAIL":
                turns.append(TurnRecord(turn, decision, None, 0, None))
                status = "FAIL"
                if on_turn_status is not None:
                    on_turn_status(turn, prim, "FAIL", decision.reasoning[:80])
                break

            # 3. Raw-depth RANSAC tabletop plane + Dual-View PCA pose + fine OBB/ESDF obstacles
            table_plane = table_plane_pre
            est_table_z = est_table_z_pre
            pose_6d: GraspPose6D | None = None
            obstacles: list[Any] = []
            scene_esdf = None
            exec_result: PhysicalExecutionResult | None = None

            try:
                # Resolve Set-of-Mark target_id -> 3D-grounded 2D box (keeps explicit box for sub-parts like handles).
                # When guarded_transport_and_place sets use_free_slot=True, ignore any stale target_id / box_yxyx!
                use_free_slot_req = (
                    prim == "guarded_transport_and_place"
                    and bool(decision.params.get("use_free_slot", False))
                )
                resolved_box = None if use_free_slot_req else decision.box_yxyx
                if decision.target_id is not None and not use_free_slot_req:
                    if decision.affordance_type == "handle_pull" and resolved_box is None:
                        raise ValueError(
                            "handle_pull targets a protruding handle sub-part, not a whole-structure Set-of-Mark badge. "
                            "Set target_id to null and provide a tight box_yxyx strictly around the protruding handle bar in Image 1."
                        )
                    if decision.target_id in som_by_id:
                        if resolved_box is None or decision.affordance_type != "handle_pull":
                            resolved_box = som_by_id[decision.target_id].box_yxyx
                    elif resolved_box is None:
                        raise ValueError(
                            f"Unknown Set-of-Mark target_id={decision.target_id}; "
                            f"valid IDs on Image 1: {sorted(som_by_id.keys())}."
                        )

                if prim == "release_and_clear":
                    self.primitives.release_and_clear_view()
                    st_after = self.boundary.get_proprioception()
                    exec_result = PhysicalExecutionResult(
                        primitive="release_and_clear",
                        event=PhysicalEvent.SUCCESS,
                        success=True,
                        message="Released gripper and cleared camera view at home posture.",
                        start_pos=proprio.ee_pos.copy(),
                        end_pos=st_after.ee_pos.copy(),
                        distance_moved_m=float(np.linalg.norm(st_after.ee_pos - proprio.ee_pos)),
                        target_distance_m=0.0,
                        peak_force_n=0.0,
                        final_force_vec=np.zeros(3),
                        estimated_payload_n=0.0,
                        refined_axis=None,
                        jaw_width_m=st_after.finger_width_m,
                        steps_taken=0,
                    )

                elif prim == "approach_and_grasp":
                    if resolved_box is None:
                        raise ValueError("approach_and_grasp requires a Set-of-Mark `target_id` or 2D `box_yxyx`.")
                    aff = decision.affordance_type or "body_pinch"
                    pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                        rgbd,
                        resolved_box,
                        affordance_type=aff,
                        proprio=proprio,
                        table_plane=table_plane,
                        direction_hint=decision.direction,
                        extra_points_world=aux_fg_pts,
                    )
                    if self.viz is not None and self.viz.enabled:
                        self.viz.set_target_pose(pose_6d.position, pose_6d.rotation)
                    obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                        rgbd,
                        proprio,
                        table_plane,
                        exclude_centers=[pose_6d.position],
                        exclude_radius_m=0.020,
                        exclude_cluster_points=pose_6d.object_points_world,
                        precomputed_fg_pts=pre_fg_pts,
                    )
                    # Live ~10 Hz RGB-D tracking for moving grasp targets (excluding offset-pinned handles/rims)
                    goal_update_fn = None
                    if self.enable_live_tracking and aff in ("top_grasp", "body_pinch"):
                        tracker = LiveRGBDTargetTracker.from_vlm_box(
                            self.boundary,
                            rgbd,
                            resolved_box,
                            pose_6d,
                            table_plane,
                            proprio,
                            frame_transform_fn=(corr.apply if corr is not None else None),
                        )
                        goal_update_fn = tracker.update

                    # Always trust metric RGB-D PCA gripper_width_m (never let a 2D VLM guess shrink
                    # pre-grasp jaw opening below the measured 3D object span!).
                    exec_result = self.primitives.approach_and_grasp(
                        pose_6d,
                        width=None,
                        max_grip_force=float(decision.params.get("max_grip_force", 45.0)),
                        obstacles=obstacles,
                        esdf=scene_esdf,
                        goal_update_fn=goal_update_fn,
                    )

                elif prim == "constrained_slide":
                    axis_vec = parse_coarse_direction(decision.direction)
                    if axis_vec is None:
                        axis_vec = parse_coarse_direction(decision.params.get("axis_vec"))
                    if axis_vec is None:
                        raise ValueError("constrained_slide requires a 3D `direction` or `params.axis_vec`.")
                    comp_ax = parse_coarse_direction(decision.params.get("compliance_axis"))
                    exec_result = self.primitives.constrained_slide(
                        axis_vec=axis_vec,
                        distance=float(decision.params.get("distance", 0.14)),
                        max_force=float(decision.params.get("max_force", 22.0)),
                        compliance_axis=comp_ax,
                        pull_speed=float(decision.params.get("pull_speed", 0.085)),
                        release_at_end=bool(decision.params.get("release_at_end", False)),
                    )

                elif prim == "constrained_hinge":
                    rad_hint = float(decision.params.get("radius_hint_m", 0.18))
                    hinge_ax = parse_coarse_direction(decision.params.get("hinge_axis"))
                    tan_hint = parse_coarse_direction(decision.direction)
                    if tan_hint is None:
                        tan_hint = parse_coarse_direction(decision.params.get("tangent_hint"))
                    if rad_hint <= 0.025 and hinge_ax is None:
                        hinge_ax = tan_hint
                    if hinge_ax is None:
                        hinge_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    if rad_hint > 0.025 and tan_hint is None:
                        raise ValueError("constrained_hinge arc mode requires initial `direction` tangent hint.")
                    sweep_req = float(decision.params.get("sweep_angle_rad", 0.95))
                    ax_n = float(np.linalg.norm(hinge_ax))
                    ax_z = abs(float(hinge_ax[2])) / max(ax_n, 1e-9)
                    if (
                        rad_hint <= 0.025
                        and ax_z < 0.45
                        and abs(sweep_req) >= 2.2
                        and holding_likely
                        and self.primitives._last_grasp_affordance != "handle_pull"
                    ):
                        raise ValueError(
                            "Do NOT use constrained_hinge to invert or flip a free tabletop object "
                            "(twisting at table height collides with neighbors). The object is still safely held — "
                            "call guarded_transport_and_place with params={'invert': true, 'use_free_slot': true} "
                            "(or a clear target surface box_yxyx with 'invert': true) instead."
                        )
                    exec_result = self.primitives.constrained_hinge(
                        hinge_axis_world=hinge_ax,
                        tangent_hint=tan_hint,
                        sweep_angle_rad=sweep_req,
                        radius_hint_m=rad_hint,
                        max_force=float(decision.params.get("max_force", 20.0)),
                        angular_speed=float(decision.params.get("angular_speed", 0.55)),
                        release_at_end=bool(decision.params.get("release_at_end", False)),
                    )

                elif prim == "guarded_transport_and_place":
                    if not self.primitives.is_holding_object(proprio.finger_width_m):
                        raise ValueError(
                            f"Cannot execute guarded_transport_and_place while gripper is empty "
                            f"(jaw_width={proprio.finger_width_m*1000:.1f} mm); call approach_and_grasp first."
                        )
                    use_free_slot = bool(decision.params.get("use_free_slot", False))
                    allow_stacking = bool(decision.params.get("allow_stacking", False))
                    held_rad_c = self.primitives.held_object_centered_radius_m()
                    if use_free_slot:
                        slot_auto = self.find_free_placement_slot(
                            rgbd,
                            proprio,
                            table_plane,
                            held_payload_radius=held_rad_c,
                            precomputed_fg_pts=non_held_fg_pts,
                        )
                        if not slot_auto.is_valid:
                            exec_result = PhysicalExecutionResult(
                                primitive="guarded_transport_and_place",
                                event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                                success=False,
                                message=(
                                    "No unobstructed tabletop pocket with sufficient clearance for the held "
                                    "object was found. Still holding object safely; clear a spot first."
                                ),
                                start_pos=proprio.ee_pos.copy(),
                                end_pos=proprio.ee_pos.copy(),
                                distance_moved_m=0.0,
                                target_distance_m=0.0,
                                peak_force_n=0.0,
                                final_force_vec=np.zeros(3),
                                estimated_payload_n=self.primitives._estimated_payload_n,
                                refined_axis=None,
                                jaw_width_m=proprio.finger_width_m,
                                steps_taken=0,
                                telemetry={"reason_code": "no_free_slot"},
                            )
                        else:
                            R_place_auto = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
                            pose_6d = GraspPose6D(
                                position=slot_auto.world_xyz.copy(),
                                rotation=R_place_auto,
                                approach_vector=R_place_auto[:, 2].copy(),
                                gripper_width_m=0.076,
                                affordance_type="flat_surface",
                                object_extent_xyz=np.array([0.08, 0.08, 0.01], dtype=np.float64),
                                object_top_z=float(slot_auto.world_xyz[2]),
                                n_points=10,
                                confidence=1.0,
                            )
                    else:
                        if resolved_box is None:
                            raise ValueError("guarded_transport_and_place requires a target `target_id` or `box_yxyx`.")
                        pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                            rgbd,
                            resolved_box,
                            affordance_type=decision.affordance_type or "flat_surface",
                            proprio=proprio,
                            table_plane=table_plane,
                            direction_hint=decision.direction,
                            extra_points_world=aux_fg_pts,
                        )
                        safety = audit_placement_footprint(
                            rgbd,
                            pose_6d.position,
                            table_plane,
                            held_radius_m=held_rad_c,
                            other_fg_pts=non_held_fg_pts,
                            proprio=proprio,
                            workspace_xy_bounds=self.synthesizer.workspace_xy_bounds,
                            allow_stacking=allow_stacking,
                            targeted_object_id=decision.target_id,
                            extra_surface_pts=aux_fg_pts,
                        )
                        if self.viz is not None and self.viz.enabled:
                            self.viz.set_target_pose(pose_6d.position, pose_6d.rotation)
                            self.viz.set_placement_footprint(
                                pose_6d.position,
                                radius_m=held_rad_c + 0.010,
                                is_safe=safety.is_safe,
                            )
                            if safety.suggested_slot_xyz is not None:
                                self.viz.set_free_slot(safety.suggested_slot_xyz, radius_m=max(0.032, held_rad_c))
                        if not safety.is_safe:
                            exec_result = PhysicalExecutionResult(
                                primitive="guarded_transport_and_place",
                                event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                                success=False,
                                message=safety.reason,
                                start_pos=proprio.ee_pos.copy(),
                                end_pos=proprio.ee_pos.copy(),
                                distance_moved_m=0.0,
                                target_distance_m=float(np.linalg.norm(pose_6d.position - proprio.ee_pos)),
                                peak_force_n=0.0,
                                final_force_vec=np.zeros(3),
                                estimated_payload_n=self.primitives._estimated_payload_n,
                                refined_axis=None,
                                jaw_width_m=proprio.finger_width_m,
                                steps_taken=0,
                                telemetry={
                                    "reason_code": safety.reason_code,
                                    "allow_stacking": allow_stacking,
                                    "occupied_max_height_cm": round(safety.occupied_max_height_m * 100.0, 1),
                                    "surface_height_span_cm": round(safety.surface_height_span_m * 100.0, 1),
                                    "min_clearance_cm": round(safety.min_clearance_m * 100.0, 1),
                                    "suggested_box_yxyx": (
                                        list(safety.suggested_box_yxyx)
                                        if safety.suggested_box_yxyx is not None
                                        else None
                                    ),
                                },
                            )

                    if exec_result is None and pose_6d is not None:
                        obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                            rgbd,
                            proprio,
                            table_plane,
                            exclude_centers=[pose_6d.position, proprio.ee_pos],
                            exclude_radius_m=0.025,
                            exclude_cluster_points=self.primitives._held_obj_points_world,
                            precomputed_fg_pts=non_held_fg_pts,
                        )
                        place_tracker_fn = None
                        if self.enable_live_tracking and resolved_box is not None:
                            place_tracker = LiveRGBDTargetTracker.from_vlm_box(
                                self.boundary,
                                rgbd,
                                resolved_box,
                                pose_6d,
                                table_plane,
                                proprio,
                                frame_transform_fn=(corr.apply if corr is not None else None),
                            )
                            place_tracker_fn = place_tracker.update

                        invert_req = bool(
                            decision.params.get("invert", False)
                            or decision.params.get("flip", False)
                            or decision.params.get("upside_down", False)
                        )
                        # If the held vessel was picked via cavity rim_grasp (one finger inside!) and
                        # invert=True is requested, set it gently upright at the target spot, re-perceive
                        # with live overhead RGB-D, switch cleanly to outside body_pinch, and then invert!
                        if (
                            invert_req
                            and self.primitives._last_grasp_affordance == "rim_grasp"
                            and self.primitives.held_object_centered_radius_m() <= 0.060
                        ):
                            set_up = self.primitives.guarded_transport_and_place(
                                pose_6d,
                                upright_lock=True,
                                touchdown_force=float(decision.params.get("touchdown_force", 2.0)),
                                obstacles=obstacles,
                                esdf=scene_esdf,
                                release_on_place=True,
                                allow_stacking=allow_stacking,
                                invert=False,
                            )
                            if set_up.success:
                                self.primitives.release_and_clear_view()
                                p_re = self.boundary.get_proprioception()
                                rgbd_re = self.boundary.capture_rgbd(
                                    camera_name=self.camera_name,
                                    width=self.img_width,
                                    height=self.img_height,
                                )
                                if corr is not None:
                                    rgbd_re = corr.apply(rgbd_re)
                                re_box = project_world_disk_to_box_yxyx(
                                    rgbd_re,
                                    pose_6d.position,
                                    radius_m=0.095,
                                )
                                if re_box is not None:
                                    re_pose = self.synthesizer.synthesize_pose_from_2d_box(
                                        rgbd_re,
                                        re_box,
                                        affordance_type="body_pinch",
                                        proprio=p_re,
                                        table_plane=table_plane,
                                    )
                                    re_obs, re_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                                        rgbd_re,
                                        p_re,
                                        table_plane,
                                        exclude_centers=[re_pose.position],
                                        exclude_radius_m=0.025,
                                        exclude_cluster_points=re_pose.object_points_world,
                                    )
                                    re_grasp = self.primitives.approach_and_grasp(
                                        re_pose,
                                        max_grip_force=45.0,
                                        obstacles=re_obs,
                                        esdf=re_esdf,
                                    )
                                    if re_grasp.success:
                                        obstacles, scene_esdf = re_obs, re_esdf
                                    else:
                                        exec_result = re_grasp
                            else:
                                exec_result = set_up

                        if exec_result is None:
                            exec_result = self.primitives.guarded_transport_and_place(
                                pose_6d,
                                upright_lock=bool(decision.params.get("upright_lock", True)),
                                touchdown_force=float(decision.params.get("touchdown_force", 2.0)),
                                obstacles=obstacles,
                                esdf=scene_esdf,
                                release_on_place=bool(decision.params.get("release_on_place", True)),
                                goal_update_fn=place_tracker_fn,
                                allow_stacking=allow_stacking,
                                invert=invert_req,
                            )

                elif prim == "spiral_insert":
                    if resolved_box is None:
                        raise ValueError("spiral_insert requires a target socket `target_id` or `box_yxyx`.")
                    pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                        rgbd,
                        resolved_box,
                        affordance_type=decision.affordance_type or "flat_surface",
                        proprio=proprio,
                        table_plane=table_plane,
                        direction_hint=decision.direction,
                        extra_points_world=aux_fg_pts,
                    )
                    obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                        rgbd,
                        proprio,
                        table_plane,
                        exclude_centers=[pose_6d.position, proprio.ee_pos],
                        exclude_radius_m=0.030,
                        exclude_cluster_points=self.primitives._held_obj_points_world,
                        precomputed_fg_pts=pre_fg_pts,
                    )
                    exec_result = self.primitives.spiral_insert(
                        pose_6d,
                        search_radius_m=float(decision.params.get("search_radius_m", 0.018)),
                        insert_depth_m=float(decision.params.get("insert_depth_m", 0.020)),
                        max_force=float(decision.params.get("max_force", 16.0)),
                        down_force_n=float(decision.params.get("down_force_n", 4.5)),
                        obstacles=obstacles,
                        esdf=scene_esdf,
                        release_on_insert=bool(decision.params.get("release_on_insert", True)),
                    )

                elif prim == "inspect_viewpoint":
                    look_at_raw = decision.params.get("look_at_xyz")
                    if isinstance(look_at_raw, (list, tuple)) and len(look_at_raw) == 3:
                        look_at = np.array([float(v) for v in look_at_raw], dtype=np.float64)
                    elif decision.target_id is not None and decision.target_id in som_by_id:
                        look_at = som_by_id[decision.target_id].center_xyz.copy()
                    elif resolved_box is not None:
                        pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                            rgbd,
                            resolved_box,
                            affordance_type="flat_surface",
                            proprio=proprio,
                            table_plane=table_plane,
                            extra_points_world=aux_fg_pts,
                        )
                        look_at = pose_6d.position.copy()
                    else:
                        raise ValueError("inspect_viewpoint requires `target_id`, `box_yxyx`, or `params.look_at_xyz`.")
                    obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                        rgbd,
                        proprio,
                        table_plane,
                        exclude_centers=[proprio.ee_pos],
                        exclude_radius_m=0.025,
                        exclude_cluster_points=self.primitives._held_obj_points_world,
                        precomputed_fg_pts=pre_fg_pts,
                    )
                    az_raw = decision.params.get("azimuth_deg")
                    exec_result = self.primitives.inspect_viewpoint(
                        look_at,
                        standoff_m=float(decision.params.get("standoff_m", 0.22)),
                        elev_deg=float(decision.params.get("elev_deg", 55.0)),
                        azimuth_deg=float(az_raw) if az_raw is not None else None,
                        obstacles=obstacles,
                        esdf=scene_esdf,
                    )
                    if exec_result.success:
                        try:
                            wrist_frame = self.boundary.capture_rgbd(
                                camera_name="wrist_cam",
                                width=self.img_width,
                                height=self.img_height,
                            )
                            st_w = self.boundary.get_proprioception()
                            pending_wrist_rgb = wrist_frame.rgb.copy()
                            w_non_arm = _non_arm_point_mask(
                                wrist_frame.points_world,
                                wrist_frame.valid_mask,
                                st_w.arm_link_spheres,
                                inflate_m=0.024,
                            )
                            raw_w = wrist_frame.points_world[w_non_arm]
                            if raw_w.shape[0] > 0:
                                pending_wrist_pts = fuse_point_clouds(raw_w, None, voxel_downsample_m=0.005)
                        except Exception:
                            pending_wrist_rgb = None
                            pending_wrist_pts = None

                elif prim == "move_blocker":
                    # Declutter blocking object -> park safely onto find_free_placement_slot() edge pocket
                    grasp_res: PhysicalExecutionResult | None = None
                    if not holding_likely:
                        if resolved_box is None:
                            raise ValueError("move_blocker requires `target_id` or `box_yxyx` when hand is empty.")
                        aff_b = decision.affordance_type or "body_pinch"
                        pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                            rgbd,
                            resolved_box,
                            affordance_type=aff_b,
                            proprio=proprio,
                            table_plane=table_plane,
                            direction_hint=decision.direction,
                            extra_points_world=aux_fg_pts,
                        )
                        obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                            rgbd,
                            proprio,
                            table_plane,
                            exclude_centers=[pose_6d.position],
                            exclude_radius_m=0.020,
                            exclude_cluster_points=pose_6d.object_points_world,
                            extra_points_world=aux_fg_pts,
                        )
                        grasp_res = self.primitives.approach_and_grasp(
                            pose_6d,
                            width=None,
                            max_grip_force=float(decision.params.get("max_grip_force", 55.0)),
                            obstacles=obstacles,
                            esdf=scene_esdf,
                        )
                        if grasp_res.event != PhysicalEvent.SUCCESS:
                            exec_result = grasp_res
                        else:
                            self.scene_memory.record_grasp(turn, pose_6d.position)

                    if exec_result is None:
                        avoid_center = pose_6d.position[:2] if pose_6d is not None else proprio.ee_pos[:2]
                        blocker_fg = filter_non_held_foreground_points(
                            pre_fg_pts,
                            ee_pos=proprio.ee_pos,
                            held_obj_points=self.primitives._held_obj_points_world,
                            held_radius_m=self.primitives.held_object_centered_radius_m(),
                        )
                        slot = self.find_free_placement_slot(
                            rgbd,
                            proprio,
                            table_plane,
                            held_payload_radius=self.primitives.held_object_centered_radius_m(),
                            precomputed_fg_pts=blocker_fg,
                            avoid_xy=avoid_center,
                            avoid_radius_m=0.14,
                        )
                        if not slot.is_valid:
                            exec_result = PhysicalExecutionResult(
                                primitive="move_blocker",
                                event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                                success=False,
                                message=(
                                    f"No clear parking slot available (max clearance {slot.clearance_m*100:.1f} cm). "
                                    "Still holding object safely; choose an explicit open destination."
                                ),
                                start_pos=grasp_res.start_pos if grasp_res is not None else proprio.ee_pos.copy(),
                                end_pos=proprio.ee_pos.copy(),
                                distance_moved_m=0.0,
                                target_distance_m=0.0,
                                peak_force_n=grasp_res.peak_force_n if grasp_res is not None else 0.0,
                                final_force_vec=np.zeros(3),
                                estimated_payload_n=self.primitives._estimated_payload_n,
                                refined_axis=None,
                                jaw_width_m=proprio.finger_width_m,
                                steps_taken=grasp_res.steps_taken if grasp_res is not None else 0,
                                telemetry={"slot_valid": False, "clearance_cm": round(slot.clearance_m * 100.0, 1)},
                            )
                        else:
                            R_place = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
                            slot_pose = GraspPose6D(
                                position=slot.world_xyz.copy(),
                                rotation=R_place,
                                approach_vector=R_place[:, 2].copy(),
                                gripper_width_m=0.076,
                                affordance_type="flat_surface",
                                object_extent_xyz=np.array([0.08, 0.08, 0.01], dtype=np.float64),
                                object_top_z=float(slot.world_xyz[2]),
                                n_points=10,
                                confidence=1.0,
                            )
                            if not obstacles or scene_esdf is None:
                                obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                                    rgbd,
                                    proprio,
                                    table_plane,
                                    exclude_centers=[slot_pose.position, proprio.ee_pos],
                                    exclude_radius_m=0.025,
                                    exclude_cluster_points=self.primitives._held_obj_points_world,
                                    precomputed_fg_pts=blocker_fg,
                                )
                            place_res = self.primitives.guarded_transport_and_place(
                                slot_pose,
                                upright_lock=True,
                                touchdown_force=float(decision.params.get("touchdown_force", 2.0)),
                                obstacles=obstacles,
                                esdf=scene_esdf,
                                release_on_place=True,
                            )
                            total_steps_extra = grasp_res.steps_taken if grasp_res is not None else 0
                            exec_result = PhysicalExecutionResult(
                                primitive="move_blocker",
                                event=place_res.event,
                                success=place_res.success,
                                message=(
                                    f"Relocated blocker to edge slot {slot.world_xyz.round(3).tolist()} "
                                    f"(clr={slot.clearance_m*100:.1f} cm): {place_res.message}"
                                ),
                                start_pos=grasp_res.start_pos if grasp_res is not None else place_res.start_pos,
                                end_pos=place_res.end_pos,
                                distance_moved_m=place_res.distance_moved_m,
                                target_distance_m=place_res.target_distance_m,
                                peak_force_n=max(grasp_res.peak_force_n if grasp_res is not None else 0.0, place_res.peak_force_n),
                                final_force_vec=place_res.final_force_vec,
                                estimated_payload_n=place_res.estimated_payload_n,
                                refined_axis=None,
                                jaw_width_m=place_res.jaw_width_m,
                                steps_taken=total_steps_extra + place_res.steps_taken,
                                telemetry={"slot_xyz": slot.world_xyz.round(3).tolist(), "slot_valid": slot.is_valid},
                            )
                            pose_6d = slot_pose

                elif prim == "pivot_and_pour":
                    if resolved_box is None:
                        raise ValueError("pivot_and_pour requires a target container `target_id` or `box_yxyx`.")
                    pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                        rgbd,
                        resolved_box,
                        affordance_type=decision.affordance_type or "flat_surface",
                        proprio=proprio,
                        table_plane=table_plane,
                        direction_hint=decision.direction,
                        extra_points_world=aux_fg_pts,
                    )
                    obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                        rgbd,
                        proprio,
                        table_plane,
                        exclude_centers=[pose_6d.position, proprio.ee_pos],
                        exclude_radius_m=0.025,
                        exclude_cluster_points=self.primitives._held_obj_points_world,
                        precomputed_fg_pts=pre_fg_pts,
                    )
                    # Target spout pouring point cleanly centered ~6.2 cm above receiving container rim
                    pour_pt = pose_6d.position.copy()
                    pour_pt[2] = max(float(pose_6d.object_top_z) + 0.062, est_table_z + 0.110)
                    pour_axis = parse_coarse_direction(decision.params.get("pour_axis") or decision.direction)
                    exec_result = self.primitives.pivot_and_pour(
                        axis_point=pour_pt,
                        angle_rad=float(decision.params.get("angle_rad", 2.15)),
                        rate=float(decision.params.get("rate", 0.70)),
                        pour_axis=pour_axis,
                        obstacles=obstacles,
                        esdf=scene_esdf,
                    )

                elif prim == "deformable_route":
                    from vmfl_v2.deformable_skills import tension_guarded_deformable_route

                    if resolved_box is None:
                        raise ValueError("deformable_route requires a target destination `target_id` or `box_yxyx`.")
                    pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                        rgbd,
                        resolved_box,
                        affordance_type=decision.affordance_type or "flat_surface",
                        proprio=proprio,
                        table_plane=table_plane,
                        direction_hint=decision.direction,
                        extra_points_world=aux_fg_pts,
                    )
                    obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
                        rgbd,
                        proprio,
                        table_plane,
                        exclude_centers=[pose_6d.position, proprio.ee_pos],
                        exclude_radius_m=0.025,
                        exclude_cluster_points=self.primitives._held_obj_points_world,
                        precomputed_fg_pts=pre_fg_pts,
                    )
                    if self.viz is not None and self.viz.enabled:
                        self.viz.set_target_pose(pose_6d.position, pose_6d.rotation)
                    exec_result = tension_guarded_deformable_route(
                        self.primitives,
                        pose_6d.position,
                        obstacles=obstacles,
                        esdf=scene_esdf,
                        drape_clearance_m=float(decision.params.get("drape_clearance_m", 0.095)),
                        max_tension_n=float(decision.params.get("max_tension_n", 14.0)),
                        release_on_place=bool(decision.params.get("release_on_place", True)),
                    )

                else:
                    raise ValueError(f"Unsupported primitive emitted by VLM: {prim!r}")
                consecutive_invalid = 0
            except ValueError as exc:
                consecutive_invalid += 1
                exec_result = PhysicalExecutionResult(
                    primitive=prim,
                    event=PhysicalEvent.EVENT_INVALID_ACTION,
                    success=False,
                    message=f"Invalid action or RGB-D pose synthesis error: {exc}",
                    start_pos=proprio.ee_pos.copy(),
                    end_pos=proprio.ee_pos.copy(),
                    distance_moved_m=0.0,
                    target_distance_m=0.0,
                    peak_force_n=0.0,
                    final_force_vec=np.zeros(3),
                    estimated_payload_n=0.0,
                    refined_axis=None,
                    jaw_width_m=proprio.finger_width_m,
                    steps_taken=0,
                )

            turns.append(TurnRecord(turn, decision, pose_6d, len(obstacles), exec_result))
            assert exec_result is not None
            total_steps += exec_result.steps_taken
            last_telemetry = exec_result.to_vlm_telemetry()
            st_post = self.boundary.get_proprioception()
            holding_after = self.primitives.is_holding_object(st_post.finger_width_m)
            last_telemetry["holding_after"] = holding_after
            # Store strictly FACTUAL executed outcomes (never unexecuted future-plan prose!)
            # plus brief grasp context only for what was actually grasped, so the model remembers
            # why it picked up an object without confusing planned slides with executed slides.
            entry: dict[str, Any] = {
                "turn": turn,
                "executed_primitive": prim,
                "direction": decision.direction,
                "event": exec_result.event.value,
                "moved_m": round(float(exec_result.distance_moved_m), 3),
                "peak_force_n": round(float(exec_result.peak_force_n), 1),
                "holding_after": holding_after,
                "result": exec_result.message[:120],
            }
            if prim == "approach_and_grasp" and holding_after:
                entry["grasped_for"] = decision.affordance_type or "object"
                if pose_6d is not None:
                    self.scene_memory.record_grasp(turn, pose_6d.position)
                    self._carve_grasped_object_from_cache(pose_6d, table_plane)
            elif (
                prim in ("guarded_transport_and_place", "spiral_insert", "move_blocker", "deformable_route")
                and exec_result.success
                and not holding_after
                and pose_6d is not None
            ):
                self.scene_memory.record_placement(turn, pose_6d.position, context=prim)
            if (
                prim in ("constrained_slide", "constrained_hinge", "move_blocker", "deformable_route")
                and exec_result.distance_moved_m > 0.015
            ):
                self._unoccluded_scene_pts = None
            history.append(entry)
            if on_turn_status is not None:
                on_turn_status(turn, prim, exec_result.event.value, exec_result.message[:80])

            # 4. Physical Interrupt Bridge -> retract arm out of camera line-of-sight on empty-hand
            #    grasp misses or after completing a placement so the next scene capture is unobstructed.
            if exec_result.event == PhysicalEvent.EVENT_INVALID_ACTION:
                interrupts.append(exec_result.event.value)
                if consecutive_invalid >= 4:
                    status = "FAIL"
                    break
            elif exec_result.event != PhysicalEvent.SUCCESS:
                interrupts.append(exec_result.event.value)
                already_local_hover = bool(exec_result.telemetry.get("local_hover_backoff", False))
                if clear_view_on_interrupt or exec_result.event == PhysicalEvent.EVENT_SLIP or (
                    not already_local_hover
                    and (
                        exec_result.event == PhysicalEvent.EVENT_GRASP_MISS
                        or (exec_result.event == PhysicalEvent.EVENT_UNEXPECTED_CONTACT and not holding_after)
                    )
                ):
                    self.primitives.release_and_clear_view()
                if exec_result.event == PhysicalEvent.EVENT_GRASP_MISS and self.camera_name not in self._extrinsic_corr:
                    drift_checked = False
            elif prim in ("guarded_transport_and_place", "spiral_insert", "deformable_route", "pivot_and_pour", "move_blocker") and not holding_after:
                self.primitives.release_and_clear_view()

        return EpisodeTrace(
            task_prompt=task_prompt,
            backend_name=self.backend.name,
            status=status,
            turns=turns,
            interrupts_encountered=interrupts,
            total_sim_steps=total_steps,
        )
