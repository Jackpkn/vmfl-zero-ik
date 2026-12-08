"""7 Universal Parametric SE(3) Force-Motion & Active-Vision Primitives (1 kHz MIHC).

Replaces task-specific hardcoded Python scripts with general geometric/force primitives
powered strictly by the clean physics core in ``vmfl_v2.se3_field_net`` and gated behind
``RealRobotSensorBoundary`` (ZERO simulator ground-truth reads):

  1. ``approach_and_grasp(pose_6d, width, max_grip_force)``
  2. ``constrained_slide(axis_vec, distance, max_force, compliance_axis)``
  3. ``guarded_transport_and_place(target_pose_6d, upright_lock, touchdown_force)``
  4. ``pivot_and_pour(axis_point, angle_rad, rate)``
  5. ``constrained_hinge(hinge_axis_world, tangent_hint, sweep_angle_rad, radius_hint_m)``
  6. ``spiral_insert(target_pose_6d, search_radius_m, insert_depth_m, max_force)``
  7. ``inspect_viewpoint(look_at_xyz, standoff_m, elev_deg)``

Every primitive monitors the 1 kHz sensorless MIHC generalized-momentum observer and
immediately transitions into compliant hold on real physical anomalies:
  - ``EVENT_JAM``                (axial resistance exceeds ``max_force`` or mechanical stall)
  - ``EVENT_SLIP``               (load drop / jaw collapse while grasping or carrying)
  - ``EVENT_UNEXPECTED_CONTACT`` (unplanned free-space collision force)
  - ``EVENT_GRASP_MISS``         (jaws closed fully on empty air)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from paper_eval.sim2real_hardening import OnlineWFSysID
from vmfl_v2.esdf_grid import ObstacleOBB3D, VoxelESDF3D, box_or_obb_sdf_and_normal
from vmfl_v2.rgbd_affordance import GraspPose6D
from vmfl_v2.se3_field_net import (
    MIHCForceEstimate,
    ObstacleBox3D,
    OnlineBroydenVisualPullback,
    OnlineConstraintManifoldEstimator,
    OnlineHingeManifoldEstimator,
    SE3HarmonicPDE3D,
    SE3RiemannianController,
    SE3VoxelFieldNet3D,
    SE3WeakFormObserver,
    rot_axis_angle,
    so3_log_error,
)
from vmfl_v2.sensor_boundary import ProprioceptiveState, RobotSensorBoundary
from vmfl_v2.whole_arm_avoidance import compute_whole_arm_repulsive_torque
from vmfl_v2.whole_arm_planner import WholeArmRRTPlanner, predict_pde_whole_arm_clear


def fit_payload_local_spheres(
    obj_pts_world: np.ndarray | None,
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    *,
    fallback_extent_xyz: np.ndarray | None = None,
    fallback_offset_local: np.ndarray | None = None,
    safety_scale: float = 1.10,
) -> list[tuple[np.ndarray, float]]:
    """Decompose grasped object points in EE frame into 3-5 principal-axis spheres (1.1x margin)."""
    ee_p = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    ee_r = np.asarray(ee_rot, dtype=np.float64).reshape(3, 3)

    pts_loc: np.ndarray | None = None
    if obj_pts_world is not None:
        raw = np.asarray(obj_pts_world, dtype=np.float64).reshape(-1, 3)
        if raw.shape[0] >= 6:
            loc = (raw - ee_p[None, :]) @ ee_r
            valid = np.all(np.isfinite(loc), axis=1) & (np.linalg.norm(loc, axis=1) <= 0.42)
            if int(np.sum(valid)) >= 6:
                pts_loc = loc[valid]

    if pts_loc is None:
        ext = (
            np.asarray(fallback_extent_xyz, dtype=np.float64).reshape(3)
            if fallback_extent_xyz is not None
            else np.array([0.06, 0.06, 0.08], dtype=np.float64)
        )
        off = (
            np.asarray(fallback_offset_local, dtype=np.float64).reshape(3)
            if fallback_offset_local is not None
            else np.zeros(3, dtype=np.float64)
        )
        maj_ax = int(np.argmax(ext))
        half_maj = max(0.02, 0.5 * float(ext[maj_ax]))
        other = np.delete(ext, maj_ax)
        rad = float(np.clip(0.5 * float(np.max(other)) * safety_scale, 0.020, 0.14))
        spheres: list[tuple[np.ndarray, float]] = []
        for s in (-0.65, 0.0, 0.65):
            c = off.copy()
            c[maj_ax] += s * half_maj
            spheres.append((c, rad))
        return spheres

    mu = np.mean(pts_loc, axis=0)
    d_pts = pts_loc - mu[None, :]
    cov = (d_pts.T @ d_pts) / max(float(pts_loc.shape[0]), 1.0)
    _, eigvecs = np.linalg.eigh(cov)
    v_max = eigvecs[:, 2]
    s_proj = d_pts @ v_max
    s_lo = float(np.percentile(s_proj, 2.0))
    s_hi = float(np.percentile(s_proj, 98.0))
    span = max(0.02, s_hi - s_lo)
    n_spheres = 5 if span >= 0.15 else (4 if span >= 0.09 else 3)

    edges = np.linspace(s_lo - 1e-4, s_hi + 1e-4, n_spheres + 1)
    spheres_out: list[tuple[np.ndarray, float]] = []
    for k in range(n_spheres):
        in_slab = (s_proj >= edges[k]) & (s_proj <= edges[k + 1])
        s_mid = 0.5 * float(edges[k] + edges[k + 1])
        if int(np.sum(in_slab)) >= 2:
            sub = pts_loc[in_slab]
            c_k = np.median(sub, axis=0)
            dists = np.linalg.norm(sub - c_k[None, :], axis=1)
            r_k = float(np.clip(float(np.percentile(dists, 96.0)) * safety_scale, 0.018, 0.15))
        else:
            c_k = mu + s_mid * v_max
            dists_near = np.abs(s_proj - s_mid)
            nearest = pts_loc[np.argsort(dists_near)[: max(2, len(pts_loc) // n_spheres)]]
            r_k = float(np.clip(float(np.max(np.linalg.norm(nearest - c_k[None, :], axis=1))) * safety_scale, 0.020, 0.15))
        spheres_out.append((c_k, r_k))
    return spheres_out


def _filter_lift_obstacles_and_esdf(
    obstacles: Sequence[Any],
    esdf: VoxelESDF3D | None,
    grasp_center: np.ndarray,
    *,
    exclude_cluster_points: np.ndarray | None = None,
    target_exclude_radius_m: float = 0.020,
) -> tuple[list[Any], VoxelESDF3D | None]:
    """Exclude only target object cluster (within 2 cm of grasp) while keeping clutter active."""
    g = np.asarray(grasp_center, dtype=np.float64).reshape(3)
    lift_esdf = (
        esdf.without_target(
            near_center=g,
            near_radius_m=float(target_exclude_radius_m),
            cluster_points=exclude_cluster_points,
        )
        if esdf is not None
        else None
    )
    if not obstacles:
        return [], lift_esdf
    kept: list[Any] = []
    for obs in obstacles:
        sd, _, _ = box_or_obb_sdf_and_normal(g[None, :], [obs])
        if float(sd[0]) > 0.025:
            kept.append(obs)
        else:
            # Keep large/neighbor components whose center is > 6 cm from the grasp site
            obs_c = obs.center if hasattr(obs, "center") else np.asarray(obs[:3], dtype=np.float64)
            if float(np.linalg.norm(obs_c - g)) > 0.060:
                kept.append(obs)
    return kept, lift_esdf

_DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "kaggle_outputs" / "se3_voxel_weights_v2.npz"


class PhysicalEvent(str, Enum):
    """Structured physical execution outcomes & 1 kHz MIHC interrupt types."""

    SUCCESS = "SUCCESS"
    EVENT_JAM = "EVENT_JAM"
    EVENT_SLIP = "EVENT_SLIP"
    EVENT_UNEXPECTED_CONTACT = "EVENT_UNEXPECTED_CONTACT"
    EVENT_GRASP_MISS = "EVENT_GRASP_MISS"
    EVENT_TIMEOUT = "EVENT_TIMEOUT"
    EVENT_INVALID_ACTION = "EVENT_INVALID_ACTION"


@dataclass(frozen=True)
class PhysicalExecutionResult:
    """Rich physical telemetry returned to the VLM reasoner after every primitive."""

    primitive: str
    event: PhysicalEvent
    success: bool
    message: str
    start_pos: np.ndarray
    end_pos: np.ndarray
    distance_moved_m: float
    target_distance_m: float
    peak_force_n: float
    final_force_vec: np.ndarray
    estimated_payload_n: float
    refined_axis: np.ndarray | None
    jaw_width_m: float
    steps_taken: int
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_vlm_telemetry(self) -> dict[str, Any]:
        """Compact JSON-serializable telemetry dict for closed-loop VLM physical reasoning."""
        return {
            "primitive": self.primitive,
            "event": self.event.value,
            "success": self.success,
            "message": self.message,
            "distance_moved_m": round(float(self.distance_moved_m), 4),
            "target_distance_m": round(float(self.target_distance_m), 4),
            "peak_force_n": round(float(self.peak_force_n), 2),
            "final_force_vec_n": [round(float(x), 2) for x in self.final_force_vec],
            "estimated_payload_n": round(float(self.estimated_payload_n), 2),
            "refined_axis": (
                [round(float(x), 3) for x in self.refined_axis]
                if self.refined_axis is not None
                else None
            ),
            "jaw_width_mm": round(float(self.jaw_width_m) * 1000.0, 1),
            "extra": self.telemetry,
        }


class UniversalSE3Primitives:
    """Unified Physics/Safety Cerebellum executing the 4 Universal SE(3) Primitives."""

    def __init__(
        self,
        boundary: RobotSensorBoundary,
        *,
        weights_npz: str | Path | None = _DEFAULT_WEIGHTS,
        enable_sysid: bool = True,
        broyden_pullback: OnlineBroydenVisualPullback | None = None,
    ) -> None:
        if not isinstance(boundary, RobotSensorBoundary):
            raise TypeError(
                "UniversalSE3Primitives strictly requires a RobotSensorBoundary "
                "(never pass a raw simulator environment)."
            )
        self.boundary = boundary
        self.dt = float(boundary.dt)
        self._step_scale: float = max(0.25, 0.001 / max(self.dt, 1e-6))
        self._table_z: float = float(boundary.nominal_table_z)
        self.pde = SE3HarmonicPDE3D(bounds=boundary.workspace_bounds)
        w_path = Path(weights_npz) if weights_npz is not None else None
        self.field_net = SE3VoxelFieldNet3D(
            self.pde,
            weights_npz=w_path if (w_path is not None and w_path.is_file()) else None,
        )
        self.observer = SE3WeakFormObserver(dt=self.dt)
        self.controller = SE3RiemannianController(
            q_min=boundary.q_min,
            q_max=boundary.q_max,
            q_home=boundary.q_home,
            torque_limit=boundary.torque_limit,
        )
        self.sysid = OnlineWFSysID() if enable_sysid else None
        self.broyden = broyden_pullback or OnlineBroydenVisualPullback(action_dim=2)
        self.whole_arm_planner = WholeArmRRTPlanner(boundary)

        self._held_grip_half_m: float = 0.04
        self._estimated_payload_n: float = 0.0
        self._last_grasp_spout_height_m: float = 0.024
        self._last_grasp_radius_m: float = 0.028
        self._last_grasp_affordance: str = ""
        self._held_handle_axis_local: np.ndarray | None = None
        self._held_bottom_offset_m: float = 0.0
        self._held_obj_center_offset_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._held_payload_local_spheres: list[tuple[np.ndarray, float]] = []
        self._held_obj_points_world: np.ndarray | None = None
        self._observer_initialized: bool = False
        self._prev_qdot: np.ndarray = np.zeros(7, dtype=np.float64)
        self._fast_proprio: bool = "include_link_kinematics" in inspect.signature(
            boundary.get_proprioception
        ).parameters
        self._sysid_step_ctr: int = 0
        self._viz_step_ctr: int = 0
        self.viz: Any = None
        self.reset_internal_state()

    def is_holding_object(self, finger_width_m: float) -> bool:
        """True when jaws actively clamp an object (including wide 74-78 mm mugs inside 80 mm jaws)."""
        w = float(finger_width_m)
        if w <= 0.003:
            return False
        if w < 0.072:
            return True
        # Wide vessels (e.g. 74-78 mm mugs) sit near the 80 mm Panda jaw limit: distinguish
        # an active squeeze hold from an open gripper via the commanded grip target.
        return bool(w < 0.0788 and self._held_grip_half_m < 0.0385)

    def held_payload_radius_m(self) -> float:
        """Effective lateral collision radius [m] of currently held payload around EE."""
        if self._held_payload_local_spheres:
            return float(
                max(float(np.linalg.norm(p[:2])) + float(r) for p, r in self._held_payload_local_spheres)
            )
        return float(max(0.032, self._last_grasp_radius_m))

    def held_object_centered_radius_m(self) -> float:
        """True horizontal base footprint radius [m] of held object around its own center."""
        if self._held_obj_points_world is not None and self._held_obj_points_world.shape[0] >= 6:
            xy = self._held_obj_points_world[:, :2]
            ctr = np.median(xy, axis=0)
            dists = np.hypot(xy[:, 0] - ctr[0], xy[:, 1] - ctr[1])
            r_med = float(np.median(dists))
            inliers = dists[dists <= max(0.032, 2.2 * r_med)]
            r_p92 = float(np.percentile(inliers if inliers.size >= 6 else dists, 92))
            return float(np.clip(r_p92, 0.020, 0.090))
        return float(np.clip(self._last_grasp_radius_m, 0.020, 0.085))

    def set_table_z(self, table_z_m: float) -> None:
        """Update live support-surface elevation from RANSAC depth plane (zero hardcoding!)."""
        self._table_z = float(table_z_m)

    def _steps(self, n_1khz: int) -> int:
        """Convert a 1 kHz step budget to an equivalent physical duration at ``self.dt``."""
        return max(1, int(round(int(n_1khz) * self._step_scale)))

    def reset_internal_state(self) -> None:
        """Reset observer, sysid, and grip memory after an environment reset."""
        st = self.boundary.get_proprioception()
        self.observer.reset(st.q)
        if self.sysid is not None:
            self.sysid.reset()
        self._held_grip_half_m = min(0.04, max(0.0, 0.5 * st.finger_width_m))
        self._estimated_payload_n = 0.0
        self._last_grasp_affordance = ""
        self._held_handle_axis_local = None
        self._held_bottom_offset_m = 0.0
        self._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)
        self._held_payload_local_spheres = []
        self._held_obj_points_world = None
        self._observer_initialized = False
        self._prev_qdot = st.qdot.copy()

    def _step_physics(
        self,
        tau_arm: np.ndarray,
        gripper_half_m: float,
        *,
        in_free_air: bool = False,
        qdot_pre: np.ndarray | None = None,
        include_link_kinematics: bool = False,
    ) -> tuple[ProprioceptiveState, MIHCForceEstimate]:
        """Single 1 kHz control + sensorless MIHC observer update."""
        tau_cmd = np.asarray(tau_arm, dtype=np.float64)
        if self.sysid is not None and self.sysid.n_updates >= 40:
            qd_pre = self._prev_qdot if qdot_pre is None else qdot_pre
            raw_ff = self.sysid.friction_feedforward_torque(qd_pre, scale=0.45)
            # Suppress dead-band sign chatter at rest while keeping low-speed stiction feedforward active
            moving = np.abs(qd_pre) > 0.008
            tau_cmd = tau_cmd + np.where(moving, raw_ff, 0.0)
        tau_clipped = np.minimum(np.maximum(tau_cmd, -self.boundary.torque_limit), self.boundary.torque_limit)
        self.boundary.step_torque(tau_clipped, float(gripper_half_m))
        if self._fast_proprio:
            st = self.boundary.get_proprioception(include_link_kinematics=include_link_kinematics)
        else:
            st = self.boundary.get_proprioception()
        est = self.observer.update(
            st.q,
            tau_clipped,
            self.boundary.compute_nominal_arm_dynamics,
            nominal_dyn=(st.Jp, st.M, st.h_bias),
        )
        if est.ready:
            self._observer_initialized = True
            if self.sysid is not None and in_free_air:
                self._sysid_step_ctr += 1
                if (self._sysid_step_ctr & 3) == 0:
                    qddot_inf = float(np.max(np.abs(st.qdot - self._prev_qdot))) / max(self.dt, 1e-6)
                    if qddot_inf < 2.2 and float(np.max(np.abs(est.tau_ext_sustained))) > 0.15:
                        self.sysid.update_free_air(st.qdot, est.tau_ext_sustained)
        self._prev_qdot = st.qdot.copy()
        if self.viz is not None and self.viz.enabled:
            self._viz_step_ctr += 1
            if (self._viz_step_ctr & 7) == 0:
                self.viz.update_live_state(st.ee_pos, est.ee_force_sustained if est.ready else None)
        return st, est

    def _evaluate_slip_and_modulate(
        self,
        st: ProprioceptiveState,
        est: MIHCForceEstimate,
        *,
        active_grip_half: float,
        baseline_jaw_w: float,
        baseline_payload_n: float,
        slip_streak: int,
    ) -> tuple[bool, float, int, bool]:
        """Detect incipient slip early (tighten grip + slow down) OR confirmed payload drop."""
        jaw_dropped = (baseline_jaw_w > 0.0045) and (st.finger_width_m < 0.0028)
        cur_load_n = max(0.0, -float(est.ee_force_sustained[2]))
        load_dropped = (
            (baseline_payload_n > 5.0)
            and (cur_load_n < min(0.45, 0.12 * baseline_payload_n))
            and (st.finger_width_m < 0.65 * baseline_jaw_w)
        )
        if jaw_dropped or load_dropped:
            slip_streak += 1
            return (slip_streak >= 35), active_grip_half, slip_streak, False

        slip_streak = max(0, slip_streak - 1)
        can_tighten = active_grip_half > 1e-4
        jaw_creep = can_tighten and (baseline_jaw_w > 0.006) and ((baseline_jaw_w - st.finger_width_m) >= 0.0012)
        load_dip = can_tighten and (baseline_payload_n > 2.0) and (cur_load_n < 0.70 * baseline_payload_n)
        if jaw_creep or load_dip:
            new_grip = max(0.0, active_grip_half - 0.015)
            self._held_grip_half_m = new_grip
            return False, new_grip, slip_streak, True
        return False, active_grip_half, slip_streak, False

    def _compliant_hold(
        self,
        steps: int = 80,
        *,
        grip_half_m: float | None = None,
        stiffness_diag: tuple[float, float, float] = (35.0, 35.0, 50.0),
        f_comp: np.ndarray | None = None,
        retreat_offset: np.ndarray | None = None,
    ) -> tuple[ProprioceptiveState, MIHCForceEstimate]:
        """Immediate low-impedance compliant hold (and optional gentle load-relief offset)."""
        st = self.boundary.get_proprioception()
        p_hold = st.ee_pos.copy()
        if retreat_offset is not None:
            p_hold = p_hold + np.asarray(retreat_offset, dtype=np.float64)
        R_hold = st.ee_rot.copy()
        K_hold = np.diag(stiffness_diag)
        g_target = self._held_grip_half_m if grip_half_m is None else float(grip_half_m)
        est = MIHCForceEstimate(np.zeros(7), np.zeros(3), np.zeros(3), st.qdot.copy(), self._observer_initialized)
        for _ in range(int(steps)):
            v_des = np.clip(4.0 * (p_hold - st.ee_pos), -0.06, 0.06)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_hold,
                R_des=R_hold,
                f_comp=f_comp,
                kp_ori_override=30.0,
            )
            st, est = self._step_physics(tau, g_target)
        return st, est

    def _ensure_observer_warm(self) -> tuple[ProprioceptiveState, MIHCForceEstimate]:
        if not self._observer_initialized:
            return self._compliant_hold(steps=42)
        st = self.boundary.get_proprioception()
        return self._compliant_hold(steps=5)

    def _execute_joint_waypoints_torque(
        self,
        waypoints_q: Sequence[np.ndarray],
        goal_pos: np.ndarray,
        R_des: np.ndarray,
        *,
        grip_half_m: float = 0.04,
        f_comp: np.ndarray | None = None,
        unexpected_contact_n: float = 12.0,
        check_slip: bool = False,
        baseline_payload_n: float = 0.0,
        baseline_jaw_w: float = 0.0,
        kp_ori: float = 52.0,
        goal_update_fn: Callable[[ProprioceptiveState], np.ndarray | None] | None = None,
        track_interval_steps: int = 80,
    ) -> tuple[PhysicalEvent, ProprioceptiveState, MIHCForceEstimate, float, int]:
        """Follow collision-free whole-arm joint waypoints via computed-torque + MIHC guards."""
        st = self.boundary.get_proprioception()
        goal_live = np.asarray(goal_pos, dtype=np.float64).copy()
        est = MIHCForceEstimate(np.zeros(7), np.zeros(3), np.zeros(3), st.qdot.copy(), self._observer_initialized)
        f_base = -np.asarray(f_comp, dtype=np.float64) if f_comp is not None else np.zeros(3, dtype=np.float64)
        kq = np.array([105.0, 105.0, 105.0, 105.0, 80.0, 80.0, 65.0], dtype=np.float64)
        kd = np.array([20.0, 20.0, 20.0, 20.0, 13.0, 13.0, 10.0], dtype=np.float64)
        peak_f = 0.0
        total_steps = 0
        contact_streak = 0
        slip_streak = 0
        active_grip = float(grip_half_m)
        track_every = max(25, self._steps(track_interval_steps))

        for idx in range(1, len(waypoints_q)):
            q_a = st.q.copy()
            q_b = np.asarray(waypoints_q[idx], dtype=np.float64)
            dq_max = float(np.max(np.abs(q_b - q_a)))
            t_seg = max(0.28, dq_max / 0.85)
            n_seg = max(40, int(round(t_seg / self.dt)))

            for s in range(n_seg):
                if goal_update_fn is not None and total_steps > 0 and (total_steps % track_every == 0):
                    upd_goal = goal_update_fn(st)
                    if upd_goal is not None:
                        goal_live[:] = np.asarray(upd_goal, dtype=np.float64).reshape(3)
                phase = math.pi * (s + 1) / float(n_seg)
                alpha = 0.5 * (1.0 - math.cos(phase))
                dalpha = 0.5 * math.sin(phase) * math.pi / (n_seg * self.dt)
                q_ref = (1.0 - alpha) * q_a + alpha * q_b
                qd_ref = dalpha * (q_b - q_a)

                tau = st.h_bias + st.M @ (kq * (q_ref - st.q) + kd * (qd_ref - st.qdot))
                if f_comp is not None:
                    tau = tau + st.Jp.T @ f_comp
                st, est = self._step_physics(
                    tau,
                    active_grip,
                    in_free_air=(not check_slip),
                    qdot_pre=st.qdot,
                )
                total_steps += 1

                if est.ready and total_steps >= 60:
                    f_res = est.ee_force_sustained - f_base
                    f_mag = float(np.linalg.norm(f_res))
                    peak_f = max(peak_f, f_mag)
                    if f_mag > unexpected_contact_n:
                        contact_streak += 1
                        if contact_streak >= 28:
                            st, est = self._compliant_hold(steps=100, grip_half_m=active_grip, f_comp=f_comp)
                            return PhysicalEvent.EVENT_UNEXPECTED_CONTACT, st, est, peak_f, total_steps
                    else:
                        contact_streak = max(0, contact_streak - 1)

                    if check_slip:
                        dropped, active_grip, slip_streak, _ = self._evaluate_slip_and_modulate(
                            st,
                            est,
                            active_grip_half=active_grip,
                            baseline_jaw_w=baseline_jaw_w,
                            baseline_payload_n=baseline_payload_n,
                            slip_streak=slip_streak,
                        )
                        if dropped:
                            self._held_grip_half_m = 0.04
                            self._held_payload_local_spheres = []
                            self._held_obj_points_world = None
                            st, est = self._compliant_hold(steps=100, grip_half_m=0.04)
                            return PhysicalEvent.EVENT_SLIP, st, est, peak_f, total_steps

        # Final Cartesian pose settle with live visual target tracking if active
        K_settle = np.diag([95.0, 95.0, 105.0])
        err_int = np.zeros(3, dtype=np.float64)
        settle_budget = self._steps(900 if goal_update_fn is not None else 450)
        for s_set in range(settle_budget):
            if goal_update_fn is not None and (s_set % track_every == 0):
                upd_goal = goal_update_fn(st)
                if upd_goal is not None:
                    upd_arr = np.asarray(upd_goal, dtype=np.float64).reshape(3)
                    if float(np.linalg.norm(upd_arr - goal_live)) >= 0.015:
                        goal_live[:] = upd_arr
                        err_int *= 0.3
            err = goal_live - st.ee_pos
            dist = float(np.linalg.norm(err))
            ori_err = float(np.linalg.norm(so3_log_error(R_des, st.ee_rot)))
            if dist < 0.012 and ori_err < 0.14 and float(np.linalg.norm(st.Jp @ st.qdot)) < 0.04:
                return PhysicalEvent.SUCCESS, st, est, peak_f, total_steps
            max_settle_spd = 0.18 if goal_update_fn is not None else 0.14
            v_des = min(max_settle_spd, max(0.025, 3.0 * dist)) * (err / max(dist, 1e-9))
            err_int = np.clip(err_int + err * self.dt, -0.05, 0.05)
            pos_corr = np.clip(160.0 * err + 150.0 * err_int, -20.0, 20.0)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_settle,
                R_des=R_des,
                f_comp=f_comp,
                pos_corr=pos_corr,
                kp_ori_override=kp_ori,
            )
            st, est = self._step_physics(tau, grip_half_m, in_free_air=(not check_slip))
            total_steps += 1
        return PhysicalEvent.SUCCESS, st, est, peak_f, total_steps

    def _harmonic_transit(
        self,
        goal_pos: np.ndarray,
        R_des: np.ndarray,
        *,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
        esdf_escape_lift: bool = False,
        grip_half_m: float = 0.04,
        max_speed: float = 0.22,
        pos_tol_m: float = 0.012,
        max_steps: int = 2400,
        f_comp: np.ndarray | None = None,
        is_heavy: bool = False,
        unexpected_contact_n: float = 10.5,
        check_slip: bool = False,
        baseline_payload_n: float = 0.0,
        baseline_jaw_w: float = 0.0,
        kp_ori: float = 52.0,
        goal_update_fn: Callable[[ProprioceptiveState], np.ndarray | None] | None = None,
        track_interval_steps: int = 200,
        allow_whole_arm_escape: bool = True,
        adapt_vertical_load: bool = False,
    ) -> tuple[PhysicalEvent, ProprioceptiveState, MIHCForceEstimate, float, int]:
        """Collision-free 3D Harmonic PDE transit with tight-clutter RRT escape & live target tracking."""
        goal = np.asarray(goal_pos, dtype=np.float64).copy()
        payload_spheres = tuple(self._held_payload_local_spheres) if check_slip else ()
        payload_dil = (
            float(np.clip(self.held_payload_radius_m() - 0.024, 0.0, 0.065))
            if payload_spheres
            else 0.0
        )
        # Clip PDE goal safely into grid domain while keeping exact final goal for convergence
        pde_goal = np.array(
            [
                float(np.clip(goal[0], self.pde.xs[0], self.pde.xs[-1])),
                float(np.clip(goal[1], self.pde.ys[0], self.pde.ys[-1])),
                float(np.clip(goal[2], self.pde.zs[0], self.pde.zs[-1])),
            ],
            dtype=np.float64,
        )
        _, K_grid, _, u_grid = self.field_net.predict_fields(
            pde_goal,
            obstacles,
            is_heavy=is_heavy,
            esdf=esdf,
            payload_dilation_m=payload_dil,
        )

        st = self.boundary.get_proprioception()
        start_lift_xy = st.ee_pos[:2].copy()

        # Whole-arm tight-clutter check (skipped on short vertical escape lifts where vertical
        # lift + ESDF gradient escape + null-space repulsion should execute without C-space swings)
        if allow_whole_arm_escape and (not esdf_escape_lift) and (obstacles or esdf is not None):
            pde_ok, _ = predict_pde_whole_arm_clear(
                st.q,
                goal,
                R_des,
                self.pde,
                u_grid,
                obstacles,
                self.boundary,
                table_z=self._table_z,
                payload_local_spheres=payload_spheres,
                esdf=esdf,
            )
            if not pde_ok:
                ee_rad = 0.048 if check_slip else 0.024
                rrt_plan = self.whole_arm_planner.plan_to_pose(
                    st.q,
                    goal,
                    R_des,
                    obstacles,
                    ee_radius_m=ee_rad,
                    table_z=self._table_z,
                    payload_local_spheres=payload_spheres,
                    esdf=esdf,
                )
                if rrt_plan.success and len(rrt_plan.waypoints_q) >= 2:
                    if self.viz is not None and self.viz.enabled:
                        rrt_xyz = [self.boundary.compute_arm_kinematics(wq)[0] for wq in rrt_plan.waypoints_q]
                        self.viz.set_planned_path(rrt_xyz, planner_kind="rrt_connect", goal_xyz=goal)
                        self.viz.set_obstacles(obstacles)
                    return self._execute_joint_waypoints_torque(
                        rrt_plan.waypoints_q,
                        goal,
                        R_des,
                        grip_half_m=grip_half_m,
                        f_comp=f_comp,
                        unexpected_contact_n=unexpected_contact_n,
                        check_slip=check_slip,
                        baseline_payload_n=baseline_payload_n,
                        baseline_jaw_w=baseline_jaw_w,
                        kp_ori=kp_ori,
                        goal_update_fn=goal_update_fn,
                        track_interval_steps=track_interval_steps,
                    )

        R_start = st.ee_rot.copy()
        if self.viz is not None and self.viz.enabled:
            from vmfl_v2.motion_viz import trace_harmonic_streamline

            stream_pts = trace_harmonic_streamline(self.pde, u_grid, st.ee_pos, goal)
            self.viz.set_planned_path(stream_pts, planner_kind="harmonic_pde", goal_xyz=goal)
            if obstacles:
                self.viz.set_obstacles(obstacles)
        e_R_total = so3_log_error(R_des, R_start)
        theta_total = float(np.linalg.norm(e_R_total))
        rot_axis_total = e_R_total / max(theta_total, 1e-9)
        max_ang_rate = 1.8  # rad/s geodesic SO(3) slew rate (prevents 12 N*m wrist saturation!)

        est = MIHCForceEstimate(np.zeros(7), np.zeros(3), np.zeros(3), st.qdot.copy(), self._observer_initialized)
        peak_f = 0.0
        contact_streak = 0
        slip_streak = 0
        err_int = np.zeros(3, dtype=np.float64)
        f_base = np.zeros(3, dtype=np.float64)
        if f_comp is not None:
            f_base = -np.asarray(f_comp, dtype=np.float64)
        f_load_z = float(f_comp[2]) if f_comp is not None else 0.0
        active_grip = float(grip_half_m)
        slip_slow_steps = 0
        track_every = max(25, self._steps(track_interval_steps))
        cached_K_spd: np.ndarray | None = None
        cached_tau_whole_arm: np.ndarray | None = None

        for step in range(int(max_steps)):
            if goal_update_fn is not None and step > 0 and (step % track_every == 0):
                upd_goal = goal_update_fn(st)
                if upd_goal is not None:
                    upd_arr = np.asarray(upd_goal, dtype=np.float64).reshape(3)
                    delta_g = float(np.linalg.norm(upd_arr[:2] - goal[:2]))
                    min_upd = 0.035 if float(np.linalg.norm(goal - st.ee_pos)) < 0.045 else 0.020
                    if delta_g >= min_upd:
                        goal = upd_arr.copy()
                        err_int *= 0.25
                        pde_goal = np.array(
                            [
                                float(np.clip(goal[0], self.pde.xs[0], self.pde.xs[-1])),
                                float(np.clip(goal[1], self.pde.ys[0], self.pde.ys[-1])),
                                float(np.clip(goal[2], self.pde.zs[0], self.pde.zs[-1])),
                            ],
                            dtype=np.float64,
                        )
                        _, K_grid, _, u_grid = self.field_net.predict_fields(
                            pde_goal,
                            obstacles,
                            is_heavy=is_heavy,
                            esdf=esdf,
                            payload_dilation_m=payload_dil,
                        )
                        cached_K_spd = None

            err = goal - st.ee_pos
            # Smooth obstacle-aware lift escape: blend [vx_esdf, vy_esdf, +vz] inside 12 cm upper cylinder
            if esdf_escape_lift and esdf is not None and err[2] > 0.015 and (step % 15 == 0):
                esc_xy = esdf.sample_cylinder_escape_gradient(st.ee_pos, radius_m=0.12, height_m=0.12)
                if float(np.linalg.norm(esc_xy)) > 1e-4:
                    raw_xy = st.ee_pos[:2] + float(err[2]) * esc_xy
                    shift = np.clip(raw_xy - start_lift_xy, -0.12, 0.12)
                    goal[:2] = start_lift_xy + shift
                    err = goal - st.ee_pos
            dist = float(np.linalg.norm(err))
            # Smooth geodesic SO(3) orientation interpolation R_start -> R_des
            if theta_total > 1e-4:
                s_rot = min(1.0, (step + 1) * self.dt * max_ang_rate / theta_total)
                R_cmd = rot_axis_angle(rot_axis_total, s_rot * theta_total) @ R_start
            else:
                R_cmd = R_des
            ori_err_now = float(np.linalg.norm(so3_log_error(R_des, st.ee_rot)))
            if dist < pos_tol_m and ori_err_now < 0.14 and float(np.linalg.norm(st.Jp @ st.qdot)) < 0.04:
                return PhysicalEvent.SUCCESS, st, est, peak_f, step

            direct_dir = err / max(dist, 1e-9)
            if dist > 0.055:
                pde_dir = self.pde.flow_direction(u_grid, st.ee_pos)
                if float(np.linalg.norm(pde_dir)) > 0.5:
                    # Blend toward direct goal inside 9 cm for crisp arrival
                    w_pde = float(np.clip((dist - 0.045) / 0.055, 0.0, 1.0))
                    v_dir = w_pde * pde_dir + (1.0 - w_pde) * direct_dir
                    v_dir /= max(float(np.linalg.norm(v_dir)), 1e-9)
                else:
                    v_dir = direct_dir
            else:
                v_dir = direct_dir

            ramp = min(1.0, (step + 1) / max(10.0, 60.0 * self._step_scale))
            spd_scale = 0.50 if slip_slow_steps > 0 else 1.0
            if slip_slow_steps > 0:
                slip_slow_steps -= 1
            spd = ramp * spd_scale * min(max_speed, max(0.035, 3.2 * dist))
            v_des = spd * v_dir

            if cached_K_spd is None or (step & 3) == 0:
                cached_K_spd = self.field_net.stiffness_at(st.ee_pos, K_grid, obstacles, esdf=esdf)
            K_spd = cached_K_spd
            if dist < 0.075:
                err_int = np.clip(err_int + err * self.dt, -0.06, 0.06)
                pos_corr = np.clip(180.0 * err + 180.0 * err_int, -22.0, 22.0)
            else:
                err_int *= 0.96
                pos_corr = None
            if (obstacles or esdf is not None) and st.arm_link_jacobians:
                if cached_tau_whole_arm is None or (step & 3) == 0:
                    cached_tau_whole_arm = compute_whole_arm_repulsive_torque(
                        st.arm_link_jacobians, obstacles, esdf=esdf
                    )
                tau_whole_arm = cached_tau_whole_arm
            else:
                tau_whole_arm = None
            f_comp_cmd = f_comp
            if adapt_vertical_load:
                if est.ready:
                    meas_load_z = float(np.clip(-est.ee_force_sustained[2], 0.0, 24.0))
                    f_load_z = 0.94 * f_load_z + 0.06 * meas_load_z
                f_comp_cmd = np.array([0.0, 0.0, f_load_z], dtype=np.float64)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_spd,
                R_des=R_cmd,
                f_comp=f_comp_cmd,
                pos_corr=pos_corr,
                kp_ori_override=kp_ori,
                tau_null_extra=tau_whole_arm,
            )
            st, est = self._step_physics(
                tau,
                active_grip,
                in_free_air=(not check_slip),
                qdot_pre=st.qdot,
                include_link_kinematics=(bool(obstacles or esdf is not None) and ((step + 1) & 3) == 0),
            )

            if est.ready and step >= 60:
                f_ref_base = np.array([0.0, 0.0, -f_load_z], dtype=np.float64) if adapt_vertical_load else f_base
                f_res = est.ee_force_sustained - f_ref_base
                f_mag = float(np.linalg.norm(f_res))
                peak_f = max(peak_f, f_mag)

                # Guard 1: unexpected free-space collision (must exceed force ceiling AND
                # genuinely oppose commanded motion direction, rejecting free-air inertial lag!)
                f_oppose_transit = float(-np.dot(f_res, v_dir))
                if dist > 0.030 and f_mag > unexpected_contact_n and f_oppose_transit > 0.60 * unexpected_contact_n:
                    contact_streak += 1
                    if contact_streak >= 25:
                        st, est = self._compliant_hold(steps=100, grip_half_m=grip_half_m, f_comp=f_comp_cmd)
                        # Attempt automatic C-space RRT-Connect escape around tight unexpected contact!
                        if allow_whole_arm_escape and (obstacles or esdf is not None):
                            ee_rad = 0.048 if check_slip else 0.024
                            esc_plan = self.whole_arm_planner.plan_to_pose(
                                st.q,
                                goal,
                                R_des,
                                obstacles,
                                ee_radius_m=ee_rad,
                                table_z=self._table_z,
                                payload_local_spheres=payload_spheres,
                                esdf=esdf,
                            )
                            if esc_plan.success and len(esc_plan.waypoints_q) >= 2:
                                ev_e, st, est, pf_e, steps_e = self._execute_joint_waypoints_torque(
                                    esc_plan.waypoints_q,
                                    goal,
                                    R_des,
                                    grip_half_m=grip_half_m,
                                    f_comp=f_comp_cmd,
                                    unexpected_contact_n=unexpected_contact_n,
                                    check_slip=check_slip,
                                    baseline_payload_n=baseline_payload_n,
                                    baseline_jaw_w=baseline_jaw_w,
                                    kp_ori=kp_ori,
                                    goal_update_fn=goal_update_fn,
                                    track_interval_steps=track_interval_steps,
                                )
                                return ev_e, st, est, max(peak_f, pf_e), step + 1 + steps_e
                        return PhysicalEvent.EVENT_UNEXPECTED_CONTACT, st, est, peak_f, step + 1
                else:
                    contact_streak = max(0, contact_streak - 1)

                # Guard 2: incipient slip arrest + confirmed drop detection while carrying
                if check_slip:
                    dropped, active_grip, slip_streak, incipient = self._evaluate_slip_and_modulate(
                        st,
                        est,
                        active_grip_half=active_grip,
                        baseline_jaw_w=baseline_jaw_w,
                        baseline_payload_n=baseline_payload_n,
                        slip_streak=slip_streak,
                    )
                    if incipient:
                        slip_slow_steps = max(slip_slow_steps, 60)
                    if dropped:
                        self._held_grip_half_m = 0.04
                        self._held_payload_local_spheres = []
                        self._held_obj_points_world = None
                        st, est = self._compliant_hold(steps=100, grip_half_m=0.04)
                        return PhysicalEvent.EVENT_SLIP, st, est, peak_f, step + 1

        # Tight-cavity / wrist-margin settle acceptance: if the arm actually reached within ~2 cm
        # and slowed cleanly near goal (e.g. cavity rim or soft joint-limit pull), accept arrival.
        final_dist = float(np.linalg.norm(goal - st.ee_pos))
        final_ori_err = float(np.linalg.norm(so3_log_error(R_des, st.ee_rot)))
        final_vel = float(np.linalg.norm(st.Jp @ st.qdot))
        if final_dist < max(pos_tol_m * 1.5, 0.021) and final_ori_err < 0.22 and final_vel < 0.055:
            return PhysicalEvent.SUCCESS, st, est, peak_f, int(max_steps)

        return PhysicalEvent.EVENT_TIMEOUT, st, est, peak_f, int(max_steps)

    def _select_best_symmetric_wrist_rot(
        self,
        goal_pos: np.ndarray,
        R_des: np.ndarray,
        q_cur: np.ndarray,
        ee_rot_cur: np.ndarray,
    ) -> np.ndarray:
        """Choose between ``R_des`` and its 180-deg parallel-jaw symmetry ``R_des @ diag(-1,-1,1)``.

        Eliminates arbitrary PCA eigenvector sign flips that wind Panda joint 7 against its
        hard stop (``±2.897 rad``) during subsequent sideways transports.
        """
        R_orig = np.asarray(R_des, dtype=np.float64).reshape(3, 3)
        R_flip = R_orig @ np.diag([-1.0, -1.0, 1.0])
        q_lo = self.boundary.q_min + 0.04
        q_hi = self.boundary.q_max - 0.04
        g = np.asarray(goal_pos, dtype=np.float64).reshape(3)

        def _eval_branch(R_cand: np.ndarray) -> tuple[bool, float, float, float]:
            q = np.clip(np.asarray(q_cur, dtype=np.float64).copy(), q_lo, q_hi)
            for _ in range(18):
                ee_p, ee_r, Jp, Jr, _ = self.boundary.compute_arm_kinematics(q)
                ep = g - ee_p
                er = so3_log_error(R_cand, ee_r)
                if float(np.linalg.norm(ep)) < 0.008 and float(np.linalg.norm(er)) < 0.08:
                    break
                J = np.vstack([Jp, Jr])
                J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.003 * np.eye(6))
                e6 = np.concatenate([np.clip(ep, -0.08, 0.08), np.clip(er, -0.35, 0.35)])
                N = np.eye(7) - J_pinv @ J
                dq = 0.85 * (J_pinv @ e6) + 0.15 * (N @ (self.boundary.q_home - q))
                q = np.clip(q + dq, q_lo, q_hi)
            ee_p, ee_r, _, _, _ = self.boundary.compute_arm_kinematics(q)
            ok = float(np.linalg.norm(g - ee_p)) < 0.030 and float(np.linalg.norm(so3_log_error(R_cand, ee_r))) < 0.22
            margin_j7 = float(min(q[6] - self.boundary.q_min[6], self.boundary.q_max[6] - q[6]))
            min_margin = float(min(np.min(q - self.boundary.q_min), np.min(self.boundary.q_max - q)))
            rot_travel = float(np.linalg.norm(so3_log_error(R_cand, ee_rot_cur)))
            return ok, margin_j7, min_margin, rot_travel

        ok0, j7_0, mm_0, tr_0 = _eval_branch(R_orig)
        ok1, j7_1, mm_1, tr_1 = _eval_branch(R_flip)
        if ok1 and not ok0:
            return R_flip
        if not ok1:
            return R_orig
        # Switch to 180-deg symmetric branch if joint-7 margin improves meaningfully, or if
        # both branches are safely centered and the flipped branch avoids an unnecessary 180° twist.
        if j7_1 > j7_0 + 0.30 and mm_1 >= mm_0 - 0.10:
            return R_flip
        if j7_0 < 0.55 and j7_1 > 0.80:
            return R_flip
        if j7_0 >= 0.85 and j7_1 >= 0.85 and tr_1 < tr_0 - 0.65:
            return R_flip
        return R_orig

    # -----------------------------------------------------------------------
    # Primitive 1: approach_and_grasp
    # -----------------------------------------------------------------------

    def local_hover_backoff(
        self,
        *,
        lift_m: float = 0.095,
        backoff_xy_m: float = 0.085,
        grip_half_m: float = 0.04,
    ) -> tuple[ProprioceptiveState, Any, int]:
        """Lift off contact into a local hover ready pose right beside the target (no full reset to home)."""
        st, est = self._ensure_observer_warm()
        tz = self._table_z
        # Shift slightly back toward robot base (-radial XY) so wrist clears overhead camera sightline
        # while staying within ~12 cm of the target for fast immediate re-planning/re-descent.
        xy = st.ee_pos[:2]
        r_xy = float(np.linalg.norm(xy))
        if r_xy > 0.28 and backoff_xy_m > 0.0:
            step_xy = min(float(backoff_xy_m), r_xy - 0.24)
            back_xy = xy - (step_xy / r_xy) * xy
        else:
            back_xy = xy.copy()
        hover_pt = np.array(
            [
                float(np.clip(back_xy[0], 0.24, 0.72)),
                float(np.clip(back_xy[1], -0.34, 0.34)),
                float(np.clip(max(st.ee_pos[2] + float(lift_m), tz + 0.22), tz + 0.20, tz + 0.40)),
            ],
            dtype=np.float64,
        )
        _, st, est, _, n_st = self._harmonic_transit(
            hover_pt,
            st.ee_rot.copy(),
            obstacles=(),
            grip_half_m=float(grip_half_m),
            max_speed=0.22,
            pos_tol_m=0.018,
            max_steps=self._steps(750),
            unexpected_contact_n=30.0,
        )
        return st, est, n_st

    def approach_and_grasp(
        self,
        pose_6d: GraspPose6D,
        *,
        width: float | None = None,
        max_grip_force: float = 45.0,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
        approach_offset_m: float = 0.11,
        touchdown_force: float = 4.5,
        unexpected_contact_n: float = 18.0,
        goal_update_fn: Callable[[ProprioceptiveState], np.ndarray | None] | None = None,
        allow_local_yaw_retry: bool = True,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 1: 3D Harmonic PDE approach + guarded descent + MIHC grasp check."""
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        open_width = float(np.clip(pose_6d.gripper_width_m if width is None else width, 0.025, 0.080))
        open_half = 0.5 * open_width
        R_des = pose_6d.rotation.copy()
        approach_dir = pose_6d.approach_vector / max(float(np.linalg.norm(pose_6d.approach_vector)), 1e-9)
        tz = self._table_z
        live_grasp_pos = pose_6d.position.copy()

        def _pregrasp_from_pos(gpos: np.ndarray) -> np.ndarray:
            pg = gpos - approach_offset_m * approach_dir
            if approach_dir[2] < -0.75:
                pg[2] = float(np.clip(pg[2], tz + 0.12, tz + 0.42))
            else:
                pg[2] = float(np.clip(pg[2], tz + 0.05, tz + 0.42))
            return pg

        pre_grasp = _pregrasp_from_pos(live_grasp_pos)
        if pose_6d.affordance_type in ("top_grasp", "body_pinch"):
            R_des = self._select_best_symmetric_wrist_rot(pre_grasp, R_des, st.q, st.ee_rot)
        pre_grasp_update_fn = None
        if goal_update_fn is not None:
            def _update_pre_grasp(st_cur: ProprioceptiveState) -> np.ndarray | None:
                upd = goal_update_fn(st_cur)
                if upd is None:
                    return None
                live_grasp_pos[:] = np.asarray(upd, dtype=np.float64).reshape(3)
                return _pregrasp_from_pos(live_grasp_pos)
            pre_grasp_update_fn = _update_pre_grasp

        total_steps = 0
        peak_f = 0.0

        # Open jaws cleanly first
        st, est = self._compliant_hold(steps=self._steps(80), grip_half_m=open_half)
        total_steps += self._steps(80)

        # If currently low on the table and moving horizontally, obstacle-aware escape lift (keep R)
        horiz_dist = float(np.linalg.norm(pre_grasp[:2] - st.ee_pos[:2]))
        if st.ee_pos[2] < tz + 0.16 and horiz_dist > 0.06:
            lift_obs, lift_esdf = _filter_lift_obstacles_and_esdf(
                obstacles,
                esdf,
                st.ee_pos,
                target_exclude_radius_m=0.020,
            )
            esc_xy = (
                lift_esdf.sample_cylinder_escape_gradient(st.ee_pos, radius_m=0.12, height_m=0.12)
                if lift_esdf is not None
                else np.zeros(2, dtype=np.float64)
            )
            lift_z_1 = max(tz + 0.20, float(pre_grasp[2]))
            dz_1 = max(0.0, lift_z_1 - float(st.ee_pos[2]))
            lift_pt = np.array(
                [st.ee_pos[0] + dz_1 * esc_xy[0], st.ee_pos[1] + dz_1 * esc_xy[1], lift_z_1],
                dtype=np.float64,
            )
            ev, st, est, pf, n_st = self._harmonic_transit(
                lift_pt,
                st.ee_rot.copy(),
                obstacles=lift_obs,
                esdf=lift_esdf,
                esdf_escape_lift=True,
                grip_half_m=open_half,
                max_speed=0.22,
                pos_tol_m=0.018,
                max_steps=1400,
                unexpected_contact_n=18.0,
            )
            total_steps += n_st
            peak_f = max(peak_f, pf)
            if ev != PhysicalEvent.SUCCESS:
                return PhysicalExecutionResult(
                    primitive="approach_and_grasp",
                    event=ev,
                    success=False,
                    message=f"Initial clearance lift interrupted by {ev.value} (peak {peak_f:.1f} N).",
                    start_pos=start_pos,
                    end_pos=st.ee_pos.copy(),
                    distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                    target_distance_m=float(np.linalg.norm(pose_6d.position - start_pos)),
                    peak_force_n=peak_f,
                    final_force_vec=est.ee_force_sustained.copy(),
                    estimated_payload_n=0.0,
                    refined_axis=None,
                    jaw_width_m=st.finger_width_m,
                    steps_taken=total_steps,
                )

        # Phase 1: 3D Harmonic PDE transit to pre-grasp hover pose (with optional live target tracking)
        ev, st, est, pf, n_st = self._harmonic_transit(
            pre_grasp,
            R_des,
            obstacles=obstacles,
            esdf=esdf,
            grip_half_m=open_half,
            max_speed=0.24,
            pos_tol_m=0.016,
            max_steps=3400,
            unexpected_contact_n=unexpected_contact_n,
            goal_update_fn=pre_grasp_update_fn,
        )
        total_steps += n_st
        peak_f = max(peak_f, pf)
        if ev != PhysicalEvent.SUCCESS:
            return PhysicalExecutionResult(
                primitive="approach_and_grasp",
                event=ev,
                success=False,
                message=f"Harmonic approach to pre-grasp interrupted by {ev.value} (peak {peak_f:.1f} N).",
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=0.0,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
            )

        # Phase 2: Guarded final linear descent to exact synthesized 6-DoF grasp pose
        # If top-down descent hits unexpected clutter/corner contact above target, immediately lift
        # locally into hover and auto-retry once with orthogonal (+90 deg) jaw orientation right from
        # hover before ever reporting an interrupt (zero full-arm reset to home!).
        K_desc = np.diag([165.0, 165.0, 95.0])
        desc_kp = np.array([420.0, 420.0, 180.0], dtype=np.float64)
        desc_ki = np.array([280.0, 280.0, 180.0], dtype=np.float64)
        can_retry_yaw = bool(
            allow_local_yaw_retry
            and pose_6d.affordance_type in ("top_grasp", "body_pinch")
            and approach_dir[2] < -0.70
        )
        retried_ortho = False
        touchdown_triggered = False

        for attempt in range(2 if can_retry_yaw else 1):
            desc_contact_streak = 0
            touchdown_triggered = False
            blocked_dist = 0.0
            blocked_force = 0.0
            desc_blocked = False
            desc_err_int = np.zeros(3, dtype=np.float64)
            for step in range(self._steps(1800)):
                if goal_update_fn is not None and attempt == 0 and step > 0 and (step % max(20, self._steps(100)) == 0):
                    if float(st.ee_pos[2] - live_grasp_pos[2]) > 0.045:
                        upd = goal_update_fn(st)
                        if upd is not None:
                            live_grasp_pos[:] = np.asarray(upd, dtype=np.float64).reshape(3)
                err = live_grasp_pos - st.ee_pos
                dist = float(np.linalg.norm(err))
                if dist < 0.005:
                    break
                spd = min(0.11, max(0.03, 3.0 * dist))
                v_des = spd * (err / max(dist, 1e-9))
                desc_err_int = np.clip(desc_err_int + err * self.dt, -0.05, 0.05)
                pos_corr = np.clip(desc_kp * err + desc_ki * desc_err_int, -26.0, 26.0)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=K_desc,
                    R_des=R_des,
                    pos_corr=pos_corr,
                    kp_ori_override=56.0,
                )
                st, est = self._step_physics(tau, open_half)
                total_steps += 1
                if est.ready and step > 35:
                    f_mag = float(np.linalg.norm(est.ee_force_sustained))
                    peak_f = max(peak_f, f_mag)
                    # Gentle tabletop touch-down guard (vertical top-down grasps only; frontal handle
                    # approaches slide jaws past light fingertip brush around the bar to full wrap!)
                    if approach_dir[2] < -0.75 and dist < 0.014 and float(est.ee_force_sustained[2]) > touchdown_force:
                        touchdown_triggered = True
                        break
                    # Hard unexpected obstruction high above target
                    if dist >= 0.028 and f_mag > max(12.5, unexpected_contact_n):
                        desc_contact_streak += 1
                        if desc_contact_streak >= 25:
                            desc_blocked = True
                            blocked_dist = dist
                            blocked_force = f_mag
                            break
                    else:
                        desc_contact_streak = max(0, desc_contact_streak - 1)

            if not desc_blocked:
                break

            if attempt == 0 and can_retry_yaw:
                # Local in-place orthogonal (+90 deg) jaw retry right from hover above target!
                retried_ortho = True
                retry_hover = _pregrasp_from_pos(live_grasp_pos)
                retry_hover[2] = max(float(retry_hover[2]), float(st.ee_pos[2]) + 0.075)
                R_ortho = np.column_stack([-R_des[:, 1], R_des[:, 0], R_des[:, 2]])
                R_des = self._select_best_symmetric_wrist_rot(retry_hover, R_ortho, st.q, st.ee_rot)
                _, st, est, _, n_rt = self._harmonic_transit(
                    retry_hover,
                    R_des,
                    obstacles=(),
                    grip_half_m=open_half,
                    max_speed=0.20,
                    pos_tol_m=0.016,
                    max_steps=self._steps(750),
                    unexpected_contact_n=30.0,
                )
                total_steps += n_rt
                continue

            # Both attempts blocked -> lift cleanly into local hover backoff (no full reset to home!)
            st, est, n_bk = self.local_hover_backoff(lift_m=0.095, backoff_xy_m=0.085, grip_half_m=0.04)
            total_steps += n_bk
            retry_note = (
                " Already auto-retried orthogonal (+90 deg) jaw orientation in hover — adjacent clutter is blocking top-down descent; call move_blocker on the crowding neighbor first."
                if retried_ortho
                else ""
            )
            return PhysicalExecutionResult(
                primitive="approach_and_grasp",
                event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                success=False,
                message=(
                    f"Guarded descent blocked {blocked_dist*100:.1f} cm above target "
                    f"({blocked_force:.1f} N contact). Gripper is already open and clear in local hover "
                    f"(do NOT call release_and_clear).{retry_note}"
                ),
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=0.0,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
                telemetry={
                    "gripper_open_and_clear": True,
                    "local_hover_backoff": True,
                    "retried_orthogonal_yaw": retried_ortho,
                    "blocked_height_cm": round(blocked_dist * 100.0, 1),
                },
            )

        # Phase 3: Smooth force-aware jaw closure while holding compliant 6-DoF pose
        p_grasp_hold = st.ee_pos.copy()
        if touchdown_triggered and approach_dir[2] < -0.75:
            # Lift 3 mm off contact surface before closing so fingertips never bind against the table!
            p_grasp_hold[2] += 0.003
        K_grip_hold = np.diag([55.0, 55.0, 75.0])
        # For standard firm grasps (>= 35 N), ramp jaws cleanly to 0.0 so thin rims & flat objects
        # receive full clamping force without premature stall-clamping and EVENT_SLIP snaps cleanly
        # to < 2.8 mm if an object ever drops; fragile grasps (< 35 N) cap squeeze margin gently.
        firm_grasp = max_grip_force >= 35.0
        squeeze_margin = 0.015 if firm_grasp else float(np.clip(max_grip_force / 45.0 * 0.005, 0.0015, 0.006))
        close_steps = self._steps(280)
        g_cmd = open_half
        prev_w = st.finger_width_m
        stalled_steps = 0
        for step in range(close_steps + self._steps(140)):
            alpha = min(1.0, (step + 1) / float(close_steps))
            desired_g = open_half * (1.0 - alpha)
            if not firm_grasp:
                if step > self._steps(50) and abs(st.finger_width_m - prev_w) < 4e-5 and st.finger_width_m > 0.004:
                    stalled_steps += 1
                else:
                    stalled_steps = 0
                prev_w = st.finger_width_m
                g_cmd = max(0.0, 0.5 * st.finger_width_m - squeeze_margin) if stalled_steps >= self._steps(18) else desired_g
            else:
                g_cmd = desired_g

            v_des = np.clip(4.0 * (p_grasp_hold - st.ee_pos), -0.05, 0.05)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_grip_hold,
                R_des=R_des,
                kp_ori_override=45.0,
            )
            st, est = self._step_physics(tau, g_cmd)
            total_steps += 1

        # Verify physical grasp (jaws must not have snapped completely shut on empty air!)
        closed_jaw_w = float(st.finger_width_m)
        if closed_jaw_w < 0.0028:
            self._held_grip_half_m = 0.04
            self._held_payload_local_spheres = []
            self._held_obj_points_world = None
            st, est, n_bk = self.local_hover_backoff(lift_m=0.090, backoff_xy_m=0.080, grip_half_m=0.04)
            total_steps += n_bk
            return PhysicalExecutionResult(
                primitive="approach_and_grasp",
                event=PhysicalEvent.EVENT_GRASP_MISS,
                success=False,
                message=(
                    f"Gripper jaws closed completely to {closed_jaw_w*1000:.1f} mm "
                    "with no object between fingers (EVENT_GRASP_MISS). Gripper is already open "
                    "and clear in local hover (do NOT call release_and_clear) — adjust target box and retry."
                ),
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=0.0,
                refined_axis=None,
                jaw_width_m=closed_jaw_w,
                steps_taken=total_steps,
                telemetry={"gripper_open_and_clear": True, "local_hover_backoff": True},
            )

        self._held_grip_half_m = 0.0 if firm_grasp else max(0.0, 0.5 * st.finger_width_m - squeeze_margin)
        self._last_grasp_affordance = str(pose_6d.affordance_type or "")
        self._held_handle_axis_local = None
        # Record raw-RGB-D geometry & rigid-body center offset of grasped object for placement/pouring
        self._last_grasp_spout_height_m = float(np.clip(pose_6d.object_top_z - pose_6d.position[2], 0.012, 0.090))
        self._last_grasp_radius_m = float(
            np.clip(0.5 * min(pose_6d.object_extent_xyz[0], pose_6d.object_extent_xyz[1]), 0.016, 0.055)
        )
        if pose_6d.object_center_offset_world is not None:
            self._held_obj_center_offset_local = st.ee_rot.T @ np.asarray(
                pose_6d.object_center_offset_world, dtype=np.float64
            ).reshape(3)
        else:
            self._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)

        # Snapshot segmented object point cloud into EE local frame & decompose into 3-5 tight spheres (1.1x)
        self._held_obj_points_world = (
            pose_6d.object_points_world.copy() if pose_6d.object_points_world is not None else None
        )
        if self._held_obj_points_world is not None and self._held_obj_points_world.shape[0] >= 20:
            h_rel = self._held_obj_points_world[:, 2] - self._table_z
            h_max_o = float(np.percentile(h_rel, 98))
            top_o = self._held_obj_points_world[h_rel >= (h_max_o - 0.016)]
            low_o = self._held_obj_points_world[h_rel < (h_max_o - 0.018)]
            if top_o.shape[0] >= 8 and low_o.shape[0] >= 8:
                t_mid_o = 0.5 * (np.percentile(top_o[:, :2], 5, axis=0) + np.percentile(top_o[:, :2], 95, axis=0))
                h_vec_o = np.mean(low_o[:, :2], axis=0) - t_mid_o
                h_n_o = float(np.linalg.norm(h_vec_o))
                if h_n_o >= 0.006:
                    u_h_w = np.array([h_vec_o[0] / h_n_o, h_vec_o[1] / h_n_o, 0.0], dtype=np.float64)
                    self._held_handle_axis_local = st.ee_rot.T @ u_h_w
        depth_bottom_below = 0.0
        obj_min_z = self._table_z
        if self._held_obj_points_world is not None and self._held_obj_points_world.shape[0] >= 4:
            obj_min_z = float(np.percentile(self._held_obj_points_world[:, 2], 5))
            depth_bottom_below = max(0.0, float(st.ee_pos[2]) - obj_min_z)
        table_below = max(0.0, float(st.ee_pos[2]) - self._table_z)
        # Objects resting on the tabletop (including tall boxes/cans/mugs whose lower walls are
        # occluded from overhead view) extend all the way down to table_z; never falsely under-estimate!
        if pose_6d.affordance_type == "rim_grasp" or (obj_min_z - self._table_z) <= 0.075:
            self._held_bottom_offset_m = float(np.clip(max(depth_bottom_below, table_below), 0.0, 0.16))
        else:
            self._held_bottom_offset_m = float(np.clip(depth_bottom_below, 0.0, 0.16))
        self._held_payload_local_spheres = fit_payload_local_spheres(
            self._held_obj_points_world,
            st.ee_pos,
            st.ee_rot,
            fallback_extent_xyz=pose_6d.object_extent_xyz,
            fallback_offset_local=self._held_obj_center_offset_local,
        )
        return PhysicalExecutionResult(
            primitive="approach_and_grasp",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=(
                f"Grasped object cleanly (jaw_width={st.finger_width_m*1000:.1f} mm, "
                f"touchdown={touchdown_triggered})."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(pose_6d.position - start_pos)),
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=0.0,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
            telemetry={
                "touchdown_triggered": touchdown_triggered,
                "affordance": pose_6d.affordance_type,
                "retried_orthogonal_yaw": retried_ortho,
            },
        )

    # -----------------------------------------------------------------------
    # Primitive 2: constrained_slide
    # -----------------------------------------------------------------------

    def constrained_slide(
        self,
        axis_vec: Sequence[float] | np.ndarray,
        distance: float,
        *,
        max_force: float = 22.0,
        compliance_axis: Sequence[float] | np.ndarray | None = None,
        pull_speed: float = 0.085,
        admittance_gain: float = 0.020,
        axis_refine_min_disp_m: float = 0.005,
        max_steps: int = 3200,
        release_at_end: bool = False,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 2: Articulated sliding with 5 mm online MIHC axis refinement & JAM guard."""
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        R_hold = st.ee_rot.copy()
        init_jaw_w = float(st.finger_width_m)
        holding_handle = self.is_holding_object(init_jaw_w) and (self._held_grip_half_m < 0.0385)
        if not holding_handle:
            return PhysicalExecutionResult(
                primitive="constrained_slide",
                event=PhysicalEvent.EVENT_GRASP_MISS,
                success=False,
                message=(
                    f"Cannot execute constrained_slide with an empty gripper "
                    f"(jaw_width={init_jaw_w*1000:.1f} mm). Call approach_and_grasp on the handle/object first."
                ),
                start_pos=start_pos,
                end_pos=start_pos.copy(),
                distance_moved_m=0.0,
                target_distance_m=float(distance),
                peak_force_n=0.0,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=0.0,
                refined_axis=None,
                jaw_width_m=init_jaw_w,
                steps_taken=0,
            )

        d0 = np.asarray(axis_vec, dtype=np.float64).reshape(3)
        d0_n = float(np.linalg.norm(d0))
        if d0_n < 1e-8:
            raise ValueError("constrained_slide requires a non-zero 3D axis_vec.")
        d_hat = d0 / d0_n
        target_dist = max(0.005, float(distance))

        comp_dir: np.ndarray | None = None
        if compliance_axis is not None:
            ca = np.asarray(compliance_axis, dtype=np.float64).reshape(3)
            cn = float(np.linalg.norm(ca))
            if cn > 1e-8:
                comp_dir = ca / cn

        is_horizontal = abs(float(d_hat[2])) < 0.25
        manifold = OnlineConstraintManifoldEstimator(initial_axis_xy=d_hat[:2], start_pos=start_pos)

        peak_force_n = 0.0
        peak_oppose_n = 0.0
        jam_force_streak = 0
        stall_steps = 0
        slip_streak = 0
        last_progress = 0.0
        best_progress = 0.0
        progress_checkpoint = 0.0
        s_ref = 0.0
        grip_cmd = self._held_grip_half_m if holding_handle else 0.002

        for step in range(int(max_steps)):
            disp = st.ee_pos - start_pos
            progress = float(np.dot(disp, d_hat))
            best_progress = max(best_progress, progress)
            if progress >= target_dist - 0.005:
                st, est = self._compliant_hold(steps=70, grip_half_m=grip_cmd)
                if release_at_end:
                    self._held_grip_half_m = 0.04
                    st, est = self._compliant_hold(steps=90, grip_half_m=0.04)
                return PhysicalExecutionResult(
                    primitive="constrained_slide",
                    event=PhysicalEvent.SUCCESS,
                    success=True,
                    message=(
                        f"Completed constrained slide ({progress*100:.1f} / {target_dist*100:.1f} cm, "
                        f"peak force {peak_force_n:.1f} N)."
                    ),
                    start_pos=start_pos,
                    end_pos=st.ee_pos.copy(),
                    distance_moved_m=progress,
                    target_distance_m=target_dist,
                    peak_force_n=peak_force_n,
                    final_force_vec=est.ee_force_sustained.copy(),
                    estimated_payload_n=self._estimated_payload_n,
                    refined_axis=d_hat.copy(),
                    jaw_width_m=st.finger_width_m,
                    steps_taken=step + 1,
                    telemetry={
                        "peak_opposing_force_n": round(peak_oppose_n, 2),
                        "max_lateral_force_n": round(float(manifold.max_lateral_force_n), 2),
                    },
                )

            f_ext = est.ee_force_sustained if est.ready else np.zeros(3, dtype=np.float64)
            f_mag = float(np.linalg.norm(f_ext))
            f_oppose = float(-np.dot(f_ext, d_hat))
            peak_force_n = max(peak_force_n, f_mag)
            peak_oppose_n = max(peak_oppose_n, max(0.0, f_oppose))

            # Online MIHC manifold refinement after initial 5 mm displacement!
            if is_horizontal:
                _, lat_n = manifold.update(
                    st.ee_pos,
                    f_ext,
                    dt=self.dt,
                    pull_speed=pull_speed,
                    admittance_gain=admittance_gain,
                )
                disp_xy = np.array([disp[0], disp[1], 0.0], dtype=np.float64)
                disp_xy_len = float(np.linalg.norm(disp_xy))
                if disp_xy_len >= axis_refine_min_disp_m:
                    chord_xy = disp_xy / disp_xy_len
                    if float(np.dot(chord_xy, d_hat)) > 0.45:
                        d_hat = 0.965 * d_hat + 0.035 * chord_xy
                        d_hat[2] = 0.0
                        d_hat /= max(float(np.linalg.norm(d_hat)), 1e-9)
                        manifold.d_hat = d_hat.copy()
                # Also align smoothly with manifold lateral compliance estimate
                if lat_n > 1.2:
                    d_hat = 0.992 * d_hat + 0.008 * manifold.d_hat
                    d_hat[2] = 0.0
                    d_hat /= max(float(np.linalg.norm(d_hat)), 1e-9)
            else:
                disp_len = float(np.linalg.norm(disp))
                if disp_len >= axis_refine_min_disp_m:
                    chord = disp / disp_len
                    if float(np.dot(chord, d_hat)) > 0.50:
                        d_hat = 0.97 * d_hat + 0.03 * chord
                        d_hat /= max(float(np.linalg.norm(d_hat)), 1e-9)

            # Decompose external force into axial vs orthogonal compliance subspace
            f_par = float(np.dot(f_ext, d_hat)) * d_hat
            f_perp = f_ext - f_par
            if comp_dir is not None:
                comp_orth = comp_dir - float(np.dot(comp_dir, d_hat)) * d_hat
                cn = float(np.linalg.norm(comp_orth))
                if cn > 1e-6:
                    comp_orth /= cn
                    v_adm = np.clip(admittance_gain * float(np.dot(f_perp, comp_orth)) * comp_orth, -0.09, 0.09)
                else:
                    v_adm = np.zeros(3, dtype=np.float64)
            else:
                v_adm = np.clip(admittance_gain * f_perp, -0.09, 0.09)

            # Advancing axial virtual spring so controller smoothly overcomes friction
            # while ramping clearly to max_force on real physical obstructions!
            ramp = min(1.0, (step + 1) / 80.0)
            s_ref = min(target_dist + 0.015, max(s_ref + ramp * pull_speed * self.dt, progress + 0.008))
            axial_err = s_ref - progress
            f_spring_par = float(np.clip(580.0 * axial_err, -12.0, max_force + 14.0))
            pos_corr = f_spring_par * d_hat

            v_des = (ramp * pull_speed) * d_hat + v_adm
            if is_horizontal:
                # Hold handle elevation gently while yielding freely laterally in XY!
                v_des[2] = float(np.clip(4.0 * (start_pos[2] - st.ee_pos[2]), -0.06, 0.06))
                pos_corr[2] += float(np.clip(120.0 * (start_pos[2] - st.ee_pos[2]), -10.0, 10.0))

            # Anisotropic stiffness: crisp along discovered slide axis, soft orthogonally
            P_par = np.outer(d_hat, d_hat)
            P_perp = np.eye(3) - P_par
            K_spd = 135.0 * P_par + 42.0 * P_perp

            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_spd,
                R_des=R_hold,
                pos_corr=pos_corr,
                kp_ori_override=42.0,
            )
            st, est = self._step_physics(tau, grip_cmd)

            # ---- Real-time 1 kHz MIHC Interrupt Checks ----
            if est.ready and step >= 80:
                # 1. EVENT_JAM: axial force ceiling hit (> max_force) OR sustained blocked stall
                if f_oppose > max_force:
                    jam_force_streak += 1
                else:
                    jam_force_streak = max(0, jam_force_streak - 1)

                if step % 200 == 0:
                    if (progress - progress_checkpoint) < 0.0035 and f_oppose > 0.55 * max_force:
                        stall_steps += 200
                    else:
                        stall_steps = 0
                    progress_checkpoint = progress

                if (jam_force_streak >= 22) or (stall_steps >= 400 and progress < 0.80 * target_dist):
                    # Immediate compliant hold + 5 mm strain relief opposite to push/pull direction
                    st, est = self._compliant_hold(
                        steps=120,
                        grip_half_m=grip_cmd,
                        stiffness_diag=(28.0, 28.0, 45.0),
                        retreat_offset=-0.005 * d_hat,
                    )
                    return PhysicalExecutionResult(
                        primitive="constrained_slide",
                        event=PhysicalEvent.EVENT_JAM,
                        success=False,
                        message=(
                            f"Action constrained_slide(axis={[round(float(x),2) for x in d_hat]}, "
                            f"dist={target_dist:.3f} m) halted at {progress:.3f} m due to EVENT_JAM "
                            f"(opposing force {peak_oppose_n:.1f} N > limit {max_force:.1f} N)."
                        ),
                        start_pos=start_pos,
                        end_pos=st.ee_pos.copy(),
                        distance_moved_m=progress,
                        target_distance_m=target_dist,
                        peak_force_n=max(peak_force_n, peak_oppose_n),
                        final_force_vec=est.ee_force_sustained.copy(),
                        estimated_payload_n=self._estimated_payload_n,
                        refined_axis=d_hat.copy(),
                        jaw_width_m=st.finger_width_m,
                        steps_taken=step + 1,
                        telemetry={
                            "peak_opposing_force_n": round(peak_oppose_n, 2),
                            "max_force_limit_n": round(float(max_force), 2),
                            "max_lateral_force_n": round(float(manifold.max_lateral_force_n), 2),
                        },
                    )

                # 2. EVENT_SLIP: handle slipped cleanly out of jaws while pulling
                if holding_handle and st.finger_width_m < 0.0028:
                    slip_streak += 1
                    if slip_streak >= 25:
                        st, est = self._compliant_hold(steps=80, grip_half_m=0.04)
                        self._held_grip_half_m = 0.04
                        return PhysicalExecutionResult(
                            primitive="constrained_slide",
                            event=PhysicalEvent.EVENT_SLIP,
                            success=False,
                            message=(
                                f"Handle slipped out of gripper jaws at {progress:.3f} m "
                                f"(jaw_width={st.finger_width_m*1000:.1f} mm)."
                            ),
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=progress,
                            target_distance_m=target_dist,
                            peak_force_n=peak_force_n,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=0.0,
                            refined_axis=d_hat.copy(),
                            jaw_width_m=st.finger_width_m,
                            steps_taken=step + 1,
                        )
                else:
                    slip_streak = 0
                last_progress = progress

        st, est = self._compliant_hold(steps=80, grip_half_m=grip_cmd)
        return PhysicalExecutionResult(
            primitive="constrained_slide",
            event=PhysicalEvent.EVENT_TIMEOUT,
            success=False,
            message=(
                f"constrained_slide reached step limit at {last_progress:.3f}/{target_dist:.3f} m "
                f"(peak force {peak_force_n:.1f} N)."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=last_progress,
            target_distance_m=target_dist,
            peak_force_n=peak_force_n,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=self._estimated_payload_n,
            refined_axis=d_hat.copy(),
            jaw_width_m=st.finger_width_m,
            steps_taken=int(max_steps),
        )

    # -----------------------------------------------------------------------
    # Primitive 3: guarded_transport_and_place
    # -----------------------------------------------------------------------

    def _pick_best_invert_flip_axis(
        self,
        *,
        flip_pos: np.ndarray,
        desc_pos: np.ndarray,
        R_start: np.ndarray,
        q_seed: np.ndarray,
    ) -> np.ndarray:
        """Select the horizontal world axis (+X/-X/+Y/-Y) with best 180-deg flip + descent reachability.

        Uses strictly robot-only URDF forward/Jacobian kinematics from ``self.boundary.compute_arm_kinematics``
        (zero scene ground truth) to avoid wrist/shoulder joint-limit stalls across all tabletop regions.
        """
        q_min = self.boundary.q_min + 0.03
        q_max = self.boundary.q_max - 0.03
        candidates = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, -1.0, 0.0], dtype=np.float64),
        )

        def _ik_step(pos_t: np.ndarray, R_t: np.ndarray, q_in: np.ndarray, n_iters: int) -> np.ndarray:
            q_c = q_in.copy()
            for _ in range(n_iters):
                p_c, R_c, Jp_c, Jr_c, _ = self.boundary.compute_arm_kinematics(q_c)
                ep = pos_t - p_c
                Re = R_t @ R_c.T
                eo = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float64)
                if float(np.linalg.norm(ep)) < 0.002 and float(np.linalg.norm(eo)) < 0.018:
                    break
                J = np.vstack([Jp_c, Jr_c])
                dq = np.linalg.solve(J.T @ J + 0.015 * np.eye(7), J.T @ np.concatenate([ep, 0.8 * eo]))
                q_c = np.clip(q_c + 0.45 * dq, q_min, q_max)
            return q_c

        best_score = -1e9
        best_ax = candidates[0]
        for ax in candidates:
            q_c = np.asarray(q_seed, dtype=np.float64).copy()
            for k in range(1, 13):
                R_k = rot_axis_angle(ax, math.pi * (k / 12.0)) @ R_start
                q_c = _ik_step(flip_pos, R_k, q_c, 8)
            R_inv = rot_axis_angle(ax, math.pi) @ R_start
            q_hi = _ik_step(flip_pos, R_inv, q_c, 22)
            q_lo = _ik_step(desc_pos, R_inv, q_hi, 48)
            p_lo, R_lo, _, _, ls_lo = self.boundary.compute_arm_kinematics(q_lo)
            pos_err = float(np.linalg.norm(p_lo - desc_pos))
            # Alignment of inverted ee_z with +Z (1.0 = exact 180 deg inverted!)
            inv_align = float(R_lo[2, 2])
            j_margin = float(np.min(np.minimum(q_lo - self.boundary.q_min, self.boundary.q_max - q_lo)))
            hand_z = float(ls_lo[8][0][2]) if len(ls_lo) > 8 else float(p_lo[2] - 0.10)
            hand_pen = max(0.0, (float(self._table_z) + 0.016) - hand_z)
            score = 2.0 * inv_align - 8.0 * pos_err + 0.35 * min(j_margin, 0.40) - 10.0 * hand_pen
            if score > best_score:
                best_score = score
                best_ax = ax
        return best_ax

    def guarded_transport_and_place(
        self,
        target_pose_6d: GraspPose6D,
        *,
        upright_lock: bool = True,
        touchdown_force: float = 2.0,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
        lift_height_m: float = 0.14,
        hover_clearance_m: float = 0.10,
        release_on_place: bool = True,
        unexpected_contact_n: float = 12.0,
        goal_update_fn: Callable[[ProprioceptiveState], np.ndarray | None] | None = None,
        allow_stacking: bool = False,
        invert: bool = False,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 3: Upright lift + MIHC payload ID + PDE transit + 2 N touchdown release."""
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        R_carry = st.ee_rot.copy() if upright_lock else target_pose_6d.rotation.copy()
        grip_cmd = self._held_grip_half_m
        baseline_jaw_w = float(st.finger_width_m)
        total_steps = 0
        peak_f = 0.0

        # Phase 1: Obstacle-aware lift + sensorless MIHC payload mass ID + 1.5 cm ESDF escape vector
        tz = self._table_z
        lift_z = float(np.clip(max(st.ee_pos[2] + lift_height_m, target_pose_6d.position[2] + hover_clearance_m + 0.05), tz + 0.16, tz + 0.42))
        lift_obs, lift_esdf = _filter_lift_obstacles_and_esdf(
            obstacles,
            esdf,
            st.ee_pos,
            exclude_cluster_points=self._held_obj_points_world,
            target_exclude_radius_m=0.020,
        )
        esc_xy = (
            lift_esdf.sample_cylinder_escape_gradient(st.ee_pos, radius_m=0.12, height_m=0.12)
            if lift_esdf is not None
            else np.zeros(2, dtype=np.float64)
        )
        dz_lift = max(0.0, lift_z - float(st.ee_pos[2]))
        lift_goal = np.array(
            [st.ee_pos[0] + dz_lift * esc_xy[0], st.ee_pos[1] + dz_lift * esc_xy[1], lift_z],
            dtype=np.float64,
        )
        ev, st, est, pf, n_st = self._harmonic_transit(
            lift_goal,
            R_carry,
            obstacles=lift_obs,
            esdf=lift_esdf,
            esdf_escape_lift=True,
            grip_half_m=grip_cmd,
            max_speed=0.16,
            pos_tol_m=0.015,
            max_steps=1600,
            unexpected_contact_n=28.0,
            kp_ori=64.0 if upright_lock else 46.0,
            adapt_vertical_load=True,
        )
        total_steps += n_st
        peak_f = max(peak_f, pf)

        # Steady hover for 140 ms to measure exact MIHC payload gravity force (with adaptive feedforward!)
        fz_samples: list[float] = []
        p_meas = st.ee_pos.copy()
        K_meas = np.diag([75.0, 75.0, 95.0])
        fz_hover = max(0.0, -float(est.ee_force_sustained[2])) if est.ready else 0.0
        for _ in range(self._steps(140)):
            if est.ready:
                fz_hover = 0.90 * fz_hover + 0.10 * float(np.clip(-est.ee_force_sustained[2], 0.0, 24.0))
            v_des = np.clip(4.0 * (p_meas - st.ee_pos), -0.05, 0.05)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_meas,
                R_des=R_carry,
                f_comp=np.array([0.0, 0.0, fz_hover], dtype=np.float64),
                kp_ori_override=64.0 if upright_lock else 46.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
            if est.ready:
                fz_samples.append(-float(est.ee_force_sustained[2]))

        payload_n = float(np.clip(np.median(fz_samples) if fz_samples else 0.0, 0.0, 24.0))
        self._estimated_payload_n = payload_n
        f_comp = np.array([0.0, 0.0, payload_n], dtype=np.float64)

        # Check immediate drop during lift (works even on thin 5 mm rims!)
        if baseline_jaw_w > 0.0045 and st.finger_width_m < 0.0028:
            st, est = self._compliant_hold(steps=60, grip_half_m=0.04)
            self._held_grip_half_m = 0.04
            self._held_payload_local_spheres = []
            self._held_obj_points_world = None
            return PhysicalExecutionResult(
                primitive="guarded_transport_and_place",
                event=PhysicalEvent.EVENT_SLIP,
                success=False,
                message="Object slipped out of jaws during initial lift.",
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(target_pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=payload_n,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
            )

        # Phase 2: 3D Harmonic PDE collision-free transit to hover above placement target.
        # For off-center grasps (e.g. wide-bowl radial rim grasp), shift EE target by -R_carry @ r_center_local
        # so the HELD OBJECT'S GEOMETRIC CENTER lands dead-center on target_pose_6d.position!
        obj_center_shift_w = R_carry @ self._held_obj_center_offset_local
        live_place_target = target_pose_6d.position.copy()

        def _hover_from_target(t_pos: np.ndarray) -> np.ndarray:
            ee_xy = t_pos[:2] - obj_center_shift_w[:2]
            min_z = tz + (0.28 if invert else 0.16)
            clr_h = max(float(hover_clearance_m), 0.26) if invert else float(hover_clearance_m)
            return np.array(
                [
                    float(ee_xy[0]),
                    float(ee_xy[1]),
                    float(np.clip(max(t_pos[2] + clr_h, min_z), min_z, tz + 0.42)),
                ],
                dtype=np.float64,
            )

        hover_goal = _hover_from_target(live_place_target)
        hover_update_fn = None
        if goal_update_fn is not None:
            def _update_hover(st_cur: ProprioceptiveState) -> np.ndarray | None:
                upd = goal_update_fn(st_cur)
                if upd is None:
                    return None
                live_place_target[:] = np.asarray(upd, dtype=np.float64).reshape(3)
                return _hover_from_target(live_place_target)
            hover_update_fn = _update_hover

        phase2_contact_thr = max(
            float(unexpected_contact_n),
            min(22.0, max(16.0, 0.90 * payload_n)) if payload_n > 6.0 else float(unexpected_contact_n),
        )
        ev, st, est, pf, n_st = self._harmonic_transit(
            hover_goal,
            R_carry,
            obstacles=lift_obs,
            esdf=lift_esdf,
            grip_half_m=grip_cmd,
            max_speed=0.20,
            pos_tol_m=0.014,
            max_steps=2800,
            f_comp=f_comp,
            is_heavy=(payload_n > 3.0),
            unexpected_contact_n=phase2_contact_thr,
            check_slip=True,
            baseline_payload_n=payload_n,
            baseline_jaw_w=baseline_jaw_w,
            kp_ori=64.0 if upright_lock else 46.0,
            goal_update_fn=hover_update_fn,
        )
        total_steps += n_st
        peak_f = max(peak_f, pf)
        if ev != PhysicalEvent.SUCCESS:
            if ev == PhysicalEvent.EVENT_SLIP:
                self._held_grip_half_m = 0.04
                self._held_payload_local_spheres = []
                self._held_obj_points_world = None
            return PhysicalExecutionResult(
                primitive="guarded_transport_and_place",
                event=ev,
                success=False,
                message=f"Guarded transport interrupted by {ev.value} (peak {peak_f:.1f} N).",
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(target_pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=payload_n,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
            )

        # Phase 2b: Optional smooth 180-deg in-air inversion in unobstructed high hover
        if invert:
            flip_pos = hover_goal.copy()
            flip_pos[2] = float(np.clip(max(flip_pos[2], tz + 0.27), tz + 0.26, tz + 0.38))
            R_flip_start = st.ee_rot.copy()
            # Choose the horizontal flip axis (+X/-X/+Y/-Y) with best URDF kinematic reachability
            # and joint-limit headroom at BOTH hover flip_pos AND low release height (tz + 0.126)!
            flip_axis = self._pick_best_invert_flip_axis(
                flip_pos=flip_pos,
                desc_pos=np.array(
                    [float(live_place_target[0]), float(live_place_target[1]), max(tz + 0.126, float(live_place_target[2]) + 0.126)],
                    dtype=np.float64,
                ),
                R_start=R_flip_start,
                q_seed=st.q,
            )
            n_flip = self._steps(850)
            K_flip = np.diag([95.0, 95.0, 95.0])
            for k in range(n_flip):
                th = math.pi * min(1.0, (k + 1) / float(max(n_flip, 1)))
                R_d = rot_axis_angle(flip_axis, th) @ R_flip_start
                v_d = np.clip(4.0 * (flip_pos - st.ee_pos), -0.10, 0.10)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_d,
                    K_spd=K_flip,
                    R_des=R_d,
                    f_comp=f_comp,
                    kp_ori_override=145.0,
                )
                st, est = self._step_physics(tau, grip_cmd)
                total_steps += 1
            # Hold 180 ms at exact 180-deg target to eliminate orientation lag AND decay
            # post-flip momentum-observer transients before guarded descent (prevents mid-air drops!).
            R_inv_target = rot_axis_angle(flip_axis, math.pi) @ R_flip_start
            for _ in range(self._steps(180)):
                v_d = np.clip(4.0 * (flip_pos - st.ee_pos), -0.06, 0.06)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_d,
                    K_spd=K_flip,
                    R_des=R_inv_target,
                    f_comp=f_comp,
                    kp_ori_override=145.0,
                )
                st, est = self._step_physics(tau, grip_cmd)
                total_steps += 1
            R_carry = R_inv_target.copy()
            obj_center_shift_w = R_carry @ self._held_obj_center_offset_local

        is_inverted = bool(invert or float(R_carry[2, 2]) > 0.20)

        # Phase 3: Guarded slow descent with live visual tracking & MIHC 2 N touch-down release
        if goal_update_fn is not None and not is_inverted:
            upd_desc = goal_update_fn(st)
            if upd_desc is not None:
                live_place_target[:] = np.asarray(upd_desc, dtype=np.float64).reshape(3)
        ee_place_xy = live_place_target[:2] - obj_center_shift_w[:2]
        K_place = np.diag([95.0, 95.0, 95.0]) if is_inverted else np.diag([85.0, 85.0, 75.0])
        desc_goal = np.array([float(ee_place_xy[0]), float(ee_place_xy[1]), float(live_place_target[2])], dtype=np.float64)
        if is_inverted:
            # Keep Panda palm (10.3 cm behind ee_tip when ee_z=+Z) safely ~2.5 cm above target surface!
            desc_goal[2] = max(float(live_place_target[2]) + 0.125, tz + 0.125)
        else:
            desc_goal[2] = max(tz + 0.018, float(desc_goal[2]))
        if is_inverted and self._held_payload_local_spheres:
            low_z = min(float((R_carry @ p_l)[2]) - float(r_l) for p_l, r_l in self._held_payload_local_spheres)
            eff_bottom_off = max(0.02, -low_z)
        else:
            eff_bottom_off = float(self._held_bottom_offset_m)
        expected_ee_touchdown_z = float(live_place_target[2]) + eff_bottom_off
        has_bottom_est = (not is_inverted) and ((self._held_bottom_offset_m > 0.005) or (self._held_obj_points_world is not None))
        touchdown_detected = False
        touchdown_n = 0.0
        premature_abort = False
        premature_msg = ""
        desc_max_steps = self._steps(2200 if is_inverted else 2000)
        desc_min_step = self._steps(60 if is_inverted else 40)
        desc_kp_ori = 140.0 if is_inverted else (64.0 if upright_lock else 46.0)
        desc_vz = -0.085 if is_inverted else -0.065
        for step in range(desc_max_steps):
            if goal_update_fn is not None and not is_inverted and step > 0 and (step % max(20, self._steps(100)) == 0):
                if float(st.ee_pos[2] - desc_goal[2]) > 0.045:
                    upd_desc = goal_update_fn(st)
                    if upd_desc is not None:
                        live_place_target[:] = np.asarray(upd_desc, dtype=np.float64).reshape(3)
                        new_xy = live_place_target[:2] - obj_center_shift_w[:2]
                        desc_goal[0] = float(new_xy[0])
                        desc_goal[1] = float(new_xy[1])
                        expected_ee_touchdown_z = float(live_place_target[2]) + float(self._held_bottom_offset_m)
            err = desc_goal - st.ee_pos
            if err[2] > -0.004 and float(np.linalg.norm(err[:2])) < 0.015:
                break
            v_des = np.array(
                [
                    float(np.clip(4.0 * err[0] if is_inverted else 3.0 * err[0], -0.07, 0.07)),
                    float(np.clip(4.0 * err[1] if is_inverted else 3.0 * err[1], -0.07, 0.07)),
                    desc_vz if err[2] < -0.004 else float(np.clip(2.0 * err[2], -0.04, 0.04)),
                ],
                dtype=np.float64,
            )
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_place,
                R_des=R_carry,
                f_comp=f_comp,
                kp_ori_override=desc_kp_ori,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
            if est.ready and step > desc_min_step:
                # Upward contact force above the suspended payload weight baseline
                df_z = float(est.ee_force_sustained[2]) + payload_n
                peak_f = max(peak_f, abs(df_z))
                # For inverted release, ignore high-altitude inertial residuals above tz_surf + 15.5 cm
                if is_inverted and float(st.ee_pos[2]) > float(live_place_target[2]) + 0.155:
                    continue
                if df_z >= touchdown_force:
                    z_excess = float(st.ee_pos[2]) - expected_ee_touchdown_z
                    f_lat = math.hypot(float(est.ee_force_sustained[0]), float(est.ee_force_sustained[1]))
                    if has_bottom_est and (
                        (not allow_stacking and (z_excess > 0.045 or (z_excess > 0.030 and f_lat > max(4.5, 1.0 * df_z))))
                        or (allow_stacking and z_excess > 0.030 and f_lat > max(5.5, 1.2 * df_z))
                    ):
                        premature_abort = True
                        premature_msg = (
                            f"Aborted placement release: premature contact {z_excess*100:.1f} cm above "
                            f"target surface (fz={df_z:.1f} N, lateral={f_lat:.1f} N) — another object is "
                            f"occupying or obstructing this spot. Still holding object safely; choose a clear surface."
                        )
                        break
                    touchdown_detected = True
                    touchdown_n = df_z
                    break

        if premature_abort:
            # Keep grip securely closed and retreat cleanly back to hover clearance (never drop on another object!)
            abort_lift = st.ee_pos + np.array([0.0, 0.0, 0.09], dtype=np.float64)
            abort_lift[2] = min(tz + 0.40, float(abort_lift[2]))
            _, st, est, _, n_ab = self._harmonic_transit(
                abort_lift,
                R_carry,
                obstacles=(),
                grip_half_m=grip_cmd,
                max_speed=0.14,
                pos_tol_m=0.015,
                max_steps=self._steps(900),
                f_comp=f_comp,
                kp_ori=64.0 if upright_lock else 46.0,
            )
            total_steps += n_ab
            return PhysicalExecutionResult(
                primitive="guarded_transport_and_place",
                event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                success=False,
                message=premature_msg,
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(target_pose_6d.position - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=payload_n,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
                telemetry={
                    "touchdown_detected": False,
                    "premature_contact_aborted": True,
                    "upright_lock": upright_lock,
                },
            )

        if release_on_place:
            # Smooth zero-velocity settle before gradual jaw opening so cups/vessels never bounce or slip
            settle_steps = self._steps(45)
            st, est = self._compliant_hold(steps=settle_steps, grip_half_m=grip_cmd, f_comp=0.35 * f_comp)
            self._held_grip_half_m = 0.04
            self._estimated_payload_n = 0.0
            self._last_grasp_affordance = ""
            self._held_handle_axis_local = None
            self._held_bottom_offset_m = 0.0
            self._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)
            self._held_payload_local_spheres = []
            self._held_obj_points_world = None
            open_steps = self._steps(150 if is_inverted else 140)
            p_rel = st.ee_pos.copy()
            K_rel = np.diag([45.0, 45.0, 55.0])
            for o_step in range(open_steps):
                frac = min(1.0, (o_step + 1) / float(max(open_steps, 1)))
                g_open = grip_cmd + frac * (0.04 - grip_cmd)
                v_des = np.clip(3.5 * (p_rel - st.ee_pos), -0.04, 0.04)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=K_rel,
                    R_des=R_carry,
                    kp_ori_override=95.0 if is_inverted else 45.0,
                )
                st, est = self._step_physics(tau, g_open)
            total_steps += settle_steps + open_steps
            if is_inverted:
                # Slide laterally out along the open jaw plane (+/- R_carry[:, 0]) so the
                # inverted palm clears completely beside the cup before lifting upward!
                lat_dir = R_carry[:, 0].copy()
                lat_dir[2] = 0.0
                ln = float(np.linalg.norm(lat_dir))
                if ln < 1e-4:
                    lat_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    lat_dir /= ln
                p_a = st.ee_pos + 0.11 * lat_dir
                p_b = st.ee_pos - 0.11 * lat_dir
                def _score_lat(pt: np.ndarray) -> float:
                    in_ws = 1.0 if (0.24 <= pt[0] <= 0.72 and -0.32 <= pt[1] <= 0.32) else -1.0
                    obs_clr = (
                        min(float(np.linalg.norm(pt[:2] - o.center[:2])) for o in obstacles)
                        if obstacles
                        else 0.30
                    )
                    ctr_pen = 0.15 * float(np.linalg.norm(pt[:2] - np.array([0.45, 0.0])))
                    return in_ws + min(obs_clr, 0.25) - ctr_pen
                ret_lat = p_a if _score_lat(p_a) >= _score_lat(p_b) else p_b
                _, st, est, _, n_lat = self._harmonic_transit(
                    ret_lat,
                    R_carry,
                    obstacles=(),
                    grip_half_m=0.04,
                    max_speed=0.18,
                    pos_tol_m=0.015,
                    max_steps=self._steps(750),
                    kp_ori=80.0,
                )
                total_steps += n_lat
                retreat_goal = ret_lat + np.array([0.0, 0.0, 0.15], dtype=np.float64)
            else:
                retreat_goal = st.ee_pos + np.array([0.0, 0.0, 0.09], dtype=np.float64)
            retreat_goal[2] = min(tz + 0.40, float(retreat_goal[2]))
            _, st, est, _, n_ret = self._harmonic_transit(
                retreat_goal,
                R_carry,
                obstacles=(),
                grip_half_m=0.04,
                max_speed=0.22 if is_inverted else 0.18,
                pos_tol_m=0.015,
                max_steps=self._steps(900),
                kp_ori=55.0 if is_inverted else 42.0,
            )
            total_steps += n_ret

        return PhysicalExecutionResult(
            primitive="guarded_transport_and_place",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=(
                f"Transported & placed object (payload={payload_n:.2f} N, "
                f"touchdown={touchdown_detected} at {touchdown_n:.2f} N)."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(target_pose_6d.position - start_pos)),
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=payload_n,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
            telemetry={
                "touchdown_detected": touchdown_detected,
                "touchdown_force_n": round(touchdown_n, 2),
                "upright_lock": upright_lock,
            },
        )

    # -----------------------------------------------------------------------
    # Primitive 4: pivot_and_pour
    # -----------------------------------------------------------------------

    def pivot_and_pour(
        self,
        axis_point: Sequence[float] | np.ndarray,
        angle_rad: float,
        *,
        rate: float = 0.70,
        pour_axis: Sequence[float] | np.ndarray | None = None,
        hold_time_s: float = 1.00,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
        return_upright: bool = True,
        spout_offset_local: Sequence[float] | np.ndarray | None = None,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 4: Upright transit + spout-locked SO(3) tilt + MIHC weight-drop.

        Uses exact spout lever-arm kinematics:
            ``p_wrist(theta) = p_pour_target - R_rel(theta) @ r_spout_0``
        so the vessel's pouring lip stays locked dead-center above ``axis_point`` throughout
        the entire tilt instead of swinging sideways past the receiving container's rim!
        """
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        pour_target = np.asarray(axis_point, dtype=np.float64).reshape(3)
        R_upright = st.ee_rot.copy()
        grip_cmd = self._held_grip_half_m
        total_steps = 0
        peak_f = 0.0

        # Default pour axis = horizontal gripper jaw axis (R_upright[:, 1]) so the vessel ALWAYS
        # pours cleanly over an UNOBSTRUCTED rim perpendicular to the fingers — never into a finger pad!
        auto_select_sign = pour_axis is None
        if pour_axis is None:
            jaw_horiz = np.array([float(R_upright[0, 1]), float(R_upright[1, 1]), 0.0], dtype=np.float64)
            jn = float(np.linalg.norm(jaw_horiz))
            p_ax = (jaw_horiz / jn) if jn > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            p_ax = np.asarray(pour_axis, dtype=np.float64).reshape(3)
            p_ax /= max(float(np.linalg.norm(p_ax)), 1e-9)

        # Phase 1: Lift vertically & transit collision-free to high hover cleanly above target container
        tz = self._table_z
        hover_z = float(np.clip(max(float(pour_target[2]) + 0.085, tz + 0.21), tz + 0.21, tz + 0.40))
        pour_obs, pour_esdf = _filter_lift_obstacles_and_esdf(
            obstacles,
            esdf,
            st.ee_pos,
            exclude_cluster_points=self._held_obj_points_world,
            target_exclude_radius_m=0.020,
        )
        if st.ee_pos[2] < tz + 0.18 and float(np.linalg.norm(pour_target[:2] - st.ee_pos[:2])) > 0.05:
            lift_pt = np.array([st.ee_pos[0], st.ee_pos[1], hover_z], dtype=np.float64)
            _, st, est, pf, n_st = self._harmonic_transit(
                lift_pt,
                R_upright,
                obstacles=pour_obs,
                esdf=pour_esdf,
                esdf_escape_lift=True,
                grip_half_m=grip_cmd,
                max_speed=0.16,
                pos_tol_m=0.016,
                max_steps=1400,
                kp_ori=65.0,
            )
            total_steps += n_st
            peak_f = max(peak_f, pf)

        f_comp = np.array([0.0, 0.0, self._estimated_payload_n], dtype=np.float64)
        hover_above = np.array([float(pour_target[0]), float(pour_target[1]), hover_z], dtype=np.float64)
        if float(np.linalg.norm(hover_above[:2] - st.ee_pos[:2])) > 0.035:
            ev, st, est, pf, n_st = self._harmonic_transit(
                hover_above,
                R_upright,
                obstacles=pour_obs,
                esdf=pour_esdf,
                grip_half_m=grip_cmd,
                max_speed=0.18,
                pos_tol_m=0.018,
                max_steps=2800,
                f_comp=f_comp,
                is_heavy=(self._estimated_payload_n > 3.0),
                check_slip=bool(self._held_payload_local_spheres),
                baseline_payload_n=self._estimated_payload_n,
                baseline_jaw_w=float(st.finger_width_m),
                kp_ori=65.0,
            )
            total_steps += n_st
            peak_f = max(peak_f, pf)
            if ev != PhysicalEvent.SUCCESS:
                return PhysicalExecutionResult(
                    primitive="pivot_and_pour",
                    event=ev,
                    success=False,
                    message=f"Transit to pour point interrupted by {ev.value}.",
                    start_pos=start_pos,
                    end_pos=st.ee_pos.copy(),
                    distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                    target_distance_m=float(np.linalg.norm(hover_above - start_pos)),
                    peak_force_n=peak_f,
                    final_force_vec=est.ee_force_sustained.copy(),
                    estimated_payload_n=self._estimated_payload_n,
                    refined_axis=p_ax.copy(),
                    jaw_width_m=st.finger_width_m,
                    steps_taken=total_steps,
                )

        # Phase 2: Joint-limit-aware pour-direction selection at the actual pour posture!
        # Both +theta and -theta around the horizontal jaw axis pour over an unobstructed rim;
        # picking the sign with larger robot joint-limit margin prevents wrist joint saturation
        # and keeps the spout rock-steady right over the receiving container!
        theta_mag = abs(float(angle_rad))
        sign = 1.0 if float(angle_rad) >= 0.0 else -1.0
        r_horiz = self._last_grasp_radius_m + 0.010
        h_rim = self._last_grasp_spout_height_m

        def _spout_vec_for_sign(s: float) -> np.ndarray:
            if spout_offset_local is not None:
                return np.asarray(spout_offset_local, dtype=np.float64).reshape(3)
            u_sp = s * np.cross(p_ax, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            u_sp[2] = 0.0
            un = float(np.linalg.norm(u_sp))
            u_sp = (u_sp / un) if un > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return r_horiz * u_sp + np.array([0.0, 0.0, h_rim], dtype=np.float64)

        if auto_select_sign and spout_offset_local is None:
            J6 = np.vstack([st.Jp, st.Jr])
            J_pinv = J6.T @ np.linalg.inv(J6 @ J6.T + 0.025 * np.eye(6))
            best_s = sign
            best_margin = -1e9
            for cand_s in (1.0, -1.0):
                r_c = _spout_vec_for_sign(cand_s)
                omega_c = cand_s * p_ax
                v_c = -np.cross(omega_c, r_c)
                dq_per_rad = J_pinv @ np.concatenate([v_c, omega_c])
                q_pred = st.q + theta_mag * dq_per_rad
                margin = float(np.min(np.minimum(self.boundary.q_max - q_pred, q_pred - self.boundary.q_min)))
                if margin > best_margin:
                    best_margin = margin
                    best_s = cand_s
            sign = best_s

        target_angle = sign * theta_mag
        r_spout_0 = _spout_vec_for_sign(sign)

        def _wrist_target_for_angle(theta: float) -> tuple[np.ndarray, np.ndarray]:
            r_rot = rot_axis_angle(p_ax, theta) @ r_spout_0
            return pour_target - r_rot, r_rot

        upright_clear_z = max(float(pour_target[2]) + 0.012, tz + 0.122)
        p_wrist_start, _ = _wrist_target_for_angle(0.0)
        p_wrist_start[2] = max(upright_clear_z, float(p_wrist_start[2]))

        # Phase 3: Clean vertical descent from hover_above to pre-pour wrist start pose
        if float(np.linalg.norm(p_wrist_start - st.ee_pos)) > 0.015:
            ev, st, est, pf, n_st = self._harmonic_transit(
                p_wrist_start,
                R_upright,
                obstacles=(),
                grip_half_m=grip_cmd,
                max_speed=0.14,
                pos_tol_m=0.012,
                max_steps=1400,
                f_comp=f_comp,
                is_heavy=(self._estimated_payload_n > 3.0),
                kp_ori=65.0,
            )
            total_steps += n_st
            peak_f = max(peak_f, pf)

        # Measure pre-pour MIHC weight at upright pre-pour pose
        w_before_samples: list[float] = []
        K_pour = np.diag([115.0, 115.0, 130.0])
        for _ in range(100):
            v_des = np.clip(4.5 * (p_wrist_start - st.ee_pos), -0.06, 0.06)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_pour,
                R_des=R_upright,
                f_comp=f_comp,
                kp_ori_override=65.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
            if est.ready:
                w_before_samples.append(-float(est.ee_force_sustained[2]))
        w_before = float(np.clip(np.median(w_before_samples) if w_before_samples else 0.0, 0.0, 15.0))

        # Phase 4: Smooth SO(3) geodesic tilt with coupled spout-locked wrist translation -> hold -> untilt
        ang_rate = max(0.20, abs(float(rate)))
        tilt_steps = max(120, int(abs(target_angle) / (ang_rate * self.dt)))
        hold_steps = max(50, int(hold_time_s / self.dt))
        untilt_steps = tilt_steps if return_upright else 0

        for phase, n_ph in (("tilt", tilt_steps), ("hold", hold_steps), ("untilt", untilt_steps)):
            for k in range(n_ph):
                if phase == "tilt":
                    theta = target_angle * ((k + 1) / float(n_ph))
                    omega_ff = (sign * ang_rate) * p_ax
                elif phase == "hold":
                    theta = target_angle
                    omega_ff = np.zeros(3, dtype=np.float64)
                else:
                    theta = target_angle * (1.0 - (k + 1) / float(n_ph))
                    omega_ff = (-sign * ang_rate) * p_ax

                R_des = rot_axis_angle(p_ax, theta) @ R_upright
                p_des, r_rot = _wrist_target_for_angle(theta)
                # Keep vessel bottom clear of receiving rim while upright (|theta| < 35 deg),
                # then blend smoothly down to exact spout-locked height as the vessel tilts!
                if abs(theta) < 0.60:
                    w_blend = abs(theta) / 0.60
                    p_des[2] = (1.0 - w_blend) * max(float(p_des[2]), upright_clear_z) + w_blend * float(p_des[2])
                # Exact kinematic feedforward velocity v_ff = -omega_ff x (R(theta) r_spout_0)
                v_ff = -np.cross(omega_ff, r_rot)
                err_p = p_des - st.ee_pos
                v_des = np.clip(v_ff + 5.5 * err_p, -0.14, 0.14)
                pos_corr = np.clip(175.0 * err_p, -18.0, 18.0)
                # Gently scale gravity feedforward down toward empty-vessel fraction once inverted
                grav_frac = 0.55 + 0.45 * max(0.0, math.cos(abs(theta))) if phase != "untilt" else 0.55
                f_comp_t = np.array([0.0, 0.0, w_before * grav_frac], dtype=np.float64)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=K_pour,
                    R_des=R_des,
                    omega_ff=omega_ff,
                    f_comp=f_comp_t,
                    pos_corr=pos_corr,
                    kp_ori_override=64.0,
                )
                st, est = self._step_physics(tau, grip_cmd)
                total_steps += 1
                if est.ready:
                    peak_f = max(peak_f, float(np.linalg.norm(est.ee_force_sustained)))

        # Measure post-pour MIHC weight drop
        w_after_samples: list[float] = []
        R_end = R_upright if return_upright else (rot_axis_angle(p_ax, target_angle) @ R_upright)
        p_end, _ = _wrist_target_for_angle(0.0 if return_upright else target_angle)
        if return_upright:
            p_end[2] = max(upright_clear_z, float(p_end[2]))
        for _ in range(100):
            v_des = np.clip(4.0 * (p_end - st.ee_pos), -0.05, 0.05)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_pour,
                R_des=R_end,
                kp_ori_override=58.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
            if est.ready:
                w_after_samples.append(-float(est.ee_force_sustained[2]))
        w_after = float(np.clip(np.median(w_after_samples) if w_after_samples else w_before, 0.0, 15.0))
        self._estimated_payload_n = w_after
        weight_drop = max(0.0, w_before - w_after)

        return PhysicalExecutionResult(
            primitive="pivot_and_pour",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=(
                f"Pivoted {math.degrees(target_angle):.1f} deg "
                f"(MIHC payload {w_before:.2f} N -> {w_after:.2f} N, drop={weight_drop:.2f} N)."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(p_wrist_start - start_pos)),
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=w_after,
            refined_axis=p_ax.copy(),
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
            telemetry={
                "angle_deg": round(math.degrees(target_angle), 1),
                "weight_before_n": round(w_before, 2),
                "weight_after_n": round(w_after, 2),
                "poured_weight_drop_n": round(weight_drop, 2),
            },
        )

    # -----------------------------------------------------------------------
    # Primitive 5: constrained_hinge (Doors, Hinged Lids, Rotary Knobs/Caps)
    # -----------------------------------------------------------------------

    def constrained_hinge(
        self,
        hinge_axis_world: Sequence[float] | np.ndarray,
        tangent_hint: Sequence[float] | np.ndarray | None = None,
        *,
        sweep_angle_rad: float = 0.95,
        radius_hint_m: float = 0.18,
        max_force: float = 20.0,
        angular_speed: float = 0.55,
        admittance_gain: float = 0.022,
        max_steps: int = 3600,
        holding_handle: bool = True,
        release_at_end: bool = False,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 5: Compliant circular-arc hinge swing OR rotary knob/cap twist.

        Automatically selects between:
          - **Rotary knob / cap twist** (``radius_hint_m <= 0.025``): pure compliant SO(3)
            rotation around ``hinge_axis_world`` with soft lateral admittance.
          - **Hinged door / flip-lid arc** (``radius_hint_m > 0.025``): online circular-arc
            manifold discovery via ``OnlineHingeManifoldEstimator`` that adapts to unknown
            pivot radius, hinge side, and stiffness using radial MIHC forces + motion chords.
        """
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        R_start = st.ee_rot.copy()
        grip_cmd = self._held_grip_half_m if holding_handle else 0.002

        a_vec = np.asarray(hinge_axis_world, dtype=np.float64).reshape(3)
        a_n = float(np.linalg.norm(a_vec))
        axis_hat = a_vec / a_n if a_n > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        raw_angle = float(sweep_angle_rad)
        if raw_angle < 0.0:
            axis_hat = -axis_hat
            raw_angle = -raw_angle
        target_angle = float(np.clip(raw_angle, 0.12, math.pi + 0.05))
        rad_hint = max(0.0, float(radius_hint_m))
        n_steps_budget = self._steps(int(max_steps))

        peak_force_n = 0.0
        peak_oppose_n = 0.0
        jam_force_streak = 0
        slip_streak = 0

        # ---- Mode A: In-Place Rotary Knob / Bottle-Cap Twist ----
        if rad_hint <= 0.025:
            R_prev = R_start.copy()
            achieved_angle = 0.0
            theta_ref = 0.0
            angle_checkpoint = 0.0
            stall_steps = 0
            peak_torque_nm = 0.0
            max_torque_nm = float(np.clip(0.18 * float(max_force), 1.6, 5.5))

            for step in range(n_steps_budget):
                d_ang = float(np.dot(so3_log_error(st.ee_rot, R_prev), axis_hat))
                achieved_angle += d_ang
                R_prev = st.ee_rot.copy()

                if achieved_angle >= target_angle - 0.05:
                    st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=grip_cmd)
                    if release_at_end:
                        self._held_grip_half_m = 0.04
                        st, est = self._compliant_hold(steps=self._steps(90), grip_half_m=0.04)
                    return PhysicalExecutionResult(
                        primitive="constrained_hinge",
                        event=PhysicalEvent.SUCCESS,
                        success=True,
                        message=(
                            f"Completed rotary twist ({math.degrees(achieved_angle):.1f} / "
                            f"{math.degrees(target_angle):.1f} deg, peak {peak_force_n:.1f} N)."
                        ),
                        start_pos=start_pos,
                        end_pos=st.ee_pos.copy(),
                        distance_moved_m=float(abs(achieved_angle)),
                        target_distance_m=target_angle,
                        peak_force_n=peak_force_n,
                        final_force_vec=est.ee_force_sustained.copy(),
                        estimated_payload_n=self._estimated_payload_n,
                        refined_axis=axis_hat.copy(),
                        jaw_width_m=st.finger_width_m,
                        steps_taken=step + 1,
                        telemetry={
                            "mode": "rotary_twist",
                            "swept_angle_deg": round(math.degrees(achieved_angle), 1),
                            "target_angle_deg": round(math.degrees(target_angle), 1),
                            "peak_opposing_torque_nm": round(peak_torque_nm, 2),
                        },
                    )

                f_ext = est.ee_force_sustained if est.ready else np.zeros(3, dtype=np.float64)
                f_mag = float(np.linalg.norm(f_ext))
                peak_force_n = max(peak_force_n, f_mag)
                m_oppose = 0.0
                if est.ready:
                    J_full = np.vstack([st.Jp, st.Jr])
                    w_ext = np.linalg.solve(
                        J_full @ J_full.T + 1e-3 * np.eye(6),
                        J_full @ est.tau_ext_sustained,
                    )
                    m_oppose = max(0.0, -float(np.dot(w_ext[3:], axis_hat)))
                    peak_torque_nm = max(peak_torque_nm, m_oppose)

                ramp = min(1.0, (step + 1) / max(15.0, 60.0 * self._step_scale))
                theta_ref = min(
                    target_angle + 0.08,
                    max(theta_ref + ramp * float(angular_speed) * self.dt, achieved_angle + 0.14),
                )
                R_des = rot_axis_angle(axis_hat, theta_ref) @ R_start
                v_des = np.clip(2.8 * (start_pos - st.ee_pos) + admittance_gain * f_ext, -0.05, 0.05)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=np.diag([48.0, 48.0, 48.0]),
                    R_des=R_des,
                    kp_ori_override=54.0,
                )
                st, est = self._step_physics(tau, grip_cmd)

                if est.ready and step >= self._steps(80):
                    if f_mag > max_force or m_oppose > max_torque_nm:
                        jam_force_streak += 1
                    else:
                        jam_force_streak = max(0, jam_force_streak - 1)
                    if step % max(40, self._steps(200)) == 0:
                        if (achieved_angle - angle_checkpoint) < 0.025 and (
                            (theta_ref - achieved_angle) > 0.10 or m_oppose > 0.45 * max_torque_nm
                        ):
                            stall_steps += max(40, self._steps(200))
                        else:
                            stall_steps = 0
                        angle_checkpoint = achieved_angle

                    if jam_force_streak >= max(8, self._steps(22)) or (
                        stall_steps >= self._steps(450) and achieved_angle < 0.80 * target_angle
                    ):
                        st, est = self._compliant_hold(steps=self._steps(90), grip_half_m=grip_cmd)
                        return PhysicalExecutionResult(
                            primitive="constrained_hinge",
                            event=PhysicalEvent.EVENT_JAM,
                            success=False,
                            message=(
                                f"Rotary twist halted at {math.degrees(achieved_angle):.1f} deg "
                                f"due to EVENT_JAM (torque {peak_torque_nm:.2f} N*m, force {peak_force_n:.1f} N)."
                            ),
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=float(abs(achieved_angle)),
                            target_distance_m=target_angle,
                            peak_force_n=peak_force_n,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=self._estimated_payload_n,
                            refined_axis=axis_hat.copy(),
                            jaw_width_m=st.finger_width_m,
                            steps_taken=step + 1,
                            telemetry={
                                "mode": "rotary_twist",
                                "swept_angle_deg": round(math.degrees(achieved_angle), 1),
                                "peak_opposing_torque_nm": round(peak_torque_nm, 2),
                            },
                        )

                    if holding_handle and st.finger_width_m < 0.0028:
                        slip_streak += 1
                        if slip_streak >= max(8, self._steps(25)):
                            st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=0.04)
                            self._held_grip_half_m = 0.04
                            return PhysicalExecutionResult(
                                primitive="constrained_hinge",
                                event=PhysicalEvent.EVENT_SLIP,
                                success=False,
                                message=f"Knob/cap slipped out of jaws at {math.degrees(achieved_angle):.1f} deg.",
                                start_pos=start_pos,
                                end_pos=st.ee_pos.copy(),
                                distance_moved_m=float(abs(achieved_angle)),
                                target_distance_m=target_angle,
                                peak_force_n=peak_force_n,
                                final_force_vec=est.ee_force_sustained.copy(),
                                estimated_payload_n=0.0,
                                refined_axis=axis_hat.copy(),
                                jaw_width_m=st.finger_width_m,
                                steps_taken=step + 1,
                            )
                    else:
                        slip_streak = 0

            st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=grip_cmd)
            return PhysicalExecutionResult(
                primitive="constrained_hinge",
                event=PhysicalEvent.EVENT_TIMEOUT,
                success=False,
                message=(
                    f"constrained_hinge (rotary_twist) timed out at "
                    f"{math.degrees(achieved_angle):.1f}/{math.degrees(target_angle):.1f} deg."
                ),
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(abs(achieved_angle)),
                target_distance_m=target_angle,
                peak_force_n=peak_force_n,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=self._estimated_payload_n,
                refined_axis=axis_hat.copy(),
                jaw_width_m=st.finger_width_m,
                steps_taken=n_steps_budget,
            )

        # ---- Mode B: Hinged Door / Flip-Lid Circular Arc ----
        if tangent_hint is None:
            t_init = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(t_init, axis_hat))) > 0.85:
                t_init = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            t_init = np.asarray(tangent_hint, dtype=np.float64).reshape(3)

        manifold = OnlineHingeManifoldEstimator(
            hinge_axis_world=axis_hat,
            tangent_hint=t_init,
            start_pos=start_pos,
            radius_hint_m=rad_hint,
            sweep_sign=1.0,
        )
        v_tan = float(np.clip(float(angular_speed) * rad_hint, 0.045, 0.125))
        s_ref = 0.0
        arc_checkpoint = 0.0
        stall_steps = 0

        for step in range(n_steps_budget):
            swept_rad = manifold.estimated_swept_angle_rad
            target_arc_m = target_angle * manifold.radius_est_m
            if swept_rad >= target_angle - 0.05 or manifold.arc_length_m >= target_arc_m - 0.008:
                st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=grip_cmd)
                if release_at_end:
                    self._held_grip_half_m = 0.04
                    st, est = self._compliant_hold(steps=self._steps(90), grip_half_m=0.04)
                return PhysicalExecutionResult(
                    primitive="constrained_hinge",
                    event=PhysicalEvent.SUCCESS,
                    success=True,
                    message=(
                        f"Completed hinged arc sweep ({math.degrees(swept_rad):.1f} / "
                        f"{math.degrees(target_angle):.1f} deg, arc={manifold.arc_length_m*100:.1f} cm, "
                        f"peak force {peak_force_n:.1f} N)."
                    ),
                    start_pos=start_pos,
                    end_pos=st.ee_pos.copy(),
                    distance_moved_m=float(manifold.arc_length_m),
                    target_distance_m=float(target_arc_m),
                    peak_force_n=peak_force_n,
                    final_force_vec=est.ee_force_sustained.copy(),
                    estimated_payload_n=self._estimated_payload_n,
                    refined_axis=manifold.t_hat.copy(),
                    jaw_width_m=st.finger_width_m,
                    steps_taken=step + 1,
                    telemetry={
                        "mode": "arc_hinge",
                        "swept_angle_deg": round(math.degrees(swept_rad), 1),
                        "target_angle_deg": round(math.degrees(target_angle), 1),
                        "estimated_radius_m": round(float(manifold.radius_est_m), 3),
                        "max_radial_force_n": round(float(manifold.max_radial_force_n), 2),
                        "peak_opposing_force_n": round(peak_oppose_n, 2),
                    },
                )

            f_ext = est.ee_force_sustained if est.ready else np.zeros(3, dtype=np.float64)
            f_mag = float(np.linalg.norm(f_ext))
            peak_force_n = max(peak_force_n, f_mag)

            ramp = min(1.0, (step + 1) / max(15.0, 80.0 * self._step_scale))
            v_des, _, oppose_n = manifold.update(
                st.ee_pos,
                f_ext,
                dt=self.dt,
                tangential_speed=ramp * v_tan,
                admittance_gain=admittance_gain,
            )
            peak_oppose_n = max(peak_oppose_n, oppose_n)

            # Advancing tangential virtual spring so controller smoothly overcomes hinge friction
            s_ref = min(
                target_arc_m + 0.02,
                max(s_ref + ramp * v_tan * self.dt, manifold.arc_length_m + 0.008),
            )
            f_spring_tan = float(np.clip(520.0 * (s_ref - manifold.arc_length_m), -12.0, max_force + 14.0))
            pos_corr = f_spring_tan * manifold.t_hat

            # Rotate gripper wrist gently with the discovered tangent swing angle
            R_des = rot_axis_angle(axis_hat, manifold.signed_turn_rad) @ R_start
            P_tan = np.outer(manifold.t_hat, manifold.t_hat)
            K_spd = 128.0 * P_tan + 36.0 * (np.eye(3) - P_tan)

            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_spd,
                R_des=R_des,
                pos_corr=pos_corr,
                kp_ori_override=34.0,
            )
            st, est = self._step_physics(tau, grip_cmd)

            if est.ready and step >= self._steps(80):
                if oppose_n > max_force:
                    jam_force_streak += 1
                else:
                    jam_force_streak = max(0, jam_force_streak - 1)

                if step % max(40, self._steps(200)) == 0:
                    if (manifold.arc_length_m - arc_checkpoint) < 0.0035 and oppose_n > 0.45 * max_force:
                        stall_steps += max(40, self._steps(200))
                    else:
                        stall_steps = 0
                    arc_checkpoint = manifold.arc_length_m

                if jam_force_streak >= max(8, self._steps(22)) or (
                    stall_steps >= self._steps(420) and swept_rad < 0.80 * target_angle
                ):
                    st, est = self._compliant_hold(
                        steps=self._steps(100),
                        grip_half_m=grip_cmd,
                        stiffness_diag=(28.0, 28.0, 42.0),
                        retreat_offset=-0.005 * manifold.t_hat,
                    )
                    return PhysicalExecutionResult(
                        primitive="constrained_hinge",
                        event=PhysicalEvent.EVENT_JAM,
                        success=False,
                        message=(
                            f"Hinged arc halted at {math.degrees(swept_rad):.1f} deg due to EVENT_JAM "
                            f"(opposing force {peak_oppose_n:.1f} N > limit {max_force:.1f} N)."
                        ),
                        start_pos=start_pos,
                        end_pos=st.ee_pos.copy(),
                        distance_moved_m=float(manifold.arc_length_m),
                        target_distance_m=float(target_arc_m),
                        peak_force_n=max(peak_force_n, peak_oppose_n),
                        final_force_vec=est.ee_force_sustained.copy(),
                        estimated_payload_n=self._estimated_payload_n,
                        refined_axis=manifold.t_hat.copy(),
                        jaw_width_m=st.finger_width_m,
                        steps_taken=step + 1,
                        telemetry={
                            "mode": "arc_hinge",
                            "swept_angle_deg": round(math.degrees(swept_rad), 1),
                            "peak_opposing_force_n": round(peak_oppose_n, 2),
                            "max_radial_force_n": round(float(manifold.max_radial_force_n), 2),
                        },
                    )

                if holding_handle and st.finger_width_m < 0.0028:
                    slip_streak += 1
                    if slip_streak >= max(8, self._steps(25)):
                        st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=0.04)
                        self._held_grip_half_m = 0.04
                        return PhysicalExecutionResult(
                            primitive="constrained_hinge",
                            event=PhysicalEvent.EVENT_SLIP,
                            success=False,
                            message=f"Hinged handle slipped out of jaws at {math.degrees(swept_rad):.1f} deg.",
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=float(manifold.arc_length_m),
                            target_distance_m=float(target_arc_m),
                            peak_force_n=peak_force_n,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=0.0,
                            refined_axis=manifold.t_hat.copy(),
                            jaw_width_m=st.finger_width_m,
                            steps_taken=step + 1,
                        )
                else:
                    slip_streak = 0

        st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=grip_cmd)
        return PhysicalExecutionResult(
            primitive="constrained_hinge",
            event=PhysicalEvent.EVENT_TIMEOUT,
            success=False,
            message=(
                f"constrained_hinge reached step limit at {math.degrees(manifold.estimated_swept_angle_rad):.1f}/"
                f"{math.degrees(target_angle):.1f} deg."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(manifold.arc_length_m),
            target_distance_m=float(target_angle * manifold.radius_est_m),
            peak_force_n=peak_force_n,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=self._estimated_payload_n,
            refined_axis=manifold.t_hat.copy(),
            jaw_width_m=st.finger_width_m,
            steps_taken=n_steps_budget,
        )

    # -----------------------------------------------------------------------
    # Primitive 6: spiral_insert (Compliant Force-Guided Peg-in-Hole Insertion)
    # -----------------------------------------------------------------------

    def spiral_insert(
        self,
        target_pose_6d: GraspPose6D,
        *,
        search_radius_m: float = 0.018,
        insert_depth_m: float = 0.020,
        max_force: float = 16.0,
        down_force_n: float = 4.5,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
        hover_clearance_m: float = 0.085,
        release_on_insert: bool = True,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 6: Compliant Archimedean XY spiral search + force-guided insertion.

        Solves sub-2 mm tight peg-in-hole / socket / slot assembly despite millimeter-scale
        vision calibration uncertainty:
          1. Collision-free transit above socket rim (with MIHC payload gravity weighing).
          2. Guarded descent until gentle rim contact (``z_contact``).
          3. Expanding Archimedean XY spiral search under constant downward bias force and soft
             orientation compliance until Z drops sharply into the bore.
          4. Pure lateral admittance centering + downward seating to ``insert_depth_m``.
        """
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        R_insert = st.ee_rot.copy()
        # Apply slightly firmer pinch margin during insertion so vertical contact never slips the peg in-hand
        grip_cmd = max(0.0, self._held_grip_half_m - 0.004)
        baseline_jaw_w = float(st.finger_width_m)
        tz = self._table_z
        total_steps = 0
        peak_f = 0.0

        tgt_pos = np.asarray(target_pose_6d.position, dtype=np.float64).reshape(3)
        obj_center_shift_w = R_insert @ self._held_obj_center_offset_local
        ee_tgt_xy = tgt_pos[:2] - obj_center_shift_w[:2]
        hover_goal = np.array(
            [
                float(ee_tgt_xy[0]),
                float(ee_tgt_xy[1]),
                float(np.clip(max(tgt_pos[2] + hover_clearance_m, tz + 0.14), tz + 0.14, tz + 0.42)),
            ],
            dtype=np.float64,
        )

        # Phase 1: Lift if low and far from target socket, then weigh payload via MIHC
        lift_obs, lift_esdf = _filter_lift_obstacles_and_esdf(
            obstacles,
            esdf,
            st.ee_pos,
            exclude_cluster_points=self._held_obj_points_world,
            target_exclude_radius_m=0.020,
        )
        if float(np.linalg.norm(hover_goal[:2] - st.ee_pos[:2])) > 0.06 and st.ee_pos[2] < hover_goal[2] - 0.02:
            lift_goal = np.array([st.ee_pos[0], st.ee_pos[1], max(st.ee_pos[2] + 0.10, hover_goal[2])], dtype=np.float64)
            lift_goal[2] = min(tz + 0.42, float(lift_goal[2]))
            ev, st, est, pf, n_st = self._harmonic_transit(
                lift_goal,
                R_insert,
                obstacles=lift_obs,
                esdf=lift_esdf,
                esdf_escape_lift=True,
                grip_half_m=grip_cmd,
                max_speed=0.16,
                pos_tol_m=0.016,
                max_steps=1400,
                unexpected_contact_n=24.0,
                kp_ori=60.0,
                adapt_vertical_load=True,
            )
            total_steps += n_st
            peak_f = max(peak_f, pf)

        fz_samples: list[float] = []
        p_meas = st.ee_pos.copy()
        fz_hover = max(0.0, self._estimated_payload_n)
        for _ in range(self._steps(110)):
            if est.ready:
                fz_hover = 0.90 * fz_hover + 0.10 * float(np.clip(-est.ee_force_sustained[2], 0.0, 24.0))
                fz_samples.append(-float(est.ee_force_sustained[2]))
            v_des = np.clip(4.0 * (p_meas - st.ee_pos), -0.05, 0.05)
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=np.diag([75.0, 75.0, 95.0]),
                R_des=R_insert,
                f_comp=np.array([0.0, 0.0, fz_hover], dtype=np.float64),
                kp_ori_override=60.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
        payload_n = float(np.clip(np.median(fz_samples) if fz_samples else self._estimated_payload_n, 0.0, 24.0))
        self._estimated_payload_n = payload_n
        f_comp = np.array([0.0, 0.0, payload_n], dtype=np.float64)

        # Phase 2: Collision-free harmonic transit to hover above socket
        ev, st, est, pf, n_st = self._harmonic_transit(
            hover_goal,
            R_insert,
            obstacles=lift_obs,
            esdf=lift_esdf,
            grip_half_m=grip_cmd,
            max_speed=0.18,
            pos_tol_m=0.012,
            max_steps=2600,
            f_comp=f_comp,
            is_heavy=(payload_n > 3.0),
            unexpected_contact_n=max(14.0, float(max_force)),
            check_slip=True,
            baseline_payload_n=payload_n,
            baseline_jaw_w=baseline_jaw_w,
            kp_ori=60.0,
        )
        total_steps += n_st
        peak_f = max(peak_f, pf)
        if ev != PhysicalEvent.SUCCESS:
            if ev == PhysicalEvent.EVENT_SLIP:
                self._held_grip_half_m = 0.04
                self._held_payload_local_spheres = []
                self._held_obj_points_world = None
            return PhysicalExecutionResult(
                primitive="spiral_insert",
                event=ev,
                success=False,
                message=f"Spiral insert approach interrupted by {ev.value} (peak {peak_f:.1f} N).",
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(tgt_pos - start_pos)),
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=payload_n,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
            )

        # Phase 3: Guarded vertical touch-down onto rim (or direct insertion if already centered)
        z_floor_stop = max(tz + 0.012, float(tgt_pos[2]) - float(insert_depth_m) - 0.015)
        contact_thr = max(2.0, 0.50 * float(down_force_n))
        z_contact: float | None = None
        K_touch = np.diag([95.0, 95.0, 68.0])
        for step in range(self._steps(2200)):
            err_xy = ee_tgt_xy - st.ee_pos[:2]
            v_des = np.array(
                [
                    float(np.clip(3.2 * err_xy[0], -0.05, 0.05)),
                    float(np.clip(3.2 * err_xy[1], -0.05, 0.05)),
                    -0.055,
                ],
                dtype=np.float64,
            )
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_touch,
                R_des=R_insert,
                f_comp=f_comp,
                kp_ori_override=52.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
            if est.ready and step > self._steps(30):
                df_z = float(est.ee_force_sustained[2]) + payload_n
                peak_f = max(peak_f, abs(df_z))
                if df_z >= contact_thr:
                    z_contact = float(st.ee_pos[2])
                    break
            if st.ee_pos[2] <= z_floor_stop:
                z_contact = float(st.ee_pos[2])
                break

        if z_contact is None:
            z_contact = float(st.ee_pos[2])

        # Settle 160 ms on rim at full search downward bias so any finger-pad compliance is absorbed
        # BEFORE recording z_contact (prevents pad slip on rim from faking bore insertion!).
        search_down_n = float(np.clip(down_force_n, 1.8, 3.2))
        f_preload = np.array([0.0, 0.0, payload_n - search_down_n], dtype=np.float64)
        for _ in range(self._steps(160)):
            err_xy = ee_tgt_xy - st.ee_pos[:2]
            v_des = np.array(
                [float(np.clip(2.5 * err_xy[0], -0.03, 0.03)), float(np.clip(2.5 * err_xy[1], -0.03, 0.03)), -0.012],
                dtype=np.float64,
            )
            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=np.diag([72.0, 72.0, 46.0]),
                R_des=R_insert,
                f_comp=f_preload,
                kp_ori_override=60.0,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1
        z_contact = float(st.ee_pos[2])

        # Phase 4: Constant-linear-speed dense-pitch Archimedean XY spiral + stiff-vertical bore seating
        center_xy = st.ee_pos[:2].copy()
        max_r = float(np.clip(search_radius_m, 0.006, 0.045))
        req_depth = float(np.clip(insert_depth_m, 0.008, 0.060))
        dr_per_turn = 0.0026  # 2.6 mm radial spacing guarantees capture for >= 1.5 mm radial clearance
        n_turns = max(5.0, max_r / dr_per_turn)
        phi_max = 2.0 * math.pi * n_turns
        v_spiral_lin = 0.030  # m/s constant tangential sweep speed
        spiral_steps = self._steps(12000)
        phi = 0.0
        in_bore = False
        seated = False
        jam_streak = 0
        slip_streak = 0
        bore_steps = 0
        max_z_drop = 0.0

        # If peg already plunged straight into socket during touch-down (below tgt_pos[2] - 0.5*depth)
        if z_contact <= float(tgt_pos[2]) - 0.55 * req_depth:
            seated = True
            max_z_drop = float(tgt_pos[2]) - z_contact

        for step in range(spiral_steps):
            if seated:
                break
            f_ext = est.ee_force_sustained if est.ready else np.zeros(3, dtype=np.float64)
            f_xy = f_ext[:2]
            df_z = float(f_ext[2]) + payload_n
            f_xy_mag = float(np.linalg.norm(f_xy))
            peak_f = max(peak_f, max(f_xy_mag, abs(df_z)))

            z_drop = z_contact - float(st.ee_pos[2])
            max_z_drop = max(max_z_drop, z_drop)
            # True bore entry: significant downward drop past settled rim plane
            if z_drop >= 0.007:
                in_bore = True

            if in_bore:
                bore_steps += 1
                # Pure lateral admittance with STIFF vertical orientation (prevents rim-corner cocking!)
                v_xy = np.clip(0.022 * f_xy, -0.035, 0.035)
                v_des = np.array([v_xy[0], v_xy[1], -0.038], dtype=np.float64)
                pos_corr = np.zeros(3, dtype=np.float64)
                K_cur = np.diag([42.0, 42.0, 48.0])
                f_cmd = np.array([0.0, 0.0, payload_n - max(search_down_n + 1.0, float(down_force_n))], dtype=np.float64)
                kp_ori_cur = 62.0
                if z_drop >= req_depth or (
                    z_drop >= 0.80 * req_depth and bore_steps >= self._steps(220) and df_z >= max(float(down_force_n) + 2.5, 7.5)
                ):
                    seated = True
                    break
            else:
                # Constant-linear-speed Archimedean XY spiral while keeping peg strictly vertical
                r_cur = max_r * (phi / phi_max)
                dphi = float(np.clip(v_spiral_lin / max(r_cur, 0.0035), 1.6, 8.5)) * self.dt
                phi = min(phi_max, phi + dphi)
                r_cur = max_r * (phi / phi_max)
                ref_xy = center_xy + np.array([r_cur * math.cos(phi), r_cur * math.sin(phi)], dtype=np.float64)
                err_xy = ref_xy - st.ee_pos[:2]
                v_xy = np.clip(4.5 * err_xy + 0.008 * f_xy, -0.055, 0.055)
                v_des = np.array([v_xy[0], v_xy[1], -0.024], dtype=np.float64)
                pos_corr = np.array(
                    [
                        float(np.clip(260.0 * err_xy[0], -10.0, 10.0)),
                        float(np.clip(260.0 * err_xy[1], -10.0, 10.0)),
                        0.0,
                    ],
                    dtype=np.float64,
                )
                K_cur = np.diag([68.0, 68.0, 38.0])
                f_cmd = np.array([0.0, 0.0, payload_n - search_down_n], dtype=np.float64)
                kp_ori_cur = 60.0
                if phi >= phi_max - 1e-4:
                    break

            tau = self.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des,
                K_spd=K_cur,
                R_des=R_insert,
                f_comp=f_cmd,
                pos_corr=pos_corr,
                kp_ori_override=kp_ori_cur,
            )
            st, est = self._step_physics(tau, grip_cmd)
            total_steps += 1

            if est.ready and step >= self._steps(60):
                if f_xy_mag > max_force or abs(df_z) > max_force + 6.0:
                    jam_streak += 1
                    if jam_streak >= max(10, self._steps(28)):
                        st, est = self._compliant_hold(steps=self._steps(80), grip_half_m=grip_cmd, f_comp=f_comp)
                        return PhysicalExecutionResult(
                            primitive="spiral_insert",
                            event=PhysicalEvent.EVENT_JAM,
                            success=False,
                            message=(
                                f"Spiral insert halted due to EVENT_JAM "
                                f"(lateral={f_xy_mag:.1f} N, z_drop={max_z_drop*1000:.1f} mm)."
                            ),
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=float(max_z_drop),
                            target_distance_m=req_depth,
                            peak_force_n=peak_f,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=payload_n,
                            refined_axis=None,
                            jaw_width_m=st.finger_width_m,
                            steps_taken=total_steps,
                            telemetry={"z_drop_mm": round(max_z_drop * 1000.0, 1), "entered_bore": in_bore},
                        )
                else:
                    jam_streak = max(0, jam_streak - 1)

                if not in_bore and baseline_jaw_w > 0.0045 and st.finger_width_m < 0.0028:
                    slip_streak += 1
                    if slip_streak >= max(8, self._steps(25)):
                        self._held_grip_half_m = 0.04
                        self._held_payload_local_spheres = []
                        self._held_obj_points_world = None
                        st, est = self._compliant_hold(steps=self._steps(70), grip_half_m=0.04)
                        return PhysicalExecutionResult(
                            primitive="spiral_insert",
                            event=PhysicalEvent.EVENT_SLIP,
                            success=False,
                            message="Peg slipped out of jaws during spiral search.",
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=float(max_z_drop),
                            target_distance_m=req_depth,
                            peak_force_n=peak_f,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=0.0,
                            refined_axis=None,
                            jaw_width_m=st.finger_width_m,
                            steps_taken=total_steps,
                        )
                else:
                    slip_streak = 0

        if not seated:
            # Retreat slightly above rim so caller can re-localize or retry without dragging
            retreat_pt = st.ee_pos + np.array([0.0, 0.0, 0.05], dtype=np.float64)
            _, st, est, _, n_ret = self._harmonic_transit(
                retreat_pt, R_insert, obstacles=(), grip_half_m=grip_cmd, max_speed=0.14, pos_tol_m=0.016, max_steps=700, f_comp=f_comp
            )
            total_steps += n_ret
            return PhysicalExecutionResult(
                primitive="spiral_insert",
                event=PhysicalEvent.EVENT_TIMEOUT,
                success=False,
                message=(
                    f"Spiral search exhausted radius {max_r*1000:.1f} mm without seating "
                    f"(max z_drop={max_z_drop*1000:.1f}/{req_depth*1000:.1f} mm)."
                ),
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(max_z_drop),
                target_distance_m=req_depth,
                peak_force_n=peak_f,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=payload_n,
                refined_axis=None,
                jaw_width_m=st.finger_width_m,
                steps_taken=total_steps,
                telemetry={"z_drop_mm": round(max_z_drop * 1000.0, 1), "entered_bore": in_bore},
            )

        # Phase 5: Crisp release & vertical retreat after confirmed bore seating
        if release_on_insert:
            st, est = self._compliant_hold(steps=self._steps(20), grip_half_m=grip_cmd, f_comp=np.zeros(3))
            self._held_grip_half_m = 0.04
            self._estimated_payload_n = 0.0
            self._last_grasp_affordance = ""
            self._held_handle_axis_local = None
            self._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)
            self._held_payload_local_spheres = []
            self._held_obj_points_world = None
            st, est = self._compliant_hold(steps=self._steps(110), grip_half_m=0.04, f_comp=np.zeros(3))
            total_steps += self._steps(130)
            retreat_goal = st.ee_pos + np.array([0.0, 0.0, 0.09], dtype=np.float64)
            retreat_goal[2] = min(tz + 0.40, float(retreat_goal[2]))
            _, st, est, _, n_ret = self._harmonic_transit(
                retreat_goal,
                R_insert,
                obstacles=(),
                grip_half_m=0.04,
                max_speed=0.18,
                pos_tol_m=0.016,
                max_steps=900,
            )
            total_steps += n_ret

        return PhysicalExecutionResult(
            primitive="spiral_insert",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=(
                f"Spiral insertion seated cleanly (z_drop={max_z_drop*1000:.1f} mm, "
                f"peak force {peak_f:.1f} N)."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(max_z_drop),
            target_distance_m=req_depth,
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=payload_n,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
            telemetry={"z_drop_mm": round(max_z_drop * 1000.0, 1), "entered_bore": True},
        )

    # -----------------------------------------------------------------------
    # Primitive 7: inspect_viewpoint (Active Eye-in-Hand Wrist Camera Exploration)
    # -----------------------------------------------------------------------

    def inspect_viewpoint(
        self,
        look_at_xyz: Sequence[float] | np.ndarray,
        *,
        standoff_m: float = 0.22,
        elev_deg: float = 55.0,
        azimuth_deg: float | None = None,
        obstacles: Sequence[Any] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> PhysicalExecutionResult:
        """Universal Primitive 7: Move eye-in-hand ``wrist_cam`` to a collision-free vantage point.

        Orients ``wrist_cam``'s true optical axis (``0.28 * x_ee + 0.96 * z_ee``) directly at
        ``look_at_xyz`` from an elevated oblique standoff so the caller can capture a close-up
        RGB-D view inside cavities, behind tall clutter, or around obscured handles.
        """
        st, est = self._ensure_observer_warm()
        start_pos = st.ee_pos.copy()
        tz = self._table_z
        p_tgt = np.asarray(look_at_xyz, dtype=np.float64).reshape(3)
        standoff = float(np.clip(standoff_m, 0.14, 0.34))
        el = math.radians(float(np.clip(elev_deg, 35.0, 82.0)))

        if azimuth_deg is not None:
            az = math.radians(float(azimuth_deg))
            horiz = np.array([math.cos(az), math.sin(az)], dtype=np.float64)
        else:
            # Default vantage on the robot-facing side of the target (maximizes kinematic reach)
            to_base = np.array([-float(p_tgt[0]), -float(p_tgt[1])], dtype=np.float64)
            bn = float(np.linalg.norm(to_base))
            horiz = to_base / bn if bn > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)

        b_x, b_y, b_z = self.boundary.workspace_bounds
        p_view = np.array(
            [
                float(np.clip(p_tgt[0] + standoff * math.cos(el) * horiz[0], b_x[0] + 0.02, b_x[1] - 0.02)),
                float(np.clip(p_tgt[1] + standoff * math.cos(el) * horiz[1], b_y[0] + 0.02, b_y[1] - 0.02)),
                float(np.clip(p_tgt[2] + standoff * math.sin(el), tz + 0.16, min(b_z[1], tz + 0.42))),
            ],
            dtype=np.float64,
        )

        # Build R_view so wrist_cam optical axis (0.28*x_ee + 0.96*z_ee) aims directly at p_tgt
        dir_to_tgt = p_tgt - p_view
        dn = float(np.linalg.norm(dir_to_tgt))
        dir_to_tgt = dir_to_tgt / dn if dn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_base = up_ref - float(np.dot(up_ref, dir_to_tgt)) * dir_to_tgt
        xn = float(np.linalg.norm(x_base))
        if xn < 0.15:
            x_base = np.array([-horiz[0], -horiz[1], 0.0], dtype=np.float64)
            x_base -= float(np.dot(x_base, dir_to_tgt)) * dir_to_tgt
            xn = float(np.linalg.norm(x_base))
        x_base /= max(xn, 1e-9)
        y_base = np.cross(dir_to_tgt, x_base)
        y_base /= max(float(np.linalg.norm(y_base)), 1e-9)
        x_base = np.cross(y_base, dir_to_tgt)
        R_base = np.column_stack([x_base, y_base, dir_to_tgt])
        # Compensate for wrist_cam's built-in 16.26° pitch toward +x_ee (0.28*x_ee + 0.96*z_ee)
        theta_cam = math.atan2(0.28, 0.96)
        R_view = R_base @ rot_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), -theta_cam)

        holding = self._held_grip_half_m < 0.0385 and self._estimated_payload_n > 0.15
        f_comp = np.array([0.0, 0.0, self._estimated_payload_n], dtype=np.float64) if holding else None
        ev, st, est, pf, n_st = self._harmonic_transit(
            p_view,
            R_view,
            obstacles=obstacles,
            esdf=esdf,
            grip_half_m=self._held_grip_half_m,
            max_speed=0.22,
            pos_tol_m=0.022,
            max_steps=2200,
            f_comp=f_comp,
            unexpected_contact_n=16.0,
            check_slip=holding,
            baseline_payload_n=self._estimated_payload_n,
            baseline_jaw_w=float(st.finger_width_m),
        )
        if ev != PhysicalEvent.SUCCESS:
            return PhysicalExecutionResult(
                primitive="inspect_viewpoint",
                event=ev,
                success=False,
                message=f"Active viewpoint transit interrupted by {ev.value} (peak {pf:.1f} N).",
                start_pos=start_pos,
                end_pos=st.ee_pos.copy(),
                distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                target_distance_m=float(np.linalg.norm(p_view - start_pos)),
                peak_force_n=pf,
                final_force_vec=est.ee_force_sustained.copy(),
                estimated_payload_n=self._estimated_payload_n,
                refined_axis=dir_to_tgt.copy(),
                jaw_width_m=st.finger_width_m,
                steps_taken=n_st,
            )

        # Brief damped settle so eye-in-hand RGB-D snapshot has zero motion blur
        st, est = self._compliant_hold(steps=self._steps(45), grip_half_m=self._held_grip_half_m, f_comp=f_comp)
        return PhysicalExecutionResult(
            primitive="inspect_viewpoint",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=(
                f"Positioned eye-in-hand camera at {[round(float(v), 3) for v in st.ee_pos]} "
                f"inspecting {[round(float(v), 3) for v in p_tgt]}."
            ),
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(p_view - start_pos)),
            peak_force_n=pf,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=self._estimated_payload_n,
            refined_axis=dir_to_tgt.copy(),
            jaw_width_m=st.finger_width_m,
            steps_taken=n_st + self._steps(45),
            telemetry={
                "look_at_xyz": [round(float(v), 3) for v in p_tgt],
                "viewpoint_xyz": [round(float(v), 3) for v in st.ee_pos],
            },
        )

    # -----------------------------------------------------------------------
    # Utility: Safe Release & Clear View / Broyden Calibration-Free Visual Servo
    # -----------------------------------------------------------------------

    def release_and_clear_view(self, home_lift_z: float = 0.34) -> None:
        """Open gripper and retract smoothly toward home so cameras have an unobstructed view."""
        tz = self._table_z
        self._held_grip_half_m = 0.04
        self._estimated_payload_n = 0.0
        self._last_grasp_affordance = ""
        self._held_handle_axis_local = None
        self._held_bottom_offset_m = 0.0
        self._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)
        self._held_payload_local_spheres = []
        self._held_obj_points_world = None
        st, _ = self._compliant_hold(steps=self._steps(90), grip_half_m=0.04)
        # First lift vertically to avoid sweeping objects
        lift_pt = np.array([st.ee_pos[0], st.ee_pos[1], max(st.ee_pos[2] + 0.08, tz + home_lift_z)], dtype=np.float64)
        lift_pt[2] = min(tz + 0.42, float(lift_pt[2]))
        R_hold = st.ee_rot.copy()
        self._harmonic_transit(lift_pt, R_hold, obstacles=(), grip_half_m=0.04, max_speed=0.22, pos_tol_m=0.018, max_steps=self._steps(1100))
        # Smooth joint-space return to camera-clear tucked posture
        q_clear = np.asarray(self.boundary.q_clear, dtype=np.float64).copy()
        q_clear = np.clip(q_clear, self.boundary.q_min + 0.1, self.boundary.q_max - 0.1)
        for _ in range(self._steps(700)):
            st = self.boundary.get_proprioception()
            if float(np.linalg.norm(q_clear - st.q)) < 0.05 and float(np.linalg.norm(st.qdot)) < 0.05:
                break
            tau = st.h_bias + 65.0 * (q_clear - st.q) - 14.0 * st.qdot
            self._step_physics(tau, 0.04)

    def broyden_visual_servo_step(
        self,
        measure_feature_uv: Callable[[], np.ndarray],
        target_uv: np.ndarray,
        *,
        n_outer_steps: int = 12,
        inner_ms: int = 45,
        gain: float = 2.0,
        max_speed: float = 0.14,
        tol_px: float = 4.0,
    ) -> float:
        """Camera-knock-proof visual servoing via ``OnlineBroydenVisualPullback`` + Smith Predictor.

        Self-identifies local 2x2 XY visual Jacobian from two 1.5 cm proprioceptive probes
        when uninitialized, then drives ``feature_uv -> target_uv`` with rank-1 Broyden updates.
        """
        st, _ = self._ensure_observer_warm()
        R_hold = st.ee_rot.copy()
        z_hold = float(st.ee_pos[2])
        grip_cmd = self._held_grip_half_m

        def _move_xy_delta(dxy: np.ndarray, steps: int = 160) -> None:
            st_cur = self.boundary.get_proprioception()
            p_tgt = np.array([st_cur.ee_pos[0] + dxy[0], st_cur.ee_pos[1] + dxy[1], z_hold], dtype=np.float64)
            for _ in range(steps):
                st_cur = self.boundary.get_proprioception()
                err = p_tgt - st_cur.ee_pos
                if float(np.linalg.norm(err)) < 0.002:
                    break
                v_des = np.clip(5.0 * err, -0.14, 0.14)
                tau = self.controller.compute_torque(
                    q=st_cur.q,
                    qdot=st_cur.qdot,
                    ee_rot=st_cur.ee_rot,
                    Jp=st_cur.Jp,
                    Jr=st_cur.Jr,
                    M=st_cur.M,
                    h_bias=st_cur.h_bias,
                    v_des=v_des,
                    K_spd=np.diag([95.0, 95.0, 110.0]),
                    R_des=R_hold,
                )
                self._step_physics(tau, grip_cmd)

        if not self.broyden.initialized:
            p0 = self.boundary.get_proprioception().ee_pos[:2].copy()
            u0 = np.asarray(measure_feature_uv(), dtype=np.float64).reshape(2)
            _move_xy_delta(np.array([0.015, 0.0]))
            p1 = self.boundary.get_proprioception().ee_pos[:2].copy()
            u1 = np.asarray(measure_feature_uv(), dtype=np.float64).reshape(2)
            _move_xy_delta(np.array([-0.015, 0.015]))
            p2 = self.boundary.get_proprioception().ee_pos[:2].copy()
            u2 = np.asarray(measure_feature_uv(), dtype=np.float64).reshape(2)
            _move_xy_delta(np.array([0.0, -0.015]))
            self.broyden.fit_from_probes([p1 - p0, p2 - p1], [u1 - u0, u2 - u1])

        u_tgt = np.asarray(target_uv, dtype=np.float64).reshape(2)
        u_cur = np.asarray(measure_feature_uv(), dtype=np.float64).reshape(2)
        p_prev = self.boundary.get_proprioception().ee_pos[:2].copy()
        err_px = float(np.linalg.norm(u_tgt - u_cur))

        for _ in range(int(n_outer_steps)):
            if err_px <= tol_px:
                break
            v_xy = self.broyden.compute_velocity(u_tgt - u_cur, gain=gain, max_speed=max_speed)
            for _ in range(int(inner_ms)):
                st = self.boundary.get_proprioception()
                v_des = np.array([v_xy[0], v_xy[1], float(np.clip(4.0 * (z_hold - st.ee_pos[2]), -0.05, 0.05))])
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=np.diag([95.0, 95.0, 110.0]),
                    R_des=R_hold,
                )
                self._step_physics(tau, grip_cmd)
            p_now = self.boundary.get_proprioception().ee_pos[:2].copy()
            u_new = np.asarray(measure_feature_uv(), dtype=np.float64).reshape(2)
            self.broyden.update(p_now - p_prev, u_new - u_cur)
            p_prev = p_now
            u_cur = u_new
            err_px = float(np.linalg.norm(u_tgt - u_cur))

        return err_px
