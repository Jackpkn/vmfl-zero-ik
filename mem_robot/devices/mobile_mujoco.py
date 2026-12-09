"""Mobile Franka Panda zero-cheat sensor boundary and typed workspace device."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from mem_robot.devices.base import ActionResult, DeviceObservation
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice
from vmfl_v2.esdf_grid import (
    ObstacleOBB3D,
    VoxelESDF3D,
    extract_obb_obstacles_from_points,
    fuse_point_clouds,
)
from vmfl_v2.rgbd_affordance import (
    RGBDAffordanceSynthesizer,
    TablePlane,
    _non_arm_point_mask,
)
from vmfl_v2.se3_field_net import SE3HarmonicPDE3D
from vmfl_v2.sensor_boundary import (
    ProprioceptiveState,
    RealRobotSensorBoundary,
    SanitizedRGBDFrame,
)
from vmfl_v2.universal_primitives import PhysicalEvent

if TYPE_CHECKING:
    from mem_robot.benchmarks.mobile_zones import MobilePandaZonesEnv

_DEFAULT_WORKSPACE_BOUNDS: tuple[
    tuple[float, float], tuple[float, float], tuple[float, float]
] = (
    (0.24, 0.74),
    (-0.34, 0.34),
    (0.03, 0.42),
)
_DEFAULT_STATION_Y: dict[str, float] = {
    "station_a": 0.0,
    "station_b": 2.0,
}


def _shifted_bounds_for_y(
    base_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    base_y: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    bx, by, bz = base_bounds
    shift = float(base_y)
    return (
        (float(bx[0]), float(bx[1])),
        (float(by[0]) + shift, float(by[1]) + shift),
        (float(bz[0]), float(bz[1])),
    )


class MobileRobotSensorBoundary(RealRobotSensorBoundary):
    """Zero-cheat sensor boundary exposing wheel odometry & base drive strictly via closures."""

    def __init__(
        self,
        env: MobilePandaZonesEnv,
        *,
        station_y_map: Mapping[str, float] | None = None,
        initial_zone: str | None = None,
        base_workspace_bounds: tuple[
            tuple[float, float], tuple[float, float], tuple[float, float]
        ] = _DEFAULT_WORKSPACE_BOUNDS,
        overhead_u_crop: tuple[float, float] = (0.20, 0.80),
        overhead_v_crop: tuple[float, float] = (0.18, 0.82),
        denoise_depth: bool = False,
    ) -> None:
        from mem_robot.benchmarks.mobile_zones import MobilePandaZonesEnv as _MobileEnv

        if not isinstance(env, _MobileEnv):
            raise TypeError(
                "MobileRobotSensorBoundary requires a MobilePandaZonesEnv instance"
            )
        super().__init__(
            env,
            overhead_u_crop=overhead_u_crop,
            overhead_v_crop=overhead_v_crop,
            denoise_depth=denoise_depth,
        )
        stations = dict(station_y_map or _DEFAULT_STATION_Y)
        if not stations:
            raise ValueError("station_y_map must not be empty")
        station_map = {str(k): float(v) for k, v in stations.items()}
        local_bounds = (
            (float(base_workspace_bounds[0][0]), float(base_workspace_bounds[0][1])),
            (float(base_workspace_bounds[1][0]), float(base_workspace_bounds[1][1])),
            (float(base_workspace_bounds[2][0]), float(base_workspace_bounds[2][1])),
        )
        self.q_carry: np.ndarray = env.CARRY_Q.copy()

        def _get_base_odom() -> tuple[float, float]:
            return float(env.base_y), float(env.base_vy)

        def _step_mobile(
            tau_arm: np.ndarray, gripper_half_m: float, base_target_y: float
        ) -> None:
            env.step_mobile(tau_arm, gripper_half_m, base_target_y)

        self._station_y_map = station_map
        self._local_workspace_bounds = local_bounds
        self._fn_get_base_odom = _get_base_odom
        self._fn_step_mobile = _step_mobile

        init_y, _ = _get_base_odom()
        if initial_zone is not None:
            if initial_zone not in station_map:
                raise ValueError(
                    f"Unknown initial_zone {initial_zone!r}; expected one of {tuple(station_map)}"
                )
            self._active_zone = str(initial_zone)
        else:
            self._active_zone = min(
                station_map, key=lambda name: abs(station_map[name] - init_y)
            )
        self.workspace_bounds = _shifted_bounds_for_y(local_bounds, init_y)

    @property
    def available_zones(self) -> tuple[str, ...]:
        return tuple(self._station_y_map.keys())

    @property
    def current_zone(self) -> str:
        return self._active_zone

    def station_y(self, zone_id: str) -> float:
        key = str(zone_id or "").strip()
        if key not in self._station_y_map:
            raise ValueError(
                f"Unknown zone {zone_id!r}; available zones: {self.available_zones}"
            )
        return float(self._station_y_map[key])

    def get_base_odometry(self) -> tuple[float, float]:
        """Return mobile base Y encoder position (m) and velocity (m/s)."""
        return self._fn_get_base_odom()

    def step_mobile_torque(
        self,
        tau_arm: np.ndarray,
        gripper_half_m: float,
        base_target_y: float,
    ) -> None:
        """Command 7-DoF arm torques, jaw opening, and mobile base Y target at 1 kHz."""
        self._step_count += 1
        self._fn_step_mobile(tau_arm, float(gripper_half_m), float(base_target_y))

    def sync_workspace_bounds(
        self, base_y: float | None = None
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Update ``workspace_bounds`` to match the active station's Y frame."""
        y_now = float(self.get_base_odometry()[0] if base_y is None else base_y)
        self.workspace_bounds = _shifted_bounds_for_y(self._local_workspace_bounds, y_now)
        return self.workspace_bounds

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        """Reset simulation and resync workspace bounds to the active base Y pose."""
        super().reset(q_init=q_init, settle_steps=settle_steps)
        base_y, _ = self.get_base_odometry()
        self.sync_workspace_bounds(base_y)

    def navigate_zone(
        self,
        zone_id: str,
        *,
        q_carry: np.ndarray | None = None,
        gripper_half_m: float | None = None,
        max_speed_mps: float = 0.5,
        holding_check: bool = False,
    ) -> dict[str, Any]:
        """Tuck arm to ``q_carry`` and drive mobile base smoothly at ``<= 0.5 m/s``."""
        target = str(zone_id or "").strip()
        if target not in self._station_y_map:
            return {
                "success": False,
                "event": PhysicalEvent.EVENT_INVALID_ACTION.value,
                "message": f"Unknown zone {target!r}; available zones: {self.available_zones}",
                "steps_taken": 0,
                "peak_speed_mps": 0.0,
            }

        target_y = float(self._station_y_map[target])
        y0, _ = self.get_base_odometry()
        q_goal = np.clip(
            np.asarray(self.q_carry if q_carry is None else q_carry, dtype=np.float64),
            self.q_min + 0.05,
            self.q_max - 0.05,
        )
        grip_cmd = float(np.clip(0.04 if gripper_half_m is None else gripper_half_m, 0.0, 0.04))

        steps_taken = 0
        slip_streak = 0
        peak_speed = 0.0

        def _abort_slip(msg: str) -> dict[str, Any]:
            self.sync_workspace_bounds(self.get_base_odometry()[0])
            return {
                "success": False,
                "event": PhysicalEvent.EVENT_SLIP.value,
                "message": msg,
                "steps_taken": steps_taken,
                "peak_speed_mps": peak_speed,
            }

        def _step_pd(q_des: np.ndarray, qd_des: np.ndarray, base_ref_y: float) -> tuple[Any, bool]:
            nonlocal steps_taken, slip_streak, peak_speed
            st = self.get_proprioception(include_link_kinematics=False)
            tau = st.h_bias + 150.0 * (q_des - st.q) + 26.0 * (qd_des - st.qdot)
            self.step_mobile_torque(tau, grip_cmd, base_ref_y)
            steps_taken += 1
            peak_speed = max(peak_speed, abs(self.get_base_odometry()[1]))
            if holding_check:
                if float(st.finger_width_m) < 0.0028:
                    slip_streak += 1
                    if slip_streak >= 25:
                        return st, True
                else:
                    slip_streak = 0
            return st, False

        # 1. Smoothly move joints to q_carry while base holds y0 rigidly.
        q_start = self.get_proprioception(include_link_kinematics=False).q.copy()
        dq_max = float(np.max(np.abs(q_goal - q_start)))
        t_arm = max(0.35, min(1.4, dq_max / 1.4)) if dq_max > 0.04 else 0.12
        n_arm = max(1, int(round(t_arm / self.dt)))
        for k in range(n_arm):
            phase = math.pi * (k + 1) / float(n_arm)
            s = 0.5 * (1.0 - math.cos(phase))
            sdot = 0.5 * (math.pi / t_arm) * math.sin(phase)
            _, slipped = _step_pd(q_start + s * (q_goal - q_start), sdot * (q_goal - q_start), y0)
            if slipped:
                return _abort_slip("Held object slipped while tucking arm to carry posture.")

        # 2. Drive base along Y with C1 cosine-ramped trapezoidal profile at <= max_speed_mps.
        disp = target_y - y0
        dist = abs(disp)
        zero_qd = np.zeros_like(q_goal)
        if dist > 1e-4:
            sgn = 1.0 if disp >= 0.0 else -1.0
            # Keep physical velocity strictly <= 0.5 m/s even under PD tracking dynamics.
            v_cruise = float(np.clip(min(float(max_speed_mps), 0.48), 0.05, 0.48))
            t_acc = 0.50
            if dist <= v_cruise * t_acc:
                t_drive = max(0.30, dist * math.pi / (2.0 * v_cruise))
                n_drive = max(1, int(round(t_drive / self.dt)))
                y_traj = [
                    y0 + disp * 0.5 * (1.0 - math.cos(math.pi * (k + 1) / float(n_drive)))
                    for k in range(n_drive)
                ]
            else:
                t_cruise = (dist - v_cruise * t_acc) / v_cruise
                t_drive = 2.0 * t_acc + t_cruise
                n_drive = max(1, int(round(t_drive / self.dt)))
                y_cruise_start = y0 + sgn * 0.5 * v_cruise * t_acc
                y_decel_start = y_cruise_start + sgn * v_cruise * t_cruise
                y_traj = []
                for k in range(n_drive):
                    t_now = (k + 1) * self.dt
                    if t_now <= t_acc:
                        y_traj.append(
                            y0
                            + sgn
                            * v_cruise
                            * 0.5
                            * (t_now - (t_acc / math.pi) * math.sin(math.pi * t_now / t_acc))
                        )
                    elif t_now <= t_acc + t_cruise:
                        y_traj.append(y_cruise_start + sgn * v_cruise * (t_now - t_acc))
                    else:
                        u = min(t_acc, t_now - (t_acc + t_cruise))
                        y_traj.append(
                            y_decel_start
                            + sgn
                            * v_cruise
                            * 0.5
                            * (u + (t_acc / math.pi) * math.sin(math.pi * u / t_acc))
                        )

            for y_ref in y_traj:
                _, slipped = _step_pd(q_goal, zero_qd, y_ref)
                if slipped:
                    return _abort_slip("Held object slipped during mobile base transit.")

        # 3. Settle cleanly at destination.
        for k in range(360):
            st, slipped = _step_pd(q_goal, zero_qd, target_y)
            if slipped:
                return _abort_slip("Held object slipped while settling at destination.")
            cur_y, cur_vy = self.get_base_odometry()
            if (
                k >= 80
                and abs(cur_y - target_y) < 0.003
                and abs(cur_vy) < 0.005
                and float(np.linalg.norm(st.qdot)) < 0.04
            ):
                break

        final_y, _ = self.get_base_odometry()
        self._active_zone = target
        self.sync_workspace_bounds(target_y)
        st_end = self.get_proprioception(include_link_kinematics=False)
        return {
            "success": True,
            "event": PhysicalEvent.SUCCESS.value,
            "message": f"Docked at {target!r} (y={final_y:.3f} m, peak_speed={peak_speed:.2f} m/s).",
            "final_y": float(final_y),
            "target_y": float(target_y),
            "peak_speed_mps": float(peak_speed),
            "steps_taken": int(steps_taken),
            "jaw_width_m": float(st_end.finger_width_m),
        }


class StationShiftedAffordanceSynthesizer(RGBDAffordanceSynthesizer):
    """RGB-D affordance synthesizer whose 3D ESDF grid tracks the active station ``y_shift``."""

    def __init__(
        self,
        workspace_xy_bounds: tuple[tuple[float, float], tuple[float, float]] = (
            (0.24, 0.74),
            (-0.34, 0.34),
        ),
        *,
        y_shift: float = 0.0,
    ) -> None:
        super().__init__(workspace_xy_bounds=workspace_xy_bounds)
        self.y_shift = float(y_shift)

    def extract_scene_obbs_and_esdf(
        self,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        *,
        exclude_centers: Sequence[np.ndarray] = (),
        exclude_radius_m: float = 0.020,
        exclude_cluster_points: np.ndarray | None = None,
        resolution: float = 0.015,
        pad_m: float = 0.008,
        extra_points_world: np.ndarray | None = None,
        precomputed_fg_pts: np.ndarray | None = None,
    ) -> tuple[list[ObstacleOBB3D], VoxelESDF3D]:
        """Build yaw-aligned per-component OBBs and station-shifted 1.5 cm VoxelESDF3D."""
        if precomputed_fg_pts is not None:
            fg_pts = np.asarray(precomputed_fg_pts, dtype=np.float64).reshape(-1, 3)
        else:
            fg_pts, _ = self.extract_foreground_points(
                rgbd,
                proprio,
                table_plane,
                extra_points_world=extra_points_world,
            )

        if fg_pts.shape[0] > 0 and exclude_cluster_points is not None:
            clus = np.asarray(exclude_cluster_points, dtype=np.float64).reshape(-1, 3)
            if clus.shape[0] > 0:
                clus_vox = np.unique(np.round(clus / 0.010).astype(np.int32), axis=0) * 0.010
                keep_fg = np.ones(fg_pts.shape[0], dtype=bool)
                r2 = 0.018 ** 2
                for s in range(0, fg_pts.shape[0], 2048):
                    sub = fg_pts[s : s + 2048]
                    d2 = np.sum((sub[:, None, :] - clus_vox[None, :, :]) ** 2, axis=-1)
                    keep_fg[s : s + 2048] = np.min(d2, axis=1) > r2
                fg_pts = fg_pts[keep_fg]

        if fg_pts.shape[0] > 0 and exclude_centers and exclude_radius_m > 0.0:
            keep_c = np.ones(fg_pts.shape[0], dtype=bool)
            r_exc = float(exclude_radius_m)
            for ctr in exclude_centers:
                cv = np.asarray(ctr, dtype=np.float64).reshape(3)
                keep_c &= np.linalg.norm(fg_pts - cv[None, :], axis=1) > r_exc
            fg_pts = fg_pts[keep_c]

        obbs, _ = extract_obb_obstacles_from_points(
            fg_pts,
            resolution=float(resolution),
            pad_m=float(pad_m),
            build_esdf=False,
        )
        esdf = VoxelESDF3D.from_points(
            fg_pts,
            resolution=float(resolution),
            bounds_lo=(0.14, self.y_shift - 0.44, -0.02),
            bounds_hi=(0.82, self.y_shift + 0.44, 0.56),
        )
        return obbs, esdf

    def synthesize_pose_from_2d_box(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        affordance_type: str = "body_pinch",
        *,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        direction_hint: str | Sequence[float] | np.ndarray | None = None,
        coord_scale: float = 1000.0,
        pixel_mask: np.ndarray | None = None,
        extra_points_world: np.ndarray | None = None,
    ):
        """Translate inputs into the station-local ``y = 0`` frame before synthesizing."""
        shift = float(self.y_shift)
        if abs(shift) <= 1e-9:
            return super().synthesize_pose_from_2d_box(
                rgbd,
                box_yxyx,
                affordance_type=affordance_type,
                proprio=proprio,
                table_plane=table_plane,
                direction_hint=direction_hint,
                coord_scale=coord_scale,
                pixel_mask=pixel_mask,
                extra_points_world=extra_points_world,
            )

        delta = np.array([0.0, -shift, 0.0], dtype=np.float64)
        rgbd_local = replace(
            rgbd,
            points_world=rgbd.points_world + delta[None, None, :],
            cam_pos=rgbd.cam_pos + delta,
        )
        proprio_local = None
        if proprio is not None:
            proprio_local = replace(
                proprio,
                ee_pos=proprio.ee_pos + delta,
                arm_link_spheres=tuple(
                    (np.asarray(c, dtype=np.float64) + delta, float(r))
                    for c, r in proprio.arm_link_spheres
                ),
                arm_link_jacobians=tuple(
                    (np.asarray(c, dtype=np.float64) + delta, float(r), J)
                    for c, r, J in proprio.arm_link_jacobians
                ),
            )
        plane_local = (
            replace(
                table_plane,
                offset=float(table_plane.offset) - float(np.dot(table_plane.normal, delta)),
            )
            if table_plane is not None
            else None
        )
        extra_local = (
            np.asarray(extra_points_world, dtype=np.float64).reshape(-1, 3) + delta[None, :]
            if extra_points_world is not None and extra_points_world.size > 0
            else extra_points_world
        )

        saved_bounds = self.workspace_xy_bounds
        self.workspace_xy_bounds = (
            saved_bounds[0],
            (saved_bounds[1][0] - shift, saved_bounds[1][1] - shift),
        )
        try:
            pose_local = super().synthesize_pose_from_2d_box(
                rgbd_local,
                box_yxyx,
                affordance_type=affordance_type,
                proprio=proprio_local,
                table_plane=plane_local,
                direction_hint=direction_hint,
                coord_scale=coord_scale,
                pixel_mask=pixel_mask,
                extra_points_world=extra_local,
            )
        finally:
            self.workspace_xy_bounds = saved_bounds

        obj_pts_world = (
            pose_local.object_points_world - delta[None, :]
            if pose_local.object_points_world is not None
            else None
        )
        return replace(
            pose_local,
            position=pose_local.position - delta,
            object_points_world=obj_pts_world,
        )


class MobileMuJoCoDevice(MuJoCoWorkspaceDevice):
    """Typed MuJoCo workspace device supporting 1 kHz mobile carry across zones."""

    def __init__(
        self,
        boundary: MobileRobotSensorBoundary,
        *,
        q_carry: np.ndarray | None = None,
        max_drive_speed_mps: float = 0.5,
        img_width: int = 320,
        img_height: int = 240,
        default_drawer_open_dir: str = "-x",
        draw_coord_grid: bool = True,
    ) -> None:
        if not isinstance(boundary, MobileRobotSensorBoundary):
            raise TypeError(
                "MobileMuJoCoDevice strictly requires a MobileRobotSensorBoundary "
                "(never pass a raw simulator environment)."
            )
        self.q_carry: np.ndarray = (
            boundary.q_carry.copy()
            if q_carry is None
            else np.asarray(q_carry, dtype=np.float64).copy()
        )
        self.max_drive_speed_mps = float(np.clip(max_drive_speed_mps, 0.05, 0.50))
        base_y, _ = boundary.get_base_odometry()
        boundary.sync_workspace_bounds(base_y)
        synthesizer = StationShiftedAffordanceSynthesizer(
            workspace_xy_bounds=boundary.workspace_bounds[:2],
            y_shift=base_y,
        )
        super().__init__(
            boundary,
            synthesizer=synthesizer,
            img_width=img_width,
            img_height=img_height,
            zone_id=boundary.current_zone,
            default_drawer_open_dir=default_drawer_open_dir,
            available_zones=boundary.available_zones,
            draw_coord_grid=draw_coord_grid,
        )

    def _sync_active_zone_frames(self, target: str) -> None:
        assert isinstance(self.boundary, MobileRobotSensorBoundary)
        tgt_y = self.boundary.station_y(target)
        self.zone_id = target
        self.boundary.sync_workspace_bounds(tgt_y)
        self.synthesizer.workspace_xy_bounds = self.boundary.workspace_bounds[:2]
        if isinstance(self.synthesizer, StationShiftedAffordanceSynthesizer):
            self.synthesizer.y_shift = float(tgt_y)
        new_pde = SE3HarmonicPDE3D(bounds=self.boundary.workspace_bounds)
        self.primitives.pde = new_pde
        self.primitives.field_net.pde = new_pde
        self._obs_cache = None

    def _clear_held_primitive_state(self) -> None:
        """Reset all held-object state on ``self.primitives`` after slip/abort."""
        self.primitives._held_grip_half_m = 0.04
        self.primitives._estimated_payload_n = 0.0
        self.primitives._last_grasp_affordance = ""
        self.primitives._held_handle_axis_local = None
        self.primitives._held_bottom_offset_m = 0.0
        self.primitives._held_obj_center_offset_local = np.zeros(3, dtype=np.float64)
        self.primitives._held_payload_local_spheres = []
        self.primitives._held_obj_points_world = None

    def _capture_aux(
        self,
        proprio: ProprioceptiveState,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Capture auxiliary camera RGB and station-shifted foreground point cloud."""
        assert isinstance(self.boundary, MobileRobotSensorBoundary)
        aux_name = self.boundary.default_aux_camera_name
        if not aux_name:
            return None, None
        base_y, _ = self.boundary.get_base_odometry()
        try:
            aux_frame = self.boundary.capture_rgbd(
                camera_name=aux_name,
                width=self.img_width,
                height=self.img_height,
            )
            non_arm = _non_arm_point_mask(
                aux_frame.points_world,
                aux_frame.valid_mask,
                proprio.arm_link_spheres,
                inflate_m=0.024,
            )
            raw_aux = aux_frame.points_world[non_arm]
            aux_pts = (
                fuse_point_clouds(
                    raw_aux,
                    None,
                    voxel_downsample_m=0.006,
                    workspace_lo=(-0.10, base_y - 0.65, -0.05),
                    workspace_hi=(0.95, base_y + 0.65, 0.70),
                )
                if raw_aux.shape[0] > 0
                else None
            )
            return aux_frame.rgb.copy(), aux_pts
        except Exception:
            return None, None

    def navigate_zone(self, zone_id: str) -> ActionResult:
        """Lift safely, tuck to ``q_carry``, drive at ``<= 0.5 m/s``, and shift station frames."""
        assert isinstance(self.boundary, MobileRobotSensorBoundary)
        target = str(zone_id or "").strip()
        if target not in self.available_zones:
            return ActionResult(
                action="navigate_zone",
                success=False,
                event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                message=f"Unknown zone {target!r}; available zones: {self.available_zones}",
            )

        cur_y, _ = self.boundary.get_base_odometry()
        tgt_y = self.boundary.station_y(target)
        if target == self.zone_id and abs(cur_y - tgt_y) <= 0.015:
            self.boundary.sync_workspace_bounds(tgt_y)
            self._sync_active_zone_frames(target)
            return ActionResult(
                action="navigate_zone",
                success=True,
                event=PhysicalEvent.SUCCESS.value,
                message=f"Already docked at zone {self.zone_id!r}.",
            )

        st0 = self.boundary.get_proprioception()
        holding = self.primitives.is_holding_object(st0.finger_width_m)
        ee_before = st0.ee_pos.copy()
        rot_before = st0.ee_rot.copy()
        grip_cmd = (
            float(
                np.clip(
                    min(
                        self.primitives._held_grip_half_m,
                        max(0.0, 0.5 * st0.finger_width_m - 0.005),
                    ),
                    0.0,
                    0.04,
                )
            )
            if holding
            else 0.04
        )

        # Lift straight off the table/desk first so held payload never clips neighbors before tucking.
        total_steps = 0
        tz = self.primitives._table_z
        if float(st0.ee_pos[2]) < tz + 0.19:
            lift_z = float(min(tz + 0.34, max(float(st0.ee_pos[2]) + 0.14, tz + 0.24)))
            lift_goal = np.array([float(st0.ee_pos[0]), float(st0.ee_pos[1]), lift_z], dtype=np.float64)
            lift_evt, st_lifted, _, _, lift_steps = self.primitives._harmonic_transit(
                lift_goal,
                rot_before,
                obstacles=(),
                grip_half_m=grip_cmd,
                max_speed=0.20,
                pos_tol_m=0.018,
                max_steps=self.primitives._steps(2400),
                unexpected_contact_n=28.0,
                adapt_vertical_load=True,
            )
            total_steps += int(lift_steps)
            if lift_evt != PhysicalEvent.SUCCESS:
                if lift_evt == PhysicalEvent.EVENT_SLIP:
                    self._clear_held_primitive_state()
                self.primitives.observer.reset(st_lifted.q)
                self.primitives._prev_qdot = st_lifted.qdot.copy()
                self.primitives._observer_initialized = False
                self._obs_cache = None
                return ActionResult(
                    action="navigate_zone",
                    success=False,
                    event=lift_evt.value,
                    message=f"Pre-drive clearance lift failed ({lift_evt.value}).",
                    steps_taken=total_steps,
                )
            if holding and float(st_lifted.finger_width_m) < 0.0028:
                self._clear_held_primitive_state()
                self.primitives.observer.reset(st_lifted.q)
                self.primitives._prev_qdot = st_lifted.qdot.copy()
                self.primitives._observer_initialized = False
                self._obs_cache = None
                return ActionResult(
                    action="navigate_zone",
                    success=False,
                    event=PhysicalEvent.EVENT_SLIP.value,
                    message="Held object slipped during pre-drive clearance lift.",
                    steps_taken=total_steps,
                )

        nav = self.boundary.navigate_zone(
            target,
            q_carry=self.q_carry,
            gripper_half_m=grip_cmd,
            max_speed_mps=self.max_drive_speed_mps,
            holding_check=holding,
        )
        total_steps += int(nav.get("steps_taken", 0))
        if not nav.get("success", False):
            if nav.get("event") == PhysicalEvent.EVENT_SLIP.value:
                self._clear_held_primitive_state()
            st_err = self.boundary.get_proprioception()
            self.primitives.observer.reset(st_err.q)
            self.primitives._prev_qdot = st_err.qdot.copy()
            self.primitives._observer_initialized = False
            self._obs_cache = None
            return ActionResult(
                action="navigate_zone",
                success=False,
                event=str(nav.get("event", PhysicalEvent.EVENT_UNEXPECTED_CONTACT.value)),
                message=str(nav.get("message", "Mobile navigation failed.")),
                steps_taken=total_steps,
            )

        self._sync_active_zone_frames(target)
        st_final = self.boundary.get_proprioception()
        if holding and self.primitives._held_obj_points_world is not None:
            pts_local = (self.primitives._held_obj_points_world - ee_before[None, :]) @ rot_before
            self.primitives._held_obj_points_world = (
                st_final.ee_pos[None, :] + pts_local @ st_final.ee_rot.T
            )
        self.primitives.observer.reset(st_final.q)
        self.primitives._prev_qdot = st_final.qdot.copy()
        self.primitives._observer_initialized = False

        return ActionResult(
            action="navigate_zone",
            success=True,
            event=PhysicalEvent.SUCCESS.value,
            message=str(nav["message"]),
            steps_taken=total_steps,
            telemetry={
                "zone_id": target,
                "base_y_m": round(float(nav["final_y"]), 4),
                "peak_speed_mps": round(float(nav["peak_speed_mps"]), 3),
                "holding_likely": bool(self.primitives.is_holding_object(st_final.finger_width_m)),
                "jaw_width_mm": round(float(st_final.finger_width_m) * 1000.0, 1),
            },
        )

    def observe(self, camera: str = "overhead_cam", include_aux: bool = True) -> DeviceObservation:
        """Capture calibrated RGB-D + SoM observation tagged with the active station ``zone_id``."""
        assert isinstance(self.boundary, MobileRobotSensorBoundary)
        base_y, _ = self.boundary.get_base_odometry()
        self.boundary.sync_workspace_bounds(base_y)
        self.synthesizer.workspace_xy_bounds = self.boundary.workspace_bounds[:2]
        if isinstance(self.synthesizer, StationShiftedAffordanceSynthesizer):
            self.synthesizer.y_shift = float(base_y)
        return super().observe(camera=camera, include_aux=include_aux)


def __getattr__(name: str) -> Any:
    if name in ("MobilePandaZonesEnv", "build_mobile_panda_zones_spec"):
        from mem_robot.benchmarks import mobile_zones as _mz

        return getattr(_mz, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MobileMuJoCoDevice",
    "MobileRobotSensorBoundary",
    "StationShiftedAffordanceSynthesizer",
]
