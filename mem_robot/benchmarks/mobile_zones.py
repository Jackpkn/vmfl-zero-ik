"""Mobile partial-observability 2-station environment and benchmark (Task 7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from mem_robot.benchmarks.base import BenchmarkEpisode, BenchmarkTask, NativeGraderResult
from mem_robot.benchmarks.drawer_memory import (
    _OBJECT_SPECS,
    _OBJ_BY_NAME,
    _is_inside_tray,
    _set_drawer_slide,
)
from mem_robot.benchmarks.scene_builders import (
    PandaTabletopEnvBase,
    _build_panda_base_xml,
    add_proxy_hand,
    add_sliding_drawer,
)
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_video_prompt_into_buffer
from vmfl_v2.sensor_boundary import SanitizedRGBDFrame, project_world_points_to_image

_STATION_Y: dict[str, float] = {
    "station_a": 0.0,
    "station_b": 2.0,
}

_DRAWER_SLOTS_A: tuple[tuple[str, float], ...] = (
    ("left", 0.16),
    ("right", -0.16),
)
_DRAWER_Y_A: dict[str, float] = dict(_DRAWER_SLOTS_A)
_DRAWER_CABINET_X = 0.63
_DRAWER_SLIDE_MAX = 0.14
_DRAWER_HANDLE_X_CLOSED = _DRAWER_CABINET_X - 0.101
_DRAWER_TRAY_OPEN_X = _DRAWER_CABINET_X - _DRAWER_SLIDE_MAX
_DRAWER_TRAY_OPEN_TARGET_X = _DRAWER_CABINET_X - 0.135
_DRAWER_TRAY_FLOOR_Z = 0.009

_STAGING_PAD_XY: tuple[float, float] = (0.32, 0.00)
_STAGING_PAD_RADIUS = 0.042

_STATION_B_SLOTS: tuple[tuple[float, float], ...] = (
    (0.44, 2.16),
    (0.48, 2.00),
    (0.44, 1.84),
)

_OVERHEAD_U_CROP: tuple[float, float] = (0.20, 0.80)
_OVERHEAD_V_CROP: tuple[float, float] = (0.18, 0.82)


def build_mobile_panda_zones_spec(
    *,
    timestep: float = 0.001,
    joint_armature: float = 0.02,
    table_rgba: Sequence[float] = (0.83, 0.85, 0.88, 1.0),
    y_range: tuple[float, float] = (0.0, 2.0),
    include_proxy_hand: bool = False,
) -> mujoco.MjSpec:
    """Build a mobile Franka Panda + onboard-camera ``MjSpec`` spanning two Y stations."""
    y_lo, y_hi = float(min(y_range[0], y_range[1])), float(max(y_range[0], y_range[1]))
    base_xml = _build_panda_base_xml(
        timestep=timestep,
        joint_armature=joint_armature,
        table_rgba=table_rgba,
    )
    root = ET.fromstring(base_xml)
    root.set("model", "mem_robot_mobile_panda_zones")

    worldbody = root.find("worldbody")
    actuator = root.find("actuator")
    if worldbody is None or actuator is None:
        raise RuntimeError("Panda base XML is missing <worldbody> or <actuator>")

    y_mid = 0.5 * (y_lo + y_hi)
    # Build two physically distinct station tabletop slabs at y_lo and y_hi plus an
    # aisle partition wall in the workspace front (+X) so cameras never glimpse the other station.
    for geom_el in list(worldbody.findall("geom")):
        if geom_el.attrib.get("name") == "table_top":
            rgba_attr = geom_el.attrib.get("rgba", "0.830 0.850 0.880 1.000")
            worldbody.remove(geom_el)
            for tag_name, sx, shx, sy, shy in (
                ("station_a_table", 0.50, 0.80, y_lo, 0.72),
                ("station_b_table", 0.71, 0.59, y_hi + 0.10, 0.58),
            ):
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": tag_name,
                        "type": "box",
                        "pos": f"{sx:.4f} {sy:.4f} -0.025",
                        "size": f"{shx:.4f} {shy:.4f} 0.025",
                        "rgba": rgba_attr,
                        "friction": "0.55 0.03 0.01",
                        "condim": "4",
                        "contype": "1",
                        "conaffinity": "1",
                        "group": "0",
                    },
                )
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": "station_partition",
                    "type": "box",
                    "pos": f"0.92 {y_mid:.4f} 0.30",
                    "size": "0.44 0.015 0.30",
                    "rgba": "0.62 0.65 0.70 1.0",
                    "contype": "1",
                    "conaffinity": "1",
                    "group": "0",
                },
            )

    mobile_children: list[ET.Element] = []
    for elem in list(worldbody):
        tag = elem.tag
        name = elem.attrib.get("name", "")
        if (tag == "camera" and name in ("overhead_cam", "front_cam")) or (
            tag == "body" and name == "link0"
        ):
            mobile_children.append(elem)
            worldbody.remove(elem)

    if len(mobile_children) != 3:
        raise RuntimeError(
            f"Expected overhead_cam, front_cam, and link0 in Panda base XML; found {len(mobile_children)}"
        )

    mobile_body = ET.SubElement(worldbody, "body", {"name": "mobile_base", "pos": "0 0 0"})
    ET.SubElement(
        mobile_body,
        "inertial",
        {"pos": "0 0 0.02", "mass": "12.0", "diaginertia": "0.2 0.2 0.2"},
    )
    ET.SubElement(
        mobile_body,
        "joint",
        {
            "name": "base_slide_y",
            "type": "slide",
            "axis": "0 1 0",
            "range": f"{y_lo:.4f} {y_hi:.4f}",
            "damping": "60.0",
            "armature": "2.0",
            "frictionloss": "0.0",
        },
    )
    ET.SubElement(
        mobile_body,
        "geom",
        {
            "name": "mobile_base_pedestal",
            "type": "cylinder",
            "pos": "0 0 0.002",
            "size": "0.085 0.002",
            "rgba": "0.24 0.26 0.30 1.0",
            "contype": "0",
            "conaffinity": "0",
            "group": "1",
        },
    )
    for child in mobile_children:
        mobile_body.append(child)

    ET.SubElement(
        actuator,
        "position",
        {
            "name": "base_y_act",
            "joint": "base_slide_y",
            "kp": "20000",
            "kv": "1200",
            "ctrlrange": f"{y_lo:.4f} {y_hi:.4f}",
            "forcerange": "-2500 2500",
        },
    )

    xml_str = ET.tostring(root, encoding="unicode")
    spec = mujoco.MjSpec.from_string(xml_str)
    if include_proxy_hand:
        add_proxy_hand(spec)
    return spec


class MobilePandaZonesEnv(PandaTabletopEnvBase):
    """Compiled Franka Panda mounted on a Y-axis mobile base with onboard cameras."""

    CARRY_Q = PandaTabletopEnvBase.CLEAR_Q.copy()

    def __init__(
        self,
        spec: mujoco.MjSpec,
        *,
        initial_q: np.ndarray | None = None,
        initial_base_y: float = 0.0,
        settle_steps: int = 80,
    ) -> None:
        self._target_base_y = float(initial_base_y)
        self._mobile_ids_ready = False
        super().__init__(spec, initial_q=initial_q, settle_steps=settle_steps)

    def _require_id(self, obj_type: int, name: str) -> int:
        idx = int(mujoco.mj_name2id(self.model, obj_type, name))
        if idx < 0:
            raise KeyError(f"Missing MuJoCo object {name!r} (type={obj_type})")
        return idx

    def _ensure_mobile_ids(self) -> None:
        if self._mobile_ids_ready:
            return
        self.arm_act_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"tau{i}") for i in range(1, 8)],
            dtype=int,
        )
        self.gripper_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_act")
        self.base_joint_id = self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "base_slide_y")
        self.base_qpos_adr = int(self.model.jnt_qposadr[self.base_joint_id])
        self.base_dof_adr = int(self.model.jnt_dofadr[self.base_joint_id])
        self.base_act_id = self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, "base_y_act")
        j_range = self.model.jnt_range[self.base_joint_id]
        self.base_range: tuple[float, float] = (float(j_range[0]), float(j_range[1]))
        self._target_base_y = float(
            np.clip(self._target_base_y, self.base_range[0], self.base_range[1])
        )
        self._mobile_ids_ready = True

    @property
    def base_y(self) -> float:
        self._ensure_mobile_ids()
        return float(self.data.qpos[self.base_qpos_adr])

    @property
    def base_vy(self) -> float:
        self._ensure_mobile_ids()
        return float(self.data.qvel[self.base_dof_adr])

    def set_base_pose(self, base_y: float) -> None:
        """Set mobile base Y position for setup/patrol transitions and run ``mj_forward``."""
        self._ensure_mobile_ids()
        y_clamped = float(np.clip(float(base_y), self.base_range[0], self.base_range[1]))
        self._target_base_y = y_clamped
        self.data.qpos[self.base_qpos_adr] = y_clamped
        self.data.qvel[self.base_dof_adr] = 0.0
        self.data.ctrl[self.base_act_id] = y_clamped
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        q_init: np.ndarray | None = None,
        settle_steps: int = 80,
        *,
        base_y: float | None = None,
    ) -> None:
        """Reset simulation state, place mobile base at ``base_y``, and settle under gravity."""
        self._ensure_mobile_ids()
        if base_y is not None:
            self._target_base_y = float(
                np.clip(float(base_y), self.base_range[0], self.base_range[1])
            )
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.base_qpos_adr] = self._target_base_y
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.arm_act_ids] = 0.0
        self.data.ctrl[self.gripper_act_id] = 0.04
        self.data.ctrl[self.base_act_id] = self._target_base_y
        mujoco.mj_forward(self.model, self.data)
        self.hold_arm(q0, steps=int(settle_steps), gripper_half=0.04)

    def hold_arm(
        self,
        q_target: np.ndarray,
        steps: int = 1,
        *,
        gripper_half: float = 0.04,
    ) -> None:
        """Hold Panda arm at ``q_target`` and mobile base at active station via named actuators."""
        self._ensure_mobile_ids()
        q_des = np.asarray(q_target, dtype=np.float64)
        g_cmd = float(np.clip(gripper_half, 0.0, 0.04))
        for _ in range(max(0, int(steps))):
            _, _, _, _, _, h = self.compute_arm_dynamics(self.q, self.qdot)
            tau_hold = h + 140.0 * (q_des - self.q) - 24.0 * self.qdot
            self.data.ctrl[self.arm_act_ids] = np.clip(
                tau_hold, -self.torque_limit, self.torque_limit
            )
            self.data.ctrl[self.gripper_act_id] = g_cmd
            self.data.ctrl[self.base_act_id] = self._target_base_y
            mujoco.mj_step(self.model, self.data)

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        """Compute exact 7-DoF Panda kinematics/dynamics at the current mobile base Y pose."""
        self._ensure_mobile_ids()
        self.dyn_data.qpos[self.base_qpos_adr] = self.data.qpos[self.base_qpos_adr]
        self.dyn_data.qpos[self.arm_qpos_adr] = q
        self.dyn_data.qpos[self.finger_qpos_adr] = self.data.qpos[self.finger_qpos_adr]
        self.dyn_data.qvel[:] = 0.0
        self.dyn_data.qvel[self.arm_dof_adr] = qdot
        return super().compute_arm_dynamics(q, qdot)

    def step(self, tau_arm: np.ndarray, gripper_half_target: float) -> dict[str, bool]:
        """Apply named 7-DoF arm torques, jaw target, and base hold position, then step physics."""
        self._ensure_mobile_ids()
        self.data.ctrl[self.arm_act_ids] = np.clip(
            np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit
        )
        self.data.ctrl[self.gripper_act_id] = float(np.clip(gripper_half_target, 0.0, 0.04))
        self.data.ctrl[self.base_act_id] = float(self._target_base_y)
        mujoco.mj_step(self.model, self.data)
        return {}

    def step_mobile(
        self,
        tau_arm: np.ndarray,
        gripper_half_target: float,
        base_target_y: float,
    ) -> None:
        """Command mobile base target Y alongside arm torque + jaw target for one 1 kHz step."""
        self._ensure_mobile_ids()
        self._target_base_y = float(
            np.clip(float(base_target_y), self.base_range[0], self.base_range[1])
        )
        self.step(tau_arm, gripper_half_target)


def _project_xy_patch_box(
    rgbd: SanitizedRGBDFrame,
    center_xy: tuple[float, float],
    *,
    half_x: float,
    half_y: float,
    z_m: float,
) -> list[float]:
    corners = np.array(
        [
            [center_xy[0] + dx, center_xy[1] + dy, z_m]
            for dx in (-float(half_x), float(half_x))
            for dy in (-float(half_y), float(half_y))
        ],
        dtype=np.float64,
    )
    vn, un, in_front = project_world_points_to_image(rgbd, corners)
    if not np.all(in_front):
        raise RuntimeError(f"Projected patch at {center_xy} is outside camera frustum")
    return [
        round(float(np.clip(np.min(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.min(un) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(un) * 1000.0, 0.0, 1000.0)), 1),
    ]


class MobileZonesBenchmark(BenchmarkTask):
    """Cross-zone partial-observability memory and mobile carry benchmark."""

    name: str = "mobile_zones"

    def __init__(
        self,
        *,
        obs_width: int = 320,
        obs_height: int = 240,
        device_img_width: int = 240,
        device_img_height: int = 180,
    ) -> None:
        self.obs_width = int(obs_width)
        self.obs_height = int(obs_height)
        self.device_img_width = int(device_img_width)
        self.device_img_height = int(device_img_height)

    def setup_episode(
        self,
        seed: int,
        *,
        video_prompt_path: Path | None = None,
    ) -> BenchmarkEpisode:
        from mem_robot.devices.mobile_mujoco import (
            MobileMuJoCoDevice,
            MobileRobotSensorBoundary,
        )

        rng = np.random.default_rng(int(seed))
        target_drawer = str(rng.choice([slot_name for slot_name, _ in _DRAWER_SLOTS_A]))
        shuffled_objs = [str(name) for name in rng.permutation([s.name for s in _OBJECT_SPECS])]
        target_obj = shuffled_objs[0]
        distractors = shuffled_objs[1:]
        b_perm = [int(i) for i in rng.permutation(len(_STATION_B_SLOTS))]
        obj_to_b_slot: dict[str, tuple[float, float]] = {
            oname: _STATION_B_SLOTS[idx] for oname, idx in zip(shuffled_objs, b_perm)
        }

        spec = build_mobile_panda_zones_spec(include_proxy_hand=True)
        for dname, dy in _DRAWER_SLOTS_A:
            add_sliding_drawer(
                spec,
                f"drawer_{dname}",
                pos_xyz=(_DRAWER_CABINET_X, dy, 0.0),
                max_slide=_DRAWER_SLIDE_MAX,
            )

        staging_pad = spec.worldbody.add_body(
            name="station_a_staging_pad",
            pos=[_STAGING_PAD_XY[0], _STAGING_PAD_XY[1], 0.0004],
        )
        staging_pad.add_geom(
            name="station_a_staging_pad_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[_STAGING_PAD_RADIUS, 0.0004, 0.0],
            rgba=[0.12, 0.82, 0.42, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
        )

        desk_mat_b = spec.worldbody.add_body(
            name="station_b_desk_mat",
            pos=[0.48, _STATION_Y["station_b"], 0.0003],
        )
        desk_mat_b.add_geom(
            name="station_b_desk_mat_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.24, 0.30, 0.0003],
            rgba=[0.76, 0.71, 0.63, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
        )

        for obj_spec in _OBJECT_SPECS:
            if obj_spec.name == target_obj:
                init_xyz = (
                    _DRAWER_CABINET_X,
                    _DRAWER_Y_A[target_drawer],
                    _DRAWER_TRAY_FLOOR_Z + obj_spec.z_center_table,
                )
            else:
                bx, by = obj_to_b_slot[obj_spec.name]
                init_xyz = (bx, by, obj_spec.z_center_table)
            body = spec.worldbody.add_body(name=obj_spec.name, pos=list(init_xyz))
            body.add_freejoint(name=f"{obj_spec.name}_free")
            body.mass = 0.08
            body.ipos = [0.0, 0.0, 0.0]
            body.inertia = [1.2e-5, 1.2e-5, 1.2e-5]
            body.add_geom(
                name=f"{obj_spec.name}_geom",
                type=obj_spec.geom_type,
                size=list(obj_spec.size),
                mass=0.0,
                friction=[0.60, 0.04, 0.01],
                condim=4,
                rgba=list(obj_spec.rgba),
                contype=1,
                conaffinity=1,
                group=1,
            )

        env = MobilePandaZonesEnv(
            spec,
            initial_q=MobilePandaZonesEnv.CLEAR_Q,
            initial_base_y=_STATION_Y["station_a"],
            settle_steps=20,
        )
        for dname, _ in _DRAWER_SLOTS_A:
            _set_drawer_slide(env, dname, 0.0)
        for oname in distractors:
            obj_spec = _OBJ_BY_NAME[oname]
            bx, by = obj_to_b_slot[oname]
            env.set_freejoint_pose(f"{oname}_free", (bx, by, obj_spec.z_center_table))

        tgt_spec = _OBJ_BY_NAME[target_obj]
        dy_tgt = _DRAWER_Y_A[target_drawer]
        z_tray = _DRAWER_TRAY_FLOOR_Z + tgt_spec.z_center_table
        z_table = tgt_spec.z_center_table
        env.set_freejoint_pose(f"{target_obj}_free", (_DRAWER_CABINET_X, dy_tgt, z_tray))

        memory_buffer = KeyframeBuffer(change_threshold=0.0005, max_gap_s=4.5)
        demo_frames: list[np.ndarray] = []

        def _capture(ts: float, zone_id: str) -> None:
            mujoco.mj_forward(env.model, env.data)
            rgb = env.render_rgb(
                "overhead_cam",
                width=self.obs_width,
                height=self.obs_height,
                u_crop=_OVERHEAD_U_CROP,
                v_crop=_OVERHEAD_V_CROP,
            )
            demo_frames.append(rgb)
            memory_buffer.ingest(
                timestamp_s=ts,
                rgb=rgb,
                camera_name="overhead_cam",
                zone_id=zone_id,
                source="live",
            )

        # Patrol Phase A (station_a, y = 0.0): reveal target removed from origin drawer and closed.
        t_s = 0.0
        env.set_base_pose(_STATION_Y["station_a"])
        env.park_proxy_hand("proxy_hand")
        _capture(t_s, "station_a")

        t_s += 0.5
        _set_drawer_slide(env, target_drawer, _DRAWER_SLIDE_MAX)
        env.set_freejoint_pose(f"{target_obj}_free", (_DRAWER_TRAY_OPEN_X, dy_tgt, z_tray))
        env.set_mocap_pose("proxy_hand", (0.34, dy_tgt, 0.13))
        _capture(t_s, "station_a")
        open_reveal_ts = t_s

        t_s += 0.5
        _capture(t_s, "station_a")

        t_s += 0.5
        env.set_freejoint_pose(f"{target_obj}_free", (_DRAWER_TRAY_OPEN_X, dy_tgt, 0.115))
        env.set_mocap_pose("proxy_hand", (_DRAWER_TRAY_OPEN_X - 0.03, dy_tgt, 0.145))
        _capture(t_s, "station_a")

        bx_tgt, by_tgt = obj_to_b_slot[target_obj]
        t_s += 0.5
        env.set_freejoint_pose(f"{target_obj}_free", (bx_tgt, by_tgt, 0.12))
        env.set_mocap_pose("proxy_hand", (0.37, dy_tgt, 0.10))
        _capture(t_s, "station_a")

        t_s += 0.5
        _set_drawer_slide(env, target_drawer, 0.0)
        env.park_proxy_hand("proxy_hand")
        _capture(t_s, "station_a")

        # Capture calibrated station_a overhead projection strictly for oracle_hint_fn.
        raw_ref_a = env.capture_rgbd(
            "overhead_cam",
            width=self.device_img_width,
            height=self.device_img_height,
            u_crop=_OVERHEAD_U_CROP,
            v_crop=_OVERHEAD_V_CROP,
        )
        ref_rgbd_a = SanitizedRGBDFrame(
            rgb=raw_ref_a.rgb.copy(),
            depth=raw_ref_a.depth.copy(),
            points_world=raw_ref_a.points_world.copy(),
            valid_mask=raw_ref_a.valid_mask.copy(),
            cam_pos=raw_ref_a.cam_pos.copy(),
            cam_mat=raw_ref_a.cam_mat.copy(),
            fovy_deg=float(raw_ref_a.fovy_deg),
            camera_name="overhead_cam",
            timestamp_s=0.0,
            u_crop=_OVERHEAD_U_CROP,
            v_crop=_OVERHEAD_V_CROP,
        )
        staging_box_a = _project_xy_patch_box(
            ref_rgbd_a, _STAGING_PAD_XY, half_x=0.038, half_y=0.038, z_m=0.001
        )
        open_tray_box_a = _project_xy_patch_box(
            ref_rgbd_a,
            (_DRAWER_TRAY_OPEN_TARGET_X, dy_tgt),
            half_x=0.036,
            half_y=0.036,
            z_m=_DRAWER_TRAY_FLOOR_Z,
        )

        # Patrol Phase B (station_b, y = 2.0): show 2 distractors, then target delivered onto desk.
        env.set_base_pose(_STATION_Y["station_b"])
        t_s += 0.5
        env.set_freejoint_pose(f"{target_obj}_free", (_DRAWER_CABINET_X, dy_tgt, z_tray))
        env.park_proxy_hand("proxy_hand")
        _capture(t_s, "station_b")

        t_s += 0.5
        env.set_freejoint_pose(f"{target_obj}_free", (bx_tgt - 0.08, by_tgt, 0.13))
        env.set_mocap_pose("proxy_hand", (bx_tgt - 0.11, by_tgt, 0.16))
        _capture(t_s, "station_b")

        t_s += 0.5
        env.set_freejoint_pose(f"{target_obj}_free", (bx_tgt, by_tgt, z_table))
        env.park_proxy_hand("proxy_hand")
        _capture(t_s, "station_b")
        station_b_final_ts = t_s

        if video_prompt_path is not None:
            load_video_prompt_into_buffer(Path(video_prompt_path), memory_buffer)

        # Test phase starts docked at station_b (completely blind to station_a).
        env.park_proxy_hand("proxy_hand")
        env.set_base_pose(_STATION_Y["station_b"])
        env.hold_arm(MobilePandaZonesEnv.CLEAR_Q, steps=40)

        settled_b_xy = {
            spec_o.name: env.body_pos(spec_o.name)[:2].copy() for spec_o in _OBJECT_SPECS
        }
        boundary = MobileRobotSensorBoundary(
            env,
            station_y_map=_STATION_Y,
            initial_zone="station_b",
        )
        device = MobileMuJoCoDevice(
            boundary,
            img_width=self.device_img_width,
            img_height=self.device_img_height,
            default_drawer_open_dir="-x",
        )

        def grade_fn() -> NativeGraderResult:
            drawer_qpos = {
                dname: round(float(env.joint_qpos(f"drawer_{dname}_slide")), 4)
                for dname, _ in _DRAWER_SLOTS_A
            }
            tray_positions = {
                dname: env.body_pos(f"drawer_{dname}_tray")
                for dname, _ in _DRAWER_SLOTS_A
            }

            obj_in_drawer: dict[str, str | None] = {}
            for spec_o in _OBJECT_SPECS:
                opos = env.body_pos(spec_o.name)
                found: str | None = None
                for dname, _ in _DRAWER_SLOTS_A:
                    if _is_inside_tray(opos, tray_positions[dname]):
                        found = dname
                        break
                obj_in_drawer[spec_o.name] = found

            wrong_placements = sum(
                1
                for oname, placed in obj_in_drawer.items()
                if placed is not None and (oname != target_obj or placed != target_drawer)
            )
            in_target = obj_in_drawer[target_obj] == target_drawer
            target_closed = drawer_qpos[target_drawer] <= 0.03
            passed = bool(in_target and target_closed and wrong_placements == 0)

            reasons: list[str] = []
            if not in_target:
                reasons.append(
                    f"target {target_obj!r} not inside origin drawer {target_drawer!r} at station_a "
                    f"(found={obj_in_drawer[target_obj]!r})"
                )
            if not target_closed:
                reasons.append(
                    f"origin drawer {target_drawer!r} still open "
                    f"(slide_qpos={drawer_qpos[target_drawer]:.3f} m > 0.03 m)"
                )
            if wrong_placements > 0:
                reasons.append(f"{wrong_placements} wrong-drawer or distractor placement(s)")

            return NativeGraderResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                reason=(
                    f"Target {target_obj!r} returned from station_b to {target_drawer!r} drawer at station_a and closed."
                    if passed
                    else "; ".join(reasons)
                ),
                metrics={
                    "target_obj": target_obj,
                    "target_drawer": target_drawer,
                    "obj_in_drawer": obj_in_drawer,
                    "in_target_drawer": bool(in_target),
                    "drawer_qpos": drawer_qpos,
                    "wrong_placements": int(wrong_placements),
                    "base_y_m": round(float(env.base_y), 4),
                },
            )

        def render_frame_fn() -> np.ndarray:
            return env.render_rgb(
                "overhead_cam",
                width=self.obs_width,
                height=self.obs_height,
                u_crop=_OVERHEAD_U_CROP,
                v_crop=_OVERHEAD_V_CROP,
            )

        def oracle_hint_fn() -> dict[str, Any]:
            return {
                "target_obj": target_obj,
                "target_drawer": target_drawer,
                "station_b_obj_xy": [
                    float(settled_b_xy[target_obj][0]),
                    float(settled_b_xy[target_obj][1]),
                ],
                "station_b_objects_xy": {
                    oname: [float(xy[0]), float(xy[1])]
                    for oname, xy in settled_b_xy.items()
                },
                "station_a_staging_xy": [
                    float(_STAGING_PAD_XY[0]),
                    float(_STAGING_PAD_XY[1]),
                ],
                "station_a_staging_box_yxyx": list(staging_box_a),
                "station_a_handle_xy": [float(_DRAWER_HANDLE_X_CLOSED), float(dy_tgt)],
                "station_a_open_tray_xy": [
                    float(_DRAWER_TRAY_OPEN_TARGET_X),
                    float(dy_tgt),
                ],
                "station_a_open_tray_box_yxyx": list(open_tray_box_a),
                "station_a_open_reveal_xy": [float(_DRAWER_TRAY_OPEN_X), float(dy_tgt)],
                "station_a_reveal_ts": round(float(open_reveal_ts), 3),
                "station_b_final_ts": round(float(station_b_final_ts), 3),
                "station_a_other_handle_xy": [
                    float(_DRAWER_HANDLE_X_CLOSED),
                    float(_DRAWER_Y_A["right" if target_drawer == "left" else "left"]),
                ],
                "station_a_other_open_tray_box_yxyx": _project_xy_patch_box(
                    ref_rgbd_a,
                    (
                        _DRAWER_TRAY_OPEN_TARGET_X,
                        _DRAWER_Y_A["right" if target_drawer == "left" else "left"],
                    ),
                    half_x=0.036,
                    half_y=0.036,
                    z_m=_DRAWER_TRAY_FLOOR_Z,
                ),
            }

        task_prompt = (
            "You are docked at station_b and cannot currently see station_a. Review the observation "
            "video memory from station_a and station_b to determine which object was originally removed "
            "from a drawer at station_a and which drawer (left or right) it came from. Pick up that "
            "object at station_b, navigate to station_a, temporarily stage it on the green staging pad "
            "if needed, open its original drawer, place the object back inside that drawer, and close "
            "the drawer."
        )

        return BenchmarkEpisode(
            task_name=self.name,
            seed=int(seed),
            task_prompt=task_prompt,
            device=device,
            memory_buffer=memory_buffer,
            demo_frames=demo_frames,
            grade_fn=grade_fn,
            render_frame_fn=render_frame_fn,
            oracle_hint_fn=oracle_hint_fn,
        )


__all__ = [
    "MobilePandaZonesEnv",
    "MobileZonesBenchmark",
    "build_mobile_panda_zones_spec",
]
