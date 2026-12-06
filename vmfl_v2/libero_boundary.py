"""Hardware-Equivalent Zero-Cheating Sensor Boundary for Official MuJoCo LIBERO.

Wraps an official LIBERO ``OffScreenRenderEnv`` (``camera_depths=True``,
``controller="JOINT_TORQUE"``, native 500 Hz physics) behind the exact same
``RobotSensorBoundary`` contract as ``RealRobotSensorBoundary``:

  - Exposes ONLY calibrated RGB-D frames (``get_real_depth_map`` + vertical OpenGL
    flip + pinhole world deprojection, ZERO ``geom_ids``) and robot-only joint
    encoders / nominal Panda URDF dynamics (``q, qdot, finger_width, Jp, Jr, M, h``).
  - Structurally blocks ``env``, ``sim``, ``data``, ``model``, ``body_xpos``,
    ``body_pos``, ``geom_ids``, ``object_pos``, ``check_success``, and BDDL state
    with ``PermissionError`` so perception, planning, and control can NEVER cheat.
  - Drives the Panda arm directly at 500 Hz via ``robot0_torq_j1..j7`` + parallel-jaw
    position targets ``gripper0_gripper_finger_joint1/2``.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable

import mujoco
import numpy as np

from vmfl_v2.kitchen_env import _MJ_FULLM_TAKES_DATA
from vmfl_v2.sensor_boundary import (
    ProprioceptiveState,
    RobotSensorBoundary,
    SanitizedRGBDFrame,
)
from vmfl_v2.video_recorder import _draw_text_5x7

_FORBIDDEN_LIBERO_ATTRS: frozenset[str] = frozenset(
    {
        "env",
        "rs_env",
        "sim",
        "data",
        "model",
        "body_pos",
        "body_xpos",
        "geom_ids",
        "object_pos",
        "object_states",
        "parsed_problem",
        "check_success",
        "_check_success",
    }
)

# Robot-only URDF link collision spheres (m) for self-filtering RGB-D point clouds strictly from q
_LIBERO_PANDA_SELF_FILTER_BODIES: tuple[tuple[str, float], ...] = (
    ("robot0_base", 0.110),
    ("robot0_link0", 0.100),
    ("robot0_link1", 0.090),
    ("robot0_link2", 0.090),
    ("robot0_link3", 0.090),
    ("robot0_link4", 0.090),
    ("robot0_link5", 0.080),
    ("robot0_link6", 0.075),
    ("robot0_link7", 0.070),
    ("robot0_right_hand", 0.078),
    ("gripper0_right_gripper", 0.068),
    ("gripper0_leftfinger", 0.036),
    ("gripper0_rightfinger", 0.036),
)


# Robosuite's Panda `gripper0_grip_site` places finger-opening along local +X (col 0),
# whereas vmfl_v2's canonical EE frame places finger-opening along local +Y (col 1) and
# approach along +Z (col 2). Right-multiplying by R_z(-90 deg) maps local +X -> local +Y
# while preserving +Z approach and det=+1 (pure URDF frame convention!).
_ROBOSUITE_SITE_TO_CANONICAL_EE = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


class LiberoSensorBoundary(RobotSensorBoundary):
    """Strict hardware-equivalent sensor boundary around an official LIBERO environment."""

    def __init__(
        self,
        libero_env: Any,
        *,
        default_camera_name: str = "agentview",
        default_aux_camera_name: str | None = "robot0_eye_in_hand",
        denoise_depth: bool = False,
        freeze_extrinsics: bool = False,
        post_step_hook: Callable[[], None] | None = None,
    ) -> None:
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
            get_real_depth_map,
        )

        # Unwrap OffScreenRenderEnv -> underlying robosuite BDDLBaseDomain env
        rs_env = getattr(libero_env, "env", libero_env)
        sim = rs_env.sim
        m: mujoco.MjModel = sim.model._model
        d: mujoco.MjData = sim.data._data

        robot = rs_env.robots[0]
        arm_jnt_names = list(robot.robot_joints)
        grip_jnt_names = list(robot.gripper.joints)
        grip_site_name = str(robot.gripper.important_sites["grip_site"])

        arm_jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in arm_jnt_names]
        arm_qpos_adr = np.array([int(m.jnt_qposadr[j]) for j in arm_jnt_ids], dtype=int)
        arm_dof_adr = np.array([int(m.jnt_dofadr[j]) for j in arm_jnt_ids], dtype=int)

        grip_jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in grip_jnt_names]
        grip_qpos_adr = np.array([int(m.jnt_qposadr[j]) for j in grip_jnt_ids], dtype=int)

        # Map exact 7 joint-torque actuators + 2 finger actuators
        arm_act_ids: list[int] = []
        for k in range(1, 8):
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot0_torq_j{k}")
            if aid < 0:
                raise RuntimeError(f"Expected LIBERO JOINT_TORQUE actuator 'robot0_torq_j{k}' not found.")
            arm_act_ids.append(int(aid))
        arm_act_arr = np.array(arm_act_ids, dtype=int)

        grip_act_ids = np.array(
            [
                int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper0_gripper_finger_joint1")),
                int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper0_gripper_finger_joint2")),
            ],
            dtype=int,
        )

        ee_site_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, grip_site_name))
        if ee_site_id < 0:
            raise RuntimeError(f"Grip site {grip_site_name!r} not found in LIBERO MuJoCo model.")

        # Robot-only URDF specs (identical to real Franka Panda datasheet)
        self.q_min: np.ndarray = m.jnt_range[arm_jnt_ids, 0].copy().astype(np.float64)
        self.q_max: np.ndarray = m.jnt_range[arm_jnt_ids, 1].copy().astype(np.float64)
        self.q_home: np.ndarray = d.qpos[arm_qpos_adr].copy().astype(np.float64)
        # High retracted observation posture that keeps arm cleanly out of agentview line-of-sight
        self.q_clear: np.ndarray = np.array([0.0, -0.45, 0.0, -2.55, 0.0, 2.15, 0.785], dtype=np.float64)
        self.torque_limit: np.ndarray = np.array(
            [float(m.actuator_ctrlrange[a, 1]) for a in arm_act_ids], dtype=np.float64
        )
        self.dt: float = float(m.opt.timestep)

        # Estimate initial workspace bounds strictly from robot base elevation (no object ground truth!)
        base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        base_z = float(d.xpos[base_bid][2]) if base_bid >= 0 else 0.90
        self.nominal_table_z: float = round(base_z - 0.012, 4)
        self.workspace_bounds = (
            (-0.46, 0.36),
            (-0.44, 0.44),
            (self.nominal_table_z + 0.02, self.nominal_table_z + 0.50),
        )
        self.default_camera_name: str = str(default_camera_name)
        self.default_aux_camera_name: str | None = (
            str(default_aux_camera_name) if default_aux_camera_name else None
        )

        # Snapshot nominal robot-only masses & inertias at init so MIHC dynamics NEVER cheat on
        # R2_MassStiction or R3_LatencyCAD live perturbations!
        robot_body_specs: list[tuple[int, float]] = []
        robot_body_ids: list[int] = []
        for bname, rad in _LIBERO_PANDA_SELF_FILTER_BODIES:
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
            if bid >= 0:
                robot_body_specs.append((bid, float(rad)))
                robot_body_ids.append(bid)
        robot_bid_arr = np.array(robot_body_ids, dtype=int)
        nom_robot_mass = m.body_mass[robot_bid_arr].copy()
        nom_robot_inertia = m.body_inertia[robot_bid_arr].copy()

        # Dedicated robot-only MjData for pure nominal FK / Jacobian / dynamics
        dyn_data = mujoco.MjData(m)
        m_full_buf = np.zeros((m.nv, m.nv), dtype=np.float64)
        jacp_buf = np.zeros((3, m.nv), dtype=np.float64)
        jacr_buf = np.zeros((3, m.nv), dtype=np.float64)
        rne_buf = np.zeros(m.nv, dtype=np.float64)

        # Optional frozen nominal camera extrinsics snapshot (for uncalibrated R1_CamBump stress tests)
        frozen_cams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if freeze_extrinsics:
            for cname in (self.default_camera_name, self.default_aux_camera_name):
                if cname:
                    cid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cname))
                    if cid >= 0:
                        frozen_cams[cname] = (
                            get_camera_extrinsic_matrix(sim, cname).copy(),
                            d.cam_xpos[cid].copy(),
                            d.cam_xmat[cid].reshape(3, 3).copy(),
                        )

        self._post_step_hook: Callable[[], None] | None = post_step_hook
        self._denoise_depth = bool(denoise_depth)
        self._step_count = 0

        def _compute_arm_dyn(q: np.ndarray, qdot: np.ndarray):
            # Temporarily ensure nominal robot-only URDF inertial parameters during dynamics eval
            saved_mass = m.body_mass[robot_bid_arr].copy()
            saved_inert = m.body_inertia[robot_bid_arr].copy()
            m.body_mass[robot_bid_arr] = nom_robot_mass
            m.body_inertia[robot_bid_arr] = nom_robot_inertia
            try:
                dyn_data.qpos[:] = 0.0
                dyn_data.qvel[:] = 0.0
                dyn_data.qpos[arm_qpos_adr] = q
                dyn_data.qvel[arm_dof_adr] = qdot
                mujoco.mj_kinematics(m, dyn_data)
                mujoco.mj_comPos(m, dyn_data)
                mujoco.mj_comVel(m, dyn_data)
                mujoco.mj_crb(m, dyn_data)
                if _MJ_FULLM_TAKES_DATA:
                    mujoco.mj_fullM(m, dyn_data, m_full_buf)
                else:
                    mujoco.mj_fullM(m, m_full_buf, dyn_data.qM)
                mujoco.mj_rne(m, dyn_data, 0, rne_buf)
                mujoco.mj_jacSite(m, dyn_data, jacp_buf, jacr_buf, ee_site_id)
            finally:
                m.body_mass[robot_bid_arr] = saved_mass
                m.body_inertia[robot_bid_arr] = saved_inert

            return (
                dyn_data.site_xpos[ee_site_id].copy(),
                (dyn_data.site_xmat[ee_site_id].reshape(3, 3) @ _ROBOSUITE_SITE_TO_CANONICAL_EE).copy(),
                jacp_buf[:, arm_dof_adr].copy(),
                jacr_buf[:, arm_dof_adr].copy(),
                m_full_buf[np.ix_(arm_dof_adr, arm_dof_adr)].copy(),
                rne_buf[arm_dof_adr].copy(),
            )

        def _compute_arm_kinematics(q: np.ndarray):
            dyn_data.qpos[:] = 0.0
            dyn_data.qvel[:] = 0.0
            dyn_data.qpos[arm_qpos_adr] = q
            mujoco.mj_kinematics(m, dyn_data)
            mujoco.mj_comPos(m, dyn_data)
            mujoco.mj_jacSite(m, dyn_data, jacp_buf, jacr_buf, ee_site_id)
            spheres = tuple((dyn_data.xpos[bid].copy(), rad) for bid, rad in robot_body_specs)
            return (
                dyn_data.site_xpos[ee_site_id].copy(),
                (dyn_data.site_xmat[ee_site_id].reshape(3, 3) @ _ROBOSUITE_SITE_TO_CANONICAL_EE).copy(),
                jacp_buf[:, arm_dof_adr].copy(),
                jacr_buf[:, arm_dof_adr].copy(),
                spheres,
            )

        def _get_proprio() -> ProprioceptiveState:
            q = d.qpos[arm_qpos_adr].copy().astype(np.float64)
            qdot = d.qvel[arm_dof_adr].copy().astype(np.float64)
            ee_pos, ee_rot, Jp, Jr, M_mat, h_bias = _compute_arm_dyn(q, qdot)
            # finger_joint1 in [0, 0.04], finger_joint2 in [-0.04, 0] -> total separation = f1 - f2
            f1 = float(d.qpos[grip_qpos_adr[0]])
            f2 = float(d.qpos[grip_qpos_adr[1]])
            jaw_w = float(np.clip(abs(f1 - f2), 0.0, 0.085))
            spheres = tuple((dyn_data.xpos[bid].copy(), rad) for bid, rad in robot_body_specs)
            link_jacs: list[tuple[np.ndarray, float, np.ndarray]] = []
            for bid, rad in robot_body_specs:
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if any(bname.endswith(s) for s in ("link3", "link4", "link5", "link6")):
                    mujoco.mj_jacBody(m, dyn_data, jacp_buf, None, bid)
                    link_jacs.append((dyn_data.xpos[bid].copy(), rad, jacp_buf[:, arm_dof_adr].copy()))
            return ProprioceptiveState(
                q=q,
                qdot=qdot,
                finger_width_m=jaw_w,
                timestamp_s=float(d.time),
                ee_pos=ee_pos,
                ee_rot=ee_rot,
                Jp=Jp,
                Jr=Jr,
                M=M_mat,
                h_bias=h_bias,
                arm_link_spheres=spheres,
                arm_link_jacobians=tuple(link_jacs),
            )

        def _capture_rgbd(camera_name: str, width: int, height: int) -> SanitizedRGBDFrame:
            mujoco.mj_forward(m, d)
            cid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
            if cid < 0:
                raise ValueError(f"Camera {camera_name!r} not found in LIBERO environment.")

            rgb_gl, depth_gl = sim.render(
                width=width,
                height=height,
                camera_name=camera_name,
                depth=True,
            )
            # OpenGL renders bottom-up -> flip vertically to standard top-down image frame
            rgb = np.ascontiguousarray(np.flipud(rgb_gl), dtype=np.uint8)
            depth_real = get_real_depth_map(sim, depth_gl)
            if depth_real.ndim == 3:
                depth_real = depth_real[:, :, 0]
            depth_m = np.ascontiguousarray(np.flipud(depth_real), dtype=np.float64)

            K = get_camera_intrinsic_matrix(sim, camera_name, height, width).astype(np.float64)
            if camera_name in frozen_cams:
                T_wc, cam_pos, cam_mat = frozen_cams[camera_name]
                T_wc = T_wc.copy()
                cam_pos = cam_pos.copy()
                cam_mat = cam_mat.copy()
            else:
                T_wc = get_camera_extrinsic_matrix(sim, camera_name).astype(np.float64)
                cam_pos = d.cam_xpos[cid].copy().astype(np.float64)
                cam_mat = d.cam_xmat[cid].reshape(3, 3).copy().astype(np.float64)

            valid_mask = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 3.5)
            depth_safe = np.where(valid_mask, depth_m, 0.0)
            uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
            x_c = (uu - K[0, 2]) / K[0, 0] * depth_safe
            y_c = (vv - K[1, 2]) / K[1, 1] * depth_safe
            pts_c = np.stack([x_c, y_c, depth_safe], axis=-1)
            pts_w = np.where(valid_mask[:, :, None], pts_c @ T_wc[:3, :3].T + T_wc[:3, 3][None, None, :], 0.0)

            return SanitizedRGBDFrame(
                rgb=rgb,
                depth=depth_m,
                points_world=pts_w,
                valid_mask=valid_mask,
                cam_pos=cam_pos,
                cam_mat=cam_mat,
                fovy_deg=float(m.cam_fovy[cid]),
                camera_name=str(camera_name),
                timestamp_s=float(d.time),
            )

        def _step_torque(tau_arm: np.ndarray, gripper_half_m: float) -> None:
            tau_cmd = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
            gh = float(np.clip(gripper_half_m, 0.0, 0.04))
            d.ctrl[arm_act_arr] = tau_cmd
            d.ctrl[grip_act_ids[0]] = gh
            d.ctrl[grip_act_ids[1]] = -gh
            mujoco.mj_step(m, d)
            if self._post_step_hook is not None:
                self._post_step_hook()

        self._fn_compute_arm_dyn = _compute_arm_dyn
        self._fn_compute_arm_kin = _compute_arm_kinematics
        self._fn_get_proprio = _get_proprio
        self._fn_capture_rgbd = _capture_rgbd
        self._fn_step_torque = _step_torque

    def __getattr__(self, name: str):
        if name in _FORBIDDEN_LIBERO_ATTRS or "xpos" in name or "geom_id" in name:
            raise PermissionError(
                f"LiberoSensorBoundary structurally blocks simulator ground-truth access: {name!r}"
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def set_post_step_hook(self, hook: Callable[[], None] | None) -> None:
        """Attach an external passive observer hook (e.g., MP4 video recorder or PhysOOD disturbance)."""
        self._post_step_hook = hook

    @property
    def step_count(self) -> int:
        return self._step_count

    def get_proprioception(self) -> ProprioceptiveState:
        return self._fn_get_proprio()

    def compute_nominal_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        return self._fn_compute_arm_dyn(q, qdot)

    def compute_arm_kinematics(self, q: np.ndarray):
        return self._fn_compute_arm_kin(q)

    def capture_rgbd(
        self,
        camera_name: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> SanitizedRGBDFrame:
        cam = camera_name or self.default_camera_name
        return self._fn_capture_rgbd(str(cam), int(width), int(height))

    def step_torque(self, tau_arm: np.ndarray, gripper_half_m: float) -> None:
        self._step_count += 1
        self._fn_step_torque(tau_arm, float(gripper_half_m))


class LiberoDualViewMP4Recorder:
    """External observer H.264 MP4 recorder for official LIBERO rollouts (agentview | eye-in-hand)."""

    def __init__(
        self,
        libero_env: Any,
        output_path: str | Path,
        *,
        task_prompt: str,
        left_cam: str = "agentview",
        right_cam: str = "robot0_eye_in_hand",
        panel_width: int = 320,
        panel_height: int = 240,
        hud_height: int = 48,
        step_stride: int = 40,
        fps: int = 20,
    ) -> None:
        self._rs_env = getattr(libero_env, "env", libero_env)
        self.output_path = Path(output_path)
        self.task_prompt = str(task_prompt)
        self.left_cam = str(left_cam)
        self.right_cam = str(right_cam)
        self.panel_w = int(panel_width)
        self.panel_h = int(panel_height)
        self.hud_h = int(hud_height)
        self.frame_w = 2 * self.panel_w
        self.frame_h = self.hud_h + self.panel_h
        self.step_stride = max(1, int(step_stride))
        self.fps = max(1, int(fps))

        self._proc: subprocess.Popen[bytes] | None = None
        self._step_counter = 0
        self.frames_written = 0
        self.turn_index = 0
        self.primitive = "INIT"
        self.status = "STARTING"

    def update_status(self, turn: int, primitive: str, status: str, detail: str = "") -> None:
        self.turn_index = int(turn)
        self.primitive = str(primitive)
        self.status = str(status)
        if self._proc is not None:
            self._write_frame(repeat=4 if status in ("DONE", "FAIL") or status.startswith("EVENT_") else 1)

    def _compose_frame(self) -> np.ndarray:
        sim = self._rs_env.sim
        left = np.flipud(sim.render(width=self.panel_w, height=self.panel_h, camera_name=self.left_cam))
        right = np.flipud(sim.render(width=self.panel_w, height=self.panel_h, camera_name=self.right_cam))

        canvas = np.zeros((self.frame_h, self.frame_w, 3), dtype=np.uint8)
        canvas[: self.hud_h, :, :] = (18, 22, 30)
        canvas[self.hud_h :, : self.panel_w] = left
        canvas[self.hud_h :, self.panel_w :] = right
        canvas[self.hud_h :, self.panel_w - 1 : self.panel_w + 1] = (45, 52, 66)

        task_str = self.task_prompt if len(self.task_prompt) <= 64 else (self.task_prompt[:61] + "...")
        _draw_text_5x7(canvas, f"LIBERO: {task_str}", 8, 10, (238, 242, 248), scale=1)

        sim_t = float(sim.data.time)
        st_up = self.status.upper()
        if st_up in ("SUCCESS", "DONE"):
            st_col = (78, 224, 128)
        elif st_up.startswith("EVENT_") or st_up == "FAIL":
            st_col = (248, 98, 92)
        else:
            st_col = (250, 204, 72)

        left_meta = f"T{self.turn_index} | {self.primitive} | "
        _draw_text_5x7(canvas, left_meta, 27, 10, (176, 190, 210), scale=1)
        x_st = 10 + len(left_meta) * 6
        _draw_text_5x7(canvas, st_up, 27, x_st, st_col, scale=1)
        _draw_text_5x7(canvas, f" | TIME {sim_t:4.1f}S", 27, x_st + len(st_up) * 6, (176, 190, 210), scale=1)

        tag_y = self.frame_h - 15
        canvas[tag_y - 3 : self.frame_h - 3, 8:96] = (18, 22, 30)
        _draw_text_5x7(canvas, "AGENTVIEW", tag_y, 14, (220, 230, 242), scale=1)
        canvas[tag_y - 3 : self.frame_h - 3, self.panel_w + 8 : self.panel_w + 114] = (18, 22, 30)
        _draw_text_5x7(canvas, "WRIST CAMERA", tag_y, self.panel_w + 14, (220, 230, 242), scale=1)
        return canvas

    def _write_frame(self, repeat: int = 1) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        raw = np.ascontiguousarray(self._compose_frame(), dtype=np.uint8).tobytes()
        for _ in range(max(1, int(repeat))):
            self._proc.stdin.write(raw)
            self.frames_written += 1

    def on_physics_step(self) -> None:
        self._step_counter += 1
        if self._step_counter % self.step_stride == 0:
            self._write_frame(repeat=1)

    def start(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH; cannot record LIBERO MP4.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.frame_w}x{self.frame_h}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._step_counter = 0
        self.frames_written = 0
        self._write_frame(repeat=8)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._write_frame(repeat=16)
            except Exception:
                pass
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            self._proc.wait(timeout=30)
            self._proc = None
