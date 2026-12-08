"""Strict Real-Robot Sensor Boundary — Structurally Blocks Simulator Ground-Truth Cheating.

On physical hardware (Franka Panda + RealSense D435i), the perception, control, and VLM
reasoning stack ONLY ever receives:
  1. Raw calibrated RGB-D frames (``rgb``, ``depth``, metric ``points_world``, camera pose)
     — with ``geom_ids`` and simulator segmentation masks COMPLETELY STRIPPED.
  2. Robot-only proprioception (joint encoders ``q``, ``qdot``, gripper jaw opening,
     nominal URDF forward kinematics ``ee_pos`` / ``ee_rot`` / ``Jp`` / ``Jr`` / ``M`` / ``h``,
     and the robot's OWN link bounding spheres from ``q`` for geometric self-filtering).
  3. Torque + gripper commands (``step_torque``) returning NO simulator contact booleans.

Any attempt to access simulator ground-truth fields (``body_pos``, ``body_xpos``,
``geom_ids``, ``drawer_open_m``, ``drawer_handle_pos``, ``bowl_pos``, ``env``, ``data``,
``model``) raises ``PermissionError`` immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import mujoco
import numpy as np

from paper_eval.sim2real_hardening import filter_realsense_depth
from vmfl_v2.kitchen_env import SE3KitchenEnv

_FORBIDDEN_SIM_ATTRS = frozenset(
    {
        "env",
        "_env",
        "data",
        "model",
        "dyn_data",
        "body_pos",
        "body_xpos",
        "body_tilt_deg",
        "geom_ids",
        "drawer_open_m",
        "drawer_handle_pos",
        "drawer_interior_pos",
        "bowl_pos",
        "count_liquid_states",
        "move_bowl_human_disturbance",
        "red_cube_body_id",
        "pitcher_body_id",
        "purple_can_body_id",
        "green_gem_body_id",
        "divider_geom_id",
    }
)

# Robot-only URDF link names & conservative collision radii (m) for self-filtering
# RGB-D point clouds strictly from proprioceptive joint angles q (zero geom_ids!).
_PANDA_SELF_FILTER_BODIES: tuple[tuple[str, float], ...] = (
    ("link0", 0.095),
    ("link1", 0.085),
    ("link2", 0.085),
    ("link3", 0.085),
    ("link4", 0.085),
    ("link5", 0.075),
    ("link6", 0.075),
    ("link7", 0.068),
    ("hand", 0.075),
    ("left_finger", 0.036),
    ("right_finger", 0.036),
)


@dataclass(frozen=True)
class SanitizedRGBDFrame:
    """Real-camera-equivalent RGB-D observation (ZERO ``geom_ids``, ZERO simulator metadata)."""

    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float64 meters along camera ray
    points_world: np.ndarray   # (H, W, 3) float64 metric world XYZ
    valid_mask: np.ndarray     # (H, W) bool
    cam_pos: np.ndarray        # (3,) camera optical center in robot base frame
    cam_mat: np.ndarray        # (3, 3) camera-to-world rotation matrix (MuJoCo OpenGL axes)
    fovy_deg: float
    camera_name: str
    timestamp_s: float
    u_crop: tuple[float, float] = (0.0, 1.0)
    v_crop: tuple[float, float] = (0.0, 1.0)


def project_world_points_to_image(
    rgbd: SanitizedRGBDFrame,
    pts_world: np.ndarray,
    *,
    min_depth_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project metric 3D world points into cropped normalized image coordinates ``(v_norm, u_norm, in_front)``.

    Exact inverse of ``capture_rgbd``'s cropped pinhole ray generation, so projected pixel coordinates
    match ``rgbd.points_world`` to sub-pixel accuracy on both full-frame and cropped overhead cameras.
    """
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    n = pts.shape[0]
    if n == 0 or float(rgbd.fovy_deg) <= 1.0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)
    h_img, w_img = rgbd.depth.shape[:2]
    if h_img <= 1 or w_img <= 1:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)

    p_cam = (pts - rgbd.cam_pos[None, :]) @ rgbd.cam_mat
    z_cam = -p_cam[:, 2]
    in_front = z_cam > float(min_depth_m)
    safe_z = np.where(in_front, z_cam, 1.0)

    half_h = math.tan(0.5 * math.radians(float(rgbd.fovy_deg)))
    half_w = half_h * (float(w_img) / float(h_img))
    u_full = 0.5 + (p_cam[:, 0] / safe_z) / (2.0 * max(half_w, 1e-6))
    v_full = 0.5 - (p_cam[:, 1] / safe_z) / (2.0 * max(half_h, 1e-6))

    u0, u1 = float(rgbd.u_crop[0]), float(rgbd.u_crop[1])
    v0, v1 = float(rgbd.v_crop[0]), float(rgbd.v_crop[1])
    u_norm = (u_full - u0) / max(u1 - u0, 1e-6)
    v_norm = (v_full - v0) / max(v1 - v0, 1e-6)
    return v_norm, u_norm, in_front


@dataclass(frozen=True)
class ProprioceptiveState:
    """Robot-only joint encoders & nominal URDF kinematics/dynamics (ZERO external scene poses)."""

    q: np.ndarray                                       # (7,) rad
    qdot: np.ndarray                                    # (7,) rad/s
    finger_width_m: float                               # total jaw separation (m)
    timestamp_s: float                                  # s
    ee_pos: np.ndarray                                  # (3,) m
    ee_rot: np.ndarray                                  # (3, 3)
    Jp: np.ndarray                                      # (3, 7)
    Jr: np.ndarray                                      # (3, 7)
    M: np.ndarray                                       # (7, 7) nominal inertia
    h_bias: np.ndarray                                  # (7,) nominal Coriolis + gravity
    arm_link_spheres: tuple[tuple[np.ndarray, float], ...]  # robot-only URDF link spheres
    arm_link_jacobians: tuple[tuple[np.ndarray, float, np.ndarray], ...] = ()  # (pos, rad, Jp_3x7) for elbow/forearm links


class RobotSensorBoundary:
    """Common hardware-equivalent interface for all robot sensor boundaries (Sim, LIBERO, Real)."""

    q_min: np.ndarray
    q_max: np.ndarray
    q_home: np.ndarray
    q_clear: np.ndarray
    torque_limit: np.ndarray
    dt: float
    nominal_table_z: float = 0.0
    workspace_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (0.24, 0.74),
        (-0.34, 0.34),
        (0.03, 0.42),
    )
    default_camera_name: str = "overhead_cam"
    default_aux_camera_name: str | None = "front_cam"

    def get_proprioception(self, *, include_link_kinematics: bool = True) -> ProprioceptiveState:
        raise NotImplementedError

    def compute_nominal_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        raise NotImplementedError

    def compute_arm_kinematics(self, q: np.ndarray):
        """Pure robot-URDF FK returning ``(ee_pos, ee_rot, Jp, Jr, link_spheres)``."""
        ee_pos, ee_rot, Jp, Jr, _, _ = self.compute_nominal_arm_dynamics(q, np.zeros_like(q))
        return ee_pos, ee_rot, Jp, Jr, ()

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 320,
        height: int = 240,
    ) -> SanitizedRGBDFrame:
        raise NotImplementedError

    def step_torque(self, tau_arm: np.ndarray, gripper_half_m: float) -> None:
        raise NotImplementedError


class RealRobotSensorBoundary(RobotSensorBoundary):
    """Strict hardware-equivalent sensor boundary around ``SE3KitchenEnv``.

    Perception, universal primitives, and VLM agents MUST take ONLY an instance of
    ``RobotSensorBoundary`` — never the underlying simulator environment.
    """

    def __init__(
        self,
        env: SE3KitchenEnv,
        *,
        overhead_u_crop: tuple[float, float] = (0.20, 0.80),
        overhead_v_crop: tuple[float, float] = (0.18, 0.82),
        denoise_depth: bool = False,
    ) -> None:
        # Store underlying sim in a private closure-backed dictionary so attribute
        # reflection cannot accidentally leak simulator state.
        self._overhead_u_crop = (float(overhead_u_crop[0]), float(overhead_u_crop[1]))
        self._overhead_v_crop = (float(overhead_v_crop[0]), float(overhead_v_crop[1]))
        self._denoise_depth = bool(denoise_depth)
        if hasattr(env, "check_divider_contacts"):
            env.check_divider_contacts = False

        # Robot datasheet constants (identical to physical Franka Emika Panda specs)
        self.q_min: np.ndarray = env.q_min.copy()
        self.q_max: np.ndarray = env.q_max.copy()
        self.q_home: np.ndarray = env.HOME_Q.copy()
        self.q_clear: np.ndarray = np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64)
        self.torque_limit: np.ndarray = env.torque_limit.copy()
        self.dt: float = float(env.dt)
        self.nominal_table_z: float = 0.0
        self.workspace_bounds = ((0.24, 0.74), (-0.34, 0.34), (0.03, 0.42))
        self.default_camera_name = "overhead_cam"
        self.default_aux_camera_name = "front_cam"

        # Pre-resolve ONLY robot-own body IDs for URDF self-filter FK & elbow/forearm link Jacobians
        robot_body_specs: list[tuple[int, float]] = []
        avoid_body_specs: list[tuple[int, float]] = []
        _avoid_link_names = frozenset({"link3", "link4", "link5", "link6"})
        for bname, rad in _PANDA_SELF_FILTER_BODIES:
            bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                robot_body_specs.append((int(bid), float(rad)))
                if bname in _avoid_link_names:
                    avoid_body_specs.append((int(bid), float(rad)))
        link_jacp_buf = np.zeros((3, env.model.nv), dtype=np.float64)
        arm_dof_adr = env.arm_dof_adr.copy()

        # Private closures — the ONLY interface touching `env`
        def _reset(q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
            env.reset(q_init=q_init, settle_steps=settle_steps)

        def _compute_arm_dyn(q: np.ndarray, qdot: np.ndarray):
            return env.compute_arm_dynamics(q, qdot)

        def _compute_arm_kinematics(q: np.ndarray):
            env.dyn_data.qpos[:] = env.data.qpos
            env.dyn_data.qvel[:] = 0.0
            env.dyn_data.qpos[env.arm_qpos_adr] = q
            mujoco.mj_kinematics(env.model, env.dyn_data)
            mujoco.mj_comPos(env.model, env.dyn_data)
            mujoco.mj_jacSite(env.model, env.dyn_data, env._jacp_buf, env._jacr_buf, env.ee_site_id)
            idx = env.arm_dof_adr
            spheres = tuple((env.dyn_data.xpos[bid].copy(), rad) for bid, rad in robot_body_specs)
            return (
                env.dyn_data.site_xpos[env.ee_site_id].copy(),
                env.dyn_data.site_xmat[env.ee_site_id].reshape(3, 3).copy(),
                env._jacp_buf[:, idx].copy(),
                env._jacr_buf[:, idx].copy(),
                spheres,
            )

        def _get_proprio(include_link_kinematics: bool = True) -> ProprioceptiveState:
            q = env.q
            qdot = env.qdot
            ee_pos, ee_rot, Jp, Jr, M, h_bias = env.compute_arm_dynamics(q, qdot)
            if include_link_kinematics:
                # Compute robot's own link spheres & elbow/forearm Jacobians strictly from dyn_data (pure robot FK)
                spheres = tuple(
                    (env.dyn_data.xpos[bid].copy(), rad) for bid, rad in robot_body_specs
                )
                link_jacs: list[tuple[np.ndarray, float, np.ndarray]] = []
                for bid, rad in avoid_body_specs:
                    mujoco.mj_jacBody(env.model, env.dyn_data, link_jacp_buf, None, bid)
                    link_jacs.append((env.dyn_data.xpos[bid].copy(), rad, link_jacp_buf[:, arm_dof_adr].copy()))
                jacs_tuple: tuple[tuple[np.ndarray, float, np.ndarray], ...] = tuple(link_jacs)
            else:
                spheres = ()
                jacs_tuple = ()
            return ProprioceptiveState(
                q=q,
                qdot=qdot,
                finger_width_m=float(env.finger_width_m),
                timestamp_s=float(env.data.time),
                ee_pos=ee_pos,
                ee_rot=ee_rot,
                Jp=Jp,
                Jr=Jr,
                M=M,
                h_bias=h_bias,
                arm_link_spheres=spheres,
                arm_link_jacobians=jacs_tuple,
            )

        def _capture_rgbd(camera_name: str, width: int, height: int) -> SanitizedRGBDFrame:
            if camera_name == "overhead_cam":
                u_cr = self._overhead_u_crop
                v_cr = self._overhead_v_crop
                raw = env.capture_rgbd(
                    "overhead_cam",
                    width=width,
                    height=height,
                    u_crop=u_cr,
                    v_crop=v_cr,
                )
            else:
                u_cr = (0.0, 1.0)
                v_cr = (0.0, 1.0)
                raw = env.capture_rgbd(camera_name, width=width, height=height)
            if self._denoise_depth:
                raw = filter_realsense_depth(raw, camera_name=camera_name)
            # Strip geom_ids completely — never exposed beyond this boundary!
            return SanitizedRGBDFrame(
                rgb=raw.rgb.copy(),
                depth=raw.depth.copy(),
                points_world=raw.points_world.copy(),
                valid_mask=raw.valid_mask.copy(),
                cam_pos=raw.cam_pos.copy(),
                cam_mat=raw.cam_mat.copy(),
                fovy_deg=float(raw.fovy_deg),
                camera_name=str(raw.camera_name),
                timestamp_s=float(env.data.time),
                u_crop=u_cr,
                v_crop=v_cr,
            )

        def _step_torque(tau_arm: np.ndarray, gripper_half_m: float) -> None:
            # Discard simulator contact booleans; real robot senses contact purely via MIHC!
            env.step(tau_arm, gripper_half_m)

        self._fn_reset: Callable = _reset
        self._fn_compute_arm_dyn: Callable = _compute_arm_dyn
        self._fn_compute_arm_kin: Callable = _compute_arm_kinematics
        self._fn_get_proprio: Callable[..., ProprioceptiveState] = _get_proprio
        self._fn_capture_rgbd: Callable[[str, int, int], SanitizedRGBDFrame] = _capture_rgbd
        self._fn_step_torque: Callable[[np.ndarray, float], None] = _step_torque
        self._step_count: int = 0

    def __getattr__(self, name: str):
        if name in _FORBIDDEN_SIM_ATTRS or "xpos" in name or "geom_id" in name:
            raise PermissionError(
                f"RealRobotSensorBoundary structurally blocks simulator ground-truth access: {name!r}"
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def step_count(self) -> int:
        return self._step_count

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        self._step_count = 0
        self._fn_reset(q_init=q_init, settle_steps=settle_steps)

    def get_proprioception(self, *, include_link_kinematics: bool = True) -> ProprioceptiveState:
        """Return robot-only joint encoders, FK, and nominal dynamics."""
        return self._fn_get_proprio(include_link_kinematics)

    def compute_nominal_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        """Pure robot-URDF dynamics callback for the sensorless MIHC observer."""
        return self._fn_compute_arm_dyn(q, qdot)

    def compute_arm_kinematics(self, q: np.ndarray):
        """Fast robot-URDF FK + EE Jacobian + all link spheres (zero scene state!)."""
        return self._fn_compute_arm_kin(q)

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 320,
        height: int = 240,
    ) -> SanitizedRGBDFrame:
        """Capture calibrated raw RGB-D with simulator ``geom_ids`` completely stripped."""
        return self._fn_capture_rgbd(camera_name, int(width), int(height))

    def step_torque(self, tau_arm: np.ndarray, gripper_half_m: float) -> None:
        """Send 7-DoF motor torques + parallel-jaw target; returns no simulator cheat flags."""
        self._step_count += 1
        self._fn_step_torque(tau_arm, float(gripper_half_m))


def describe_image_world_axes(rgbd: SanitizedRGBDFrame) -> dict[str, str]:
    """Derive human/VLM-readable image directions for world (+X, +Y, +Z) purely from ``cam_mat``.

    MuJoCo camera axes: col 0 = +right (+u), col 1 = +up (-v), col 2 = backward (+out of screen).
    Therefore image-right = ``cam_mat[:, 0]`` and image-down = ``-cam_mat[:, 1]``.
    """
    img_right = rgbd.cam_mat[:, 0]
    img_down = -rgbd.cam_mat[:, 1]

    def _dir_label(world_vec: np.ndarray) -> str:
        r = float(np.dot(world_vec, img_right))
        d = float(np.dot(world_vec, img_down))
        parts: list[str] = []
        if abs(d) >= 0.35:
            parts.append("DOWN (+ymin->ymax)" if d > 0 else "UP (ymax->ymin)")
        if abs(r) >= 0.35:
            parts.append("RIGHT (+xmin->xmax)" if r > 0 else "LEFT (xmax->xmin)")
        return " & ".join(parts) if parts else "OUT-OF-PLANE"

    return {
        "+X": _dir_label(np.array([1.0, 0.0, 0.0])),
        "-X": _dir_label(np.array([-1.0, 0.0, 0.0])),
        "+Y": _dir_label(np.array([0.0, 1.0, 0.0])),
        "-Y": _dir_label(np.array([0.0, -1.0, 0.0])),
        "+Z": "UP (out of table)",
        "-Z": "DOWN (toward table)",
    }
