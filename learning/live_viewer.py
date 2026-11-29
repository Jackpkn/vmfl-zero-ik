"""Operator Console & ROS 2 Web Bridge (http://localhost:8000) — Franka Emika Panda 7-DOF.

Serves `learning/console_ui.html` (reloaded fresh on every page load!) and bridges ROS 2:
  - Streams crisp 640x480 JPEG live video from `/sim/camera`.
  - Streams live 30-float MuJoCo `qpos` on `/api/qpos` so native Mac 60 FPS `mjpython`
    (`learning/mac_3d_mirror.py`) mirrors the Docker simulation with Apple Silicon GPU!
  - Performs general, non-hardcoded 3D depth-cloud clustering (`inspect_3d_target`) to find
    the true geometric center, top surface height, and grasp/stack height of ANY tabletop object.
  - Exposes live 7-DOF joint states + finger velocities, TF2 `ee_tip` & object poses,
    `/sim/reset_scene`, click-to-move, and closed-loop `TaskExecutionEngine` + Gemini 4 Agent.
"""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from geometry_msgs.msg import PointStamped
import numpy as np
from pydantic import BaseModel
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener
import uvicorn

from robot_agent import TaskExecutionEngine
from robot_interfaces.action import MoveArm

UI_HTML_PATH = Path(__file__).with_name("console_ui.html")


def _quat_xyzw_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert ROS 2 quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


class ViewerBridgeNode(Node):
    """ROS 2 node bridged into FastAPI: subscribes to sensors and drives Franka safely."""

    def __init__(self) -> None:
        super().__init__("live_viewer")
        self.lock = threading.Lock()
        self.latest_frame: bytes = b""
        self.latest_fmt: str = "jpeg"
        self.latest_rgb_small: np.ndarray | None = None
        self.latest_depth_m: np.ndarray | None = None
        self.camera_k: tuple[float, float, float, float] | None = None
        self.camera_frame: str = "overview_camera"
        self.frames_received: int = 0
        self._frame_times: list[float] = []
        self.joints: dict[str, float] = {}
        self.joint_vels: dict[str, float] = {}
        self.latest_qpos: list[float] = []
        self.detected_cube: dict[str, float] | None = None
        self.status_text: str = "Ready — enter any task prompt or click the workbench."
        self.active_goal = None

        self.cb_group = ReentrantCallbackGroup()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.cam_sub = self.create_subscription(
            CompressedImage, "/sim/camera", self.on_camera, sensor_qos, callback_group=self.cb_group
        )
        self.rgb_sub = self.create_subscription(
            Image, "/sim/rgb", self.on_rgb, sensor_qos, callback_group=self.cb_group
        )
        self.depth_sub = self.create_subscription(
            Image, "/sim/depth", self.on_depth, sensor_qos, callback_group=self.cb_group
        )
        self.info_sub = self.create_subscription(
            CameraInfo, "/sim/camera_info", self.on_camera_info, latched_qos, callback_group=self.cb_group
        )
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.on_joints, sensor_qos, callback_group=self.cb_group
        )
        self.qpos_sub = self.create_subscription(
            Float64MultiArray, "/sim/qpos", self.on_qpos, sensor_qos, callback_group=self.cb_group
        )
        self.cube_sub = self.create_subscription(
            PointStamped, "/detected_cube", self.on_detected_cube, 10, callback_group=self.cb_group
        )
        self.arm_client = ActionClient(self, MoveArm, "/arm/move", callback_group=self.cb_group)
        self.gripper_client = self.create_client(
            SetBool, "/gripper/set_closed", callback_group=self.cb_group
        )
        self.rand_cube_client = self.create_client(
            Trigger, "/sim/randomize_cube", callback_group=self.cb_group
        )
        self.reset_scene_client = self.create_client(
            Trigger, "/sim/reset_scene", callback_group=self.cb_group
        )
        self.task_engine = TaskExecutionEngine(
            move_arm_sync=self.move_arm_sync,
            set_gripper_sync=self.set_gripper_sync,
            inspect_3d_target=self.inspect_3d_target,
            get_camera_snapshot=self.get_camera_snapshot,
            get_fresh_camera_snapshot=self.get_fresh_camera_snapshot,
            get_gripper_state=self.get_gripper_state,
            get_ee_pos=self.get_ee_pos,
        )

    def get_gripper_state(self) -> tuple[float, float, float, float]:
        """Return (finger1_pos_m, finger2_pos_m, finger1_vel_mps, finger2_vel_mps)."""
        with self.lock:
            return (
                float(self.joints.get("finger_joint1", 0.04)),
                float(self.joints.get("finger_joint2", 0.04)),
                float(self.joint_vels.get("finger_joint1", 0.0)),
                float(self.joint_vels.get("finger_joint2", 0.0)),
            )

    def get_ee_pos(self) -> dict[str, float] | None:
        try:
            t = self.tf_buffer.lookup_transform("world", "ee_tip", Time())
            p = t.transform.translation
            return {"x": round(float(p.x), 3), "y": round(float(p.y), 3), "z": round(float(p.z), 3)}
        except TransformException:
            return None

    def get_scene_objects(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for key, frame in (
            ("red_cube", "target_cube"),
            ("yellow_block", "yellow_block"),
            ("purple_cup", "purple_cup"),
        ):
            try:
                t = self.tf_buffer.lookup_transform("world", frame, Time())
                p = t.transform.translation
                out[key] = {"x": round(float(p.x), 3), "y": round(float(p.y), 3), "z": round(float(p.z), 3)}
            except TransformException:
                pass
        return out

    def on_camera(self, msg: CompressedImage) -> None:
        now = time.monotonic()
        with self.lock:
            self.latest_frame = bytes(msg.data)
            self.latest_fmt = msg.format or "jpeg"
            self.frames_received += 1
            self._frame_times.append(now)
            if len(self._frame_times) > 12:
                self._frame_times.pop(0)

    def get_fps(self) -> float:
        with self.lock:
            ts = list(self._frame_times)
        if len(ts) < 2:
            return 0.0
        dt = ts[-1] - ts[0]
        return round((len(ts) - 1) / dt, 1) if dt > 0.05 else 0.0

    def on_rgb(self, msg: Image) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        with self.lock:
            self.latest_rgb_small = arr

    def on_depth(self, msg: Image) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000.0
        with self.lock:
            self.latest_depth_m = arr
            self.camera_frame = msg.header.frame_id or "overview_camera"

    def on_camera_info(self, msg: CameraInfo) -> None:
        with self.lock:
            self.camera_k = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

    def get_camera_snapshot(self) -> tuple[bytes, np.ndarray | None, str]:
        with self.lock:
            rgb_copy = self.latest_rgb_small.copy() if self.latest_rgb_small is not None else None
            return self.latest_frame, rgb_copy, self.latest_fmt

    def get_fresh_camera_snapshot(self, max_wait_s: float = 0.9) -> tuple[bytes, np.ndarray | None, str]:
        """Wait for a strictly NEW camera frame rendered AFTER the robot finishes moving."""
        with self.lock:
            seq0 = self.frames_received
        deadline = time.monotonic() + max_wait_s
        while time.monotonic() < deadline:
            with self.lock:
                if self.frames_received > seq0 and self.latest_frame:
                    rgb_copy = self.latest_rgb_small.copy() if self.latest_rgb_small is not None else None
                    return self.latest_frame, rgb_copy, self.latest_fmt
            time.sleep(0.04)
        return self.get_camera_snapshot()

    def _project_patch_world(
        self, y_norm: int, x_norm: int, radius_px: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Project a local depth patch around [y_norm, x_norm] into world 3D points.

        Returns (world_pts_Nx3, pixel_dist_N, cam_pos_3) for all valid depth pixels in the patch.
        """
        with self.lock:
            depth = self.latest_depth_m.copy() if self.latest_depth_m is not None else None
            cam_k = self.camera_k
            cam_frame = self.camera_frame
        if depth is None or cam_k is None:
            return None

        try:
            tf = self.tf_buffer.lookup_transform("world", cam_frame, Time(), timeout=Duration(seconds=0.2))
        except TransformException:
            return None

        h, w = depth.shape
        v0 = int(np.clip(round(y_norm / 1000.0 * (h - 1)), 0, h - 1))
        u0 = int(np.clip(round(x_norm / 1000.0 * (w - 1)), 0, w - 1))
        v_lo, v_hi = max(0, v0 - radius_px), min(h, v0 + radius_px + 1)
        u_lo, u_hi = max(0, u0 - radius_px), min(w, u0 + radius_px + 1)

        patch = depth[v_lo:v_hi, u_lo:u_hi]
        vs, us = np.mgrid[v_lo:v_hi, u_lo:u_hi]
        valid = (patch > 0.05) & (patch < 5.0)
        if not np.any(valid):
            return None

        d = patch[valid].astype(np.float64)
        u = us[valid].astype(np.float64)
        v = vs[valid].astype(np.float64)
        pix_dist = np.hypot(u - u0, v - v0)

        fx, fy, cx, cy = cam_k
        pts_cam = np.stack([(u - cx) / fx * d, -(v - cy) / fy * d, -d], axis=-1)

        q = tf.transform.rotation
        tr = tf.transform.translation
        R = _quat_xyzw_to_rot(float(q.x), float(q.y), float(q.z), float(q.w))
        t_vec = np.array([float(tr.x), float(tr.y), float(tr.z)], dtype=np.float64)
        pts_world = pts_cam @ R.T + t_vec
        return pts_world, pix_dist, t_vec

    def inspect_3d_target(self, y_norm: int, x_norm: int, mode: str = "pick") -> dict | None:
        """General 3D depth-cloud perception for ANY object or placement surface (zero hardcoding!).

        - mode='pick': clusters foreground tabletop object points (z in 1.4..16 cm) near [y, x],
          uses the visible top face to compute the true geometric 3D center (cx, cy), top height
          `z_top`, and general mid-body `grasp_z`. Works on any object shape, color, or height!
        - mode='place': detects whether [y, x] points to a flat surface (table/pad) OR an object
          to stack onto, automatically centering on the support object and returning `z_surface`!
        - mode='hover': projects [y, x] cleanly to 3D world coordinates.
        """
        radii = (5, 9) if mode == "pick" else (5,) if mode == "place" else (2,)
        pts_world = None
        pix_dist = None
        cam_pos = None

        for rad in radii:
            res = self._project_patch_world(y_norm, x_norm, radius_px=rad)
            if res is None:
                continue
            pw, pd, cp = res
            pts_world, pix_dist, cam_pos = pw, pd, cp
            # Foreground object filter: above table (>= 1.4 cm) and below robot wrist (<= 16 cm)
            obj_mask = (pw[:, 2] >= 0.014) & (pw[:, 2] <= 0.16)
            if mode in ("pick", "place") and int(np.sum(obj_mask)) >= 4:
                obj_pts = pw[obj_mask]
                obj_pd = pd[obj_mask]

                # If multiple objects sit inside the search window, lock onto the cluster
                # closest to the clicked pixel!
                seed_idx = int(np.argmin(obj_pd))
                seed_xy = obj_pts[seed_idx, :2]
                cluster_mask = np.linalg.norm(obj_pts[:, :2] - seed_xy, axis=1) <= 0.065
                cluster = obj_pts[cluster_mask]
                if len(cluster) >= 3:
                    obj_pts = cluster

                z_top = float(np.percentile(obj_pts[:, 2], 92))
                top_pts = obj_pts[obj_pts[:, 2] >= z_top - 0.014]
                if len(top_pts) >= 3:
                    # Top face of any tabletop cube/cylinder/box is symmetric -> mean XY is true center!
                    cx = float(np.median(top_pts[:, 0]))
                    cy = float(np.median(top_pts[:, 1]))
                else:
                    # Narrow/thin object fallback: shift slightly away from camera along XY ray
                    cx = float(np.median(obj_pts[:, 0]))
                    cy = float(np.median(obj_pts[:, 1]))
                    ray_xy = np.array([cx - cp[0], cy - cp[1]], dtype=np.float64)
                    norm = float(np.linalg.norm(ray_xy))
                    if norm > 1e-4:
                        cx += float(ray_xy[0] / norm * 0.014)
                        cy += float(ray_xy[1] / norm * 0.014)

                # General grasp height proportional to measured object height (safe above 2.8cm floor)
                grasp_z = max(0.028, min(z_top - 0.014, z_top * 0.58))
                return {
                    "x": round(cx, 4),
                    "y": round(cy, 4),
                    "z": round(z_top, 4),
                    "z_top": round(z_top, 4),
                    "z_surface": round(z_top, 4),
                    "grasp_z": round(grasp_z, 4),
                    "snapped_object": True,
                    "is_stack": mode == "place",
                    "n_points": int(len(top_pts)),
                }

        if pts_world is None:
            return None

        # No elevated object near click -> flat table / pad point at exact clicked pixel
        center_mask = pix_dist <= 1.8
        sel = pts_world[center_mask] if np.any(center_mask) else pts_world
        tx = float(np.median(sel[:, 0]))
        ty = float(np.median(sel[:, 1]))
        tz = max(0.0, float(np.median(sel[:, 2])))
        return {
            "x": round(tx, 4),
            "y": round(ty, 4),
            "z": round(tz, 4),
            "z_top": round(tz, 4),
            "z_surface": round(tz, 4),
            "grasp_z": max(0.028, round(tz + 0.015, 4)),
            "snapped_object": False,
            "is_stack": False,
            "n_points": int(len(sel)),
        }

    def move_arm_sync(
        self, x: float, y: float, z: float, timeout_s: float, cancel_event: threading.Event
    ) -> tuple[bool, str]:
        if not self.arm_client.wait_for_server(timeout_sec=1.5):
            return False, "/arm/move server not running"

        goal = MoveArm.Goal(target_x=float(x), target_y=float(y), target_z=float(z))
        goal_done = threading.Event()
        holder: dict = {"handle": None, "result": None}

        self.arm_client.send_goal_async(goal).add_done_callback(
            lambda f: (holder.__setitem__("handle", f.result()), goal_done.set())
        )
        if not goal_done.wait(timeout=2.0):
            return False, "Timed out waiting for goal acceptance"
        handle = holder["handle"]
        if handle is None or not handle.accepted:
            return False, f"Goal ({x:.2f}, {y:.2f}, {z:.2f}) rejected by IK controller"

        with self.lock:
            self.active_goal = handle

        res_done = threading.Event()
        handle.get_result_async().add_done_callback(
            lambda rf: (holder.__setitem__("result", rf.result()), res_done.set())
        )
        deadline = time.monotonic() + timeout_s
        while not res_done.is_set():
            if cancel_event.is_set():
                handle.cancel_goal_async()
                res_done.wait(timeout=1.0)
                return False, "Canceled mid-motion"
            if time.monotonic() > deadline:
                handle.cancel_goal_async()
                res_done.wait(timeout=1.0)
                return False, f"Motion timed out after {timeout_s:.1f}s"
            res_done.wait(timeout=0.05)

        wrapped = holder["result"]
        if wrapped is None:
            return False, "No result received"
        return bool(wrapped.result.success), str(wrapped.result.message)

    def set_gripper_sync(self, closed: bool) -> tuple[bool, str]:
        if not self.gripper_client.wait_for_service(timeout_sec=1.5):
            return False, "/gripper/set_closed service not running"
        done = threading.Event()
        holder: dict = {"resp": None}
        fut = self.gripper_client.call_async(SetBool.Request(data=closed))
        fut.add_done_callback(lambda f: (holder.__setitem__("resp", f.result()), done.set()))
        if not done.wait(timeout=2.0) or holder["resp"] is None:
            return False, "Gripper service timed out"
        return bool(holder["resp"].success), str(holder["resp"].message)

    def on_joints(self, msg: JointState) -> None:
        with self.lock:
            self.joints = {name: round(float(val), 4) for name, val in zip(msg.name, msg.position)}
            if len(msg.velocity) == len(msg.name):
                self.joint_vels = {name: float(v) for name, v in zip(msg.name, msg.velocity)}

    def on_qpos(self, msg: Float64MultiArray) -> None:
        with self.lock:
            self.latest_qpos = list(msg.data)

    def on_detected_cube(self, msg: PointStamped) -> None:
        with self.lock:
            self.detected_cube = {
                "x": round(float(msg.point.x), 3),
                "y": round(float(msg.point.y), 3),
                "z": round(float(msg.point.z), 3),
            }

    def set_status(self, text: str) -> None:
        with self.lock:
            self.status_text = text

    def send_move(self, x: float, y: float, z: float) -> dict:
        if not self.arm_client.wait_for_server(timeout_sec=1.0):
            return {"ok": False, "message": "/arm/move server not running"}

        goal = MoveArm.Goal(target_x=x, target_y=y, target_z=z)
        self.set_status(f"Moving Franka to ({x:.2f}, {y:.2f}, {z:.2f})...")

        def on_feedback(fb_msg) -> None:
            fb = fb_msg.feedback
            self.set_status(f"Moving... {fb.progress_pct:.0f}% ({fb.distance_remaining_m:.3f}m left)")

        send_fut = self.arm_client.send_goal_async(goal, feedback_callback=on_feedback)

        def on_goal_resp(fut) -> None:
            handle = fut.result()
            if handle is None or not handle.accepted:
                self.set_status("Goal REJECTED (out of reach or sim not ready)")
                return
            with self.lock:
                self.active_goal = handle
            handle.get_result_async().add_done_callback(
                lambda rf: self.set_status(
                    f"Done: {rf.result().result.message} (err={rf.result().result.final_distance_m:.3f}m)"
                )
            )

        send_fut.add_done_callback(on_goal_resp)
        return {"ok": True, "message": f"Sent goal ({x:.2f}, {y:.2f}, {z:.2f})"}

    def cancel_move(self) -> dict:
        task_cancel = self.task_engine.request_cancel()
        with self.lock:
            handle = self.active_goal
        if handle is not None:
            handle.cancel_goal_async()
            self.set_status("E-STOP / Cancel requested!")
            return {"ok": True, "message": "Cancel sent"}
        return task_cancel

    def set_gripper(self, closed: bool) -> dict:
        if not self.gripper_client.wait_for_service(timeout_sec=1.0):
            return {"ok": False, "message": "/gripper/set_closed service not running"}
        fut = self.gripper_client.call_async(SetBool.Request(data=closed))
        fut.add_done_callback(lambda f: self.set_status(f"Hand: {f.result().message}"))
        return {"ok": True, "message": "Closed" if closed else "Opened"}

    def randomize_cube(self) -> dict:
        if not self.rand_cube_client.wait_for_service(timeout_sec=1.0):
            return {"ok": False, "message": "/sim/randomize_cube service not running"}
        fut = self.rand_cube_client.call_async(Trigger.Request())
        fut.add_done_callback(lambda f: self.set_status(f"Table: {f.result().message}"))
        return {"ok": True, "message": "Randomizing cube"}

    def reset_scene(self) -> dict:
        self.task_engine.request_cancel()
        with self.lock:
            handle = self.active_goal
        if handle is not None:
            handle.cancel_goal_async()
        if not self.reset_scene_client.wait_for_service(timeout_sec=1.0):
            return {"ok": False, "message": "/sim/reset_scene service not running"}
        fut = self.reset_scene_client.call_async(Trigger.Request())
        fut.add_done_callback(lambda f: self.set_status(f"Reset: {f.result().message}"))
        self.task_engine.reset_state_display()
        return {"ok": True, "message": "Scene reset requested"}

    def move_to_detected_cube(self) -> dict:
        with self.lock:
            cube = dict(self.detected_cube) if self.detected_cube else None
        if cube is None:
            return {"ok": False, "message": "Camera has not detected the red cube yet"}
        return self.send_move(cube["x"], cube["y"], max(0.15, cube["z"] + 0.12))

    def click_hover(self, y_norm: int, x_norm: int) -> dict:
        info = self.inspect_3d_target(y_norm, x_norm, mode="pick")
        if info is None:
            return {"ok": False, "message": "Depth/TF unavailable at clicked pixel"}
        tx, ty, tz = info["x"], info["y"], info["z_top"]
        with self.task_engine._lock:
            self.task_engine.overlay = {"pick": [y_norm, x_norm], "place": None, "label": "click target"}
        return self.send_move(tx, ty, max(0.16, tz + 0.12))


class MoveBody(BaseModel):
    x: float
    y: float
    z: float


class GripperBody(BaseModel):
    closed: bool


class ClickBody(BaseModel):
    y: int
    x: int


class TaskBody(BaseModel):
    prompt: str
    mode: str = "auto"
    model: str | None = None
    fault: str | None = None


def build_app(bridge: ViewerBridgeNode) -> FastAPI:
    shutdown_event = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        bridge.get_logger().info("Franka Operator Console ready -> open http://localhost:8000 in your browser!")
        yield
        shutdown_event.set()

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state() -> dict:
        fps = bridge.get_fps()
        ee_pos = bridge.get_ee_pos()
        scene_objects = bridge.get_scene_objects()
        with bridge.lock:
            return {
                "frames_received": bridge.frames_received,
                "fps": fps,
                "rmw": os.environ.get("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
                "joints": bridge.joints,
                "ee_pos": ee_pos,
                "scene_objects": scene_objects,
                "detected_cube": bridge.detected_cube,
                "status": bridge.status_text,
                "task": bridge.task_engine.snapshot(),
                "gemini_configured": bool(
                    os.environ.get("GEMINI_API_KEY")
                    or os.environ.get("GOOGLE_API_KEY")
                    or os.environ.get("GOOGLE_CLOUD_PROJECT")
                ),
            }

    @app.get("/api/qpos")
    def api_qpos() -> dict:
        with bridge.lock:
            return {"qpos": bridge.latest_qpos}

    @app.get("/frame")
    def single_frame() -> Response:
        with bridge.lock:
            data = bridge.latest_frame
            fmt = bridge.latest_fmt
        if not data:
            return Response(status_code=503, content=b"No camera frame yet")
        return Response(content=data, media_type=f"image/{fmt}")

    @app.get("/stream")
    async def mjpeg_stream(request: Request) -> StreamingResponse:
        async def generate():
            last_sent = -1
            while rclpy.ok() and not shutdown_event.is_set():
                if await request.is_disconnected():
                    break
                with bridge.lock:
                    frame_id = bridge.frames_received
                    data = bridge.latest_frame
                    fmt = bridge.latest_fmt
                if data and frame_id != last_sent:
                    last_sent = frame_id
                    yield (
                        b"--frame\r\n"
                        + f"Content-Type: image/{fmt}\r\n".encode()
                        + f"Content-Length: {len(data)}\r\n\r\n".encode()
                        + data
                        + b"\r\n"
                    )
                await asyncio.sleep(0.08)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/move")
    def api_move(body: MoveBody) -> dict:
        return bridge.send_move(body.x, body.y, body.z)

    @app.post("/api/cancel")
    def api_cancel() -> dict:
        return bridge.cancel_move()

    @app.post("/api/gripper")
    def api_gripper(body: GripperBody) -> dict:
        return bridge.set_gripper(body.closed)

    @app.post("/api/randomize_cube")
    def api_randomize_cube() -> dict:
        return bridge.randomize_cube()

    @app.post("/api/reset_scene")
    def api_reset_scene() -> dict:
        return bridge.reset_scene()

    @app.post("/api/auto_find")
    def api_auto_find() -> dict:
        return bridge.move_to_detected_cube()

    @app.post("/api/click_hover")
    def api_click_hover(body: ClickBody) -> dict:
        return bridge.click_hover(body.y, body.x)

    @app.post("/api/task")
    def api_task(body: TaskBody) -> dict:
        return bridge.task_engine.start_task_async(
            prompt=body.prompt, mode=body.mode, model=body.model, fault=body.fault
        )

    return app


def main() -> None:
    rclpy.init()
    bridge = ViewerBridgeNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(bridge)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    app = build_app(bridge)
    port = int(os.environ.get("VIEWER_PORT", "8000"))
    try:
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
    finally:
        executor.shutdown()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
