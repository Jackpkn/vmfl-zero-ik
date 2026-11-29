"""MuJoCo <-> ROS 2 Simulator Bridge ("The Robot Body & Senses" — Franka Emika Panda 7-DOF).

Runs Google DeepMind's official Franka Emika Panda (`franka_scene.xml`) at 50 Hz:
  - Publishes `/joint_states` (7 arm joints + 2 finger joints, BEST_EFFORT QoS).
  - Publishes `/sim/camera` (crisp 640x480 JPEG via Pillow, BEST_EFFORT QoS).
  - Publishes `/sim/rgb` (160x120 rgb8) & `/sim/depth` (160x120 16UC1 mm) + `/sim/camera_info`.
  - Broadcasts `/tf_static` (`world -> overview_camera`) and `/tf` (`ee_tip`, objects).
  - Subscribes to `/arm/joint_target` (7 joint angles in radians).
  - Serves `/gripper/set_closed` (SetBool) and `/sim/randomize_cube` (Trigger).
Runs Google DeepMind's official Franka Emika Panda (`franka_scene.xml`) at true real-time 50 Hz:
  - Decouples CPU camera rendering onto a dedicated thread so 50 Hz physics & `/sim/qpos`
    NEVER stutter (smooth 1.0x real-time grasping + buttery 60 FPS Mac 3D mirroring!).
  - Ramps Franka Hand actuator smoothly (~0.6s close/open) so lightweight objects self-center
    cleanly without getting pinch-flung across the workbench.
  - Publishes `/joint_states` (7 arm joints + 2 finger joints with positions & velocities).
  - Publishes `/sim/camera` (crisp 640x480 JPEG via Pillow), `/sim/rgb` (160x120 rgb8),
    `/sim/depth` (160x120 16UC1 mm), and latched `/sim/camera_info`.
  - Broadcasts `/tf_static` (`world -> overview_camera`) and `/tf` (`ee_tip`, tabletop objects).
  - Serves `/gripper/set_closed` (SetBool), `/sim/randomize_cube` (Trigger), and `/sim/reset_scene` (Trigger).
"""

from io import BytesIO
import math
from pathlib import Path
import random
import struct
import threading
import time
import zlib

from geometry_msgs.msg import TransformStamped
import mujoco
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None

MODEL_PATH = Path(__file__).with_name("franka_scene.xml")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
ALL_JOINTS = ARM_JOINTS + FINGER_JOINTS
# Official DeepMind Franka Panda home posture (hand pointing straight down)
HOME_Q = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def encode_rgb_frame(rgb: np.ndarray) -> tuple[str, bytes]:
    """Encode an HxWx3 uint8 RGB array to fast JPEG (Pillow) or fallback PNG."""
    if _PILImage is not None:
        buf = BytesIO()
        _PILImage.fromarray(rgb).save(buf, format="JPEG", quality=86)
        return "jpeg", buf.getvalue()

    height, width, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=1))
        + _chunk(b"IEND", b"")
    )
    return "png", png


class MuJoCoRosSim(Node):
    def __init__(self) -> None:
        super().__init__("mujoco_ros_sim")

        # 1. Load official Franka Emika Panda workcell & initialize to clean home pose.
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        for name, val in zip(ARM_JOINTS, HOME_Q):
            self.data.joint(name).qpos[0] = val
        self.data.joint("finger_joint1").qpos[0] = 0.04
        self.data.joint("finger_joint2").qpos[0] = 0.04
        # Actuators: [joint1..joint7, actuator8 (tendon gripper: 255=open, 0=closed)]
        self.target_ctrl = list(HOME_Q) + [255.0]
        self.data.ctrl[:] = self.target_ctrl
        mujoco.mj_forward(self.model, self.data)
        self._apply_home_state()
        self._initial_qpos = self.data.qpos.copy()

        # Dual renderers: crisp 640x480 HD for Chrome & Gemini, fast 160x120 for depth vision!
        self.rgb_renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.depth_renderer = mujoco.Renderer(self.model, height=120, width=160)
        self.depth_renderer.enable_depth_rendering()
        self.rgb_renderer.update_scene(self.data, camera="overview")
        self.rgb_renderer.render()
        self.tick_count = 0
        # Thread-safe qpos handoff to dedicated camera rendering thread (never blocks 50 Hz physics!)
        self._qpos_lock = threading.Lock()
        self._latest_qpos = self.data.qpos.copy()
        self._render_stop = threading.Event()
        self._render_ready = threading.Event()

        # 2. Sensor topics (BEST_EFFORT QoS) + latched camera calibration (TRANSIENT_LOCAL).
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
        self.joint_pub = self.create_publisher(JointState, "/joint_states", sensor_qos)
        self.qpos_pub = self.create_publisher(Float64MultiArray, "/sim/qpos", sensor_qos)
        self.cam_pub = self.create_publisher(CompressedImage, "/sim/camera", sensor_qos)
        self.rgb_pub = self.create_publisher(Image, "/sim/rgb", sensor_qos)
        self.depth_pub = self.create_publisher(Image, "/sim/depth", sensor_qos)
        self.info_pub = self.create_publisher(CameraInfo, "/sim/camera_info", latched_qos)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_camera_calibration()

        # 3. Command interfaces (reliable by default).
        self.cmd_sub = self.create_subscription(
            Float64MultiArray, "/arm/joint_target", self.on_joint_target, 10
        )
        self.gripper_srv = self.create_service(
            SetBool, "/gripper/set_closed", self.on_gripper_request
        )
        self.rand_cube_srv = self.create_service(
            Trigger, "/sim/randomize_cube", self.on_randomize_cube
        )
        self.reset_scene_srv = self.create_service(
            Trigger, "/sim/reset_scene", self.on_reset_scene
        )

        # 4. Step physics at 50 Hz (10 * 0.002s = 0.02s simulated time per tick).
        # 4. Launch dedicated OSMesa render thread (owns its own GL context & MjData).
        self._render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self._render_thread.start()
        self._render_ready.wait(timeout=5.0)

        # 5. Step physics at true 50 Hz (10 * 0.002s = 0.02s simulated time per tick).
        self.create_timer(0.02, self.step_sim)
        self.get_logger().info(
            "Franka Emika Panda MuJoCoRosSim running at 50 Hz (640x480 JPEG + 160x120 RGB-D)"
            "Franka Emika Panda MuJoCoRosSim running at true 50 Hz (decoupled 640x480 JPEG + 160x120 RGB-D)"
        )

    def _apply_home_state(self) -> None:
        for name, val in zip(ARM_JOINTS, HOME_Q):
            self.data.joint(name).qpos[0] = val
        self.data.joint("finger_joint1").qpos[0] = 0.04
        self.data.joint("finger_joint2").qpos[0] = 0.04
        # Actuators: [joint1..joint7, actuator8 (tendon gripper: 255=open, 0=closed)]
        self.target_ctrl = list(HOME_Q) + [255.0]
        self.gripper_goal = 255.0
        self.data.ctrl[:] = self.target_ctrl
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _publish_camera_calibration(self) -> None:
        cam_id = self.model.camera("overview").id
        cam_pos = self.data.cam_xpos[cam_id]
        quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(quat_wxyz, self.data.cam_xmat[cam_id])

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = "overview_camera"
        t.transform.translation.x = float(cam_pos[0])
        t.transform.translation.y = float(cam_pos[1])
        t.transform.translation.z = float(cam_pos[2])
        t.transform.rotation.w = float(quat_wxyz[0])
        t.transform.rotation.x = float(quat_wxyz[1])
        t.transform.rotation.y = float(quat_wxyz[2])
        t.transform.rotation.z = float(quat_wxyz[3])
        self.static_tf.sendTransform(t)

        sw, sh = 160, 120
        fovy = float(self.model.cam_fovy[cam_id])
        fy = (sh / 2.0) / math.tan(math.radians(fovy) / 2.0)
        cx, cy = (sw - 1) / 2.0, (sh - 1) / 2.0
        info = CameraInfo()
        info.header.stamp = t.header.stamp
        info.header.frame_id = "overview_camera"
        info.width = sw
        info.height = sh
        info.k = [fy, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.info_pub.publish(info)

    def on_reset_scene(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = 0.0
        self.target_ctrl = list(HOME_Q) + [255.0]
        self.gripper_goal = 255.0
        self.data.ctrl[:] = self.target_ctrl
        mujoco.mj_forward(self.model, self.data)
        with self._qpos_lock:
            self._latest_qpos = self.data.qpos.copy()
        response.success = True
        response.message = "Scene reset: Franka Home + all tabletop objects restored"
        self.get_logger().info(response.message)
        return response

    def on_randomize_cube(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        x = random.uniform(0.38, 0.56)
        y = random.uniform(-0.22, 0.08)
        jnt_id = self.model.joint("cube_free").id
        qpos_adr = self.model.jnt_qposadr[jnt_id]
        qvel_adr = self.model.jnt_dofadr[jnt_id]
        self.data.qpos[qpos_adr : qpos_adr + 7] = [x, y, 0.026, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        response.success = True
        response.message = f"Moved red cube to ({x:.2f}, {y:.2f}, 0.03)"
        self.get_logger().info(response.message)
        return response

    def on_joint_target(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 7:
            self.get_logger().warning(f"Ignoring /arm/joint_target with {len(msg.data)} values (expected 7)")
            return
        for i in range(7):
            self.target_ctrl[i] = float(msg.data[i])

    def on_gripper_request(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        # Franka Panda tendon actuator8: 0.0 = CLOSED, 255.0 = OPEN (8.0 cm wide)
        self.target_ctrl[7] = 0.0 if request.data else 255.0
        state = "CLOSED" if request.data else "OPEN"
        self.gripper_goal = 0.0 if request.data else 255.0
        state = "CLOSING" if request.data else "OPENING"
        response.success = True
        response.message = f"Franka Hand set to {state} (ctrl={self.target_ctrl[7]:.0f})"
        response.message = f"Franka Hand {state} smoothly (target={self.gripper_goal:.0f})"
        self.get_logger().info(response.message)
        return response

    def _publish_tf(self, stamp, child_frame: str, pos) -> None:
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "world"
        t.child_frame_id = child_frame
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def _render_loop(self) -> None:
        """Render 640x480 RGB + 160x120 Depth off the physics thread so 50 Hz sim stays real-time."""
        render_data = mujoco.MjData(self.model)
        rgb_renderer = mujoco.Renderer(self.model, height=480, width=640)
        depth_renderer = mujoco.Renderer(self.model, height=120, width=160)
        depth_renderer.enable_depth_rendering()
        try:
            while not self._render_stop.is_set() and rclpy.ok():
                t0 = time.monotonic()
                with self._qpos_lock:
                    render_data.qpos[:] = self._latest_qpos
                mujoco.mj_forward(self.model, render_data)

                stamp = self.get_clock().now().to_msg()
                rgb_renderer.update_scene(render_data, camera="overview")
                rgb = rgb_renderer.render()

                fmt, payload = encode_rgb_frame(rgb)
                cam_msg = CompressedImage()
                cam_msg.header.stamp = stamp
                cam_msg.header.frame_id = "overview_camera"
                cam_msg.format = fmt
                cam_msg.data = payload

                rgb_small = np.ascontiguousarray(rgb[::4, ::4])
                rgb_msg = Image()
                rgb_msg.header.stamp = stamp
                rgb_msg.header.frame_id = "overview_camera"
                rgb_msg.height, rgb_msg.width = rgb_small.shape[:2]
                rgb_msg.encoding = "rgb8"
                rgb_msg.step = rgb_msg.width * 3
                rgb_msg.data = rgb_small.tobytes()

                depth_renderer.update_scene(render_data, camera="overview")
                depth = depth_renderer.render()
                depth_mm = np.ascontiguousarray(np.clip(depth * 1000.0, 0, 65535).astype(np.uint16))
                depth_msg = Image()
                depth_msg.header.stamp = stamp
                depth_msg.header.frame_id = "overview_camera"
                depth_msg.height, depth_msg.width = depth_mm.shape[:2]
                depth_msg.encoding = "16UC1"
                depth_msg.step = depth_msg.width * 2
                depth_msg.data = depth_mm.tobytes()

                try:
                    if rclpy.ok():
                        self.cam_pub.publish(cam_msg)
                        self.rgb_pub.publish(rgb_msg)
                        self.depth_pub.publish(depth_msg)
                except Exception:
                    break

                self._render_ready.set()
                # Pace to ~4 FPS max so CPU stays cool while 50 Hz physics gets full priority
                elapsed = time.monotonic() - t0
                if elapsed < 0.22:
                    self._render_stop.wait(0.22 - elapsed)
        finally:
            rgb_renderer.close()
            depth_renderer.close()

    def step_sim(self) -> None:
        # Smoothly ramp gripper command (~0.60s full stroke) to avoid flinging cylinders/blocks!
        diff = self.gripper_goal - self.target_ctrl[7]
        max_step = 8.5
        if abs(diff) <= max_step:
            self.target_ctrl[7] = self.gripper_goal
        else:
            self.target_ctrl[7] += math.copysign(max_step, diff)

        self.data.ctrl[:] = self.target_ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        with self._qpos_lock:
            self._latest_qpos = self.data.qpos.copy()

        if not rclpy.ok():
            return
        stamp = self.get_clock().now().to_msg()

        # Publish /joint_states (7 arm joints + 2 Franka fingers)
        # Publish /joint_states (7 arm joints + 2 Franka fingers with velocities!)
        js = JointState()
        js.header.stamp = stamp
        js.name = list(ALL_JOINTS)
        js.position = [float(self.data.joint(name).qpos[0]) for name in ALL_JOINTS]
        js.velocity = [float(self.data.joint(name).qvel[0]) for name in ALL_JOINTS]
        self.joint_pub.publish(js)

        # Publish full MuJoCo qpos (30 floats = 240 bytes) so native Mac 60 FPS mjpython can mirror live!
        # Publish full MuJoCo qpos (30 floats = 240 bytes) at full 50 Hz for native Mac 60 FPS 3D!
        self.qpos_pub.publish(Float64MultiArray(data=self.data.qpos.tolist()))

        # Publish /tf for end-effector tip and tabletop objects
        self._publish_tf(stamp, "ee_tip", self.data.site("ee_tip").xpos)
        self._publish_tf(stamp, "target_cube", self.data.body("target_cube").xpos)
        self._publish_tf(stamp, "yellow_block", self.data.body("yellow_block").xpos)
        self._publish_tf(stamp, "purple_cup", self.data.body("purple_cup").xpos)

        # Render & publish overhead camera (~3.3 Hz: crisp 640x480 JPEG for Chrome/Gemini;
        # meanwhile /sim/qpos streams at full 50 Hz for silky-smooth 60 FPS native Mac 3D!)
        self.tick_count += 1
        if self.tick_count % 15 == 0:
            self.rgb_renderer.update_scene(self.data, camera="overview")
            rgb = self.rgb_renderer.render()
    def stop_renderer(self) -> None:
        self._render_stop.set()
        if self._render_thread.is_alive():
            self._render_thread.join(timeout=2.0)

            fmt, payload = encode_rgb_frame(rgb)
            cam_msg = CompressedImage()
            cam_msg.header.stamp = stamp
            cam_msg.header.frame_id = "overview_camera"
            cam_msg.format = fmt
            cam_msg.data = payload
            if rclpy.ok():
                self.cam_pub.publish(cam_msg)

            rgb_small = np.ascontiguousarray(rgb[::4, ::4])
            rgb_msg = Image()
            rgb_msg.header.stamp = stamp
            rgb_msg.header.frame_id = "overview_camera"
            rgb_msg.height, rgb_msg.width = rgb_small.shape[:2]
            rgb_msg.encoding = "rgb8"
            rgb_msg.step = rgb_msg.width * 3
            rgb_msg.data = rgb_small.tobytes()
            if rclpy.ok():
                self.rgb_pub.publish(rgb_msg)

            self.depth_renderer.update_scene(self.data, camera="overview")
            depth = self.depth_renderer.render()
            depth_mm = np.ascontiguousarray(np.clip(depth * 1000.0, 0, 65535).astype(np.uint16))
            depth_msg = Image()
            depth_msg.header.stamp = stamp
            depth_msg.header.frame_id = "overview_camera"
            depth_msg.height, depth_msg.width = depth_mm.shape[:2]
            depth_msg.encoding = "16UC1"
            depth_msg.step = depth_msg.width * 2
            depth_msg.data = depth_mm.tobytes()
            if rclpy.ok():
                self.depth_pub.publish(depth_msg)


def main() -> None:
    rclpy.init()
    node = MuJoCoRosSim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.rgb_renderer.close()
        node.depth_renderer.close()
        node.stop_renderer()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
