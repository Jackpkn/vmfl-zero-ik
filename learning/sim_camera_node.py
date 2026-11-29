"""Dedicated ROS 2 RGB-D Camera Renderer Node (`sim_camera_node.py`).

Decouples OSMesa CPU rendering into its own OS process (separate GIL, main-thread GL context!)
subscribed to `/sim/qpos` from `mujoco_ros_sim.py`.
  - Publishes `/tf_static` (`world -> overview_camera`) and latched `/sim/camera_info` (160x120).
  - Renders crisp 480x360 JPEG (`/sim/camera`) + 160x120 RGB (`/sim/rgb`) + 160x120 16UC1 mm Depth
    (`/sim/depth`) at ~3 Hz without ever slowing down the 50 Hz physics loop!
"""

from io import BytesIO
import math
from pathlib import Path
import struct
import zlib

from geometry_msgs.msg import TransformStamped
import mujoco
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Float64MultiArray
from tf2_ros import StaticTransformBroadcaster

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None

MODEL_PATH = Path(__file__).with_name("franka_scene.xml")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
HOME_Q = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def encode_rgb_frame(rgb: np.ndarray) -> tuple[str, bytes]:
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


class SimCameraNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_camera_node")

        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        for name, val in zip(ARM_JOINTS, HOME_Q):
            self.data.joint(name).qpos[0] = val
        self.data.joint("finger_joint1").qpos[0] = 0.04
        self.data.joint("finger_joint2").qpos[0] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.latest_qpos: np.ndarray | None = None

        # Main-thread OSMesa renderers (100% GL-safe on Linux aarch64!)
        self.rgb_renderer = mujoco.Renderer(self.model, height=360, width=480)
        self.depth_renderer = mujoco.Renderer(self.model, height=120, width=160)
        self.depth_renderer.enable_depth_rendering()
        self.rgb_renderer.update_scene(self.data, camera="overview")
        self.rgb_renderer.render()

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
        self.qpos_sub = self.create_subscription(
            Float64MultiArray, "/sim/qpos", self.on_qpos, sensor_qos
        )
        self.cam_pub = self.create_publisher(CompressedImage, "/sim/camera", sensor_qos)
        self.rgb_pub = self.create_publisher(Image, "/sim/rgb", sensor_qos)
        self.depth_pub = self.create_publisher(Image, "/sim/depth", sensor_qos)
        self.info_pub = self.create_publisher(CameraInfo, "/sim/camera_info", latched_qos)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_camera_calibration()

        # Steady 3 Hz render loop in its own OS process — zero impact on 50 Hz physics!
        self.create_timer(0.33, self.render_tick)
        self.get_logger().info("SimCameraNode ready (3 Hz decoupled 480x360 JPEG + 160x120 RGB-D)")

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

    def on_qpos(self, msg: Float64MultiArray) -> None:
        if len(msg.data) == self.model.nq:
            self.latest_qpos = np.asarray(msg.data, dtype=np.float64)

    def render_tick(self) -> None:
        if not rclpy.ok():
            return
        if self.latest_qpos is not None:
            self.data.qpos[:] = self.latest_qpos
        mujoco.mj_forward(self.model, self.data)

        stamp = self.get_clock().now().to_msg()
        self.rgb_renderer.update_scene(self.data, camera="overview")
        rgb = self.rgb_renderer.render()

        fmt, payload = encode_rgb_frame(rgb)
        cam_msg = CompressedImage()
        cam_msg.header.stamp = stamp
        cam_msg.header.frame_id = "overview_camera"
        cam_msg.format = fmt
        cam_msg.data = payload
        self.cam_pub.publish(cam_msg)

        rgb_small = np.ascontiguousarray(rgb[::3, ::3])
        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = "overview_camera"
        rgb_msg.height, rgb_msg.width = rgb_small.shape[:2]
        rgb_msg.encoding = "rgb8"
        rgb_msg.step = rgb_msg.width * 3
        rgb_msg.data = rgb_small.tobytes()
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
        self.depth_pub.publish(depth_msg)


def main() -> None:
    rclpy.init()
    node = SimCameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.rgb_renderer.close()
        node.depth_renderer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
