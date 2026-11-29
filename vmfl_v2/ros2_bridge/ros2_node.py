"""100% Standalone ROS 2 Humble/Jazzy Hardware & RealSense Bridge Node (Zero Existing Code Reuse!).

Run inside ANY standard ROS 2 environment (real Franka FCI + Intel RealSense D435i,
or any ROS 2 simulator) to expose a real-time ``RobotHAL`` + ``TCPBridgeServer``
so the native macOS ``vmfl_v2`` SE(3)-VMFL-MIHC brain can control a real ROS 2 robot!

Standard ROS 2 Topics Spoken:
  Subscribed:
    - ``/joint_states``                                (sensor_msgs/JointState)
    - ``/camera/color/image_raw``                      (sensor_msgs/Image, rgb8)
    - ``/camera/aligned_depth_to_color/image_raw``     (sensor_msgs/Image, 16UC1 mm)
    - ``/camera/color/camera_info``                    (sensor_msgs/CameraInfo)
    - ``/wrist_camera/color/image_raw``                (sensor_msgs/Image, rgb8)
    - ``/wrist_camera/aligned_depth_to_color/image_raw`` (sensor_msgs/Image, 16UC1 mm)
  Published:
    - ``/franka/joint_effort_command``                 (std_msgs/Float64MultiArray)
    - ``/franka/joint_position_target``                (std_msgs/Float64MultiArray)
    - ``/franka/gripper_width_command``                (std_msgs/Float64)

Usage (inside ROS 2 environment):
    python3 -m vmfl_v2.ros2_bridge.ros2_node --port 18888
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2
from vmfl_v2.ros2_bridge.hal import (
    RobotHAL,
    RobotStateSnapshot,
    RobotTorqueCommand,
    TCPBridgeServer,
    deproject_realsense_depth,
)

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import Float64, Float64MultiArray

    HAS_RCLPY = True
except ImportError:  # macOS native Python without ROS 2 installed
    HAS_RCLPY = False
    Node = object  # type: ignore[assignment,misc]


class ROS2StandaloneHAL(RobotHAL):
    """Pure standalone rclpy HAL bridging standard ROS 2 / RealSense topics to ``vmfl_v2``."""

    ARM_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
    ALT_ARM_NAMES = tuple(f"joint{i}" for i in range(1, 8))

    def __init__(
        self,
        *,
        T_world_overhead: np.ndarray | None = None,
        T_world_wrist: np.ndarray | None = None,
    ) -> None:
        if not HAS_RCLPY:
            raise RuntimeError(
                "rclpy is not installed in this Python environment. "
                "Run `vmfl_v2.ros2_bridge.ros2_node` inside a ROS 2 Humble/Jazzy environment, "
                "and connect from macOS via `TCPBridgeHAL(host, port)`."
            )
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("vmfl_v2_standalone_bridge")
        self._lock = threading.Lock()
        self._q = np.zeros(7, dtype=np.float64)
        self._qdot = np.zeros(7, dtype=np.float64)
        self._finger_w = 0.08
        self._t_state = 0.0

        self._rgb_oh: np.ndarray | None = None
        self._dep_oh: np.ndarray | None = None
        self._K_oh: tuple[float, float, float, float] = (615.0, 615.0, 320.0, 240.0)
        self._rgb_wr: np.ndarray | None = None
        self._dep_wr: np.ndarray | None = None
        self._K_wr: tuple[float, float, float, float] = (420.0, 420.0, 160.0, 120.0)

        self.T_world_overhead = (
            np.eye(4, dtype=np.float64) if T_world_overhead is None else np.asarray(T_world_overhead, dtype=np.float64)
        )
        self.T_world_wrist = (
            np.eye(4, dtype=np.float64) if T_world_wrist is None else np.asarray(T_world_wrist, dtype=np.float64)
        )

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(JointState, "/joint_states", self._on_joint_state, qos)
        self.node.create_subscription(Image, "/camera/color/image_raw", self._on_oh_rgb, qos)
        self.node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self._on_oh_depth, qos)
        self.node.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_oh_info, qos)
        self.node.create_subscription(Image, "/wrist_camera/color/image_raw", self._on_wr_rgb, qos)
        self.node.create_subscription(Image, "/wrist_camera/aligned_depth_to_color/image_raw", self._on_wr_depth, qos)

        self._pub_effort = self.node.create_publisher(Float64MultiArray, "/franka/joint_effort_command", 10)
        self._pub_pos = self.node.create_publisher(Float64MultiArray, "/franka/joint_position_target", 10)
        self._pub_grip = self.node.create_publisher(Float64, "/franka/gripper_width_command", 10)

        self._stop = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while not self._stop.is_set() and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.005)

    def _on_joint_state(self, msg) -> None:
        name_map = {n: i for i, n in enumerate(msg.name)}
        keys = self.ARM_NAMES if self.ARM_NAMES[0] in name_map else self.ALT_ARM_NAMES
        if not all(k in name_map for k in keys):
            return
        with self._lock:
            for j, k in enumerate(keys):
                idx = name_map[k]
                self._q[j] = float(msg.position[idx])
                self._qdot[j] = float(msg.velocity[idx]) if idx < len(msg.velocity) else 0.0
            f1 = name_map.get("panda_finger_joint1", name_map.get("finger_joint1"))
            f2 = name_map.get("panda_finger_joint2", name_map.get("finger_joint2"))
            if f1 is not None and f2 is not None:
                self._finger_w = float(msg.position[f1] + msg.position[f2])
            self._t_state = time.time()

    def _on_oh_rgb(self, msg) -> None:
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        with self._lock:
            self._rgb_oh = arr

    def _on_oh_depth(self, msg) -> None:
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.width).copy()
        with self._lock:
            self._dep_oh = arr

    def _on_oh_info(self, msg) -> None:
        with self._lock:
            self._K_oh = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

    def _on_wr_rgb(self, msg) -> None:
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        with self._lock:
            self._rgb_wr = arr

    def _on_wr_depth(self, msg) -> None:
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.width).copy()
        with self._lock:
            self._dep_wr = arr

    def get_state(self) -> RobotStateSnapshot:
        with self._lock:
            return RobotStateSnapshot(self._q.copy(), self._qdot.copy(), self._finger_w, self._t_state)

    def send_command(self, cmd: RobotTorqueCommand) -> dict[str, bool]:
        arr_msg = Float64MultiArray(data=[float(v) for v in cmd.tau_arm[:7]])
        if cmd.mode == "position":
            self._pub_pos.publish(arr_msg)
        else:
            self._pub_effort.publish(arr_msg)
        self._pub_grip.publish(Float64(data=float(2.0 * cmd.gripper_half_m)))
        return {"arm_hit_divider": False, "pitcher_hit_divider": False}

    def capture_rgbd(self, camera_name: str = "overhead_cam", width: int = 240, height: int = 180) -> RGBDFrameV2:
        _ = (width, height)
        with self._lock:
            if camera_name == "wrist_cam":
                rgb, dep, (fx, fy, cx, cy), T = self._rgb_wr, self._dep_wr, self._K_wr, self.T_world_wrist
            else:
                rgb, dep, (fx, fy, cx, cy), T = self._rgb_oh, self._dep_oh, self._K_oh, self.T_world_overhead
        if rgb is None or dep is None:
            raise RuntimeError(f"No live ROS 2 RGB-D frame received yet on {camera_name!r}")
        return deproject_realsense_depth(rgb, dep, fx=fx, fy=fy, cx=cx, cy=cy, T_world_cam=T, camera_name=camera_name)

    def close(self) -> None:
        self._stop.set()
        self._spin_thread.join(timeout=1.0)
        self.node.destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone VMFL v2 ROS 2 + RealSense TCP Bridge Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18888)
    args = parser.parse_args()

    hal = ROS2StandaloneHAL()
    srv = TCPBridgeServer(hal, host=args.host, port=args.port)
    print(f"[VMFL v2 Standalone ROS 2 Bridge] Listening on {srv.host}:{srv.port}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        hal.close()


if __name__ == "__main__":
    main()
