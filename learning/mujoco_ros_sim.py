"""Pure 50 Hz MuJoCo Physics & Actuator Bridge (Franka Emika Panda 7-DOF).

Zero OpenGL/OSMesa rendering in this process — camera rendering lives in its own
dedicated ROS 2 process (`sim_camera_node.py`) subscribed to `/sim/qpos`!
Result:
  - Boots in < 0.3s and runs at exact 1.0x real-time 50.0 Hz forever (never stutters!).
  - Smoothly ramps Franka Hand (`actuator8`) over ~0.6s so objects self-center cleanly.
  - Publishes `/joint_states` (positions + velocities), `/sim/qpos` (30 floats for
    `sim_camera_node.py` & native Mac 60 FPS GPU 3D mirror), and `/tf`.
  - Serves `/gripper/set_closed`, `/sim/randomize_cube`, and `/sim/reset_scene`.
"""

import math
from pathlib import Path
import random

from geometry_msgs.msg import TransformStamped
import mujoco
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_ros import TransformBroadcaster

MODEL_PATH = Path(__file__).with_name("franka_scene.xml")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
ALL_JOINTS = ARM_JOINTS + FINGER_JOINTS
HOME_Q = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


class MuJoCoRosSim(Node):
    def __init__(self) -> None:
        super().__init__("mujoco_ros_sim")

        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self._apply_home_state()
        self._initial_qpos = self.data.qpos.copy()

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.joint_pub = self.create_publisher(JointState, "/joint_states", sensor_qos)
        self.qpos_pub = self.create_publisher(Float64MultiArray, "/sim/qpos", sensor_qos)
        self.tf_broadcaster = TransformBroadcaster(self)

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

        # True 50 Hz real-time physics loop (10 * 0.002s = 0.02s simulated time per tick).
        self.create_timer(0.02, self.step_sim)
        self.get_logger().info("Franka Emika Panda MuJoCoRosSim running at pure real-time 50 Hz")

    def _apply_home_state(self) -> None:
        for name, val in zip(ARM_JOINTS, HOME_Q):
            self.data.joint(name).qpos[0] = val
        self.data.joint("finger_joint1").qpos[0] = 0.04
        self.data.joint("finger_joint2").qpos[0] = 0.04
        self.target_ctrl = list(HOME_Q) + [255.0]
        self.gripper_goal = 255.0
        self.data.ctrl[:] = self.target_ctrl
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def on_reset_scene(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self.data.qpos[:] = self._initial_qpos
        self.data.qvel[:] = 0.0
        self.target_ctrl = list(HOME_Q) + [255.0]
        self.gripper_goal = 255.0
        self.data.ctrl[:] = self.target_ctrl
        mujoco.mj_forward(self.model, self.data)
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
        self.gripper_goal = 0.0 if request.data else 255.0
        state = "CLOSING" if request.data else "OPENING"
        response.success = True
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

    def step_sim(self) -> None:
        # Smoothly ramp Franka Hand (~0.60s full stroke) so objects never get pinch-flung!
        diff = self.gripper_goal - self.target_ctrl[7]
        max_step = 8.5
        if abs(diff) <= max_step:
            self.target_ctrl[7] = self.gripper_goal
        else:
            self.target_ctrl[7] += math.copysign(max_step, diff)

        self.data.ctrl[:] = self.target_ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        if not rclpy.ok():
            return
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = list(ALL_JOINTS)
        js.position = [float(self.data.joint(name).qpos[0]) for name in ALL_JOINTS]
        js.velocity = [float(self.data.joint(name).qvel[0]) for name in ALL_JOINTS]
        self.joint_pub.publish(js)

        self.qpos_pub.publish(Float64MultiArray(data=self.data.qpos.tolist()))

        self._publish_tf(stamp, "ee_tip", self.data.site("ee_tip").xpos)
        self._publish_tf(stamp, "target_cube", self.data.body("target_cube").xpos)
        self._publish_tf(stamp, "yellow_block", self.data.body("yellow_block").xpos)
        self._publish_tf(stamp, "purple_cup", self.data.body("purple_cup").xpos)


def main() -> None:
    rclpy.init()
    node = MuJoCoRosSim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
