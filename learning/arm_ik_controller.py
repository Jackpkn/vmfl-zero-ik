"""Franka Emika Panda 7-DOF 6D Top-Down Jacobian IK Controller ("The Arm Brain").

Exposes the EXACT same ROS 2 `/arm/move` Action interface as Day 3 and Day 7!
Uses MuJoCo's full 6x7 position + orientation Jacobian (`mj_jacSite`) plus a nullspace
posture term so the Franka Hand smoothly reaches any (x, y, z) while staying pointed
strictly straight down (`-Z`) for reliable top-down grasping.
"""

import math
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from robot_interfaces.action import MoveArm

MODEL_PATH = Path(__file__).with_name("franka_scene.xml")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=float)


class ArmIKController(Node):
    def __init__(self) -> None:
        super().__init__("arm_ik_controller")

        self.ik_model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.ik_data = mujoco.MjData(self.ik_model)
        self.site_id = mujoco.mj_name2id(self.ik_model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.qpos_ids = [self.ik_model.joint(n).qposadr[0] for n in ARM_JOINTS]
        self.dof_ids = [self.ik_model.joint(n).dofadr[0] for n in ARM_JOINTS]
        self.jnt_limits = np.array([self.ik_model.joint(n).range.copy() for n in ARM_JOINTS])

        # Capture the exact top-down orientation quaternion from Franka's home pose
        for q_adr, val in zip(self.qpos_ids, HOME_Q):
            self.ik_data.qpos[q_adr] = val
        mujoco.mj_forward(self.ik_model, self.ik_data)
        self.target_quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(self.target_quat, self.ik_data.site_xmat[self.site_id])

        self.current_q: np.ndarray | None = None
        self._ik_lock = threading.Lock()
        self._goal_lock = threading.Lock()
        self._goal_seq = 0
        self.cb_group = ReentrantCallbackGroup()

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.on_joint_states, sensor_qos, callback_group=self.cb_group
        )
        self.cmd_pub = self.create_publisher(Float64MultiArray, "/arm/joint_target", 10)
        self.action_server = ActionServer(
            self,
            MoveArm,
            "/arm/move",
            execute_callback=self.execute_move,
            goal_callback=self.on_goal,
            cancel_callback=self.on_cancel,
            callback_group=self.cb_group,
        )
        self.get_logger().info("Franka 7-DOF ArmIKController ready on /arm/move")

    def on_joint_states(self, msg: JointState) -> None:
        by_name = dict(zip(msg.name, msg.position))
        if all(n in by_name for n in ARM_JOINTS):
            self.current_q = np.array([by_name[n] for n in ARM_JOINTS], dtype=float)

    def _ee_pose_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Thread-safe (ee_pos, ee_rot_3x3, J_6x7) for 7-DOF joint vector `q`."""
        with self._ik_lock:
            for q_adr, val in zip(self.qpos_ids, q):
                self.ik_data.qpos[q_adr] = val
            mujoco.mj_forward(self.ik_model, self.ik_data)

            ee_pos = self.ik_data.site_xpos[self.site_id].copy()
            ee_rot = self.ik_data.site_xmat[self.site_id].reshape(3, 3).copy()
            jacp = np.zeros((3, self.ik_model.nv), dtype=float)
            jacr = np.zeros((3, self.ik_model.nv), dtype=float)
            mujoco.mj_jacSite(self.ik_model, self.ik_data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, self.dof_ids], jacr[:, self.dof_ids]])
            return ee_pos, ee_rot, J

    def on_goal(self, goal_request: MoveArm.Goal) -> GoalResponse:
        if self.current_q is None:
            self.get_logger().warning("Rejecting goal: no /joint_states received yet")
            return GoalResponse.REJECT
        dist = math.dist((0.0, 0.0, 0.333), (goal_request.target_x, goal_request.target_y, goal_request.target_z))
        if dist > 0.84 or goal_request.target_z < 0.025:
            self.get_logger().warning(f"Rejecting unreachable/unsafe goal (dist={dist:.2f}m, z={goal_request.target_z:.2f}m)")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_cancel(self, _goal_handle: ServerGoalHandle) -> CancelResponse:
        self.get_logger().warning("Cancel received! Holding current Franka pose.")
        return CancelResponse.ACCEPT

    def execute_move(self, goal_handle: ServerGoalHandle) -> MoveArm.Result:
        with self._goal_lock:
            self._goal_seq += 1
            my_seq = self._goal_seq

        goal = goal_handle.request
        target = np.array([goal.target_x, goal.target_y, goal.target_z], dtype=float)
        assert self.current_q is not None

        q_cmd = self.current_q.copy()
        ee_start, _, _ = self._ee_pose_and_jacobian(q_cmd)
        initial_dist = max(float(np.linalg.norm(target - ee_start)), 1e-6)

        feedback = MoveArm.Feedback()
        lam = 0.08
        tolerance_m = 0.007
        cur_quat = np.zeros(4, dtype=float)
        err_local = np.zeros(3, dtype=float)

        for _ in range(160):  # up to 8.0s at 20 Hz
            if my_seq != self._goal_seq:
                ee_now, _, _ = self._ee_pose_and_jacobian(self.current_q)
                rem = float(np.linalg.norm(target - ee_now))
                goal_handle.abort()
                return MoveArm.Result(success=False, message="Preempted by newer goal", final_distance_m=rem)

            if goal_handle.is_cancel_requested:
                self.cmd_pub.publish(Float64MultiArray(data=self.current_q.tolist()))
                ee_now, _, _ = self._ee_pose_and_jacobian(self.current_q)
                rem = float(np.linalg.norm(target - ee_now))
                goal_handle.canceled()
                return MoveArm.Result(success=False, message="Canceled safely on Franka", final_distance_m=rem)

            ee_actual, _, _ = self._ee_pose_and_jacobian(self.current_q)
            dist_actual = float(np.linalg.norm(target - ee_actual))

            feedback.distance_remaining_m = dist_actual
            feedback.progress_pct = float(np.clip((1.0 - dist_actual / initial_dist) * 100.0, 0.0, 100.0))
            goal_handle.publish_feedback(feedback)

            if dist_actual <= tolerance_m:
                goal_handle.succeed()
                self.get_logger().info(
                    f"Franka reached target! ee={np.round(ee_actual, 3).tolist()}, err={dist_actual:.3f}m"
                )
                return MoveArm.Result(success=True, message="Reached target on Franka Panda", final_distance_m=dist_actual)

            # 6-DOF Damped Least-Squares IK + nullspace posture keeping hand strictly downward
            ee_cmd, rot_cmd, J = self._ee_pose_and_jacobian(q_cmd)
            mujoco.mju_mat2Quat(cur_quat, rot_cmd.reshape(-1))
            mujoco.mju_subQuat(err_local, self.target_quat, cur_quat)
            rot_err = rot_cmd @ err_local
            err6 = np.concatenate([target - ee_cmd, 0.5 * rot_err])

            J_pinv = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), np.eye(6))
            null_proj = np.eye(7) - J_pinv @ J
            dq = J_pinv @ err6 + 0.05 * (null_proj @ (HOME_Q - q_cmd))
            dq = np.clip(dq, -0.09, 0.09)
            q_cmd = np.clip(q_cmd + dq, self.jnt_limits[:, 0], self.jnt_limits[:, 1])

            self.cmd_pub.publish(Float64MultiArray(data=q_cmd.tolist()))
            time.sleep(0.05)

        ee_final, _, _ = self._ee_pose_and_jacobian(self.current_q)
        rem = float(np.linalg.norm(target - ee_final))
        goal_handle.abort()
        return MoveArm.Result(success=False, message="Franka IK move timed out", final_distance_m=rem)


def main() -> None:
    rclpy.init()
    node = ArmIKController()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
