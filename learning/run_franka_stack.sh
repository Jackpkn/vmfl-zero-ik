#!/usr/bin/env bash
# Launch the 5-node decoupled Franka Emika Panda ROS 2 stack inside teleop-runtime.
set -eo pipefail

source /opt/ros/jazzy/setup.bash
source /workspace/ros2_ws/install/setup.bash

# Stop any stale nodes from an earlier run cleanly
pkill -f "learning/(mujoco_ros_sim|sim_camera_node|cube_detector|arm_ik_controller|live_viewer)\.py" 2>/dev/null || true
sleep 0.5

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

export MUJOCO_GL=osmesa
export LP_NUM_THREADS=2
export OMP_NUM_THREADS=2

# 1. Pure 50 Hz real-time MuJoCo physics (zero GL overhead!)
python3 /workspace/learning/mujoco_ros_sim.py &
PIDS+=($!)
sleep 0.6

# 2. Dedicated OSMesa RGB-D camera renderer process (~3 Hz)
python3 /workspace/learning/sim_camera_node.py &
PIDS+=($!)
sleep 0.6

# 3. Perception, 7-DOF 7mm Jacobian IK, and Closed-Loop Operator Console
python3 /workspace/learning/cube_detector.py &
PIDS+=($!)

python3 /workspace/learning/arm_ik_controller.py &
PIDS+=($!)

python3 /workspace/learning/live_viewer.py &
PIDS+=($!)

wait -n "${PIDS[@]}"
