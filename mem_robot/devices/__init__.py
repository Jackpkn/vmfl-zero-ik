"""Kinex-style typed device protocols, MuJoCo workspace adapter, and real-video CLI."""

from __future__ import annotations

from mem_robot.devices.base import ActionResult, DeviceObservation, RobotWorkspaceDevice
from mem_robot.devices.mobile_mujoco import (
    MobileMuJoCoDevice,
    MobileRobotSensorBoundary,
)
from mem_robot.devices.mujoco_device import (
    MuJoCoWorkspaceDevice,
    extract_handle_som_detections,
)
from mem_robot.devices.video_replay import run_video_replay

__all__ = [
    "ActionResult",
    "DeviceObservation",
    "MobileMuJoCoDevice",
    "MobileRobotSensorBoundary",
    "MuJoCoWorkspaceDevice",
    "RobotWorkspaceDevice",
    "extract_handle_som_detections",
    "run_video_replay",
]
