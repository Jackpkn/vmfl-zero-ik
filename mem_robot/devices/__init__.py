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


def __getattr__(name: str):
    if name == "run_video_replay":
        from mem_robot.devices.video_replay import run_video_replay

        return run_video_replay
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
