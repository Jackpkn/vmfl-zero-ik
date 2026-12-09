"""Kinex-style typed device protocols, observations, and zero-cheat base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import inspect
from typing import Any, Callable, Sequence

import numpy as np

from mem_robot.reasoner.memory_reasoner import ActionDecision
from vmfl_v2.sensor_boundary import SanitizedRGBDFrame, _FORBIDDEN_SIM_ATTRS
from vmfl_v2.som_overlay import SoMDetection


@dataclass(frozen=True)
class DeviceObservation:
    """Calibrated, zero-cheat workspace observation returned by ``RobotWorkspaceDevice``."""

    zone_id: str
    rgbd: SanitizedRGBDFrame
    aux_rgb: np.ndarray | None
    annotated_rgb: np.ndarray
    som_detections: list[dict[str, Any]]
    som_objects: list[SoMDetection]
    proprio_summary: dict[str, Any]
    available_zones: tuple[str, ...]


@dataclass(frozen=True)
class ActionResult:
    """Structured outcome returned by every typed device primitive."""

    action: str
    success: bool
    event: str
    message: str
    peak_force_n: float = 0.0
    steps_taken: int = 0
    telemetry: dict[str, Any] = field(default_factory=dict)


def _call_with_supported_kwargs(fn: Callable[..., ActionResult], **kwargs: Any) -> ActionResult:
    """Invoke ``fn`` forwarding only keyword parameters accepted by its signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def _safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


class RobotWorkspaceDevice(ABC):
    """Typed workspace device abstraction enforcing the zero-cheat simulator boundary."""

    def __getattr__(self, name: str) -> Any:
        if name in _FORBIDDEN_SIM_ATTRS or "xpos" in name or "geom_id" in name:
            raise PermissionError(
                f"{type(self).__name__} structurally blocks simulator ground-truth access: {name!r}"
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @abstractmethod
    def observe(self, camera: str = "overhead_cam", include_aux: bool = True) -> DeviceObservation:
        """Capture calibrated primary/aux observations with Set-of-Mark annotations."""

    @abstractmethod
    def pick(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        affordance: str = "top_grasp",
        obs: DeviceObservation,
    ) -> ActionResult:
        """Grasp a target object identified by ``target_id`` or ``box_yxyx``."""

    @abstractmethod
    def place(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        upright_lock: bool = True,
        obs: DeviceObservation,
    ) -> ActionResult:
        """Transport and place the currently held object onto the target surface or container."""

    @abstractmethod
    def lift_cover(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        lift_height_m: float = 0.14,
        obs: DeviceObservation,
    ) -> ActionResult:
        """Grasp a cover/cup from above, lift vertically, and set aside clear of neighbors."""

    @abstractmethod
    def open_drawer(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        pull_distance_m: float = 0.14,
        direction: str | Sequence[float] | None = None,
        obs: DeviceObservation,
    ) -> ActionResult:
        """Grasp a drawer handle and slide the drawer open compliantly."""

    @abstractmethod
    def close_drawer(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        push_distance_m: float = 0.14,
        direction: str | Sequence[float] | None = None,
        obs: DeviceObservation,
    ) -> ActionResult:
        """Grasp a drawer handle and slide the drawer closed compliantly."""

    @abstractmethod
    def navigate_zone(self, zone_id: str) -> ActionResult:
        """Navigate to a named workspace zone when supported by the device."""

    def execute(self, decision: ActionDecision, obs: DeviceObservation) -> ActionResult:
        """Dispatch a structured ``ActionDecision`` onto the typed device primitives."""
        act = str(decision.action or "").strip()
        if act in ("DONE", "FAIL"):
            return ActionResult(
                action=act,
                success=(act == "DONE"),
                event=act,
                message=decision.raw_reasoning or act,
            )

        if act == "inspect_memory_window":
            return ActionResult(
                action="inspect_memory_window",
                success=True,
                event="VIRTUAL_MEMORY_ZOOM",
                message="Memory zoom requested (no robot motion).",
                telemetry={
                    "t_start_s": decision.params.get("t_start_s"),
                    "t_end_s": decision.params.get("t_end_s"),
                },
            )

        if act == "navigate_zone":
            return self.navigate_zone(str(decision.zone_id or "").strip())

        if act == "pick":
            return _call_with_supported_kwargs(
                self.pick,
                target_id=decision.target_id,
                box_yxyx=decision.box_yxyx,
                affordance=decision.affordance or "top_grasp",
                direction=decision.direction,
                max_grip_force=_safe_float(decision.params.get("max_grip_force"), 45.0),
                obs=obs,
            )

        if act == "place":
            return _call_with_supported_kwargs(
                self.place,
                target_id=decision.target_id,
                box_yxyx=decision.box_yxyx,
                upright_lock=bool(decision.params.get("upright_lock", True)),
                use_free_slot=bool(decision.params.get("use_free_slot", False)),
                allow_stacking=bool(decision.params.get("allow_stacking", False)),
                direction=decision.direction,
                obs=obs,
            )

        if act == "lift_cover":
            return _call_with_supported_kwargs(
                self.lift_cover,
                target_id=decision.target_id,
                box_yxyx=decision.box_yxyx,
                lift_height_m=_safe_float(decision.params.get("lift_height_m"), 0.14),
                obs=obs,
            )

        if act == "open_drawer":
            return _call_with_supported_kwargs(
                self.open_drawer,
                target_id=decision.target_id,
                box_yxyx=decision.box_yxyx,
                pull_distance_m=_safe_float(decision.params.get("pull_distance_m"), 0.14),
                direction=decision.direction,
                obs=obs,
            )

        if act == "close_drawer":
            return _call_with_supported_kwargs(
                self.close_drawer,
                target_id=decision.target_id,
                box_yxyx=decision.box_yxyx,
                push_distance_m=_safe_float(decision.params.get("push_distance_m"), 0.14),
                direction=decision.direction,
                obs=obs,
            )

        return ActionResult(
            action=act or "UNKNOWN",
            success=False,
            event="EVENT_INVALID_ACTION",
            message=f"Unsupported device action: {act!r}",
        )
