"""Deterministic zero-API mock backend for fast CI/pytest verification."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from vmfl_v2.vlm.base import VLMReasonerBackend
from vmfl_v2.vlm.prompt import VLMPlanDecision

MockPlannerFn = Callable[
    [int, np.ndarray, str, dict[str, Any] | None, Sequence[dict[str, Any]]],
    VLMPlanDecision,
]


class MockVLMBackend(VLMReasonerBackend):
    """Deterministic zero-API, zero-download backend for fast CI/pytest verification."""

    def __init__(
        self,
        plan: Sequence[VLMPlanDecision] | None = None,
        *,
        planner_fn: MockPlannerFn | None = None,
    ) -> None:
        if plan is None and planner_fn is None:
            raise ValueError("MockVLMBackend requires either `plan` sequence or `planner_fn`.")
        self._plan = list(plan) if plan is not None else []
        self._planner_fn = planner_fn
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "mock_vlm"

    def decide_next_action(
        self,
        *,
        rgb: np.ndarray,
        task_prompt: str,
        image_axes: dict[str, str],
        proprio_summary: dict[str, Any],
        last_telemetry: dict[str, Any] | None = None,
        history: Sequence[dict[str, Any]] = (),
        step_index: int = 0,
        aux_rgb: np.ndarray | None = None,
        prior_tasks: Sequence[dict[str, Any]] = (),
        som_detections: Sequence[dict[str, Any]] = (),
        scene_memory: Sequence[dict[str, Any]] = (),
        aux_label: str | None = None,
    ) -> VLMPlanDecision:
        self.calls.append(
            {
                "step_index": step_index,
                "rgb_shape": tuple(rgb.shape),
                "aux_rgb_shape": tuple(aux_rgb.shape) if aux_rgb is not None else None,
                "aux_label": aux_label,
                "task_prompt": task_prompt,
                "image_axes": dict(image_axes),
                "proprio_summary": dict(proprio_summary),
                "last_telemetry": dict(last_telemetry) if last_telemetry is not None else None,
                "prior_tasks": list(prior_tasks),
                "som_detections": list(som_detections),
                "scene_memory": list(scene_memory),
            }
        )
        if self._planner_fn is not None:
            return self._planner_fn(step_index, rgb, task_prompt, last_telemetry, history)
        if step_index < len(self._plan):
            return self._plan[step_index]
        return VLMPlanDecision(reasoning="Scripted mock plan exhausted.", primitive="DONE")
