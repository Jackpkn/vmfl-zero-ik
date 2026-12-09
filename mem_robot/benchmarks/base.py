"""Shared benchmark contracts, grader result, and episode dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from mem_robot.devices.base import RobotWorkspaceDevice
from mem_robot.memory.frame_buffer import KeyframeBuffer


@dataclass(frozen=True)
class NativeGraderResult:
    """Deterministic physical grading outcome computed from simulator state."""

    passed: bool
    score: float
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkEpisode:
    """Single seeded benchmark episode with observation memory and strict device boundary."""

    task_name: str
    seed: int
    task_prompt: str
    device: RobotWorkspaceDevice
    memory_buffer: KeyframeBuffer
    demo_frames: list[np.ndarray]
    grade_fn: Callable[[], NativeGraderResult]
    render_frame_fn: Callable[[], np.ndarray]
    oracle_hint_fn: Callable[[], dict[str, Any]]


class BenchmarkTask(ABC):
    """Abstract base class for long-horizon visual memory manipulation benchmarks."""

    name: str = ""

    @abstractmethod
    def setup_episode(
        self,
        seed: int,
        *,
        video_prompt_path: Path | None = None,
    ) -> BenchmarkEpisode:
        """Build a fresh seeded episode, record observation history, and return ``BenchmarkEpisode``."""
