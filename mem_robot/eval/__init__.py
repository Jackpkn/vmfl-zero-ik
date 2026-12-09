"""Resumable evaluation harness and Markdown reporting for ``mem_robot``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mem_robot.eval.report import EpisodeOutcome, render_markdown_summary

if TYPE_CHECKING:
    from mem_robot.eval.runner import ALL_TASKS, run_ablation_suite, run_episode

_RUNNER_EXPORTS: frozenset[str] = frozenset({"ALL_TASKS", "run_ablation_suite", "run_episode"})


def __getattr__(name: str) -> Any:
    if name in _RUNNER_EXPORTS:
        from mem_robot.eval import runner as _runner

        return getattr(_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_TASKS",
    "EpisodeOutcome",
    "render_markdown_summary",
    "run_ablation_suite",
    "run_episode",
]
