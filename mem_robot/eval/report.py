"""Episode outcome schema and Markdown ablation report generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Mapping, Sequence

CANONICAL_TASK_ORDER: tuple[str, ...] = (
    "shell_game",
    "drawer_put_away",
    "drawer_multihop",
    "video_sorting",
    "mobile_zones",
)
CANONICAL_MODE_ORDER: tuple[str, ...] = (
    "no_memory",
    "memory_subtask_only",
    "memory_reason_then_act",
)


def json_default(obj: Any) -> Any:
    """Safely convert NumPy scalars/arrays or Path-like objects for JSON serialization."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def to_json_safe(value: Any) -> Any:
    """Recursively normalize nested dicts/lists into JSON-primitive Python objects."""
    return json.loads(json.dumps(value, default=json_default))


@dataclass(frozen=True)
class EpisodeOutcome:
    """Complete result, timing, memory telemetry, and trace for one evaluation episode."""

    task: str
    mode: str
    seed: int
    passed: bool
    score: float
    reason: str
    turns: int
    wall_s: float
    mean_vlm_ms: float
    raw_frames: int
    keyframes_used: int
    zoom_calls: int
    metrics: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    filmstrip_paths: list[str] = field(default_factory=list)
    video_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert this outcome to a JSON-serializable dictionary."""
        return to_json_safe(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EpisodeOutcome:
        """Reconstruct an ``EpisodeOutcome`` from a parsed JSON dictionary."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"EpisodeOutcome payload must be a mapping, got {type(payload).__name__}")
        missing = [
            key
            for key in ("task", "mode", "seed", "passed", "score", "reason", "turns")
            if key not in payload
        ]
        if missing:
            raise ValueError(f"EpisodeOutcome payload missing required keys: {missing}")
        return cls(
            task=str(payload["task"]),
            mode=str(payload["mode"]),
            seed=int(payload["seed"]),
            passed=bool(payload["passed"]),
            score=float(payload["score"]),
            reason=str(payload["reason"]),
            turns=int(payload["turns"]),
            wall_s=float(payload.get("wall_s", 0.0)),
            mean_vlm_ms=float(payload.get("mean_vlm_ms", 0.0)),
            raw_frames=int(payload.get("raw_frames", 0)),
            keyframes_used=int(payload.get("keyframes_used", 0)),
            zoom_calls=int(payload.get("zoom_calls", 0)),
            metrics=dict(payload.get("metrics") or {}),
            trace=[dict(t) for t in (payload.get("trace") or []) if isinstance(t, Mapping)],
            filmstrip_paths=[str(p) for p in (payload.get("filmstrip_paths") or [])],
            video_path=str(payload["video_path"]) if payload.get("video_path") is not None else None,
        )


def _format_mode_cell(items: Sequence[EpisodeOutcome]) -> str:
    if not items:
        return "—"
    passed = sum(1 for item in items if item.passed)
    total = len(items)
    pct = 100.0 * passed / float(total)
    return f"{passed}/{total} ({pct:.0f}%)"


def _format_summary_row(
    label: str,
    items: Sequence[EpisodeOutcome],
    modes: Sequence[str],
) -> str:
    cells = [label]
    for mode in modes:
        mode_items = [item for item in items if item.mode == mode]
        cells.append(_format_mode_cell(mode_items))
    avg_turns = sum(item.turns for item in items) / float(len(items))
    avg_lat = sum(item.mean_vlm_ms for item in items) / float(len(items))
    avg_kf = sum(item.keyframes_used for item in items) / float(len(items))
    cells.extend([f"{avg_turns:.1f}", f"{avg_lat:.1f} ms", f"{avg_kf:.1f}"])
    return "| " + " | ".join(cells) + " |"


def _ordered_tasks(outcomes: Sequence[EpisodeOutcome]) -> list[str]:
    present = {item.task for item in outcomes}
    ordered = [task for task in CANONICAL_TASK_ORDER if task in present]
    extras = sorted(task for task in present if task not in CANONICAL_TASK_ORDER)
    return ordered + extras


def _ordered_modes(outcomes: Sequence[EpisodeOutcome]) -> list[str]:
    present = {item.mode for item in outcomes}
    ordered = list(CANONICAL_MODE_ORDER)
    extras = sorted(mode for mode in present if mode not in CANONICAL_MODE_ORDER)
    return ordered + extras


def render_markdown_summary(outcomes: Sequence[EpisodeOutcome]) -> str:
    """Render an ablation scorecard, per-mode stats, and per-episode breakdown in Markdown."""
    lines = ["# mem_robot Evaluation Summary", ""]
    if not outcomes:
        lines.append("_No episodes recorded._")
        return "\n".join(lines)

    tasks = _ordered_tasks(outcomes)
    modes = _ordered_modes(outcomes)

    headers = ["Task", *modes, "Avg Turns", "Avg Latency", "Keyframes"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for task in tasks:
        task_items = [item for item in outcomes if item.task == task]
        lines.append(_format_summary_row(task, task_items, modes))
    lines.append(_format_summary_row("Overall", outcomes, modes))

    lines.extend(["", "## Per-Mode Breakdown", ""])
    lines.append(
        "| Mode | Pass Rate | Mean Score | Avg Turns | Avg Wall | Avg Latency | Avg Keyframes | Total Zooms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for mode in modes:
        mode_items = [item for item in outcomes if item.mode == mode]
        if not mode_items:
            continue
        passed = sum(1 for item in mode_items if item.passed)
        total = len(mode_items)
        mean_score = sum(item.score for item in mode_items) / float(total)
        avg_turns = sum(item.turns for item in mode_items) / float(total)
        avg_wall = sum(item.wall_s for item in mode_items) / float(total)
        avg_lat = sum(item.mean_vlm_ms for item in mode_items) / float(total)
        avg_kf = sum(item.keyframes_used for item in mode_items) / float(total)
        total_zooms = sum(item.zoom_calls for item in mode_items)
        lines.append(
            f"| {mode} | {passed}/{total} ({100.0 * passed / total:.0f}%) | "
            f"{mean_score:.2f} | {avg_turns:.1f} | {avg_wall:.2f} s | "
            f"{avg_lat:.1f} ms | {avg_kf:.1f} | {total_zooms} |"
        )

    lines.extend(["", "## Episode Details", ""])
    lines.append("| Task | Mode | Seed | Result | Score | Turns | Wall | Zooms | Reason |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for item in outcomes:
        status = "PASS" if item.passed else "FAIL"
        clean_reason = item.reason.replace("|", "/").replace("\n", " ").strip()
        lines.append(
            f"| {item.task} | {item.mode} | {item.seed} | {status} | "
            f"{item.score:.2f} | {item.turns} | {item.wall_s:.2f} s | "
            f"{item.zoom_calls} | {clean_reason} |"
        )
    return "\n".join(lines) + "\n"
