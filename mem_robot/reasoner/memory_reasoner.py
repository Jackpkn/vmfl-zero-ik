"""Single-call ablatable memory reasoner mapping visual memory + observations to actions."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.filmstrip import compose_filmstrips
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.reasoner.prompts import (
    ALLOWED_ACTIONS,
    AUX_VIEW_CAPTION,
    PRIMARY_VIEW_CAPTION,
    ReasoningMode,
    build_system_prompt,
    build_turn_user_text,
    format_filmstrip_caption,
)
from mem_robot.reasoner.vlm_client import MultiImageVLMClient

_UPPERCASE_ACTIONS: frozenset[str] = frozenset({"DONE", "FAIL"})
_HOISTED_PARAM_KEYS: tuple[str, ...] = (
    "t_start_s",
    "t_end_s",
    "lift_height_m",
    "pull_distance_m",
    "push_distance_m",
    "upright_lock",
    "use_free_slot",
    "allow_stacking",
    "max_grip_force",
)


@dataclass(frozen=True)
class ActionDecision:
    """Structured action, reasoning trace, and episodic updates from one reasoner step."""

    action: str
    target_id: int | None = None
    box_yxyx: list[float] | None = None
    affordance: str | None = None
    direction: str | None = None
    zone_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    temporal_trace: list[str] = field(default_factory=list)
    memory_updates: dict[str, Any] = field(default_factory=dict)
    raw_reasoning: str = ""
    latency_ms: float = 0.0
    image_count: int = 0


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_target_id(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_box_yxyx(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    coords: list[float] = []
    for item in val:
        f = _finite_float(item)
        if f is None:
            return None
        coords.append(f)
    return coords


def _parse_temporal_trace(val: Any) -> list[str]:
    if isinstance(val, str):
        stripped = val.strip()
        return [stripped] if stripped else []
    if not isinstance(val, (list, tuple)):
        return []
    out: list[str] = []
    for item in val:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def _canonicalize_action(raw_action: Any) -> tuple[str, bool]:
    """Return ``(canonical_action, is_known)`` normalizing casing safely."""
    raw_str = str(raw_action or "").strip()
    if not raw_str:
        return "FAIL", False
    upper = raw_str.upper()
    if upper in _UPPERCASE_ACTIONS:
        return upper, True
    lower = raw_str.lower()
    if lower in ALLOWED_ACTIONS:
        return lower, True
    return "FAIL", False


def _infer_current_timestamp(
    proprio_summary: dict[str, Any],
    memory_buffer: KeyframeBuffer,
) -> float:
    for key in ("timestamp_s", "t_s"):
        ts = _finite_float(proprio_summary.get(key))
        if ts is not None:
            return ts
    live_tail = memory_buffer.frames_in_window(-1e12, 1e12, max_frames=2, source="live")
    if live_tail:
        return float(live_tail[-1].timestamp_s)
    return 0.0


def _append_filmstrip_blocks(
    blocks: list[tuple[str, bytes | None]],
    *,
    frames: Sequence[Any],
    kind: str,
    tag_prefix: str = "",
    cols: int = 4,
    rows: int = 3,
    tile_size: tuple[int, int] = (256, 192),
    max_sheets: int = 2,
    time_window: tuple[float, float] | None = None,
) -> None:
    """Render filmstrip PNG sheets and append captioned image blocks."""
    batch = compose_filmstrips(
        frames,
        cols=cols,
        rows=rows,
        tile_size=tile_size,
        max_sheets=max_sheets,
        tag_prefix=tag_prefix,
    )
    total_sheets = len(batch.images_png)
    for sheet_idx, png_bytes in enumerate(batch.images_png):
        sheet_refs = [ref for ref in batch.frame_refs if ref["sheet_index"] == sheet_idx]
        caption = format_filmstrip_caption(
            kind,
            sheet_idx,
            total_sheets,
            sheet_refs,
            time_window=time_window,
        )
        blocks.append((caption, png_bytes))


class MemoryReasoner:
    """Single-call ablatable VLM controller over visual filmstrips and ``EpisodicStore``."""

    def __init__(
        self,
        client: MultiImageVLMClient,
        mode: ReasoningMode | str = ReasoningMode.MEMORY_REASON_THEN_ACT,
        *,
        max_history_frames: int = 24,
        max_demo_frames: int = 12,
        max_zooms: int = 2,
    ) -> None:
        if max_history_frames < 0:
            raise ValueError(f"max_history_frames must be >= 0, got {max_history_frames}")
        if max_demo_frames < 0:
            raise ValueError(f"max_demo_frames must be >= 0, got {max_demo_frames}")
        if max_zooms < 0:
            raise ValueError(f"max_zooms must be >= 0, got {max_zooms}")

        self.client = client
        self.mode = ReasoningMode(mode)
        self.max_history_frames = int(max_history_frames)
        self.max_demo_frames = int(max_demo_frames)
        self.max_zooms = int(max_zooms)
        self._zoom_count = 0

    @property
    def zoom_count(self) -> int:
        return self._zoom_count

    def reset(self) -> None:
        """Reset per-episode zoom budget counters."""
        self._zoom_count = 0

    def _build_turn_blocks(
        self,
        *,
        task_prompt: str,
        current_rgb_png: bytes,
        aux_rgb_png: bytes | None,
        som_detections: Sequence[dict[str, Any]],
        proprio_summary: dict[str, Any],
        execution_log: Sequence[dict[str, Any]],
        memory_buffer: KeyframeBuffer,
        episodic_store: EpisodicStore,
        zoom_window: tuple[float, float] | None,
        available_zones: Sequence[str],
    ) -> list[tuple[str, bytes | None]]:
        blocks: list[tuple[str, bytes | None]] = []
        zoom_note: str | None = None

        if self.mode in (ReasoningMode.MEMORY_SUBTASK_ONLY, ReasoningMode.MEMORY_REASON_THEN_ACT):
            if self.max_history_frames > 0:
                live_kfs = memory_buffer.select_keyframes(
                    max_frames=self.max_history_frames,
                    source="live",
                )
                if live_kfs:
                    _append_filmstrip_blocks(
                        blocks,
                        frames=live_kfs,
                        kind="LIVE OBSERVATION FILMSTRIP",
                        max_sheets=max(1, math.ceil(len(live_kfs) / 12)),
                    )
            if self.max_demo_frames > 0:
                demo_kfs = memory_buffer.select_keyframes(
                    max_frames=self.max_demo_frames,
                    source="video_prompt",
                )
                if demo_kfs:
                    _append_filmstrip_blocks(
                        blocks,
                        frames=demo_kfs,
                        kind="DEMO VIDEO PROMPT FILMSTRIP",
                        tag_prefix="DEMO",
                        max_sheets=max(1, math.ceil(len(demo_kfs) / 12)),
                    )

        if (
            self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT
            and zoom_window is not None
            and len(zoom_window) == 2
            and self.max_zooms > 0
        ):
            z0 = _finite_float(zoom_window[0])
            z1 = _finite_float(zoom_window[1])
            if z0 is not None and z1 is not None:
                lo, hi = min(z0, z1), max(z0, z1)
                zoom_frames = memory_buffer.frames_in_window(lo, hi, max_frames=16, source="live")
                if not zoom_frames:
                    zoom_frames = memory_buffer.frames_in_window(lo, hi, max_frames=16, source="video_prompt")
                if zoom_frames:
                    _append_filmstrip_blocks(
                        blocks,
                        frames=zoom_frames,
                        kind="ZOOM FILMSTRIP",
                        tag_prefix="ZOOM",
                        cols=4,
                        rows=4 if len(zoom_frames) > 12 else 3,
                        tile_size=(320, 240),
                        max_sheets=1,
                        time_window=(lo, hi),
                    )
                else:
                    zoom_note = f"ZOOM WINDOW [t={lo:.1f}s..{hi:.1f}s]: no raw frames recorded in this interval."

        blocks.append((PRIMARY_VIEW_CAPTION, current_rgb_png))
        if aux_rgb_png is not None:
            blocks.append((AUX_VIEW_CAPTION, aux_rgb_png))

        episodic_dict = (
            episodic_store.to_prompt_dict()
            if self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT
            else None
        )
        zooms_remaining = (
            max(0, self.max_zooms - self._zoom_count)
            if self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT
            else None
        )
        user_text = build_turn_user_text(
            task_prompt=task_prompt,
            som_detections=som_detections,
            proprio_summary=proprio_summary,
            execution_log=execution_log,
            available_zones=available_zones,
            episodic_memory=episodic_dict,
            zooms_remaining=zooms_remaining,
            zoom_note=zoom_note,
        )
        blocks.append((user_text, None))
        return blocks

    def _normalize_response(
        self,
        raw_payload: dict[str, Any],
        *,
        proprio_summary: dict[str, Any],
        memory_buffer: KeyframeBuffer,
        episodic_store: EpisodicStore,
        latency_ms: float,
        image_count: int,
    ) -> ActionDecision:
        raw_act_val = raw_payload.get("action")
        if raw_act_val is None:
            raw_act_val = raw_payload.get("primitive")
        action, known = _canonicalize_action(raw_act_val)

        raw_params = raw_payload.get("params")
        params: dict[str, Any] = dict(raw_params) if isinstance(raw_params, dict) else {}
        for key in _HOISTED_PARAM_KEYS:
            if key in raw_payload and key not in params and raw_payload[key] is not None:
                params[key] = raw_payload[key]

        if not known:
            params["rejected_action"] = str(raw_act_val or "")
            params["reason"] = "unknown_action"

        target_id = _parse_target_id(raw_payload.get("target_id"))
        box_yxyx = _parse_box_yxyx(raw_payload.get("box_yxyx"))

        raw_aff = raw_payload.get("affordance")
        if raw_aff is None:
            raw_aff = raw_payload.get("affordance_type")
        affordance = str(raw_aff).strip() or None if raw_aff is not None else None

        raw_dir = raw_payload.get("direction")
        direction: str | None = None
        if isinstance(raw_dir, str):
            direction = raw_dir.strip() or None
        elif raw_dir is not None:
            params.setdefault("direction_raw", raw_dir)

        raw_zone = raw_payload.get("zone_id")
        zone_id = str(raw_zone).strip() or None if raw_zone is not None else None

        raw_reasoning = str(
            raw_payload.get("reasoning")
            or raw_payload.get("raw_reasoning")
            or ""
        ).strip()

        if self.mode in (ReasoningMode.NO_MEMORY, ReasoningMode.MEMORY_SUBTASK_ONLY):
            temporal_trace: list[str] = []
            memory_updates: dict[str, Any] = {}
            if action == "inspect_memory_window":
                params["rejected_action"] = "inspect_memory_window"
                params["reason"] = f"disallowed_in_{self.mode.value}"
                action = "FAIL"
        else:
            temporal_trace = _parse_temporal_trace(raw_payload.get("temporal_trace"))
            raw_updates = raw_payload.get("memory_updates")
            memory_updates = dict(raw_updates) if isinstance(raw_updates, dict) else {}
            if memory_updates:
                cur_t = _infer_current_timestamp(proprio_summary, memory_buffer)
                episodic_store.apply_updates(memory_updates, current_t_s=cur_t)

            if action == "inspect_memory_window":
                if self._zoom_count >= self.max_zooms:
                    params["rejected_action"] = "inspect_memory_window"
                    params["reason"] = "max_zooms_exceeded"
                    action = "FAIL"
                else:
                    t0 = _finite_float(params.get("t_start_s"))
                    t1 = _finite_float(params.get("t_end_s"))
                    if t0 is None or t1 is None:
                        params["rejected_action"] = "inspect_memory_window"
                        params["reason"] = "invalid_zoom_window"
                        action = "FAIL"
                    else:
                        params["t_start_s"] = min(t0, t1)
                        params["t_end_s"] = max(t0, t1)
                        self._zoom_count += 1

        return ActionDecision(
            action=action,
            target_id=target_id,
            box_yxyx=box_yxyx,
            affordance=affordance,
            direction=direction,
            zone_id=zone_id,
            params=params,
            temporal_trace=temporal_trace,
            memory_updates=memory_updates,
            raw_reasoning=raw_reasoning,
            latency_ms=latency_ms,
            image_count=image_count,
        )

    def decide_next_action(
        self,
        *,
        task_prompt: str,
        current_rgb_png: bytes,
        aux_rgb_png: bytes | None,
        som_detections: Sequence[dict[str, Any]],
        proprio_summary: dict[str, Any],
        execution_log: Sequence[dict[str, Any]],
        memory_buffer: KeyframeBuffer,
        episodic_store: EpisodicStore,
        zoom_window: tuple[float, float] | None = None,
        available_zones: Sequence[str] = (),
    ) -> ActionDecision:
        """Assemble mode-isolated visual memory context, query VLM once, and return ``ActionDecision``."""
        blocks = self._build_turn_blocks(
            task_prompt=task_prompt,
            current_rgb_png=current_rgb_png,
            aux_rgb_png=aux_rgb_png,
            som_detections=som_detections,
            proprio_summary=proprio_summary,
            execution_log=execution_log,
            memory_buffer=memory_buffer,
            episodic_store=episodic_store,
            zoom_window=zoom_window,
            available_zones=available_zones,
        )
        image_count = sum(1 for _, img in blocks if img is not None)
        allow_zoom = (self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT) and (self._zoom_count < self.max_zooms)
        system_prompt = build_system_prompt(self.mode, allow_zoom=allow_zoom)

        t0 = time.perf_counter()
        try:
            raw_payload = self.client.complete_json(system_prompt, blocks)
            if not isinstance(raw_payload, dict):
                raise ValueError(f"VLM response root must be a JSON object, got {type(raw_payload).__name__}")
        except ValueError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ActionDecision(
                action="FAIL",
                params={"error": str(exc)},
                raw_reasoning=f"Malformed VLM response: {exc}",
                latency_ms=latency_ms,
                image_count=image_count,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return self._normalize_response(
            raw_payload,
            proprio_summary=proprio_summary,
            memory_buffer=memory_buffer,
            episodic_store=episodic_store,
            latency_ms=latency_ms,
            image_count=image_count,
        )
