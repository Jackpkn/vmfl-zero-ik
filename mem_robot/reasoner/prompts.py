"""Shared task-agnostic prompt builders, schemas, and ablation modes for ``mem_robot``."""

from __future__ import annotations

from enum import StrEnum
import json
from typing import Any, Sequence


class ReasoningMode(StrEnum):
    """Strictly isolated memory-ablation modes."""

    NO_MEMORY = "no_memory"
    MEMORY_SUBTASK_ONLY = "memory_subtask_only"
    MEMORY_REASON_THEN_ACT = "memory_reason_then_act"


ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "pick",
        "place",
        "lift_cover",
        "open_drawer",
        "close_drawer",
        "navigate_zone",
        "inspect_memory_window",
        "DONE",
        "FAIL",
    }
)

PRIMARY_VIEW_CAPTION = (
    "CURRENT PRIMARY VIEW (calibrated camera with Set-of-Mark badges [1], [2], ...; "
    "all target_id or box_yxyx [ymin, xmin, ymax, xmax] references use THIS image):"
)
AUX_VIEW_CAPTION = (
    "CURRENT AUXILIARY VIEW (secondary perspective for 3D height, open/closed containers, "
    "and physical clearances):"
)

_CORE_CONTROLLER_RULES = """You are a zero-shot closed-loop robotic memory and physical manipulation controller.
Select ONE action per turn grounded strictly in visual observations, Set-of-Mark badges, and proprioception.

GROUNDING RULES:
- On the CURRENT PRIMARY VIEW, detected foreground objects and drawer handles are marked with numbered badges [1], [2], ...
- FRESH BADGE IDS EVERY TURN: Set-of-Mark badge numbers [1], [2], ... are re-assigned fresh on EVERY turn's CURRENT PRIMARY VIEW — always read the CURRENT image's badges rather than reusing an old target_id from earlier turns.
- Prefer "target_id": <int> when targeting a cleanly badged object, cup, or handle (note "kind": "handle" vs "object"/"container").
- Use "box_yxyx": [ymin, xmin, ymax, xmax] in normalized [0, 1000] image coordinates (top-left=[0,0], bottom-right=[1000,1000]) when targeting an unbadged region such as an open drawer tray, bin interior, or empty table spot (set "target_id": null).
- SINGLE-ARM PRECONDITION: You have ONE gripper. You CANNOT open or close a drawer while holding an object ("holding_likely": true). Place or stage any held object onto a free surface first, then manipulate the drawer handle.
- DRAWER PLACEMENT RULE: To place an item inside a closed drawer, open the drawer FIRST using its "handle" target_id, visually confirm the open tray in the next view, place inside the open tray using a tight "box_yxyx", and then close the drawer.
- CHECK CURRENT COMPLETION FIRST: Always inspect the CURRENT PRIMARY VIEW, CURRENT AUXILIARY VIEW, and CURRENT-EPISODE EXECUTION LOG before acting. If the user's goal is ALREADY satisfied right now (for example, a hidden target is already visibly exposed, or all requested items are already inside their target bins/drawers with required drawers closed), immediately emit "DONE" — NEVER repeat an already-succeeded action or move an extra object!
- VERIFY BEFORE DONE: Never emit "DONE" unless all parts of the user goal are confirmed complete (and do not emit "DONE" immediately after a failed action).

AVAILABLE ACTIONS:
- "pick": Grasp an object. Fields: "target_id" or "box_yxyx", optional "affordance" ("top_grasp"|"body_pinch"|"rim_grasp"), optional "direction".
- "place": Transport and place the currently held object. Fields: "target_id" or "box_yxyx" (or "params": {"use_free_slot": true}), optional "params": {"upright_lock": true, "allow_stacking": false}.
- "lift_cover": Grasp a cover/cup from above and lift it clear aside to reveal what is underneath. Fields: "target_id" or "box_yxyx", optional "params": {"lift_height_m": 0.14}.
- "open_drawer": Pull a drawer handle open. Fields: "target_id" or "box_yxyx" (prefer the "handle" badge); leave "direction": null to use the calibrated workspace axis, optional "params": {"pull_distance_m": 0.14}.
- "close_drawer": Push a drawer handle closed. Fields: "target_id" or "box_yxyx" (prefer the "handle" badge); leave "direction": null to use the calibrated opposite axis, optional "params": {"push_distance_m": 0.14}.
- "navigate_zone": Move a mobile base to another workspace zone. Fields: "zone_id" (from available_zones).
- "DONE": Task goal is completely satisfied.
- "FAIL": Task goal is physically impossible or unrecoverable."""

_ZOOM_ACTION_DOC = (
    '- "inspect_memory_window": Virtual memory inspection tool (no robot motion). '
    'Requests a higher-resolution filmstrip of raw frames inside [t_start_s, t_end_s]. '
    'Fields: "params": {"t_start_s": <float>, "t_end_s": <float>}.'
)

_DIRECT_ACTION_SCHEMA = """Respond with STRICT JSON ONLY (no markdown fences, no commentary, no reasoning field):
{
  "action": "<one allowed action name>",
  "target_id": <int or null>,
  "box_yxyx": [ymin, xmin, ymax, xmax] or null,
  "affordance": "<string or null>",
  "direction": "<string or null>",
  "zone_id": "<string or null>",
  "params": {}
}"""

_REASON_THEN_ACT_SCHEMA = """Respond with STRICT JSON ONLY (no markdown fences, no commentary outside JSON):
{
  "temporal_trace": ["t=<time>s: <observed visual event or state change>", "..."],
  "memory_updates": {
    "events": [{"t_start_s": 0.0, "t_end_s": 1.0, "zone_id": "table", "summary": "..."}],
    "entities": [{"label": "...", "origin_zone": "...", "origin_container": "...", "observation_count": 1, "notes": "..."}],
    "rules": [{"rule_text": "...", "source_demo_id": "demo", "confidence": 1.0}]
  },
  "reasoning": "<concise synthesis connecting temporal_trace + episodic memory to next physical step>",
  "action": "<one allowed action name>",
  "target_id": <int or null>,
  "box_yxyx": [ymin, xmin, ymax, xmax] or null,
  "affordance": "<string or null>",
  "direction": "<string or null>",
  "zone_id": "<string or null>",
  "params": {}
}"""


def allowed_actions_for_mode(mode: ReasoningMode, *, zooms_remaining: int = 0) -> frozenset[str]:
    """Return the exact set of actions permitted under ``mode`` and zoom budget."""
    if mode == ReasoningMode.MEMORY_REASON_THEN_ACT and zooms_remaining > 0:
        return ALLOWED_ACTIONS
    return ALLOWED_ACTIONS - {"inspect_memory_window"}


def build_system_prompt(mode: ReasoningMode, *, allow_zoom: bool = True) -> str:
    """Build the shared task-agnostic system prompt parameterized solely by ``mode``."""
    sections = [_CORE_CONTROLLER_RULES]
    if mode == ReasoningMode.NO_MEMORY:
        sections.append(
            "MODE (STATELESS CURRENT-VIEW BASELINE):\n"
            "- Rely only on the current camera view(s), Set-of-Mark detections, proprioception, and current-episode execution log.\n"
            "- Do NOT emit temporal_trace, memory_updates, or inspect_memory_window."
        )
        sections.append(_DIRECT_ACTION_SCHEMA)
    elif mode == ReasoningMode.MEMORY_SUBTASK_ONLY:
        sections.append(
            "MODE (DIRECT VISUAL HISTORY ACTION):\n"
            "- Inspect the attached overview filmstrip(s) and current view, then directly emit the single next action.\n"
            "- Do NOT emit temporal_trace, memory_updates, or inspect_memory_window."
        )
        sections.append(_DIRECT_ACTION_SCHEMA)
    elif mode == ReasoningMode.MEMORY_REASON_THEN_ACT:
        if allow_zoom:
            sections.append(_ZOOM_ACTION_DOC)
        sections.append(
            "MODE (TEST-TIME TEMPORAL REASONING THEN ACT):\n"
            "- FIRST check the CURRENT PRIMARY VIEW and CURRENT-EPISODE EXECUTION LOG: if the task goal is already satisfied in the current state (e.g. target already exposed, or all requested items already placed and drawers closed), emit \"DONE\" immediately without repeating prior actions.\n"
            "- Otherwise, inspect all timestamped filmstrips and the EPISODIC MEMORY LEDGER BEFORE choosing an action.\n"
            "- Compare consecutive tiles (#01 -> #02 -> #03 ...) carefully: explicitly note which items stayed stationary vs. which moved, opened, or changed state between consecutive timestamps, and track counts/origins step-by-step.\n"
            "- Record step-by-step timestamped visual evidence in \"temporal_trace\" citing exact tile timestamps (e.g. \"t=02.5s: ...\").\n"
            "- Update \"memory_updates\" with any newly discovered events, entity origins/counts, or demonstrated rules so persistent memory stays accurate across turns and zone changes.\n"
            + (
                "- If fast motions or distant events in the overview filmstrip are ambiguous and zoom budget remains, call \"inspect_memory_window\" with {\"t_start_s\": ..., \"t_end_s\": ...} first."
                if allow_zoom
                else "- Zoom budget is exhausted; act directly from the available visual and episodic memory."
            )
        )
        sections.append(_REASON_THEN_ACT_SCHEMA)
    else:
        raise ValueError(f"Unsupported ReasoningMode: {mode!r}")

    return "\n\n".join(sections)


def format_filmstrip_caption(
    kind: str,
    sheet_index: int,
    total_sheets: int,
    frame_refs: Sequence[dict[str, Any]],
    *,
    time_window: tuple[float, float] | None = None,
) -> str:
    """Format a compact caption summarizing one filmstrip PNG sheet and its tiles."""
    header = f"{kind} (sheet {sheet_index + 1}/{total_sheets}"
    if time_window is not None:
        header += f", window t={time_window[0]:.1f}s..{time_window[1]:.1f}s"
    header += "):"
    tile_summaries = [
        f"#{int(ref['tile_index']) + 1:02d}@t={float(ref['timestamp_s']):.1f}s({ref.get('zone_id', 'table')})"
        for ref in frame_refs
    ]
    if not tile_summaries:
        return header
    return f"{header} frames [{', '.join(tile_summaries)}]"


def _json_default(obj: Any) -> Any:
    """Safely serialize numpy scalars/arrays or custom objects inside prompt JSON."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _safe_dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default)


def build_turn_user_text(
    *,
    task_prompt: str,
    som_detections: Sequence[dict[str, Any]],
    proprio_summary: dict[str, Any],
    execution_log: Sequence[dict[str, Any]],
    available_zones: Sequence[str] = (),
    episodic_memory: dict[str, Any] | None = None,
    zooms_remaining: int | None = None,
    zoom_note: str | None = None,
) -> str:
    """Format the per-turn structured context text block without mode leakage."""
    lines = [
        f"TASK GOAL: {task_prompt}",
        "",
        f"ROBOT PROPRIOCEPTION: {_safe_dumps(proprio_summary)}",
    ]
    if available_zones:
        lines.append(f"AVAILABLE ZONES: {_safe_dumps(list(available_zones))}")

    if som_detections:
        lines.append("")
        lines.append("SET-OF-MARK DETECTIONS ON CURRENT PRIMARY VIEW:")
        for det in som_detections[:24]:
            lines.append(f"  - {_safe_dumps(det)}")

    if execution_log:
        lines.append("")
        lines.append("CURRENT-EPISODE EXECUTION LOG:")
        for item in execution_log[-24:]:
            lines.append(f"  - {_safe_dumps(item)}")

    if episodic_memory is not None:
        lines.append("")
        lines.append(f"EPISODIC MEMORY LEDGER: {_safe_dumps(episodic_memory)}")

    if zooms_remaining is not None:
        lines.append(f"MEMORY ZOOM BUDGET REMAINING: {zooms_remaining}")

    if zoom_note:
        lines.append(zoom_note)

    lines.append("")
    lines.append("Return STRICT JSON for the next action.")
    return "\n".join(lines)
