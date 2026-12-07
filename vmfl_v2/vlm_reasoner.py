"""Pluggable VLM Physical Reasoning Backends (Vertex AI, Gemini, Anthropic, OpenAI, Qwen, Mock).

100% task-agnostic & zero object-name hardcoding:
  - The VLM NEVER emits hardcoded skill names like ``open_drawer`` or simulator coordinates.
  - It ONLY emits one of the Universal Parametric Primitives (plus ``release_and_clear`` /
    ``DONE`` / ``FAIL``), a Set-of-Mark ``target_id`` or normalized 2D bounding box
    ``[ymin, xmin, ymax, xmax]`` in ``[0, 1000]``, a geometric ``affordance_type``, a coarse
    3D direction, and continuous physical parameters.
  - On any 1 kHz MIHC physical interrupt (``EVENT_JAM``, ``EVENT_SLIP``,
    ``EVENT_UNEXPECTED_CONTACT``, ``EVENT_GRASP_MISS``), the VLM receives a fresh raw RGB
    frame + physical telemetry and performs causal recovery reasoning.

Backends implementing ``VLMReasonerBackend``:
  1. ``VertexAIGeminiBackend``      — Vertex AI API Key (Express) OR gcloud ADC OAuth2 Bearer.
  2. ``GeminiVisionBackend``        — Google AI Studio REST API (``GEMINI_API_KEY``).
  3. ``AnthropicClaudeBackend``     — Anthropic Messages API (``ANTHROPIC_API_KEY``, e.g. Claude Opus).
  4. ``OpenAICompatibleVLMBackend`` — OpenAI / Astra / OpenRouter / Bedrock Mantle / vLLM Vision API.
  5. ``AmazonBedrockVLMBackend``    — Amazon Bedrock Runtime Converse API (``AWS_BEARER_TOKEN_BEDROCK``
                                      or AWS IAM / ``aws login`` / SSO via ``boto3``).
  6. ``Qwen25VLBackend``            — Local zero-cost ``Qwen/Qwen2.5-VL-3B-Instruct`` (MPS/CUDA/CPU
                                      via ``HF_TOKEN``) OR local Ollama fallback.
  7. ``MockVLMBackend``             — Deterministic zero-API, zero-download backend for ``< 5s``
                                      pytest / CI verification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from typing import Any, Callable, Sequence
import zlib

import numpy as np
import requests


# ---------------------------------------------------------------------------
# Pure-NumPy/Stdlib PNG Encoder + Subtle 0..1000 Coordinate Grid Overlay
# (Zero PIL / OpenCV dependency so it runs cleanly in minimal environments!)
# ---------------------------------------------------------------------------

_DIGITS_3X5: dict[str, tuple[str, ...]] = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
}


def _draw_text_3x5(
    img: np.ndarray,
    text: str,
    r0: int,
    c0: int,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    h, w, _ = img.shape
    s = max(1, int(scale))
    # Subtle light pill background for crisp legibility on any tabletop texture
    text_w = len(text) * 4 * s
    text_h = 5 * s
    br0, br1 = max(0, r0 - 1), min(h, r0 + text_h + 1)
    bc0, bc1 = max(0, c0 - 1), min(w, c0 + text_w + 1)
    img[br0:br1, bc0:bc1] = (0.45 * img[br0:br1, bc0:bc1] + 0.55 * 255.0).astype(np.uint8)
    col = c0
    for ch in text:
        glyph = _DIGITS_3X5.get(ch)
        if glyph is None:
            col += 4 * s
            continue
        for dr, row_bits in enumerate(glyph):
            for dc, bit in enumerate(row_bits):
                if bit == "1":
                    rr0, rr1 = max(0, r0 + dr * s), min(h, r0 + (dr + 1) * s)
                    cc0, cc1 = max(0, col + dc * s), min(w, col + (dc + 1) * s)
                    img[rr0:rr1, cc0:cc1] = color
        col += 4 * s


def draw_coord_grid_overlay(rgb: np.ndarray, step: int = 100) -> np.ndarray:
    """Draw a crisp 0..1000 coordinate ruler grid (every 100 units) for accurate VLM 2D pointing."""
    out = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
    h, w, _ = out.shape
    scale = 2 if min(h, w) >= 220 else 1
    for val in range(step, 1000, step):
        r = int(round(val / 1000.0 * h))
        c = int(round(val / 1000.0 * w))
        if 0 <= r < h:
            out[r, :, :] = (0.72 * out[r, :, :] + 0.28 * np.array([255, 255, 255])).astype(np.uint8)
            _draw_text_3x5(out, str(val), max(1, min(h - 6 * scale, r - 3 * scale)), 3, (15, 15, 15), scale=scale)
        if 0 <= c < w:
            out[:, c, :] = (0.72 * out[:, c, :] + 0.28 * np.array([255, 255, 255])).astype(np.uint8)
            _draw_text_3x5(out, str(val), 3, max(1, min(w - 13 * scale, c - 5 * scale)), (15, 15, 15), scale=scale)
    return out


def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 NumPy RGB array to valid PNG bytes using stdlib ``zlib``."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    if ch != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    # Prepend filter byte 0 to each scanline
    raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Generic, Zero-Object-Name System Prompt & Structured Plan Schema
# ---------------------------------------------------------------------------

GENERIC_PHYSICAL_REASONER_PROMPT = """You are a closed-loop robotic physical reasoning controller.
You control a 7-DoF torque-controlled robot arm using Universal Parametric SE(3)
Force-Motion & Active-Vision Primitives plus release_and_clear, DONE, and FAIL.

You NEVER output raw millimeter 3D coordinates for grasping — you select either a Set-of-Mark
"target_id" (matching a numbered [1], [2], ... badge drawn on Image 1) OR a tight 2D bounding
box [ymin, xmin, ymax, xmax] in normalized [0, 1000] image coordinates (top-left=[0,0],
bottom-right=[1000,1000]) plus an affordance_type, and an onboard RGB-D PCA synthesizer
computes the exact 6-DoF grasp or surface pose from depth.

AVAILABLE PRIMITIVES:
1. "approach_and_grasp":
   Approach an object collision-free and grasp it.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]),
             "affordance_type": one of ["body_pinch", "handle_pull", "rim_grasp", "top_grasp", "deformable_end"]
   Optional: "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z" or [dx,dy,dz],
             "params": {"max_grip_force": 45.0}

2. "constrained_slide":
   Pull, push, or slide a grasped articulated mechanism (linear drawer, sliding door, wiper) along
   a coarse world direction. Onboard force control refines the exact slide axis online after
   5 mm of motion and halts safely on EVENT_JAM if resistance exceeds max_force.
   Required: "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z" or [dx,dy,dz],
             "params": {"distance": 0.14, "max_force": 22.0, "release_at_end": false}

3. "constrained_hinge":
   Swing a grasped hinged door/lid along a circular arc OR twist a grasped rotary knob/cap around
   its axis. Onboard radial admittance adapts to unknown hinge radius and halts safely on EVENT_JAM.
   Required: "direction": initial pull/push tangent (for door/lid) or twist axis (for knob),
             "params": {"hinge_axis": [0,0,1], "sweep_angle_rad": 1.0, "radius_hint_m": 0.18,
                        "max_force": 20.0, "release_at_end": false}
   (Set "radius_hint_m": 0.0 for in-place rotary knob/cap twisting.)

4. "guarded_transport_and_place":
   Lift the currently held object, transport it collision-free, and place it gently on a
   target surface with 2 N touch-down release.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (target placement surface),
             "affordance_type": "flat_surface"
   Optional: "params": {"upright_lock": true, "touchdown_force": 2.0, "release_on_place": true}

5. "spiral_insert":
   Insert the currently held object/peg into a tight socket, slot, or narrow cavity using compliant
   Archimedean XY force-guided spiral search under gentle downward bias until Z-drop seating.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (target hole/socket),
             "affordance_type": "flat_surface"
   Optional: "params": {"search_radius_m": 0.018, "insert_depth_m": 0.020, "max_force": 16.0}

6. "pivot_and_pour":
   Move the currently held vessel above a target container and tilt in SO(3) to pour contents
   cleanly over the open rim perpendicular to the gripper jaws.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (target receiving container),
             "affordance_type": "flat_surface",
             "params": {"angle_rad": 2.0, "rate": 0.70}

7. "deformable_route":
   Move/drape a currently held flexible strand/edge endpoint safely onto a target zone
   with low drape height and 1 kHz MIHC tension ceiling (use after grasping "deformable_end").
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (destination target),
             "affordance_type": "flat_surface",
             "params": {"drape_clearance_m": 0.075, "max_tension_n": 9.0}

8. "move_blocker":
   Grasp a clutter/blocking object ("target_id" or "box_yxyx") and automatically relocate it to
   the cleanest free workspace-edge pocket via onboard 2D ESDF distance-transform planning
   (if already holding the blocker, set both "target_id": null and "box_yxyx": null to park it).
   Required: ("target_id": <int> | null, "box_yxyx": [ymin, xmin, ymax, xmax] | null),
             "affordance_type": "body_pinch"|"rim_grasp"|"top_grasp"

9. "inspect_viewpoint":
   Move the eye-in-hand wrist camera to an elevated close-up vantage point looking into an
   occluded cavity, behind tall clutter, or at a fine handle. The resulting calibrated wrist RGB-D
   close-up is fused into 3D perception and shown as Image 2 on the next turn.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (region to inspect)
   Optional: "params": {"standoff_m": 0.22, "elev_deg": 55.0}

10. "release_and_clear":
   Open gripper and retract arm to home posture so the camera has a clear view.

11. "DONE":
   The user's goal is VISUALLY verified as complete in the CURRENT image (never assume
   completion solely from a previous action message — inspect the current image!).

12. "FAIL":
   The goal is physically impossible to complete safely.

CRITICAL EXECUTION & PHYSICAL-TRUTH RULES:
- DUAL-VIEW INPUT & SET-OF-MARK: Image 1 is the calibrated PRIMARY view with a 0..1000 coordinate
  grid and optional numbered Set-of-Mark badges [1], [2], ... around detected 3D foreground objects.
  For whole badged foreground objects, prefer emitting "target_id": <int> to prevent pointing drift.
  For sub-parts (e.g., a protruding handle bar for "handle_pull"), empty tabletop regions, or
  unbadged cavities, ALWAYS emit an explicit tight "box_yxyx" in Image 1's coordinates (and set
  "target_id": null). When Image 2 is attached, it is a secondary perspective or wrist close-up
  view showing true 3D height, whether containers are open or closed, and vertical jams.
- PERSISTENT 3D SCENE MEMORY: When provided, PERSISTENT 3D SCENE MEMORY tracks previously observed
  objects that are currently held or hidden/contained (e.g. inside a closed compartment) so you
  retain object permanence even when an item is temporarily occluded from overhead view.
- SINGLE-ARM CONTAINER PRECONDITION: You only have ONE gripper — you CANNOT pull a handle to
  open a closed container while holding an object! Whenever the goal requires placing an object
  INSIDE (or taking an object OUT OF) an enclosed container/compartment, inspect Image 2 (3/4
  perspective view) FIRST: if the front panel is flush/closed beneath a roof or lid, you MUST
  open it FIRST while empty-handed (approach_and_grasp handle_pull -> constrained_slide or
  constrained_hinge -> release_and_clear), and ONLY AFTER seeing the open tray/interior in
  Image 2 should you grasp and place the target object inside! Placing on top of a closed roof
  does NOT satisfy "inside".
- PRECONDITION: "constrained_slide", "constrained_hinge", "guarded_transport_and_place",
  "spiral_insert", and "pivot_and_pour" ONLY move an object that is ALREADY held in the gripper
  ("holding_object_likely": true). If "holding_object_likely" is false, call "approach_and_grasp" FIRST!
- NO FALSE DONE AFTER INTERRUPTS: NEVER emit "DONE" if the last action ended with EVENT_JAM,
  EVENT_SLIP, EVENT_UNEXPECTED_CONTACT, or EVENT_GRASP_MISS, or halted short of its target stroke.
  Inspect Image 1 and Image 2 to find the physical obstruction and resolve it before retrying.
- VESSEL RELEASE HYGIENE: After "pivot_and_pour" succeeds, either emit "DONE" directly or set the
  held vessel gently down on a clear open table surface via "guarded_transport_and_place" — NEVER
  call "release_and_clear" while hovering directly above the receiving container (that drops it inside!).
- TIGHT BOXES: Draw "box_yxyx" tightly centered on the exact target part in Image 1 (e.g., tightly
  around the protruding handle bar itself for "handle_pull", NOT the whole cabinet).
- MULTI-STEP GOALS: When the user's goal has multiple sub-goals (e.g., clear an obstruction, open a
  compartment, retrieve or pour contents, place items, and close), track which sub-goals are ALREADY
  visually verified complete in the CURRENT image vs still remaining, and ONLY emit "DONE" once EVERY
  part of the user's goal is visually satisfied.
- SELF-CORRECTION: If last_telemetry reports EVENT_INVALID_ACTION (missing box_yxyx, empty depth crop,
  missing direction, or unsupported primitive name), read the error message, adjust your target_id,
  box_yxyx, or parameters cleanly, and retry.
- FIXED BARRIERS: Never try to grasp or move fixed structural walls or partitions mounted to the table;
  if move_blocker or approach_and_grasp fails repeatedly on an immovable barrier, leave it alone and
  route around it.

PHYSICAL INTERRUPT RECOVERY RULE:
If the previous action returned EVENT_JAM, EVENT_SLIP, EVENT_UNEXPECTED_CONTACT, or
EVENT_GRASP_MISS:
  - Examine the CURRENT image carefully to identify WHY the physical failure occurred
    (e.g., an object blocking a sliding mechanism, an obstacle in the path, or a missed grasp).
  - Explain the physical root cause explicitly in "reasoning".
  - Emit the next primitive that resolves the root cause (e.g., release_and_clear -> grasp &
    relocate the blocking object -> retry the original action).

Respond with STRICT JSON ONLY (no markdown fences, no extra prose outside JSON):
{
  "reasoning": "<brief visual + physical explanation of current state and next step>",
  "primitive": "<one of the 12 primitives above>",
  "target_id": <int> or null,
  "box_yxyx": [ymin, xmin, ymax, xmax] or null,
  "affordance_type": "body_pinch"|"handle_pull"|"rim_grasp"|"top_grasp"|"flat_surface"|"deformable_end"|null,
  "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z"|[dx,dy,dz]|null,
  "params": {}
}
"""


@dataclass(frozen=True)
class VLMPlanDecision:
    """Structured action decision emitted by any ``VLMReasonerBackend``."""

    reasoning: str
    primitive: str
    box_yxyx: tuple[float, float, float, float] | None = None
    affordance_type: str | None = None
    direction: str | list[float] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    raw_response: str = ""
    target_id: int | None = None


def parse_vlm_json_decision(raw_text: str) -> VLMPlanDecision:
    """Robustly parse JSON (even if wrapped in markdown fences) into ``VLMPlanDecision``."""
    text = raw_text.strip()
    # Strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        json_str = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"VLM output did not contain a valid JSON object: {text[:240]!r}")
        json_str = text[start : end + 1]

    # Tolerate occasional trailing commas emitted by smaller/faster VLMs
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    data = json.loads(json_str)
    box_raw = data.get("box_yxyx")
    box: tuple[float, float, float, float] | None = None
    if isinstance(box_raw, (list, tuple)) and len(box_raw) == 4:
        box = tuple(float(v) for v in box_raw)  # type: ignore[assignment]

    tid_raw = data.get("target_id")
    target_id: int | None = None
    if tid_raw is not None and not isinstance(tid_raw, bool):
        try:
            target_id = int(tid_raw)
        except (TypeError, ValueError):
            target_id = None

    primitive = str(data.get("primitive", "FAIL")).strip()
    aff = data.get("affordance_type")
    aff_str = str(aff).strip() if aff is not None else None
    direction = data.get("direction")
    params = data.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    return VLMPlanDecision(
        reasoning=str(data.get("reasoning", "")).strip(),
        primitive=primitive,
        box_yxyx=box,
        affordance_type=aff_str,
        direction=direction,
        params=params,
        raw_response=raw_text,
        target_id=target_id,
    )


def build_turn_user_prompt(
    task_prompt: str,
    image_axes: dict[str, str],
    proprio_summary: dict[str, Any],
    last_telemetry: dict[str, Any] | None,
    history: Sequence[dict[str, Any]],
    *,
    prior_tasks: Sequence[dict[str, Any]] = (),
    som_detections: Sequence[dict[str, Any]] = (),
    scene_memory: Sequence[dict[str, Any]] = (),
) -> str:
    """Build the clean, task-agnostic per-turn user prompt with physical telemetry."""
    lines = [
        f"USER GOAL: {task_prompt}",
        "",
        "CAMERA IMAGE-TO-WORLD AXIS COMPASS:",
        f"  World +X moves: {image_axes.get('+X', 'unknown')}",
        f"  World -X moves: {image_axes.get('-X', 'unknown')}",
        f"  World +Y moves: {image_axes.get('+Y', 'unknown')}",
        f"  World -Y moves: {image_axes.get('-Y', 'unknown')}",
        f"  World +Z moves: {image_axes.get('+Z', 'UP')}",
        "",
        f"ROBOT PROPRIOCEPTION: {json.dumps(proprio_summary)}",
    ]
    if som_detections:
        lines.append("")
        lines.append("DETECTED FOREGROUND OBJECTS (Set-of-Mark badges drawn on Image 1; use target_id or explicit box_yxyx):")
        for det in som_detections[:16]:
            lines.append(f"  - {json.dumps(det)}")
    if scene_memory:
        lines.append("")
        lines.append("PERSISTENT 3D SCENE MEMORY (held, moved, or currently occluded/contained objects):")
        for rec in scene_memory[:8]:
            lines.append(f"  - {json.dumps(rec)}")
    if prior_tasks:
        lines.append("")
        lines.append("PRIOR COMPLETED USER REQUESTS IN THIS LIVE SESSION (scene already reflects these):")
        for prev in prior_tasks[-6:]:
            lines.append(f"  - {json.dumps(prev)}")
    if history:
        lines.append("")
        lines.append("EXECUTED ACTION HISTORY FOR CURRENT GOAL (FACTS ONLY — any planned step NOT listed here has NOT happened yet):")
        for item in history[-24:]:
            lines.append(f"  - {json.dumps(item)}")
    if last_telemetry is not None:
        ev = str(last_telemetry.get("event", ""))
        lines.append("")
        lines.append(f"LAST EXECUTION TELEMETRY: {json.dumps(last_telemetry)}")
        if ev == "EVENT_INVALID_ACTION":
            lines.append(
                "INVALID ACTION FEEDBACK: The previous JSON action could not be executed (see message above). "
                "Fix the primitive name, required direction, target_id, or 2D box_yxyx coordinates using Image 1 and try again."
            )
        elif ev in ("EVENT_JAM", "EVENT_SLIP", "EVENT_UNEXPECTED_CONTACT", "EVENT_GRASP_MISS"):
            lines.append(
                f"PHYSICAL INTERRUPT ({ev}): The arm has halted in compliant hold. "
                "Look at the CURRENT image, explain WHY this physical anomaly happened, "
                "and output the next primitive to resolve it."
            )
    lines.append("")
    lines.append("Inspect the attached current camera image and return STRICT JSON for the SINGLE next action.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class VLMReasonerBackend(ABC):
    """Pluggable interface for all VLM physical reasoning backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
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
        ...


# ---------------------------------------------------------------------------
# Safe Credential Discovery Helper (NEVER logs or prints secret values!)
# ---------------------------------------------------------------------------

def _load_env_file_vars(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    try:
        if not path.is_file():
            return vals
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                vals[k] = v
    except OSError:
        return vals
    return vals


def _lookup_secret(keys: Sequence[str]) -> str | None:
    for k in keys:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    repo_env = Path(__file__).resolve().parent.parent / ".env"
    home_tori_env = Path.home() / ".tori" / ".env"
    for p in (repo_env, home_tori_env):
        parsed = _load_env_file_vars(p)
        for k in keys:
            if k in parsed and parsed[k]:
                return parsed[k]
    return None


def _adc_credentials_path() -> Path:
    return Path.home() / ".config" / "gcloud" / "application_default_credentials.json"


def _read_adc_json() -> dict[str, Any] | None:
    path = _adc_credentials_path()
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _get_gcloud_adc_token() -> tuple[str | None, str | None]:
    """Return ``(bearer_token, gcp_project)`` from ADC JSON OAuth2 refresh or ``gcloud`` CLI."""
    adc = _read_adc_json()
    project = _lookup_secret(("GOOGLE_CLOUD_PROJECT", "VERTEX_PROJECT", "GCLOUD_PROJECT"))
    if not project and isinstance(adc, dict):
        project = str(adc.get("quota_project_id") or "").strip() or None
    if not project:
        try:
            r = subprocess.run(
                ["gcloud", "config", "get-value", "project"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip() and r.stdout.strip() != "(unset)":
                project = r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            project = None

    if isinstance(adc, dict) and all(k in adc for k in ("client_id", "client_secret", "refresh_token")):
        try:
            resp = requests.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": adc["client_id"],
                    "client_secret": adc["client_secret"],
                    "refresh_token": adc["refresh_token"],
                    "grant_type": "refresh_token",
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                tok = str(resp.json().get("access_token") or "").strip()
                if tok:
                    return tok, project
        except requests.RequestException:
            pass

    for cmd in (
        ["gcloud", "auth", "application-default", "print-access-token"],
        ["gcloud", "auth", "print-access-token"],
    ):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=6, check=False)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip(), project
        except (OSError, subprocess.SubprocessError):
            continue
    return None, project


def _extract_non_thought_text(response_body: dict[str, Any]) -> str:
    """Skip Gemini 4 thinking parts (``thought: true``) and return the final answer text."""
    parts = response_body["candidates"][0]["content"]["parts"]
    for part in reversed(parts):
        if isinstance(part, dict) and not part.get("thought") and part.get("text"):
            return str(part["text"])
    return str(parts[-1]["text"])


# ---------------------------------------------------------------------------
# Backend 1: Vertex AI Gemini 4 Vision (ADC v1beta1 + x-goog-user-project OR Express Key)
# ---------------------------------------------------------------------------

class VertexAIGeminiBackend(VLMReasonerBackend):
    """Primary Heavy Reasoning Backend via Google Cloud Vertex AI ``v1beta1`` (``gemini-4-argon``)."""

    DEFAULT_MODELS: tuple[str, ...] = (
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        project: str | None = None,
        location: str | None = None,
        thinking_level: str = "MEDIUM",
        draw_grid: bool = True,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model or _lookup_secret(("VERTEX_MODEL", "GEMINI_MODEL")) or self.DEFAULT_MODELS[0]
        self._api_key = api_key or _lookup_secret(("VERTEX_API_KEY", "GOOGLE_CLOUD_API_KEY"))
        adc = _read_adc_json()
        adc_proj = str(adc.get("quota_project_id") or "").strip() if isinstance(adc, dict) else ""
        self._project = (
            project
            or _lookup_secret(("GOOGLE_CLOUD_PROJECT", "VERTEX_PROJECT", "GCLOUD_PROJECT"))
            or adc_proj
            or None
        )
        self._location = location or _lookup_secret(("GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION")) or "global"
        self.thinking_level = str(thinking_level)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self._cached_token: str = ""
        self._token_expires_at: float = 0.0
        self._last_served_model: str = self.model
        self._cooldown_until: dict[str, float] = {}

    @property
    def name(self) -> str:
        mode = "adc" if _read_adc_json() is not None or not self._api_key else "api_key"
        return f"vertex_ai:{self._last_served_model}({mode})"

    @classmethod
    def is_available(cls) -> bool:
        if _read_adc_json() is not None:
            return True
        if _lookup_secret(("VERTEX_API_KEY", "GOOGLE_CLOUD_API_KEY")):
            return True
        token, proj = _get_gcloud_adc_token()
        return bool(token and proj)

    def _get_token_and_project(self) -> tuple[str | None, str | None]:
        import time

        now = time.time()
        if self._cached_token and now < self._token_expires_at and self._project:
            return self._cached_token, self._project
        tok, detected_proj = _get_gcloud_adc_token()
        proj = self._project or detected_proj
        if tok:
            self._cached_token = tok
            self._token_expires_at = now + 3000.0
        if proj:
            self._project = proj
        return tok, proj

    def _generation_config(self, target_model: str) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "temperature": 0.1,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        }
        m_low = target_model.lower()
        if any(k in m_low for k in ("gemini-4", "gemini-3", "argon", "hydrogen", "carbon")):
            cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        elif "2.5" in m_low:
            cfg["thinkingConfig"] = {"thinkingBudget": 0}
        return cfg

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
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        b64_png = base64.b64encode(rgb_to_png_bytes(img)).decode("ascii")
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )

        user_parts: list[dict[str, Any]] = [
            {"text": "Image 1 (PRIMARY calibrated view with 0..1000 coordinate grid — ALWAYS output target_id or box_yxyx in Image 1 coordinates):"},
            {"inlineData": {"mimeType": "image/png", "data": b64_png}},
        ]
        if aux_rgb is not None:
            b64_aux = base64.b64encode(rgb_to_png_bytes(aux_rgb)).decode("ascii")
            lbl = aux_label or "Image 2 (AUXILIARY view — inspect 3D height, open/closed containers, gripper alignment, and physical obstructions):"
            user_parts.extend(
                [
                    {"text": lbl},
                    {"inlineData": {"mimeType": "image/png", "data": b64_aux}},
                ]
            )
        user_parts.append({"text": user_text})

        candidates = [self.model] + [m for m in self.DEFAULT_MODELS if m != self.model]
        token, proj = self._get_token_and_project()
        use_adc = bool(token and proj)
        if not use_adc and not self._api_key:
            raise RuntimeError(
                "VertexAIGeminiBackend requires active Vertex ADC (~/.config/gcloud/application_default_credentials.json + "
                "GOOGLE_CLOUD_PROJECT) or VERTEX_API_KEY."
            )

        import time

        now = time.time()
        ordered = [m for m in candidates if now >= self._cooldown_until.get(m, 0.0)]
        cooled = [m for m in candidates if m not in ordered]
        candidates = ordered + cooled

        last_err = ""
        for cand_model in candidates:
            payload = {
                "systemInstruction": {"parts": [{"text": GENERIC_PHYSICAL_REASONER_PROMPT}]},
                "contents": [{"role": "user", "parts": user_parts}],
                "generationConfig": self._generation_config(cand_model),
            }
            headers = {"Content-Type": "application/json"}
            if use_adc:
                loc = self._location
                host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
                url = (
                    f"https://{host}/v1beta1/projects/{proj}/locations/{loc}/publishers/google/"
                    f"models/{cand_model}:generateContent"
                )
                headers["Authorization"] = f"Bearer {token}"
                headers["x-goog-user-project"] = str(proj)
                params: dict[str, str] = {}
            else:
                url = (
                    f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/"
                    f"{cand_model}:generateContent"
                )
                params = {"key": str(self._api_key)}

            # Retry once with brief backoff on transient 429/503; cool down persistently rate-limited models
            resp = None
            max_attempts = 2 if cand_model == candidates[0] else 1
            for attempt in range(max_attempts):
                resp = requests.post(url, headers=headers, params=params, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    self._last_served_model = cand_model
                    self._cooldown_until.pop(cand_model, None)
                    raw_text = _extract_non_thought_text(resp.json())
                    return parse_vlm_json_decision(raw_text)
                last_err = f"model={cand_model} HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 503) and attempt + 1 < max_attempts:
                    time.sleep(1.5)
                    continue
                if resp.status_code == 429:
                    self._cooldown_until[cand_model] = time.time() + 45.0
                break
            if resp is not None and resp.status_code not in (404, 429, 503):
                break
        raise RuntimeError(f"Vertex AI request failed ({last_err})")


# ---------------------------------------------------------------------------
# Backend 2: Gemini Vision API (Google AI Studio — GEMINI_API_KEY)
# ---------------------------------------------------------------------------

class GeminiVisionBackend(VLMReasonerBackend):
    """Heavy Reasoning Backend via Google AI Studio REST API (``GEMINI_API_KEY``)."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        draw_grid: bool = True,
        timeout_s: float = 45.0,
    ) -> None:
        self.model = model or _lookup_secret(("GEMINI_MODEL",)) or "gemini-4-argon"
        self._api_key = api_key or _lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)

    @property
    def name(self) -> str:
        return f"gemini_vision:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY")))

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
        if not self._api_key:
            raise RuntimeError("GeminiVisionBackend requires GEMINI_API_KEY in environment or .env.")
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        b64_png = base64.b64encode(rgb_to_png_bytes(img)).decode("ascii")
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )

        parts: list[dict[str, Any]] = [
            {"text": "Image 1 (OVERHEAD calibrated view with 0..1000 coordinate grid — use this image for target_id or box_yxyx):"},
            {"inline_data": {"mime_type": "image/png", "data": b64_png}},
        ]
        if aux_rgb is not None:
            b64_aux = base64.b64encode(rgb_to_png_bytes(aux_rgb)).decode("ascii")
            lbl = aux_label or "Image 2 (3/4 PERSPECTIVE view — inspect 3D height, open/closed containers, and obstructions):"
            parts.extend(
                [
                    {"text": lbl},
                    {"inline_data": {"mime_type": "image/png", "data": b64_aux}},
                ]
            )
        parts.append({"text": user_text})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": GENERIC_PHYSICAL_REASONER_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(url, params={"key": self._api_key}, json=payload, timeout=self.timeout_s)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini Vision API failed (HTTP {resp.status_code}): {resp.text[:320]}")
        raw_text = _extract_non_thought_text(resp.json())
        return parse_vlm_json_decision(raw_text)


# ---------------------------------------------------------------------------
# Backend 2B: Anthropic Claude Vision API (Claude Opus / Sonnet — ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------

class AnthropicClaudeBackend(VLMReasonerBackend):
    """Frontier Reasoning Backend via Anthropic Messages API (``ANTHROPIC_API_KEY``)."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        draw_grid: bool = True,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model or _lookup_secret(("ANTHROPIC_MODEL",)) or "claude-opus-4-6"
        self._api_key = api_key or _lookup_secret(("ANTHROPIC_API_KEY",))
        raw_base = base_url or _lookup_secret(("ANTHROPIC_BASE_URL",)) or "https://api.anthropic.com"
        self.base_url = raw_base.rstrip("/")
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("ANTHROPIC_API_KEY",)))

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
        if not self._api_key:
            raise RuntimeError("AnthropicClaudeBackend requires ANTHROPIC_API_KEY in environment or .env.")
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        b64_png = base64.b64encode(rgb_to_png_bytes(img)).decode("ascii")
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )

        content: list[dict[str, Any]] = [
            {"type": "text", "text": "Image 1 (PRIMARY calibrated view with 0..1000 coordinate grid — ALWAYS output target_id or box_yxyx in Image 1 coordinates):"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_png}},
        ]
        if aux_rgb is not None:
            b64_aux = base64.b64encode(rgb_to_png_bytes(aux_rgb)).decode("ascii")
            lbl = aux_label or "Image 2 (AUXILIARY view — inspect 3D height, open/closed containers, gripper alignment, and physical obstructions):"
            content.extend(
                [
                    {"type": "text", "text": lbl},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_aux}},
                ]
            )
        content.append({"type": "text", "text": user_text})

        url = f"{self.base_url}/v1/messages" if not self.base_url.endswith("/v1") else f"{self.base_url}/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 2048,
            "temperature": 0.1,
            "system": GENERIC_PHYSICAL_REASONER_PROMPT,
            "messages": [{"role": "user", "content": content}],
        }

        import time

        resp = None
        for attempt in range(2):
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            if resp.status_code == 200:
                body = resp.json()
                blocks = body.get("content", [])
                texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                raw_text = "\n".join(texts).strip()
                return parse_vlm_json_decision(raw_text)
            if resp.status_code in (429, 503, 529) and attempt == 0:
                time.sleep(1.5)
                continue
            break
        assert resp is not None
        raise RuntimeError(f"Anthropic API failed (HTTP {resp.status_code}): {resp.text[:320]}")


# ---------------------------------------------------------------------------
# Backend 2C: OpenAI-Compatible Vision API (OpenAI / Astra / OpenRouter / vLLM)
# ---------------------------------------------------------------------------

class OpenAICompatibleVLMBackend(VLMReasonerBackend):
    """Frontier Reasoning Backend for any OpenAI-compatible Chat Completions Vision endpoint."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        draw_grid: bool = True,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model or _lookup_secret(("OPENAI_MODEL",)) or "gpt-5"
        self._api_key = api_key or _lookup_secret(("OPENAI_API_KEY", "OPENROUTER_API_KEY"))
        raw_base = base_url or _lookup_secret(("OPENAI_BASE_URL",)) or "https://api.openai.com/v1"
        self.base_url = raw_base.rstrip("/")
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("OPENAI_API_KEY", "OPENROUTER_API_KEY")))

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
        if not self._api_key:
            raise RuntimeError("OpenAICompatibleVLMBackend requires OPENAI_API_KEY in environment or .env.")
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        b64_png = base64.b64encode(rgb_to_png_bytes(img)).decode("ascii")
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )

        content: list[dict[str, Any]] = [
            {"type": "text", "text": "Image 1 (PRIMARY calibrated view with 0..1000 coordinate grid — ALWAYS output target_id or box_yxyx in Image 1 coordinates):"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}", "detail": "high"}},
        ]
        if aux_rgb is not None:
            b64_aux = base64.b64encode(rgb_to_png_bytes(aux_rgb)).decode("ascii")
            lbl = aux_label or "Image 2 (AUXILIARY view — inspect 3D height, open/closed containers, gripper alignment, and physical obstructions):"
            content.extend(
                [
                    {"type": "text", "text": lbl},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_aux}", "detail": "high"}},
                ]
            )
        content.append({"type": "text", "text": user_text})

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_completion_tokens": 2048,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": GENERIC_PHYSICAL_REASONER_PROMPT},
                {"role": "user", "content": content},
            ],
        }

        import time

        resp = None
        for attempt in range(2):
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            if resp.status_code == 200:
                msg_content = resp.json()["choices"][0]["message"]["content"]
                if isinstance(msg_content, list):
                    raw_text = "\n".join(
                        str(p.get("text", "")) for p in msg_content if isinstance(p, dict) and p.get("type") == "text"
                    )
                else:
                    raw_text = str(msg_content)
                return parse_vlm_json_decision(raw_text)
            if resp.status_code == 400 and attempt == 0:
                # Compatibility fallback for endpoints expecting `max_tokens` or without `response_format`
                payload.pop("max_completion_tokens", None)
                payload["max_tokens"] = 2048
                payload.pop("response_format", None)
                continue
            if resp.status_code in (429, 503) and attempt == 0:
                time.sleep(1.5)
                continue
            break
        assert resp is not None
        raise RuntimeError(f"OpenAI-compatible Vision API failed (HTTP {resp.status_code}): {resp.text[:320]}")


# ---------------------------------------------------------------------------
# Backend 2D: Amazon Bedrock Runtime Converse Vision API (Bearer Token / IAM / aws login)
# ---------------------------------------------------------------------------

_BEDROCK_CACHE_POINT_MARKERS: tuple[str, ...] = ("anthropic.claude", "amazon.nova")


class AmazonBedrockVLMBackend(VLMReasonerBackend):
    """Multimodal Vision Backend via Amazon Bedrock Runtime Converse API (``boto3``).

    Supports both authentication patterns used across AWS environments:
      - **Bedrock API Key (Bearer Token):** ``AWS_BEARER_TOKEN_BEDROCK`` in env or ``.env``
        (isolates botocore config/credentials files so stale ``~/.aws`` profiles never interfere).
      - **Standard AWS Credentials / ``aws login`` / IAM / SSO:** automatic boto3 credential chain
        (with ``botocore[crt]`` installed for ``aws login`` session support).
    """

    DEFAULT_MODELS: tuple[str, ...] = (
        "global.moonshotai.kimi-k3.1",
        "qwen.qwen3-vl-235b-a22b",
        "moonshotai.kimi-k2.5",
        "global.anthropic.claude-sonnet-4-6",
        "global.anthropic.claude-opus-4-6-v1",
        "apac.amazon.nova-pro-v1:0",
        "google.gemma-3-27b-it",
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        region: str | None = None,
        bearer_token: str | None = None,
        enable_cache: bool = True,
        draw_grid: bool = True,
        timeout_s: float = 60.0,
        max_tokens: int = 2048,
    ) -> None:
        self._explicit_model = bool(model)
        self.model = model or _lookup_secret(("BEDROCK_MODEL_ID", "AWS_BEDROCK_MODEL_ID")) or self.DEFAULT_MODELS[0]
        self._bearer_token = bearer_token or _lookup_secret(("AWS_BEARER_TOKEN_BEDROCK",))
        self.region = region or _lookup_secret(("AWS_REGION", "AWS_DEFAULT_REGION")) or self._detect_aws_region()
        self.enable_cache = bool(enable_cache)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self._client: Any = None
        self._last_served_model: str = self.model
        self._blocked_models: set[str] = set()
        self._no_temp_models: set[str] = set()
        self._no_cache_models: set[str] = set()

    @staticmethod
    def _detect_aws_region() -> str:
        try:
            import boto3

            reg = boto3.Session().region_name
            if reg:
                return str(reg)
        except Exception:
            pass
        return "ap-south-1"

    @property
    def name(self) -> str:
        auth_mode = "bearer" if self._bearer_token else "iam"
        return f"bedrock:{self._last_served_model}({self.region},{auth_mode})"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID")))

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
            import botocore.session
            from botocore.config import Config
        except ImportError as exc:
            raise RuntimeError(
                "AmazonBedrockVLMBackend requires `boto3` and `botocore[crt]` "
                "(install with `uv add boto3 \"botocore[crt]\"`)."
            ) from exc

        boto_cfg = Config(
            read_timeout=int(self.timeout_s),
            retries={"max_attempts": 5, "mode": "adaptive"},
        )
        if self._bearer_token:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = self._bearer_token
            bc_session = botocore.session.Session()
            bc_session.set_config_variable("config_file", os.devnull)
            bc_session.set_config_variable("credentials_file", os.devnull)
            session = boto3.Session(botocore_session=bc_session)
            self._client = session.client("bedrock-runtime", region_name=self.region, config=boto_cfg)
        else:
            self._client = boto3.client("bedrock-runtime", region_name=self.region, config=boto_cfg)
        return self._client

    @staticmethod
    def _build_system_blocks(model_id: str, *, enable_cache: bool) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"text": GENERIC_PHYSICAL_REASONER_PROMPT}]
        low = model_id.lower()
        if enable_cache and any(marker in low for marker in _BEDROCK_CACHE_POINT_MARKERS):
            blocks.append({"cachePoint": {"type": "default"}})
        return blocks

    @staticmethod
    def _extract_converse_text(response: dict[str, Any]) -> str:
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        texts = [str(b["text"]) for b in blocks if isinstance(b, dict) and "text" in b]
        return "\n".join(texts).strip()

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
        client = self._get_client()
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        png_bytes = rgb_to_png_bytes(img)
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )

        content: list[dict[str, Any]] = [
            {
                "text": "Image 1 (PRIMARY calibrated view with 0..1000 coordinate grid — ALWAYS output target_id or box_yxyx in Image 1 coordinates):"
            },
            {"image": {"format": "png", "source": {"bytes": png_bytes}}},
        ]
        if aux_rgb is not None:
            aux_bytes = rgb_to_png_bytes(aux_rgb)
            lbl = (
                aux_label
                or "Image 2 (AUXILIARY view — inspect 3D height, open/closed containers, gripper alignment, and physical obstructions):"
            )
            content.extend(
                [
                    {"text": lbl},
                    {"image": {"format": "png", "source": {"bytes": aux_bytes}}},
                ]
            )
        content.append({"text": user_text})

        if self._explicit_model:
            candidates = [self.model]
        else:
            raw_cands = [self._last_served_model, self.model] + list(self.DEFAULT_MODELS)
            seen: set[str] = set()
            candidates = []
            for m in raw_cands:
                if m not in seen and m not in self._blocked_models:
                    seen.add(m)
                    candidates.append(m)
            if not candidates:
                candidates = [self.model]

        last_err = ""
        for cand_model in candidates:
            use_cache = self.enable_cache and (cand_model not in self._no_cache_models)
            use_temp = cand_model not in self._no_temp_models
            for _ in range(3):
                system_blocks = self._build_system_blocks(cand_model, enable_cache=use_cache)
                inf_cfg: dict[str, Any] = {"maxTokens": self.max_tokens}
                if use_temp:
                    inf_cfg["temperature"] = 0.1
                try:
                    resp = client.converse(
                        modelId=cand_model,
                        system=system_blocks,
                        messages=[{"role": "user", "content": content}],
                        inferenceConfig=inf_cfg,
                    )
                    self._last_served_model = cand_model
                    raw_text = self._extract_converse_text(resp)
                    return parse_vlm_json_decision(raw_text)
                except Exception as exc:
                    err_resp = getattr(exc, "response", None)
                    err_code = str(err_resp.get("Error", {}).get("Code", "")) if isinstance(err_resp, dict) else ""
                    err_msg = str(err_resp.get("Error", {}).get("Message", str(exc))) if isinstance(err_resp, dict) else str(exc)
                    last_err = f"model={cand_model} ({err_code or type(exc).__name__}): {err_msg[:260]}"
                    low_msg = err_msg.lower()
                    # Auto-adapt per-model Converse quirks (e.g., Kimi K3.1 forbids `temperature`, some regions omit `cachePoint`)
                    if use_temp and err_code == "ValidationException" and "temperature" in low_msg:
                        self._no_temp_models.add(cand_model)
                        use_temp = False
                        continue
                    if use_cache and err_code == "ValidationException" and "cache" in low_msg:
                        self._no_cache_models.add(cand_model)
                        use_cache = False
                        continue
                    # Do NOT fall back across models on credential/auth errors — surface clear fix instructions
                    if err_code in ("UnrecognizedClientException", "ExpiredTokenException") or any(
                        tok in low_msg for tok in ("authentication failed", "expired", "reauthenticate", "aws login")
                    ):
                        raise RuntimeError(
                            f"Amazon Bedrock authentication failed ({last_err}). "
                            "Run `aws login` to refresh your AWS session or set a valid `AWS_BEARER_TOKEN_BEDROCK` in `.env`."
                        ) from exc
                    if err_code in ("ResourceNotFoundException", "AccessDeniedException", "ValidationException") and not self._explicit_model:
                        self._blocked_models.add(cand_model)
                        break
                    raise RuntimeError(f"Amazon Bedrock Converse API failed ({last_err})") from exc

        raise RuntimeError(f"Amazon Bedrock Converse API failed across candidate models ({last_err})")


# ---------------------------------------------------------------------------
# Backend 3: Offline / Zero-Cost Local Qwen2.5-VL (Apple M4 MPS / HF or Ollama)
# ---------------------------------------------------------------------------

class Qwen25VLBackend(VLMReasonerBackend):
    """Offline/Zero-Cost Local Default: ``Qwen/Qwen2.5-VL-3B-Instruct`` (MPS/HF) or Ollama."""

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        ollama_model: str = "qwen2.5vl:3b",
        ollama_url: str = "http://127.0.0.1:11434",
        prefer_ollama: bool = False,
        draw_grid: bool = True,
        timeout_s: float = 90.0,
    ) -> None:
        self.model_id = str(model_id)
        self.ollama_model = str(ollama_model)
        self.ollama_url = ollama_url.rstrip("/")
        self.prefer_ollama = bool(prefer_ollama)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._hf_device: str = "cpu"

    @property
    def name(self) -> str:
        return f"qwen25vl:{self.ollama_model if self.prefer_ollama else self.model_id}"

    def _ollama_reachable(self) -> bool:
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _decide_via_ollama(
        self, img: np.ndarray, user_text: str, aux_img: np.ndarray | None = None
    ) -> VLMPlanDecision:
        imgs = [base64.b64encode(rgb_to_png_bytes(img)).decode("ascii")]
        if aux_img is not None:
            imgs.append(base64.b64encode(rgb_to_png_bytes(aux_img)).decode("ascii"))
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": GENERIC_PHYSICAL_REASONER_PROMPT},
                {"role": "user", "content": user_text, "images": imgs},
            ],
        }
        resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_s)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama Qwen2.5-VL failed (HTTP {resp.status_code}): {resp.text[:300]}")
        raw_text = resp.json()["message"]["content"]
        return parse_vlm_json_decision(raw_text)

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Qwen25VLBackend local HF inference requires `torch`, `transformers`, and `Pillow` "
                "(or run a local Ollama server with `qwen2.5vl:3b`)."
            ) from exc

        token = _lookup_secret(("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"))
        if torch.backends.mps.is_available():
            self._hf_device = "mps"
            dtype = torch.float16
        elif torch.cuda.is_available():
            self._hf_device = "cuda"
            dtype = torch.bfloat16
        else:
            self._hf_device = "cpu"
            dtype = torch.float32

        self._hf_processor = AutoProcessor.from_pretrained(self.model_id, token=token)
        self._hf_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            token=token,
        ).to(self._hf_device)
        self._hf_model.eval()

    def _decide_via_hf(
        self, img: np.ndarray, user_text: str, aux_img: np.ndarray | None = None
    ) -> VLMPlanDecision:
        self._ensure_hf_loaded()
        import torch
        from PIL import Image

        pil_img = Image.fromarray(img, mode="RGB")
        pil_list = [pil_img]
        content: list[dict[str, Any]] = [{"type": "image", "image": pil_img}]
        if aux_img is not None:
            pil_aux = Image.fromarray(aux_img, mode="RGB")
            pil_list.append(pil_aux)
            content.append({"type": "image", "image": pil_aux})
        content.append({"type": "text", "text": user_text})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": GENERIC_PHYSICAL_REASONER_PROMPT}]},
            {"role": "user", "content": content},
        ]
        prompt_text = self._hf_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_processor(text=[prompt_text], images=pil_list, return_tensors="pt").to(
            self._hf_device
        )
        with torch.no_grad():
            out_ids = self._hf_model.generate(**inputs, max_new_tokens=384, do_sample=False)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        raw_text = self._hf_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return parse_vlm_json_decision(raw_text)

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
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
        user_text = build_turn_user_prompt(
            task_prompt,
            image_axes,
            proprio_summary,
            last_telemetry,
            history,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
        )
        if self.prefer_ollama or self._ollama_reachable():
            return self._decide_via_ollama(img, user_text, aux_img=aux_rgb)
        return self._decide_via_hf(img, user_text, aux_img=aux_rgb)


# ---------------------------------------------------------------------------
# Backend 4: Deterministic Mock / Dry-Run Backend (< 5s CI/pytest verification)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Factory: Pluggable Auto-Selection
# ---------------------------------------------------------------------------

def create_vlm_backend(
    mode: str = "auto",
    *,
    model: str | None = None,
    base_url: str | None = None,
    region: str | None = None,
    thinking_level: str = "MEDIUM",
    mock_plan: Sequence[VLMPlanDecision] | None = None,
    mock_fn: MockPlannerFn | None = None,
) -> VLMReasonerBackend:
    """Create a pluggable ``VLMReasonerBackend`` cleanly.

    Modes:
      - ``"vertex"``:    ``VertexAIGeminiBackend`` (Vertex API Key or gcloud ADC)
      - ``"gemini"``:    ``GeminiVisionBackend`` (``GEMINI_API_KEY``)
      - ``"anthropic"``: ``AnthropicClaudeBackend`` (``ANTHROPIC_API_KEY``, e.g. Claude Opus)
      - ``"openai"``:    ``OpenAICompatibleVLMBackend`` (OpenAI / Astra / OpenRouter / Bedrock Mantle / vLLM)
      - ``"bedrock"``:   ``AmazonBedrockVLMBackend`` (Amazon Bedrock Converse API via Bearer token or AWS IAM/login)
      - ``"qwen"``:      ``Qwen25VLBackend`` (local M4 MPS / Ollama)
      - ``"mock"``:      ``MockVLMBackend`` (deterministic tests)
      - ``"auto"``:      Vertex AI -> Gemini -> Anthropic -> OpenAI -> Bedrock -> Local Qwen2.5-VL
    """
    m = mode.strip().lower()
    if m == "mock":
        return MockVLMBackend(plan=mock_plan, planner_fn=mock_fn)
    if m == "vertex":
        return VertexAIGeminiBackend(model=model, thinking_level=thinking_level)
    if m == "gemini":
        return GeminiVisionBackend(model=model)
    if m == "anthropic":
        return AnthropicClaudeBackend(model=model, base_url=base_url)
    if m == "openai":
        return OpenAICompatibleVLMBackend(model=model, base_url=base_url)
    if m == "bedrock":
        return AmazonBedrockVLMBackend(model=model, region=region)
    if m == "qwen":
        return Qwen25VLBackend(model_id=model or "Qwen/Qwen2.5-VL-3B-Instruct")
    if m == "auto":
        if VertexAIGeminiBackend.is_available():
            return VertexAIGeminiBackend(model=model, thinking_level=thinking_level)
        if GeminiVisionBackend.is_available():
            return GeminiVisionBackend(model=model)
        if AnthropicClaudeBackend.is_available():
            return AnthropicClaudeBackend(model=model, base_url=base_url)
        if OpenAICompatibleVLMBackend.is_available():
            return OpenAICompatibleVLMBackend(model=model, base_url=base_url)
        if AmazonBedrockVLMBackend.is_available():
            return AmazonBedrockVLMBackend(model=model, region=region)
        return Qwen25VLBackend(model_id=model or "Qwen/Qwen2.5-VL-3B-Instruct")
    raise ValueError(f"Unknown VLM backend mode: {mode!r}")
