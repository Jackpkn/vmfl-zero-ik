"""Task-agnostic physical reasoning system prompt, plan schema, and JSON parser."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Sequence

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
   Optional: "direction": "+x"|"-x"|"+y"|"-y"|"+z"|"-z" or [dx,dy,dz] (preferred jaw pinch axis / clutter-clearing tilt),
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
   verified unobstructed flat target surface with 2 N touch-down release. Set "invert": true
   to cleanly flip the held cup/mug/object 180 degrees upside down in unobstructed high hover
   and place it inverted onto a clear surface without collisions.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (target placement surface;
             or set "params": {"use_free_slot": true} to place onto the onboard verified clear spot),
             "affordance_type": "flat_surface"
   Optional: "params": {"upright_lock": true, "touchdown_force": 2.0, "release_on_place": true,
                        "allow_stacking": false, "use_free_slot": false, "invert": false}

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
   Move, fold, or drape a currently held flexible cloth/garment edge or strand smoothly along a
   parabolic fold arc onto a target zone with tension protection (use after grasping "deformable_end").
   To fold a cloth/towel in half: first call "approach_and_grasp" with "affordance_type": "deformable_end"
   and a tight "box_yxyx" on ONE edge/hem (or "direction" pointing toward that end), then call
   "deformable_route" with "box_yxyx" on the OPPOSITE edge/hem.
   Required: ("target_id": <int> OR "box_yxyx": [ymin, xmin, ymax, xmax]) (destination target),
             "affordance_type": "flat_surface",
             "params": {"drape_clearance_m": 0.085, "max_tension_n": 9.0}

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
- INVERTING / FLIPPING OBJECTS UPSIDE DOWN: To invert or flip a cup, mug, glass, bowl, or block
  upside down without colliding with neighbors:
    (1) Grasp the outside body using "approach_and_grasp" with "affordance_type": "body_pinch" or
        "top_grasp" (prefer outside body grasp over "rim_grasp" when inverting).
    (2) Call "guarded_transport_and_place" with "params": {"invert": true, "use_free_slot": true}
        (or provide a clear tabletop "box_yxyx" with "params": {"invert": true} to invert at a
        specific clear spot).
  NEVER use "constrained_hinge" to invert or flip a free tabletop object ("constrained_hinge" is
  strictly for attached hinged doors, lids, and rotary knobs).
- PLACEMENT OCCUPANCY & STABILITY HYGIENE: NEVER place a held object on top of or clipping another
  object/vessel unless the user explicitly asked to stack onto a wide flat support (set
  "params": {"allow_stacking": true} only then). For placing INSIDE a hollow bowl/tub/tray, draw a
  tight "box_yxyx" strictly on that single container (with "target_id": null if two adjacent bowls
  share one SoM badge) — onboard 3D geometry automatically centers on the hollow cavity floor. Before
  placing on a table, visually verify that the destination is genuinely empty with clearance around
  the held object's footprint; when ROBOT PROPRIOCEPTION provides "free_placement_box_yxyx" (a
  3D-verified empty flat spot), prefer it whenever you need an open spot. If
  "guarded_transport_and_place" returns EVENT_UNEXPECTED_CONTACT because the spot is occupied or
  unstable, the object is STILL safely held — pick a clear spot or use "suggested_box_yxyx" from
  telemetry (or move the blocking object first).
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
    (e.g., an object blocking a sliding mechanism, adjacent clutter crowding a grasp, or a missed grasp).
  - Explain the physical root cause explicitly in "reasoning".
  - NO WASTED release_and_clear: Only call "release_and_clear" if you are STILL holding a handle or
    object ("holding_object_likely": true) that you must let go of. If last_telemetry reports
    "holding_after": false and "gripper_open_and_clear": true, the arm is ALREADY open and lifted
    clear in local hover right beside the target — NEVER call "release_and_clear", go straight to
    your corrective grasp or "move_blocker"!
  - If "approach_and_grasp" failed with "retried_orthogonal_yaw": true (both orthogonal overhead jaw
    angles hit adjacent clutter), do NOT repeat the same grasp — call "move_blocker" on the crowding
    neighbor first, then grasp the target cleanly!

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
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        json_str = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"VLM output did not contain a valid JSON object: {text[:240]!r}")
        json_str = text[start : end + 1]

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
    else:
        params = dict(params)
    # Hoist known primitive parameter keys if a VLM accidentally places them at top-level JSON
    _TOP_LEVEL_PARAM_KEYS = (
        "allow_stacking",
        "use_free_slot",
        "invert",
        "upright_lock",
        "touchdown_force",
        "release_on_place",
        "max_grip_force",
        "distance",
        "max_force",
        "release_at_end",
        "hinge_axis",
        "sweep_angle_rad",
        "radius_hint_m",
        "angle_rad",
        "rate",
        "drape_clearance_m",
        "max_tension_n",
        "standoff_m",
        "elev_deg",
        "search_radius_m",
        "insert_depth_m",
    )
    for k in _TOP_LEVEL_PARAM_KEYS:
        if k in data and k not in params and data[k] is not None:
            params[k] = data[k]
    if not params.get("invert") and (
        bool(data.get("flip")) or bool(data.get("upside_down"))
        or bool(params.get("flip")) or bool(params.get("upside_down"))
    ):
        params["invert"] = True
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
