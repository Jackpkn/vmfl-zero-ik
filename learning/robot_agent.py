"""Closed-Loop Robotics Task Execution Engine + Official Gemini 4 Interactions Agent.

Architecture (Zero Hardcoded Objects or Tasks — True See -> Act -> Re-See -> Verify Loop):
  PART 1 — `TaskExecutionEngine` (Deterministic Sensor Verification & Safety Gate):
    - Holds a single-arm lock so two tasks can never collide.
    - Exposes general atomic skills: `observe_scene`, `pick_object`, `place_object`,
      `hover_above`, `set_gripper`, `go_home`.
    - Uses general 3D depth-cloud top-surface clustering (`inspect_3d_target`) to measure
      the true geometric center, object height, grasp height, and stacking surface height
      of ANY object on the workbench (zero hardcoded colors, coordinates, or shapes!).
    - Waits for Franka finger VELOCITIES to settle (never a blind wall-clock sleep!),
      then verifies grasp TWICE:
        1. On table after jaws stop moving (`1.2 <= width_cm <= 7.4` & symmetric).
        2. Mid-air AFTER lifting (`LIFT`) to catch any slip/drop immediately!
    - After EVERY atomic action, waits for a strictly NEW rendered camera frame so Gemini
      visually verifies the actual outcome and self-corrects automatically if needed.

  PART 2 — `run_gemini_interactions_agent` (Official 2026 Gemini Interactions API):
    - Uses `google-genai` (`client.interactions.create` + `previous_interaction_id`).
    - Prioritizes frontier Gemini 4 models (`gemini-4-hydrogen` -> `gemini-4-argon` ->
      `gemini-3.5-flash-lite`) with real `image/jpeg` MIME types.
    - Returns BOTH structured sensor telemetry AND a fresh post-action camera photo inside
      every `function_result`, enabling genuine closed-loop visual verification & retries!
"""

import base64
import json
import math
import os
import threading
import time
from typing import Callable

import numpy as np


# Safe Home pose for Franka Emika Panda above the workbench
HOME_XYZ = (0.554, 0.00, 0.522)

# Atomic, general-purpose tool schemas passed to `client.interactions.create(tools=...)`.
# Every tool returns BOTH real sensor telemetry AND a fresh post-action camera image!
ROBOT_TOOLS_SCHEMA = [
    {
        "type": "function",
        "name": "observe_scene",
        "description": (
            "Captures a fresh live overhead camera photo plus live robot state (end-effector XYZ, "
            "gripper jaw aperture in cm, and whether an object is currently held). Call anytime "
            "you want to inspect the current table state without moving."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "pick_object",
        "description": (
            "General-purpose pick & lift skill for ANY tabletop object at normalized image point "
            "[y, x] (0-1000 scale). Automatically finds the object's 3D center and height using "
            "depth perception, opens jaws, approaches from above, descends to mid-height, closes "
            "gently until finger velocities settle, lifts into the air, and verifies mid-air with "
            "finger encoders whether the object is truly held. Returns sensor verification AND a "
            "fresh post-lift camera photo so you MUST visually confirm the pick succeeded before "
            "calling place_object."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "y": {"type": "integer", "description": "Normalized Y (0=top, 1000=bottom) of object center to pick"},
                "x": {"type": "integer", "description": "Normalized X (0=left, 1000=right) of object center to pick"},
                "label": {"type": "string", "description": "Short name of the object being picked, e.g. 'yellow block'"},
            },
            "required": ["y", "x"],
        },
    },
    {
        "type": "function",
        "name": "place_object",
        "description": (
            "General-purpose place & stack skill: moves the currently held object over normalized "
            "image point [y, x] (0-1000 scale), automatically measures whether the destination is "
            "a flat surface (table/pad) OR another object to stack onto (automatically matching "
            "the support object's center and top height!), lowers gently, releases the jaws, lifts "
            "clear out of view, and returns sensor truth PLUS a fresh post-place camera photo so "
            "you can visually confirm placement/stacking succeeded."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "y": {"type": "integer", "description": "Normalized Y (0=top, 1000=bottom) of placement or stacking target"},
                "x": {"type": "integer", "description": "Normalized X (0=left, 1000=right) of placement or stacking target"},
                "label": {"type": "string", "description": "Short description of destination, e.g. 'top of red cube' or 'green pad'"},
            },
            "required": ["y", "x"],
        },
    },
    {
        "type": "function",
        "name": "hover_above",
        "description": (
            "Moves the robot hand to hover safely above normalized image point [y, x] (0-1000) "
            "without opening/closing the gripper, and returns a fresh camera photo."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "y": {"type": "integer", "description": "Normalized Y (0=top, 1000=bottom)"},
                "x": {"type": "integer", "description": "Normalized X (0=left, 1000=right)"},
                "label": {"type": "string", "description": "Name of point or object to hover over"},
            },
            "required": ["y", "x"],
        },
    },
    {
        "type": "function",
        "name": "set_gripper",
        "description": (
            "Smoothly opens (opened=True) or closes (opened=False) the Franka Hand until fingers "
            "settle, returning the measured jaw aperture in cm and a fresh camera photo."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "opened": {"type": "boolean", "description": "True to open jaws, False to close jaws"},
            },
            "required": ["opened"],
        },
    },
    {
        "type": "function",
        "name": "go_home",
        "description": "Returns the robot arm smoothly to its neutral Home pose above the table and returns a fresh camera photo.",
        "parameters": {"type": "object", "properties": {}},
    },
]


class TaskExecutionEngine:
    """Deterministic robotics runtime safety gate, closed-loop verifier & state machine."""

    def __init__(
        self,
        move_arm_sync: Callable[[float, float, float, float, threading.Event], tuple[bool, str]],
        set_gripper_sync: Callable[[bool], tuple[bool, str]],
        inspect_3d_target: Callable[[int, int, str], dict | None],
        get_camera_snapshot: Callable[[], tuple[bytes, np.ndarray | None, str]],
        get_fresh_camera_snapshot: Callable[[float], tuple[bytes, np.ndarray | None, str]],
        get_gripper_state: Callable[[], tuple[float, float, float, float]],
        get_ee_pos: Callable[[], dict[str, float] | None] | None = None,
    ) -> None:
        self._move_arm_sync = move_arm_sync
        self._set_gripper_sync = set_gripper_sync
        self._inspect_3d_target = inspect_3d_target
        self._get_camera_snapshot = get_camera_snapshot
        self._get_fresh_camera_snapshot = get_fresh_camera_snapshot
        self._get_gripper_state = get_gripper_state
        self._get_ee_pos = get_ee_pos

        self._lock = threading.Lock()
        self._arm_busy = False
        self._cancel_event = threading.Event()
        self._simulate_fault: str | None = None
        self._held_object_height_m: float = 0.05

        self.state: str = "IDLE"
        self.trace: list[str] = []
        self.last_summary: str = "Idle — enter any task prompt or click the camera."
        self.overlay: dict | None = None
        self._task_t0: float = 0.0

    def reset_state_display(self) -> None:
        with self._lock:
            self.overlay = None
            self._held_object_height_m = 0.05
            if not self._arm_busy:
                self.state = "IDLE"
                self.last_summary = "Scene reset — ready for any task."
                self.trace.append("[RESET] Franka Home + tabletop objects restored")

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state,
                "busy": self._arm_busy,
                "summary": self.last_summary,
                "overlay": dict(self.overlay) if self.overlay else None,
                "trace": list(self.trace[-24:]),
            }

    def _set_state(self, new_state: str, note: str | None = None) -> None:
        with self._lock:
            self.state = new_state
            if note:
                dt = time.monotonic() - self._task_t0 if self._task_t0 else 0.0
                self.trace.append(f"[+{dt:4.1f}s {new_state}] {note}")
                self.last_summary = note

    def request_cancel(self) -> dict:
        self._cancel_event.set()
        with self._lock:
            if self._arm_busy:
                self.state = "CANCELING"
                self.trace.append("[CANCELING] Operator requested immediate cancel!")
                return {"ok": True, "message": "Task cancel requested — recovering safely"}
        return {"ok": False, "message": "No running task to cancel"}

    def _check_safe_xyz(self, x: float, y: float, z: float) -> tuple[bool, str]:
        """Hard safety guard: AI hallucinations can NEVER send Franka underground, into its base, or out of reach."""
        dist = math.dist((0.0, 0.0, 0.333), (x, y, z))
        xy_dist = math.hypot(x, y)
        if z < 0.026:
            return False, f"Blocked unsafe z={z:.3f}m (below table safety limit 0.026m)"
        if xy_dist < 0.21:
            return False, f"Blocked self-collision target ({x:.2f}, {y:.2f}) too close to Franka base (r={xy_dist:.2f}m < 0.21m)"
        if dist > 0.81:
            return False, f"Blocked unreachable target ({x:.2f}, {y:.2f}, {z:.2f}) dist={dist:.2f}m > 0.81m"
        return True, "ok"

    def _safe_move(self, state_name: str, x: float, y: float, z: float, timeout_s: float = 10.0) -> tuple[bool, str]:
        if self._cancel_event.is_set():
            return False, "Canceled before motion"
        ok_bounds, reason = self._check_safe_xyz(x, y, z)
        if not ok_bounds:
            self._set_state("SAFETY_BLOCK", reason)
            return False, reason

        self._set_state(state_name, f"Moving arm to ({x:.2f}, {y:.2f}, {z:.2f})")
        if self._simulate_fault == "timeout" and state_name in ("MOVE", "LIFT"):
            self._simulate_fault = None
            return False, "FAULT INJECTED: Motion timeout mid-carry!"

        return self._move_arm_sync(x, y, z, timeout_s, self._cancel_event)

    def _wait_gripper_settle(self, closed: bool, max_wait_s: float = 2.8) -> tuple[float, float, float]:
        """Wait until Franka's fingers physically STOP moving (velocity settle), never blind sleep!

        Returns (f1_m, f2_m, width_cm).
        """
        # Wait at least 0.70s so the smooth 0.60s gripper ramp completes before testing velocity
        t_start = time.monotonic()
        stable_ticks = 0
        f1, f2, v1, v2 = self._get_gripper_state()

        while time.monotonic() - t_start < max_wait_s:
            if self._cancel_event.is_set():
                break
            f1, f2, v1, v2 = self._get_gripper_state()
            width_cm = max(0.0, (f1 + f2) * 100.0)
            elapsed = time.monotonic() - t_start
            if elapsed >= 0.70:
                if not closed and width_cm >= 7.2 and abs(v1) < 0.004 and abs(v2) < 0.004:
                    stable_ticks += 1
                elif closed and abs(v1) < 0.0025 and abs(v2) < 0.0025:
                    stable_ticks += 1
                else:
                    stable_ticks = 0
                if stable_ticks >= 3:
                    break
            time.sleep(0.05)

        return f1, f2, max(0.0, (f1 + f2) * 100.0)

    def _current_sensor_telemetry(self) -> dict:
        f1, f2, _v1, _v2 = self._get_gripper_state()
        width_cm = round(max(0.0, (f1 + f2) * 100.0), 2)
        holding = (1.2 <= width_cm <= 7.2) and (abs(f1 - f2) <= 0.016)
        ee = self._get_ee_pos() if self._get_ee_pos is not None else None
        return {
            "gripper_width_cm": width_cm,
            "holding_object": holding,
            "ee_xyz": ee,
        }

    def _recover_home(self, reason: str) -> None:
        """Safe recovery sequence: open gripper & lift cleanly back to Home pose."""
        self._set_state("RECOVERING", f"Recovering to Home ({reason})")
        self._set_gripper_sync(False)
        recovery_cancel = threading.Event()
        self._move_arm_sync(*HOME_XYZ, 5.0, recovery_cancel)

    # --- General Atomic Tools called by Gemini or Local Mode ---

    def tool_observe_scene(self) -> dict:
        self._set_state("OBSERVE", "Capturing fresh live scene observation + telemetry")
        return {"ok": True, **self._current_sensor_telemetry()}

    def tool_go_home(self) -> dict:
        ok, msg = self._safe_move("HOME", *HOME_XYZ)
        return {"ok": ok, "message": msg, **self._current_sensor_telemetry()}

    def tool_set_gripper(self, opened: bool) -> dict:
        if self._cancel_event.is_set():
            return {"ok": False, "message": "Canceled"}
        self._set_state("GRIPPER", "Opening Franka Hand" if opened else "Closing Franka Hand")
        ok, msg = self._set_gripper_sync(not opened)
        if ok:
            self._wait_gripper_settle(closed=not opened)
        return {"ok": ok, "message": msg, **self._current_sensor_telemetry()}

    def tool_hover_above(self, y: int, x: int, label: str = "target") -> dict:
        with self._lock:
            self.overlay = {"pick": [int(y), int(x)], "place": None, "label": label}
        info = self._inspect_3d_target(int(y), int(x), "pick")
        if info is None:
            return {"ok": False, "message": f"Depth/TF unavailable for pixel [{y}, {x}]"}
        tx, ty, z_top = info["x"], info["y"], info["z_top"]
        hover_z = max(0.18, z_top + 0.14)
        self._set_state("PERCEIVE", f"{label} [{y},{x}] -> 3D ({tx:.2f}, {ty:.2f}, top={z_top:.3f}m)")
        ok, msg = self._safe_move("APPROACH", tx, ty, hover_z)
        return {
            "ok": ok,
            "world_xyz": [round(tx, 3), round(ty, 3), round(z_top, 3)],
            "snapped_object": info["snapped_object"],
            "message": msg,
            **self._current_sensor_telemetry(),
        }

    def tool_pick_object(self, y: int, x: int, label: str = "object") -> dict:
        """Pick ANY tabletop object at [y, x] with 3D top-face centering + double pre/post-lift verification."""
        with self._lock:
            self.overlay = {"pick": [int(y), int(x)], "place": None, "label": label}

        info = self._inspect_3d_target(int(y), int(x), "pick")
        if info is None:
            return {"ok": False, "picked": False, "message": f"Could not project pixel [{y}, {x}] via Depth + TF2"}

        px, py, z_top, grasp_z = info["x"], info["y"], info["z_top"], info["grasp_z"]
        self._set_state(
            "PERCEIVE",
            f"Pick {label}: [{y},{x}] -> ({px:.3f}, {py:.3f}), height={z_top*100:.1f}cm, grasp_z={grasp_z:.3f}m "
            f"(3D snap={'yes' if info['snapped_object'] else 'no'})",
        )
        if not info["snapped_object"]:
            self._set_state(
                "GRASP_MISS",
                f"Depth camera sees flat table (z={z_top*100:.1f}cm) at [{y},{x}] — no raised object found there!",
            )
            return {
                "ok": False,
                "picked": False,
                "snapped_object": False,
                "world_xyz": [round(px, 3), round(py, 3), round(z_top, 3)],
                "message": (
                    f"No raised object detected at [{y}, {x}] (surface height={z_top*100:.1f}cm). "
                    "Inspect the fresh image and pick coordinates directly on the object."
                ),
                **self._current_sensor_telemetry(),
            }

        # Step 1: Open jaws fully & verify open
        ok, msg = self._set_gripper_sync(False)
        if not ok:
            return {"ok": False, "picked": False, "message": msg}
        self._wait_gripper_settle(closed=False, max_wait_s=1.8)

        # Step 2: Approach directly overhead
        approach_z = max(0.19, z_top + 0.14)
        ok, msg = self._safe_move("APPROACH", px, py, approach_z)
        if not ok:
            self._recover_home(f"APPROACH failed: {msg}")
            return {"ok": False, "picked": False, "message": f"Approach failed: {msg}", **self._current_sensor_telemetry()}

        # Step 3: Vertical descent to measured mid-height
        ok, msg = self._safe_move("DESCEND", px, py, grasp_z)
        if not ok:
            self._recover_home(f"DESCEND failed: {msg}")
            return {"ok": False, "picked": False, "message": f"Descend failed: {msg}", **self._current_sensor_telemetry()}

        # Step 4: Smooth close + wait for finger VELOCITY to physically settle!
        self._set_state("GRASP", f"Closing Franka jaws smoothly on {label}...")
        ok, msg = self._set_gripper_sync(True)
        if not ok:
            return {"ok": False, "picked": False, "message": msg}
        f1, f2, pre_width_cm = self._wait_gripper_settle(closed=True, max_wait_s=2.8)

        # Verification #1 (On Table): Did the jaws actually contact an object?
        if pre_width_cm < 1.2 or abs(f1 - f2) > 0.016:
            why = (
                f"jaws closed on empty air (width={pre_width_cm:.1f}cm)"
                if pre_width_cm < 1.2
                else f"asymmetric graze (f1={f1:.3f}m, f2={f2:.3f}m)"
            )
            self._set_state("GRASP_MISS", f"Pre-lift check FAILED: {why}")
            self._set_gripper_sync(False)
            self._wait_gripper_settle(closed=False, max_wait_s=1.5)
            self._safe_move("CLEAR", px, py, approach_z)
            return {
                "ok": False,
                "picked": False,
                "pre_lift_width_cm": round(pre_width_cm, 2),
                "world_xyz": [round(px, 3), round(py, 3), round(z_top, 3)],
                "message": f"Grasp missed ({why}). Look at the fresh image to locate {label} accurately and retry pick_object.",
                **self._current_sensor_telemetry(),
            }

        self._set_state("GRASP_OK", f"Contact detected (width={pre_width_cm:.1f}cm) — lifting to verify hold...")

        # Step 5: Lift straight up into clear view
        lift_z = max(0.25, z_top + 0.18)
        ok, msg = self._safe_move("LIFT", px, py, lift_z)
        if not ok:
            self._recover_home(f"LIFT failed: {msg}")
            return {"ok": False, "picked": False, "message": f"Lift failed: {msg}", **self._current_sensor_telemetry()}

        # Verification #2 (MID-AIR POST-LIFT CHECK!): Confirm object didn't slip out during lift!
        time.sleep(0.30)
        f1_air, f2_air, air_width_cm = self._wait_gripper_settle(closed=True, max_wait_s=1.2)
        if air_width_cm < 1.2 or abs(f1_air - f2_air) > 0.016:
            self._set_state(
                "GRASP_SLIPPED",
                f"Object SLIPPED during lift! Post-lift width={air_width_cm:.1f}cm (empty jaws mid-air)",
            )
            self._set_gripper_sync(False)
            self._wait_gripper_settle(closed=False, max_wait_s=1.2)
            return {
                "ok": False,
                "picked": False,
                "slipped_during_lift": True,
                "post_lift_width_cm": round(air_width_cm, 2),
                "message": (
                    f"{label} slipped out while lifting (mid-air jaw width={air_width_cm:.1f}cm). "
                    "Inspect the fresh photo to see where it sits now and retry pick_object."
                ),
                **self._current_sensor_telemetry(),
            }

        self._held_object_height_m = max(0.035, min(0.12, z_top))
        self._set_state(
            "GRASP_VERIFIED",
            f"VERIFIED {label} held mid-air! (aperture={air_width_cm:.1f}cm, height={z_top*100:.1f}cm)",
        )
        return {
            "ok": True,
            "picked": True,
            "post_lift_width_cm": round(air_width_cm, 2),
            "measured_object_height_cm": round(z_top * 100.0, 1),
            "world_xyz": [round(px, 3), round(py, 3), round(z_top, 3)],
            "message": (
                f"Sensor check verified {label} held mid-air (width={air_width_cm:.1f}cm). "
                "Visually verify in the fresh camera photo before calling place_object."
            ),
            **self._current_sensor_telemetry(),
        }

    def tool_place_object(self, y: int, x: int, label: str = "target") -> dict:
        """Place or stack the held object cleanly at [y, x] using measured surface/object height."""
        with self._lock:
            prev_pick = self.overlay.get("pick") if self.overlay else None
            self.overlay = {"pick": prev_pick, "place": [int(y), int(x)], "label": label}

        # Verify we haven't dropped the object before moving to place
        tel_pre = self._current_sensor_telemetry()
        if not tel_pre["holding_object"]:
            self._set_state(
                "GRASP_SLIPPED",
                f"Cannot place on {label}: Franka Hand is empty (width={tel_pre['gripper_width_cm']}cm)!",
            )
            return {
                "ok": False,
                "placed": False,
                "message": (
                    f"Gripper is not holding an object (width={tel_pre['gripper_width_cm']}cm). "
                    "Call pick_object first."
                ),
                **tel_pre,
            }

        info = self._inspect_3d_target(int(y), int(x), "place")
        if info is None:
            return {"ok": False, "placed": False, "message": f"Could not project place pixel [{y}, {x}] via Depth + TF2"}

        dx, dy, z_surface = info["x"], info["y"], info["z_surface"]
        is_stack = bool(info["is_stack"])
        held_h = self._held_object_height_m

        # Compute general release height:
        # - On flat table/pad (z_surface ~ 0.003m): lower ee_tip to ~mid-height + 1.2cm clearance
        # - Stacking on another object (z_surface ~ 0.048..0.065m): lower ee_tip to z_surface + held_h*0.55 + 1.0cm!
        if is_stack:
            place_z = max(0.052, z_surface + held_h * 0.56 + 0.012)
        else:
            place_z = max(0.036, z_surface + held_h * 0.52 + 0.012)
        transit_z = max(0.25, place_z + 0.14)

        self._set_state(
            "PERCEIVE",
            f"Place on {label}: ({dx:.3f}, {dy:.3f}), surface={z_surface*100:.1f}cm, "
            f"stack={'YES' if is_stack else 'no'}, place_z={place_z:.3f}m",
        )

        # Step 1: Move horizontally at high safe transit altitude
        ok, msg = self._safe_move("MOVE", dx, dy, transit_z)
        if not ok:
            self._recover_home(f"MOVE failed: {msg}")
            return {"ok": False, "placed": False, "message": f"Move failed: {msg}", **self._current_sensor_telemetry()}

        # Check mid-transit slip before descending!
        tel_mid = self._current_sensor_telemetry()
        if not tel_mid["holding_object"]:
            self._set_state("GRASP_SLIPPED", "Object slipped during transit before placement!")
            self._set_gripper_sync(False)
            return {
                "ok": False,
                "placed": False,
                "dropped_in_transit": True,
                "message": "Object slipped out during transit! Inspect the fresh photo and re-pick it.",
                **tel_mid,
            }

        # Step 2: Lower vertically onto surface / stack
        ok, msg = self._safe_move("PLACE", dx, dy, place_z)
        if not ok:
            self._recover_home(f"PLACE failed: {msg}")
            return {"ok": False, "placed": False, "message": f"Place descent failed: {msg}", **self._current_sensor_telemetry()}

        # Step 3: Smoothly open jaws & wait for full open so object isn't dragged on retreat!
        self._set_state("RELEASE", f"Releasing smoothly onto {label}...")
        ok, msg = self._set_gripper_sync(False)
        if not ok:
            return {"ok": False, "placed": False, "message": msg}
        self._wait_gripper_settle(closed=False, max_wait_s=1.8)

        # Step 4: Lift straight up clear of the placed object for unobstructed visual verification
        ok, msg = self._safe_move("CLEAR", dx, dy, transit_z)
        if not ok:
            self._recover_home(f"CLEAR failed: {msg}")
            return {"ok": False, "placed": False, "message": f"Clear failed: {msg}", **self._current_sensor_telemetry()}

        self._set_state("VERIFY", f"Released on {label} — capturing fresh photo for visual verification")
        return {
            "ok": True,
            "placed": True,
            "is_stack": is_stack,
            "surface_z_cm": round(z_surface * 100.0, 1),
            "place_xyz": [round(dx, 3), round(dy, 3), round(place_z, 3)],
            "message": (
                f"Placed onto {label} ({'stacked on surface z=' + str(round(z_surface*100,1)) + 'cm' if is_stack else 'tabletop'}). "
                "Visually verify in the fresh camera photo that the goal is actually achieved!"
            ),
            **self._current_sensor_telemetry(),
        }

    def dispatch_tool(self, name: str, arguments: dict) -> dict:
        if name == "observe_scene":
            return self.tool_observe_scene()
        if name == "pick_object":
            return self.tool_pick_object(**arguments)
        if name == "place_object":
            return self.tool_place_object(**arguments)
        if name == "hover_above":
            return self.tool_hover_above(**arguments)
        if name == "set_gripper":
            return self.tool_set_gripper(**arguments)
        if name == "go_home":
            return self.tool_go_home()
        return {"ok": False, "message": f"Unknown tool: {name}"}

    def start_task_async(
        self, prompt: str, mode: str = "auto", model: str | None = None, fault: str | None = None
    ) -> dict:
        with self._lock:
            if self._arm_busy:
                return {"ok": False, "message": f"Arm busy (state={self.state}) — cancel first or wait"}
            self._arm_busy = True
            self._cancel_event.clear()
            self._simulate_fault = fault
            self.overlay = None
            self._task_t0 = time.monotonic()
            self.trace = [f"[+ 0.0s LOCKED] Prompt: {prompt!r} (mode={mode})"]
            self.state = "PLANNING"
            self.last_summary = f"Planning: {prompt}"

        t = threading.Thread(
            target=self._run_worker, args=(prompt, mode, model), daemon=True
        )
        t.start()
        return {"ok": True, "message": "Task started"}

    def _run_worker(self, prompt: str, mode: str, model: str | None) -> None:
        try:
            frame_bytes, rgb_small, frame_fmt = self._get_camera_snapshot()
            if not frame_bytes:
                self._set_state("FAILED", "No camera frame available yet")
                return

            has_key = bool(
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
            )
            use_gemini = (mode == "gemini") or (mode == "auto" and has_key)

            if use_gemini:
                summary = run_gemini_interactions_agent(
                    prompt=prompt,
                    frame_bytes=frame_bytes,
                    frame_fmt=frame_fmt,
                    engine=self,
                    model_id=model or os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
                )
            else:
                summary = run_local_color_planner(prompt=prompt, rgb_small=rgb_small, engine=self)

            if self._cancel_event.is_set():
                self._set_state("CANCELED", summary)
            elif self.state not in ("FAILED", "RECOVERING", "SAFETY_BLOCK"):
                self._set_state("DONE", summary)
        except Exception as exc:
            self._recover_home(f"agent error: {exc}")
            self._set_state("FAILED", f"Error: {exc}")
        finally:
            with self._lock:
                self._arm_busy = False


# ==============================================================================
# PART 2: Closed-Loop Official Gemini 4 Interactions Agent (+ Local Fallback)
# ==============================================================================


def build_genai_client(model_id: str = ""):
    """Create a `google-genai` Client for Gemini Enterprise (ADC) or Gemini Developer API."""
    from google import genai
    from google.genai import types

    use_enterprise = os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() in ("1", "true", "yes")
    project = (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip() or None
    location = (os.environ.get("GOOGLE_CLOUD_LOCATION") or "global").strip()
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip() or None

    retry_cfg = types.HttpRetryOptions(attempts=1)

    if use_enterprise and project:
        return genai.Client(
            enterprise=True,
            project=project,
            location=location,
            http_options=types.HttpOptions(timeout=25_000, retry_options=retry_cfg),
        )

    api_ver = "v1beta" if "preview" in model_id else None
    http_opts = types.HttpOptions(api_version=api_ver, timeout=25_000, retry_options=retry_cfg)
    if api_key:
        return genai.Client(api_key=api_key, http_options=http_opts)
    return genai.Client(http_options=http_opts)


def _mime_for_fmt(fmt: str) -> str:
    return "image/png" if fmt.lower() == "png" else "image/jpeg"


# Track transient 429 rate limits per model so we don't waste 15-35s hitting a cooled-down quota
_MODEL_COOLDOWN: dict[str, float] = {}


def _is_429(exc: Exception) -> bool:
    s = str(exc)
    return "429" in s or "too_many_requests" in s or "Resource exhausted" in s


def run_gemini_interactions_agent(
    prompt: str,
    frame_bytes: bytes,
    frame_fmt: str,
    engine: TaskExecutionEngine,
    model_id: str,
) -> str:
    """Closed-loop See -> Act -> Re-See -> Verify Robotics Agent using Gemini Interactions API."""
    img_b64 = base64.b64encode(frame_bytes).decode("utf-8")
    img_mime = _mime_for_fmt(frame_fmt)

    system_prompt = (
        "You are the closed-loop visual brain of a 7-DOF Franka Emika Panda robotic arm.\n"
        "You can pick, lift, move, place, stack, or inspect ANY object visible on the workbench.\n"
        "Coordinates in tool calls are normalized [y, x] on a 0-1000 scale "
        "(y=0 is top edge, y=1000 is bottom edge; x=0 is left edge, x=1000 is right edge).\n\n"
        "MANDATORY CLOSED-LOOP VERIFICATION RULES:\n"
        "1. Work ONE atomic step at a time. Call `pick_object(y, x, label)` FIRST — NEVER call "
        "`place_object` in the same turn before visually confirming the object is held in the hand.\n"
        "2. Aim [y, x] directly at the center of the visible TOP face of the object you want to pick "
        "or stack onto.\n"
        "3. After EVERY tool call, you will receive BOTH real finger-encoder sensor telemetry AND a "
        "FRESH live camera photo taken AFTER the motion finished. LOOK CAREFULLY AT THAT PHOTO:\n"
        "   - After `pick_object`: check BOTH `picked == true` AND visually verify in the fresh photo "
        "that the object is lifted inside Franka's gripper (not still sitting on the table). If it "
        "missed or slipped, locate where the object is now in the fresh photo and call `pick_object` "
        "again (up to 3 attempts).\n"
        "   - After `place_object`: visually inspect the fresh photo to confirm the object actually "
        "landed where requested (e.g., on the pad, or balanced on top of the other block when stacking). "
        "If it rolled off or missed, re-pick and fix it.\n"
        "4. NEVER claim success unless the latest camera photo AND sensor telemetry confirm the task "
        "succeeded. Be strictly honest if an attempt failed.\n\n"
        f"Live robot state: {json.dumps(engine._current_sensor_telemetry())}\n"
        f"User task: {prompt}"
    )

    # Prioritize frontier Gemini 4 models first, skipping models in temporary 429 cooldown!
    base_order = [model_id] + [
        m for m in ("gemini-4-hydrogen", "gemini-4-argon", "gemini-3.5-flash-lite") if m != model_id
    ]
    now = time.monotonic()
    fallback_order = [m for m in base_order if _MODEL_COOLDOWN.get(m, 0.0) <= now] + [
        m for m in base_order if _MODEL_COOLDOWN.get(m, 0.0) > now
    ]

    client = None
    active_model = model_id
    interaction = None
    last_err: Exception | None = None

    for candidate in fallback_order:
        t0 = time.monotonic()
        engine._set_state("PLANNING", f"Calling Gemini ({candidate})...")
        try:
            client = build_genai_client(model_id=candidate)
            interaction = client.interactions.create(
                model=candidate,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {"type": "image", "data": img_b64, "mime_type": img_mime},
                            {"type": "text", "text": system_prompt},
                        ],
                    }
                ],
                tools=ROBOT_TOOLS_SCHEMA,
                generation_config={"thinking_level": "low"},
            )
            active_model = candidate
            engine._set_state("PLANNED", f"{candidate} replied in {time.monotonic() - t0:.2f}s")
            break
        except Exception as exc:
            last_err = exc
            if _is_429(exc):
                _MODEL_COOLDOWN[candidate] = time.monotonic() + 90.0
                engine._set_state("RETRY", f"429 rate-limit on {candidate} ({time.monotonic() - t0:.1f}s) -> trying fallback...")
                continue
            raise

    if interaction is None or client is None:
        raise RuntimeError(f"All Gemini models rate-limited (429): {last_err}")

    history_log: list[str] = []
    max_turns = 12
    for turn in range(1, max_turns + 1):
        if engine._cancel_event.is_set():
            return "Canceled by operator."

        tool_calls = [step for step in interaction.steps if step.type == "function_call"]
        if not tool_calls:
            return interaction.output_text or "Task finished."

        function_results = []
        latest_fresh_bytes = b""
        latest_fresh_mime = "image/jpeg"
        for step in tool_calls:
            if engine._cancel_event.is_set():
                return "Canceled by operator."
            args = dict(step.arguments or {})
            engine._set_state("TOOL_CALL", f"[Turn {turn}] {active_model} -> {step.name}({args})")
            result = engine.dispatch_tool(step.name, args)
            history_log.append(f"Turn {turn}: {step.name}({args}) -> {json.dumps(result)}")

            # Capture a strictly FRESH camera photo rendered AFTER this robot action completed!
            fresh_bytes, _rgb, fresh_fmt = engine._get_fresh_camera_snapshot(0.9)
            result_parts: list[dict] = [{"type": "text", "text": json.dumps(result)}]
            if fresh_bytes:
                latest_fresh_bytes = fresh_bytes
                latest_fresh_mime = _mime_for_fmt(fresh_fmt)
                result_parts.append(
                    {
                        "type": "image",
                        "data": base64.b64encode(fresh_bytes).decode("utf-8"),
                        "mime_type": latest_fresh_mime,
                    }
                )
            function_results.append(
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": result_parts,
                }
            )

        t_reply = time.monotonic()
        engine._set_state("VERIFY", f"Sending fresh post-action photo + sensors to {active_model}...")
        try:
            interaction = client.interactions.create(
                model=active_model,
                previous_interaction_id=interaction.id,
                tools=ROBOT_TOOLS_SCHEMA,
                generation_config={"thinking_level": "low"},
                input=function_results,
            )
            engine._set_state("PLANNED", f"{active_model} verified photo in {time.monotonic() - t_reply:.2f}s")
        except Exception as exc:
            if not _is_429(exc):
                raise
            # Seamless mid-task handoff to next available model (respecting 429 cooldown!)
            _MODEL_COOLDOWN[active_model] = time.monotonic() + 90.0
            now_ho = time.monotonic()
            others = [m for m in base_order if m != active_model]
            handoff_candidates = (
                [m for m in others if _MODEL_COOLDOWN.get(m, 0.0) <= now_ho]
                + [m for m in others if _MODEL_COOLDOWN.get(m, 0.0) > now_ho]
                + [active_model]
            )
            handed_off = False
            for next_model in handoff_candidates:
                engine._set_state("RETRY", f"429 on {active_model} -> handing off live state + photo to {next_model}...")
                try:
                    client = build_genai_client(model_id=next_model)
                    handoff_content: list[dict] = []
                    if latest_fresh_bytes:
                        handoff_content.append(
                            {
                                "type": "image",
                                "data": base64.b64encode(latest_fresh_bytes).decode("utf-8"),
                                "mime_type": latest_fresh_mime,
                            }
                        )
                    handoff_content.append(
                        {
                            "type": "text",
                            "text": (
                                system_prompt
                                + "\n\nActions already executed so far:\n"
                                + "\n".join(history_log[-6:])
                                + f"\n\nCurrent live robot state: {json.dumps(engine._current_sensor_telemetry())}\n"
                                "Inspect the fresh photo above and continue from here until the user's task is verified complete."
                            ),
                        }
                    )
                    t_ho = time.monotonic()
                    interaction = client.interactions.create(
                        model=next_model,
                        input=[{"type": "user_input", "content": handoff_content}],
                        tools=ROBOT_TOOLS_SCHEMA,
                        generation_config={"thinking_level": "low"},
                    )
                    active_model = next_model
                    engine._set_state("PLANNED", f"{next_model} continued loop in {time.monotonic() - t_ho:.2f}s")
                    handed_off = True
                    break
                except Exception as exc2:
                    if _is_429(exc2):
                        _MODEL_COOLDOWN[next_model] = time.monotonic() + 90.0
                        continue
                    raise
            if not handed_off:
                return f"Stopped after turn {turn}: all Gemini models returned 429 rate-limit."

    return interaction.output_text or "Reached max closed-loop verification steps."


def _find_color_norm_yx(rgb: np.ndarray, target_name: str) -> tuple[int, int] | None:
    """Offline fallback detector (no API key needed) returning normalized [y, x] in 0..1000."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    masks = {
        "red": (r > 120) & (r > g * 1.8) & (r > b * 1.8),
        "yellow": (r > 150) & (g > 130) & (b < 80),
        "purple": (r > 100) & (b > 130) & (g < 90),
        "green": (g > 120) & (g > r * 1.5) & (g > b * 1.3),
    }
    mask = masks.get(target_name)
    if mask is None:
        return None
    ys, xs = np.where(mask)
    if len(xs) < 5:
        return None
    return int(round(float(ys.mean()) / h * 1000.0)), int(round(float(xs.mean()) / w * 1000.0))


def run_local_color_planner(
    prompt: str, rgb_small: np.ndarray | None, engine: TaskExecutionEngine
) -> str:
    """Free offline planner using the exact same verified pick_object -> place_object skills."""
    if rgb_small is None:
        return "No RGB frame received yet."

    text = prompt.lower()
    if "home" in text:
        return engine.dispatch_tool("go_home", {})["message"]

    aliases = [
        ("red", ("red", "cube")),
        ("yellow", ("yellow", "block")),
        ("purple", ("purple", "cup", "mug")),
        ("green", ("green", "pad", "mat", "drop")),
    ]
    found: list[tuple[int, str]] = []
    for color, words in aliases:
        positions = [text.find(w) for w in words if text.find(w) != -1]
        if positions:
            found.append((min(positions), color))
    found.sort()
    ordered = [color for _, color in found]

    if not ordered:
        return "Local Mode supports red/yellow/purple/green or 'home'. Switch to Auto/Gemini 4 for any open-ended task!"

    if len(ordered) >= 2 and any(w in text for w in ("pick", "lift", "put", "place", "move", "drop", "keep", "stack")):
        src, dst = ordered[0], ordered[1]
        p1 = _find_color_norm_yx(rgb_small, src)
        p2 = _find_color_norm_yx(rgb_small, dst)
        if p1 is None or p2 is None:
            return f"Could not see {src} or {dst} in camera."
        pick_res = engine.dispatch_tool("pick_object", {"y": p1[0], "x": p1[1], "label": src})
        if not pick_res.get("picked"):
            return f"Pick failed & verified: {pick_res.get('message')}"
        place_res = engine.dispatch_tool("place_object", {"y": p2[0], "x": p2[1], "label": dst})
        return place_res.get("message", "Done")

    p = _find_color_norm_yx(rgb_small, ordered[0])
    if p is None:
        return f"Could not see {ordered[0]} in camera."
    if any(w in text for w in ("pick", "lift", "grab", "hold")):
        return engine.dispatch_tool("pick_object", {"y": p[0], "x": p[1], "label": ordered[0]})["message"]
    res = engine.dispatch_tool("hover_above", {"y": p[0], "x": p[1], "label": ordered[0]})
    return f"Hovered over {ordered[0]} ({res['message']})"
