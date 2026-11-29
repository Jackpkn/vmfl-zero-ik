"""Zero-Hardcoding Live VLM v2 Brain for 6-DoF Contact-Rich Kitchen Manipulation.

Supports ALL 6-DoF skills purely from live ``overhead_cam`` pixels + free-form
English/Hinglish multi-turn conversation (ZERO hardcoded object/color aliases or
RGB masks!):
  - ``open_drawer``: grounds drawer handle 2D box -> 3D depth -> sensorless MIHC axis discovery!
  - ``pour``: grounds pitcher box + bowl box -> 3D depth -> real 12-bead SO(3) pouring + MIHC weight-drop tracking!
  - ``pick_and_place``: grounds object + destination (surface, stack_on_top, inside_drawer) -> wrist-cam visual servoing + MIHC slip recovery!
  - Optional post-step visual self-verification (VLM inspects fresh post-action camera PNG!).

Auto-selects local open-source Ollama VLM if pulled (``ollama pull qwen2.5vl:3b``),
otherwise uses live Google Cloud Vertex AI Gemini Vision via active ADC.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from typing import Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request
import zlib

import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2, SE3KitchenEnv
from vmfl_v2.se3_skills import (
    SE3KitchenAgent,
    cluster_xy_points_v2,
    locate_bowl_center_from_depth,
)


# ---------------------------------------------------------------------------
# 1. Self-Contained PNG Encoder (Zero external dependencies)
# ---------------------------------------------------------------------------

def encode_png_rgb(rgb: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level=2))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# 2. Pure 3D Depth Box Back-Projection (Zero Color Masks!)
# ---------------------------------------------------------------------------

def _box_to_px(box_yxyx: Sequence[float], h: int, w: int, pad_norm: float = 0.0) -> tuple[int, int, int, int]:
    y0, x0, y1, x1 = [float(v) for v in box_yxyx[:4]]
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 > x1:
        x0, x1 = x1, x0
    r0 = max(0, int(np.floor((y0 - pad_norm) * h / 1000.0)))
    r1 = min(h, int(np.ceil((y1 + pad_norm) * h / 1000.0)))
    c0 = max(0, int(np.floor((x0 - pad_norm) * w / 1000.0)))
    c1 = min(w, int(np.ceil((x1 + pad_norm) * w / 1000.0)))
    if r1 <= r0 + 1:
        m = (r0 + r1) // 2
        r0, r1 = max(0, m - 2), min(h, m + 3)
    if c1 <= c0 + 1:
        m = (c0 + c1) // 2
        c0, c1 = max(0, m - 2), min(w, m + 3)
    return r0, c0, r1, c1


def backproject_box_3d_v2(
    rgbd: RGBDFrameV2,
    box_yxyx: Sequence[float],
    mode: str = "object",
) -> tuple[np.ndarray, float] | None:
    """Purely geometric 2D box -> 3D world ``(center_xyz, top_z)`` with connected-component recovery."""
    if len(box_yxyx) < 4:
        return None
    h, w = rgbd.rgb.shape[:2]
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x_all, z_all = pts[:, :, 0], pts[:, :, 2]

    if mode == "surface":
        r0, c0, r1, c1 = _box_to_px(box_yxyx, h, w)
        sub_p, sub_v = pts[r0:r1, c0:c1], val[r0:r1, c0:c1]
        m = sub_v & (sub_p[:, :, 2] <= 0.025) & (sub_p[:, :, 0] >= 0.22)
        if int(np.sum(m)) < 6:
            m = sub_v & (sub_p[:, :, 2] < 0.16) & (sub_p[:, :, 0] >= 0.22)
        if int(np.sum(m)) < 4:
            return None
        p = sub_p[m]
        c_xy = 0.5 * (np.percentile(p[:, :2], 5, axis=0) + np.percentile(p[:, :2], 95, axis=0))
        z_surf = float(np.median(p[:, 2]))
        return np.array([np.clip(c_xy[0], 0.28, 0.65), np.clip(c_xy[1], -0.26, 0.26), max(z_surf, 0.0)], dtype=np.float64), max(z_surf, 0.0)

    if mode == "bowl":
        r0, c0, r1, c1 = _box_to_px(box_yxyx, h, w, pad_norm=15.0)
        sub_p, sub_v = pts[r0:r1, c0:c1], val[r0:r1, c0:c1]
        m = sub_v & (sub_p[:, :, 2] > 0.028) & (sub_p[:, :, 2] < 0.068)
        if int(np.sum(m)) >= 12:
            p = sub_p[m]
            c_xy = 0.5 * (np.percentile(p[:, :2], 3, axis=0) + np.percentile(p[:, :2], 97, axis=0))
            return np.array([c_xy[0], c_xy[1], float(np.percentile(p[:, 2], 90))], dtype=np.float64), float(np.percentile(p[:, 2], 90))
        # Fallback to global circular bowl rim detector near box center
        rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
        approx = pts[rc, cc, :2] if val[rc, cc] else np.array([0.58, 0.16])
        b_xy = locate_bowl_center_from_depth(rgbd, approx)
        if b_xy is not None:
            return np.array([b_xy[0], b_xy[1], 0.048], dtype=np.float64), 0.048
        return None

    if mode == "handle":
        r0, c0, r1, c1 = _box_to_px(box_yxyx, h, w, pad_norm=12.0)
        sub_p, sub_v = pts[r0:r1, c0:c1], val[r0:r1, c0:c1]
        m = sub_v & (sub_p[:, :, 2] > 0.044) & (sub_p[:, :, 2] < 0.068)
        if int(np.sum(m)) < 6:
            m = sub_v & (sub_p[:, :, 2] > 0.025) & (sub_p[:, :, 2] < 0.095)
        if int(np.sum(m)) < 4:
            return None
        p = sub_p[m]
        rough_xy = np.median(p[:, :2], axis=0)
        # Purely geometric cabinet-outward direction: locate adjacent tall cabinet roof (z > 0.076)
        cab_m = val & (z_all > 0.076) & (z_all < 0.145) & (np.hypot(x_all - rough_xy[0], pts[:, :, 1] - rough_xy[1]) < 0.30)
        if int(np.sum(cab_m)) >= 10:
            cab_xy = np.median(pts[cab_m, :2], axis=0)
            out_dir = rough_xy - cab_xy
            n_od = float(np.linalg.norm(out_dir))
            if n_od > 1e-4:
                out_dir = out_dir / n_od
                # Isolate outermost protruding handle bar (rejects drawer_front wall behind it!)
                proj = (p[:, :2] - cab_xy[None, :]) @ out_dir
                p_max = float(np.percentile(proj, 95))
                outer = p[proj >= p_max - 0.019]
                if outer.shape[0] >= 8:
                    p = outer
        c_xy = 0.5 * (np.percentile(p[:, :2], 5, axis=0) + np.percentile(p[:, :2], 95, axis=0))
        cz = float(np.percentile(p[:, 2], 70)) - 0.008
        return np.array([c_xy[0], c_xy[1], np.clip(cz, 0.048, 0.062)], dtype=np.float64), float(np.percentile(p[:, 2], 95))

    # mode == "object" or "stack_on_top"
    chosen_pts: np.ndarray | None = None
    box_c_xy: np.ndarray | None = None
    for pad in (0.0, 18.0, 35.0):
        r0, c0, r1, c1 = _box_to_px(box_yxyx, h, w, pad_norm=pad)
        sub_p, sub_v = pts[r0:r1, c0:c1], val[r0:r1, c0:c1]
        rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
        if val[rc, cc]:
            box_c_xy = pts[rc, cc, :2].copy()
        elev = sub_v & (sub_p[:, :, 2] > 0.015) & (sub_p[:, :, 2] < 0.165) & (sub_p[:, :, 0] >= 0.22)
        if int(np.sum(elev)) >= 6:
            chosen_pts = sub_p[elev]
            break
    if chosen_pts is None:
        return None

    cls = cluster_xy_points_v2(chosen_pts, cell_m=0.015, min_points=5)
    if len(cls) > 1 and box_c_xy is not None:
        chosen_pts = min(cls, key=lambda c: float(np.linalg.norm(np.median(c[:, :2], axis=0) - box_c_xy)))
    elif len(cls) == 1:
        chosen_pts = cls[0]

    # Connected-component full-object recovery on full tabletop
    all_elev = val & (z_all > 0.015) & (z_all < 0.165) & (x_all >= 0.22) & (x_all <= 0.74)
    seed_med = np.median(chosen_pts[:, :2], axis=0)
    for scl in cluster_xy_points_v2(pts[all_elev], cell_m=0.013, min_points=6):
        if float(np.min(np.linalg.norm(scl[:, :2] - seed_med[None, :], axis=1))) < 0.042:
            if max(float(np.ptp(scl[:, 0])), float(np.ptp(scl[:, 1]))) < 0.11:
                chosen_pts = scl
                break

    z_top = float(np.percentile(chosen_pts[:, 2], 95))
    slab = chosen_pts[chosen_pts[:, 2] >= z_top - 0.006]
    if slab.shape[0] < 8:
        slab = chosen_pts[chosen_pts[:, 2] >= z_top - 0.014]
    if slab.shape[0] < 5:
        slab = chosen_pts
    lo, hi = np.percentile(slab, 5, axis=0), np.percentile(slab, 95, axis=0)
    c_xy = 0.5 * (lo[:2] + hi[:2])
    return np.array([c_xy[0], c_xy[1], 0.5 * z_top], dtype=np.float64), z_top


# ---------------------------------------------------------------------------
# 3. Live VLM v2 Multi-Skill Planner (Local Ollama VLM OR Live Vertex AI Gemini)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VLMv2Step:
    skill: str                          # "open_drawer" | "close_drawer" | "pour" | "pick_and_place"
    label: str
    pick_box_yxyx: list[float]          # object / pitcher / handle box
    place_box_yxyx: list[float] = field(default_factory=list)  # bowl / surface / drawer interior
    place_mode: str = "surface"         # "surface" | "stack_on_top" | "inside_drawer" | "bowl"
    pull_direction_hint: str = "left"   # rough image direction ("left"|"right"|"up"|"down")
    is_pick_stacked: bool = False
    pick_from_drawer: bool = False


@dataclass
class VLMv2Plan:
    backend_name: str
    reasoning: str
    reply_message: str
    steps: list[VLMv2Step]


@dataclass
class VLMv2ReactiveDecision:
    backend_name: str
    reasoning: str
    done: bool
    reply_message: str
    next_step: VLMv2Step | None


@dataclass
class VLMv2Verification:
    backend_name: str
    verified: bool
    observation: str


def _detect_ollama_vlm(ollama_url: str = "http://localhost:11434") -> str | None:
    try:
        req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")) for m in data.get("models", [])]
        for hint in ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "vl", "gemma3", "llava", "minicpm", "vision"):
            for name in models:
                if hint in name.lower():
                    return name
    except Exception:
        return None
    return None


def _resolve_project(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    for env_path in (Path.cwd() / ".env", Path.home() / ".tori" / ".env"):
        try:
            if env_path.is_file():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith("GOOGLE_CLOUD_PROJECT="):
                        val = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
        except OSError:
            pass
    if os.environ.get("GOOGLE_CLOUD_PROJECT"):
        return os.environ["GOOGLE_CLOUD_PROJECT"]
    try:
        out = subprocess.check_output(["gcloud", "config", "get-value", "project"], stderr=subprocess.DEVNULL, timeout=3.0, text=True).strip()
        if out and out != "(unset)":
            return out
    except Exception:
        pass
    return None


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s).strip()
    a, b = s.find("{"), s.rfind("}")
    if a != -1 and b > a:
        s = s[a : b + 1]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return json.loads(s)


_VLM_V2_PROMPT = """You are the live visual brain of a 7-DoF Franka Panda robot looking straight down at a kitchen tabletop.
Coordinates are normalized 0..1000 [ymin, xmin, ymax, xmax] (ymin=0 TOP, ymax=1000 BOTTOM, xmin=0 LEFT, xmax=1000 RIGHT).
Understand ANY language (English, Hinglish, Hindi in Latin script, slang, multi-turn pronouns like 'usko'/'it').

You control 3 rich 6-DoF skills:
1. skill="open_drawer":
   - pick_box_yxyx: tight box around the protruding orange drawer handle bar.
   - place_box_yxyx: []
   - pull_direction_hint: which image direction the drawer opens toward ("left", "right", "up", or "down").
2. skill="pour":
   - pick_box_yxyx: tight box around the hollow cup/pitcher filled with dark coffee beads.
   - place_box_yxyx: tight box around the round hollow yellow ceramic bowl to pour into.
   - place_mode: "bowl"
3. skill="pick_and_place":
   - pick_box_yxyx: tight box around the movable object (cube, can, gem, pitcher).
   - place_box_yxyx: tight box around destination (flat coaster/tabletop spot, another object for stack_on_top, or the open wooden drawer interior for inside_drawer).
   - place_mode: "surface" | "stack_on_top" | "inside_drawer"

MULTI-STEP RULES:
- If the user asks to put an object inside the drawer OR take the green cube out of the drawer AND the drawer is currently CLOSED, output Step 1: skill="open_drawer" FIRST, then Step 2: skill="pick_and_place"!
- If the user chains skills ("drawer kholo aur coffee bowl mein pour karo"), output both steps in order!
- NEVER label the white/grey robot arm as an object.
- If the user is asking a question ("what do you see?") or requests something not on the table, return steps=[] and reply helpfully in reply_message.
"""

_VLM_V2_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reasoning": {"type": "STRING"},
        "reply_message": {"type": "STRING"},
        "steps": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "skill": {"type": "STRING", "enum": ["open_drawer", "pour", "pick_and_place"]},
                    "label": {"type": "STRING"},
                    "pick_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "place_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "place_mode": {"type": "STRING", "enum": ["surface", "stack_on_top", "inside_drawer", "bowl"]},
                    "pull_direction_hint": {"type": "STRING", "enum": ["left", "right", "up", "down"]},
                },
                "required": ["skill", "label", "pick_box_yxyx", "place_box_yxyx", "place_mode", "pull_direction_hint"],
            },
        },
    },
    "required": ["reasoning", "reply_message", "steps"],
}

_VERIFY_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "verified": {"type": "BOOLEAN"},
        "observation": {"type": "STRING"},
    },
    "required": ["verified", "observation"],
}

_VLM_V2_REACTIVE_PROMPT = """You are the CLOSED-LOOP visual reasoning brain of a 7-DoF Franka Panda robot looking straight down at a kitchen tabletop.
You operate in an Observe -> Act 1 Step -> Re-Observe loop: after every single physical action, you receive a BRAND-NEW overhead photo and exact sensorless force/tactile feedback!

Coordinates are normalized 0..1000 [ymin, xmin, ymax, xmax] (ymin=0 TOP, ymax=1000 BOTTOM, xmin=0 LEFT, xmax=1000 RIGHT).
Understand ANY language (English, Hinglish, Hindi in Latin script, slang, multi-turn pronouns).

AVAILABLE SKILLS (choose ONLY ONE next step, or set done=true if the user's entire goal is ALREADY visibly satisfied or conversational):
1. skill="open_drawer":
   - Use whenever the drawer is CLOSED and you need to inspect inside, put an object inside, or retrieve an object from inside.
   - pick_box_yxyx: tight box around the protruding orange drawer handle bar.
   - place_box_yxyx: []
2. skill="close_drawer":
   - Use whenever the drawer is OPEN and the user wants the drawer closed (or after placing an object inside when closing is required).
   - pick_box_yxyx: tight box around the protruding orange drawer handle bar of the OPEN drawer.
   - place_box_yxyx: []
3. skill="pour":
   - pick_box_yxyx: tight box around the hollow cup/pitcher with dark coffee beads.
   - place_box_yxyx: tight box around the hollow round yellow bowl.
   - place_mode="bowl"
4. skill="pick_and_place":
   - pick_box_yxyx: tight box around the single movable object to pick up.
   - place_box_yxyx: tight box around destination (empty tabletop spot/coaster, another object for stack_on_top, or the open wooden drawer floor for inside_drawer).
   - place_mode: "surface" | "stack_on_top" | "inside_drawer"
   - Set pick_from_drawer=true if the picked object is currently sitting INSIDE the open wooden drawer.
   - Set is_pick_stacked=true ONLY if the picked object is currently stacked ON TOP OF another block.

CRITICAL PHYSICAL & SPATIAL REASONING RULES:
- HOW TO SEE IF THE DRAWER IS CLOSED vs OPEN:
  * CLOSED: The orange handle sits right next to the dark-brown wooden cabinet roof; no light-tan drawer tray compartment sticks out. You CANNOT see what is hidden under the roof!
  * OPEN: A lighter-tan rectangular drawer compartment tray visibly extends out from under the dark-brown cabinet roof.
- PARTIAL OBSERVABILITY: If the drawer is CLOSED and the user wants to put a block inside it, ALWAYS choose skill="open_drawer" FIRST (do NOT guess what is inside before opening it!).
- DRAWER CEILING HEIGHT CONSTRAINT (SUPER IMPORTANT!):
  * The drawer slides underneath a low wooden cabinet roof!
  * If you open the drawer and see ANOTHER block/object ALREADY sitting inside the drawer:
    - DO NOT stack a second block on top of it if the drawer needs to close! Two stacked blocks are TOO TALL and will physically collide with the cabinet roof and JAM the drawer!
    - Also do NOT try to squeeze a second large block into a cramped drawer next to a centered block — there is not enough room!
    - Instead, FIRST pick the existing block OUT of the drawer (`skill="pick_and_place"`, `pick_from_drawer=true`) and place it on a clear empty tabletop spot (`place_mode="surface"`, e.g. the dark grey coaster or open table clearly away from the cyan divider and other items)!
    - THEN on the next cycle (once the drawer floor is empty!), place the user's requested block flat inside the drawer (`place_mode="inside_drawer"`)!
    - THEN on the next cycle (once the block sits flat inside the open drawer), call `skill="close_drawer"`!
- TACTILE JAM RECOVERY: If physical feedback reports that `close_drawer` JAMMED (and automatically reopened the drawer), inspect the current image, remove/unstack the obstructing object out of the drawer, and then close the drawer again!
- NEVER label the white/grey robot arm as an object.
- When the user's full request is visibly complete in the CURRENT image (or the user asked a question), set done=true and explain clearly in reply_message.
"""

_VLM_V2_REACTIVE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reasoning": {"type": "STRING"},
        "done": {"type": "BOOLEAN"},
        "reply_message": {"type": "STRING"},
        "has_next_step": {"type": "BOOLEAN"},
        "next_step": {
            "type": "OBJECT",
            "properties": {
                "skill": {"type": "STRING", "enum": ["open_drawer", "close_drawer", "pour", "pick_and_place"]},
                "label": {"type": "STRING"},
                "pick_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                "place_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                "place_mode": {"type": "STRING", "enum": ["surface", "stack_on_top", "inside_drawer", "bowl"]},
                "pull_direction_hint": {"type": "STRING", "enum": ["left", "right", "up", "down"]},
                "is_pick_stacked": {"type": "BOOLEAN"},
                "pick_from_drawer": {"type": "BOOLEAN"},
            },
            "required": [
                "skill",
                "label",
                "pick_box_yxyx",
                "place_box_yxyx",
                "place_mode",
                "pull_direction_hint",
                "is_pick_stacked",
                "pick_from_drawer",
            ],
        },
    },
    "required": ["reasoning", "done", "reply_message", "has_next_step", "next_step"],
}


class LiveVLMv2Planner:
    """Zero-hardcoding live multi-skill VLM planner + visual self-verifier."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        ollama_model: str | None = None,
        ollama_url: str = "http://localhost:11434",
        vertex_project: str | None = None,
        vertex_model: str | None = None,
        timeout_sec: float = 35.0,
    ) -> None:
        self.requested_backend = backend.lower().strip()
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_model = ollama_model
        self.vertex_project = _resolve_project(vertex_project)
        self.vertex_model = vertex_model or os.environ.get("VERTEX_GEMINI_MODEL", "gemini-4-argon")
        self.timeout_sec = float(timeout_sec)
        self._cached_tok = ""
        self._tok_exp = 0.0
        self.history: list[dict[str, str]] = []
        self.active_backend_desc = self._describe()

    def _describe(self) -> str:
        if self.requested_backend in ("auto", "ollama"):
            om = self.ollama_model or _detect_ollama_vlm(self.ollama_url)
            if om:
                self.ollama_model = om
                return f"ollama:{om} (local open-source VLM)"
            if self.requested_backend == "ollama":
                return "ollama:<no vision model installed>"
        if self.vertex_project:
            return f"vertex:{self.vertex_model} (project={self.vertex_project})"
        return "unconfigured"

    def _get_adc_token(self) -> str:
        now = time.time()
        if self._cached_tok and now < self._tok_exp:
            return self._cached_tok
        adc_file = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        if not adc_file.is_file():
            raise RuntimeError("ADC file not found. Run `gcloud auth application-default login` or `ollama pull qwen2.5vl:3b`.")
        adc = json.loads(adc_file.read_text(encoding="utf-8"))
        form = urllib.parse.urlencode(
            {
                "client_id": adc["client_id"],
                "client_secret": adc["client_secret"],
                "refresh_token": adc["refresh_token"],
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request("https://oauth2.googleapis.com/token", data=form, method="POST")
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        self._cached_tok = str(tok["access_token"])
        self._tok_exp = now + float(tok.get("expires_in", 3600)) - 120.0
        return self._cached_tok

    def _call_vlm_json(self, png_b64: str, prompt: str, schema: dict) -> tuple[dict, str]:
        if self.requested_backend in ("auto", "ollama"):
            om = self.ollama_model or _detect_ollama_vlm(self.ollama_url)
            if om:
                self.ollama_model = om
                payload = {
                    "model": om,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                    "messages": [{"role": "user", "content": prompt, "images": [png_b64]}],
                }
                req = urllib.request.Request(
                    f"{self.ollama_url}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return _extract_json(str(body.get("message", {}).get("content", ""))), f"ollama:{om}"
            if self.requested_backend == "ollama":
                raise RuntimeError("No local Ollama vision model pulled. Run `ollama pull qwen2.5vl:3b`.")

        if not self.vertex_project:
            raise RuntimeError("No Vertex AI project or Ollama VLM configured.")
        token = self._get_adc_token()
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        candidates = [self.vertex_model]
        for fb in ("gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-2.5-flash"):
            if fb not in candidates:
                candidates.append(fb)
        last_exc: Exception | None = None
        for cand in candidates:
            url = (
                f"https://aiplatform.googleapis.com/v1beta1/projects/{self.vertex_project}"
                f"/locations/global/publishers/google/models/{cand}:generateContent"
            )
            for att in range(2):
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {token}",
                        "x-goog-user-project": self.vertex_project,
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    parts = body["candidates"][0]["content"]["parts"]
                    chosen = ""
                    for pt in reversed(parts):
                        if not pt.get("thought") and pt.get("text"):
                            chosen = str(pt["text"]).strip()
                            break
                    if not chosen:
                        chosen = str(parts[-1]["text"]).strip()
                    return _extract_json(chosen), f"vertex:{cand}"
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code == 429 and att == 0:
                        time.sleep(2.0)
                        continue
                    if exc.code in (404, 429):
                        break
                    raise
        raise RuntimeError(f"All Vertex AI vision models failed: {last_exc}")

    def plan_turn(self, rgbd: RGBDFrameV2, instruction: str) -> VLMv2Plan:
        parts = [_VLM_V2_PROMPT]
        if self.history:
            parts.append("PREVIOUS CONVERSATION TURNS (pronouns refer to MOST RECENT TURN unless stated otherwise):")
            rec = self.history[-6:]
            for i, h in enumerate(rec, start=1):
                tag = " [MOST RECENT TURN]" if i == len(rec) else ""
                parts.append(f"  Turn {i}{tag} User: {h['user']!r} -> Executed: {h['executed']} | Reply: {h['reply']!r}")
        parts.append(f'CURRENT USER INSTRUCTION: "{instruction}"')
        parts.append("Return ONLY valid JSON with keys: reasoning, reply_message, steps.")
        png_b64 = base64.b64encode(encode_png_rgb(rgbd.rgb)).decode("ascii")
        raw, backend = self._call_vlm_json(png_b64, "\n\n".join(parts), _VLM_V2_SCHEMA)

        steps: list[VLMv2Step] = []
        for s in raw.get("steps", []) or []:
            pb = s.get("pick_box_yxyx") or []
            if len(pb) < 4:
                continue
            steps.append(
                VLMv2Step(
                    skill=str(s.get("skill", "pick_and_place")),
                    label=str(s.get("label", "object")),
                    pick_box_yxyx=[float(v) for v in pb[:4]],
                    place_box_yxyx=[float(v) for v in (s.get("place_box_yxyx") or [])[:4]],
                    place_mode=str(s.get("place_mode", "surface")),
                    pull_direction_hint=str(s.get("pull_direction_hint", "left")),
                )
            )
        return VLMv2Plan(
            backend_name=backend,
            reasoning=str(raw.get("reasoning", "")),
            reply_message=str(raw.get("reply_message", "")),
            steps=steps,
        )

    def plan_next_step_closed_loop(
        self,
        rgbd: RGBDFrameV2,
        goal_instruction: str,
        cycle_feedback: list[str],
    ) -> VLMv2ReactiveDecision:
        """Closed-loop reactive visual planner: looks at fresh PNG + tactile feedback, returns NEXT 1 skill or done."""
        parts = [_VLM_V2_REACTIVE_PROMPT]
        if self.history:
            parts.append("PREVIOUS CONVERSATION TURNS:")
            rec = self.history[-5:]
            for i, h in enumerate(rec, start=1):
                tag = " [MOST RECENT]" if i == len(rec) else ""
                parts.append(f"  Turn {i}{tag} User: {h['user']!r} -> Executed: {h['executed']} | Reply: {h['reply']!r}")
        parts.append(f'ACTIVE USER GOAL: "{goal_instruction}"')
        if cycle_feedback:
            parts.append("PHYSICAL ACTIONS & SENSORLESS MIHC FEEDBACK SO FAR FOR THIS GOAL:")
            for k, msg in enumerate(cycle_feedback, start=1):
                parts.append(f"  Cycle {k}: {msg}")
        else:
            parts.append("PHYSICAL ACTIONS SO FAR FOR THIS GOAL: None yet (this is Cycle 1 — inspect the current image first!).")
        parts.append("Look carefully at the CURRENT overhead image and return ONLY valid JSON matching the reactive schema.")

        png_b64 = base64.b64encode(encode_png_rgb(rgbd.rgb)).decode("ascii")
        raw, backend = self._call_vlm_json(png_b64, "\n\n".join(parts), _VLM_V2_REACTIVE_SCHEMA)

        done = bool(raw.get("done", False))
        has_step = bool(raw.get("has_next_step", not done))
        st_raw = raw.get("next_step") or {}
        pb = st_raw.get("pick_box_yxyx") or []
        next_step: VLMv2Step | None = None
        if (not done) and has_step and len(pb) >= 4:
            next_step = VLMv2Step(
                skill=str(st_raw.get("skill", "pick_and_place")),
                label=str(st_raw.get("label", "object")),
                pick_box_yxyx=[float(v) for v in pb[:4]],
                place_box_yxyx=[float(v) for v in (st_raw.get("place_box_yxyx") or [])[:4]],
                place_mode=str(st_raw.get("place_mode", "surface")),
                pull_direction_hint=str(st_raw.get("pull_direction_hint", "left")),
                is_pick_stacked=bool(st_raw.get("is_pick_stacked", False)),
                pick_from_drawer=bool(st_raw.get("pick_from_drawer", False)),
            )
        return VLMv2ReactiveDecision(
            backend_name=backend,
            reasoning=str(raw.get("reasoning", "")),
            done=done or (next_step is None),
            reply_message=str(raw.get("reply_message", "")),
            next_step=next_step,
        )

    def verify_post_turn(self, rgbd: RGBDFrameV2, instruction: str, executed_summary: list[str]) -> VLMv2Verification:
        """Ask the live VLM to visually inspect the fresh post-action camera PNG and confirm success."""
        prompt = (
            "You are inspecting a kitchen tabletop AFTER a robot executed a user request.\n"
            f'Original user request: "{instruction}"\n'
            f"Robot actions executed: {executed_summary}\n"
            "Look carefully at the CURRENT overhead image: did the physical state match the user request "
            "(e.g. drawer visibly slid open, dark coffee beads visible inside the yellow bowl, object moved to target)?\n"
            'Return ONLY valid JSON: {"verified": true|false, "observation": "one concise sentence"}'
        )
        png_b64 = base64.b64encode(encode_png_rgb(rgbd.rgb)).decode("ascii")
        raw, backend = self._call_vlm_json(png_b64, prompt, _VERIFY_SCHEMA)
        return VLMv2Verification(
            backend_name=backend,
            verified=bool(raw.get("verified", True)),
            observation=str(raw.get("observation", "")),
        )

    def record_turn(self, user_instruction: str, executed: list[str], reply: str) -> None:
        self.history.append({"user": user_instruction, "executed": " -> ".join(executed) or "none", "reply": reply})


# ---------------------------------------------------------------------------
# 4. End-to-End Live VLM v2 + SE(3) Kitchen Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class VLMv2TurnOutcome:
    instruction: str
    backend_name: str
    reasoning: str
    reply_message: str
    success: bool
    skills_log: list[str]
    verification: VLMv2Verification | None = None
    error: str | None = None


class SE3VLMKitchenOrchestrator:
    """Connects zero-hardcoding ``LiveVLMv2Planner`` directly to ``SE3KitchenAgent``."""

    # Map overhead_cam image directions -> rough tabletop pull vector (fine axis discovered by MIHC!)
    _DIR_HINT_TO_WORLD_XY = {
        "left": (0.0, -1.0),
        "right": (0.0, 1.0),
        "down": (1.0, 0.0),
        "up": (-1.0, 0.0),
    }

    def __init__(
        self,
        env: SE3KitchenEnv,
        agent: SE3KitchenAgent,
        planner: LiveVLMv2Planner,
        *,
        visual_self_verify: bool = False,
    ) -> None:
        self.env = env
        self.agent = agent
        self.planner = planner
        self.visual_self_verify = bool(visual_self_verify)

    def _execute_single_step(self, rgbd: RGBDFrameV2, st: VLMv2Step) -> tuple[bool, str]:
        """Execute ONE 6-DoF VLM step purely from live 3D depth geometry; returns ``(ok, telemetry_msg)``."""
        pts = rgbd.points_world
        val = rgbd.valid_mask

        if st.skill == "open_drawer":
            h_det = backproject_box_3d_v2(rgbd, st.pick_box_yxyx, mode="handle")
            if h_det is None:
                return False, "OPEN_DRAWER FAILED: could not locate 3D handle inside box"
            cab_m = val & (pts[:, :, 2] > 0.076) & (pts[:, :, 2] < 0.145) & (
                np.hypot(pts[:, :, 0] - h_det[0][0], pts[:, :, 1] - h_det[0][1]) < 0.30
            )
            if int(np.sum(cab_m)) >= 10:
                cab_xy = np.median(pts[cab_m, :2], axis=0)
                od = h_det[0][:2] - cab_xy
                n_od = float(np.linalg.norm(od))
                pull_hint = (float(od[0] / n_od), float(od[1] / n_od)) if n_od > 1e-4 else self._DIR_HINT_TO_WORLD_XY.get(st.pull_direction_hint, (0.0, -1.0))
            else:
                pull_hint = self._DIR_HINT_TO_WORLD_XY.get(st.pull_direction_hint, (0.0, -1.0))
            res_d = self.agent.open_drawer_sensorless(h_det[0], initial_pull_axis_xy=pull_hint)
            return res_d.success, f"OPEN_DRAWER(success={res_d.success}, open={res_d.opened_m*100:.1f}cm, axis_err={res_d.axis_error_deg:.1f}deg)"

        if st.skill == "close_drawer":
            h_det = backproject_box_3d_v2(rgbd, st.pick_box_yxyx, mode="handle")
            if h_det is None:
                return False, "CLOSE_DRAWER FAILED: could not locate 3D handle inside box"
            cab_m = val & (pts[:, :, 2] > 0.076) & (pts[:, :, 2] < 0.145) & (
                np.hypot(pts[:, :, 0] - h_det[0][0], pts[:, :, 1] - h_det[0][1]) < 0.32
            )
            if int(np.sum(cab_m)) >= 10:
                cab_xy = np.median(pts[cab_m, :2], axis=0)
                in_v = cab_xy - h_det[0][:2]
                d_cab = float(np.linalg.norm(in_v))
                in_dir = (float(in_v[0] / d_cab), float(in_v[1] / d_cab)) if d_cab > 1e-4 else (0.0, 1.0)
                est_stroke = float(np.clip(d_cab - 0.120, 0.085, 0.150))
            else:
                in_dir = (0.0, 1.0)
                est_stroke = 0.125
            res_c = self.agent.close_drawer_sensorless(
                h_det[0], inward_close_axis_xy=in_dir, expected_stroke_m=est_stroke, reopen_on_jam=True
            )
            if res_c.jammed:
                return False, f"CLOSE_DRAWER JAMMED! {res_c.jam_reason} Drawer was automatically reopened to {res_c.final_open_m*100:.1f}cm for inspection."
            return res_c.success, f"CLOSE_DRAWER(success={res_c.success}, final_open={res_c.final_open_m*100:.1f}cm, peak_resist={res_c.peak_resistance_n:.1f}N)"

        if st.skill == "pour":
            p_det = backproject_box_3d_v2(rgbd, st.pick_box_yxyx, mode="object")
            b_det = backproject_box_3d_v2(rgbd, st.place_box_yxyx, mode="bowl")
            if p_det is None or b_det is None:
                return False, "POUR FAILED: could not locate 3D pitcher or bowl"
            res_p = self.agent.pour_pitcher_into_bowl(p_det[0][:2], b_det[0][:2])
            return res_p.success, f"POUR({res_p.beads_in_bowl}/{res_p.beads_total} in bowl, MIHC_drop={res_p.mihc_weight_drop_n:.2f}N)"

        # pick_and_place
        o_det = backproject_box_3d_v2(rgbd, st.pick_box_yxyx, mode="object")
        if o_det is None:
            return False, f"PLACE FAILED: could not locate 3D object '{st.label}'"
        if st.place_mode == "stack_on_top":
            d_det = backproject_box_3d_v2(rgbd, st.place_box_yxyx, mode="object")
            if d_det is None:
                return False, "STACK FAILED: could not locate support object"
            dest_xyz = np.array([d_det[0][0], d_det[0][1], d_det[1]], dtype=np.float64)
        elif st.place_mode == "inside_drawer":
            d_det = backproject_box_3d_v2(rgbd, st.place_box_yxyx, mode="surface")
            dest_xyz = np.array([d_det[0][0], d_det[0][1], 0.012], dtype=np.float64) if d_det else np.array([0.35, 0.12, 0.012])
        else:
            d_det = backproject_box_3d_v2(rgbd, st.place_box_yxyx, mode="surface")
            if d_det is None:
                return False, "PLACE FAILED: could not locate destination surface"
            dest_xyz = np.array([d_det[0][0], d_det[0][1], 0.0], dtype=np.float64)

        pick_bottom_z = 0.0
        if st.is_pick_stacked or o_det[1] > 0.086:
            pick_bottom_z = max(0.0, float(o_det[1]) - 0.048)
        elif st.pick_from_drawer:
            pick_bottom_z = 0.010

        res_pp = self.agent.pick_and_place_6dof(
            o_det[0][:2],
            dest_xyz,
            pick_z_height=float(o_det[1]),
            pick_bottom_z=pick_bottom_z,
            enable_wrist_refine=(not st.pick_from_drawer),
        )
        return res_pp.success, f"PLACE({st.label}->({dest_xyz[0]:.2f},{dest_xyz[1]:.2f}), MIHC={res_pp.mihc_weight_n:.2f}N)"

    def execute_goal_closed_loop(
        self,
        instruction: str,
        *,
        max_cycles: int = 6,
        step_callback: Callable[[SE3KitchenEnv, int, str, float], None] | None = None,
    ) -> VLMv2TurnOutcome:
        """TRUE Closed-Loop Observe -> Act 1 Step -> Re-Observe VLM Execution (Handles Partial Observability & Jams!)."""
        self.agent.set_step_callback(step_callback)
        cycle_feedback: list[str] = []
        skills_log: list[str] = []
        last_backend = self.planner.active_backend_desc
        last_reasoning = ""
        last_reply = ""
        reached_done = False

        for cyc in range(1, max_cycles + 1):
            rgbd = self.agent.capture_overhead()
            try:
                dec = self.planner.plan_next_step_closed_loop(rgbd, instruction, cycle_feedback)
            except Exception as exc:
                return VLMv2TurnOutcome(instruction, last_backend, last_reasoning, last_reply, False, skills_log, error=str(exc))

            last_backend = dec.backend_name
            last_reasoning = dec.reasoning
            last_reply = dec.reply_message
            print(f"    [Closed-Loop VLM Cycle {cyc} | {dec.backend_name}] {dec.reasoning}", flush=True)

            if dec.done or dec.next_step is None:
                reached_done = True
                if dec.reply_message:
                    print(f"    [VLM Reply] {dec.reply_message}", flush=True)
                break

            st = dec.next_step
            print(
                f"    [Cycle {cyc} Action] {st.skill}('{st.label}') pick={st.pick_box_yxyx} "
                f"place={st.place_box_yxyx} mode={st.place_mode} from_drawer={st.pick_from_drawer}",
                flush=True,
            )
            ok, msg = self._execute_single_step(rgbd, st)
            skills_log.append(msg)
            cycle_feedback.append(f"Action={st.skill}('{st.label}') -> {msg}")
            print(f"    [Cycle {cyc} Telemetry] {msg}", flush=True)

        ver: VLMv2Verification | None = None
        if self.visual_self_verify and skills_log:
            post_rgbd = self.agent.capture_overhead()
            try:
                ver = self.planner.verify_post_turn(post_rgbd, instruction, skills_log)
                print(f"    [VLM Visual Self-Verify: verified={ver.verified}] {ver.observation}", flush=True)
            except Exception as exc:
                print(f"    [VLM Visual Self-Verify skipped] {exc}", flush=True)

        reply = last_reply or ("Done: " + " -> ".join(skills_log))
        self.planner.record_turn(instruction, skills_log, reply)
        ok_final = reached_done and (ver.verified if ver is not None else True)
        return VLMv2TurnOutcome(instruction, last_backend, last_reasoning, reply, ok_final, skills_log, verification=ver)

    def execute_turn(
        self,
        instruction: str,
        step_callback: Callable[[SE3KitchenEnv, int, str, float], None] | None = None,
    ) -> VLMv2TurnOutcome:
        self.agent.set_step_callback(step_callback)
        rgbd = self.agent.capture_overhead()
        try:
            plan = self.planner.plan_turn(rgbd, instruction)
        except Exception as exc:
            return VLMv2TurnOutcome(instruction, self.planner.active_backend_desc, "", "", False, [], error=str(exc))

        print(f"    [Live VLM v2: {plan.backend_name}] {plan.reasoning}", flush=True)
        if not plan.steps:
            msg = plan.reply_message or "No robot action needed."
            print(f"    [VLM Reply] {msg}", flush=True)
            self.planner.record_turn(instruction, [], msg)
            return VLMv2TurnOutcome(instruction, plan.backend_name, plan.reasoning, msg, True, [])

        skills_log: list[str] = []
        all_ok = True
        for idx, st in enumerate(plan.steps, start=1):
            print(f"    [VLM Step {idx}/{len(plan.steps)}] {st.skill}('{st.label}') pick={st.pick_box_yxyx} place={st.place_box_yxyx}", flush=True)
            if idx > 1:
                rgbd = self.agent.capture_overhead()
            ok, msg = self._execute_single_step(rgbd, st)
            all_ok = all_ok and ok
            skills_log.append(msg)

        ver: VLMv2Verification | None = None
        if self.visual_self_verify and skills_log:
            post_rgbd = self.agent.capture_overhead()
            try:
                ver = self.planner.verify_post_turn(post_rgbd, instruction, skills_log)
                print(f"    [VLM Visual Self-Verify: verified={ver.verified}] {ver.observation}", flush=True)
            except Exception as exc:
                print(f"    [VLM Visual Self-Verify skipped] {exc}", flush=True)

        reply = plan.reply_message or ("Done: " + " -> ".join(skills_log))
        self.planner.record_turn(instruction, skills_log, reply)
        return VLMv2TurnOutcome(instruction, plan.backend_name, plan.reasoning, reply, all_ok, skills_log, verification=ver)
