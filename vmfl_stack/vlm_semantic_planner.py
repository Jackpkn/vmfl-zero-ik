"""Layer 1 (1-5 Hz Async): Pluggable VLM & Real RGB-D Semantic Scene Grounder.

Takes ONLY a calibrated ``RGBDFrame`` (real rendered camera RGB pixels + metric
3D back-projected point cloud) and a natural-language instruction — NEVER raw
simulator ground-truth poses — and outputs a structured ``SemanticScenePlan``:
  - Target block 3D pose, half-size, and material tag ("heavy"/"fragile"/"standard")
  - Target goal zone 3D pose
  - 3D obstacle bounding boxes with per-obstacle material tags ("fragile"/"rigid")
  - Ordered compositional subgoal stages ("approach_behind" -> "push_to_goal" -> "retract_home")

Supported pluggable backends:
  1. ``RGBDColorDepthGrounder``: Built-in offline zero-dependency RGB-D vision-language
     grounder operating on real rendered HSV pixels + depth back-projection.
  2. ``GeminiVLMPlanner``: Live Gemini Vision API (``gemini-2.5-flash``) over stdlib
     HTTPS + exact 3D depth back-projection of VLM pixel boxes (auto-falls back to
     ``RGBDColorDepthGrounder`` if ``GEMINI_API_KEY`` is unset or offline).
  3. ``PaliGemmaVLMPlanner``: Drop-in adapter for HuggingFace PaliGemma / PaliGemma 2
     object detection (``detect ...``) when running on PyTorch / Kaggle GPUs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from vmfl_stack.workcell_env import RGBDFrame, encode_rgb_png


@dataclass(frozen=True)
class GroundedObstacle3D:
    """3D obstacle box grounded from camera RGB-D + VLM semantics."""

    name: str
    center: np.ndarray         # (3,) world xyz (m)
    half_extents: np.ndarray   # (3,) world half-sizes (m)
    material_tag: str = "fragile"  # "fragile" | "rigid"


@dataclass
class SemanticScenePlan:
    """Structured semantic + geometric output of Layer 1 (VLM Semantic Planner)."""

    instruction: str
    backend_name: str
    target_color: str
    goal_color: str
    target_center: np.ndarray          # (3,) m
    target_half_size: float            # m
    goal_center: np.ndarray            # (3,) m
    obstacles: list[GroundedObstacle3D]
    target_material: str               # "heavy" | "standard" | "fragile"
    push_axis: np.ndarray              # (3,) horizontal unit vector
    pre_push_pos: np.ndarray           # (3,) centerline staging pose behind target block
    stages: tuple[str, ...] = ("approach_behind", "push_to_goal", "retract_home")


def _rgb_to_hsv_np(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy RGB uint8 -> (H in [0, 360), S in [0, 1], V in [0, 1])."""
    rgb = rgb_u8.astype(np.float64) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-6
    r_max = nonzero & (cmax == r)
    g_max = nonzero & (cmax == g) & (~r_max)
    b_max = nonzero & (~r_max) & (~g_max)

    h[r_max] = (60.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 360.0
    h[g_max] = (60.0 * ((b[g_max] - r[g_max]) / delta[g_max]) + 120.0) % 360.0
    h[b_max] = (60.0 * ((r[b_max] - g[b_max]) / delta[b_max]) + 240.0) % 360.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def _color_hue_mask(color: str, h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return boolean mask for named vivid tabletop color in HSV space."""
    sat_ok = (s > 0.32) & (v > 0.18)
    c = color.lower().strip()
    if c == "red":
        return sat_ok & ((h < 18.0) | (h > 340.0))
    if c == "yellow":
        return sat_ok & (h >= 38.0) & (h <= 72.0)
    if c == "green":
        return sat_ok & (h >= 85.0) & (h <= 155.0)
    if c in ("cyan", "glass", "teal"):
        return sat_ok & (h >= 165.0) & (h <= 202.0)
    if c == "blue":
        return sat_ok & (h >= 205.0) & (h <= 255.0)
    if c == "magenta":
        return sat_ok & (h >= 280.0) & (h <= 335.0)
    return sat_ok


def _parse_instruction_semantics(instruction: str) -> tuple[str, str, str, str]:
    """Extract (target_color, goal_color, target_material, obstacle_material) from text."""
    text = instruction.lower()

    # Look for "push/move the [adj] <color> block/cube ... to/onto the <color> zone/target"
    colors = ("red", "blue", "green", "yellow", "cyan", "magenta")
    target_color = "red"
    goal_color = "green"

    m_target = re.search(
        r"\b(red|blue|green|yellow|magenta)\s+(?:heavy\s+|fragile\s+)?(?:block|cube|box|object)\b",
        text,
    )
    if not m_target:
        m_target = re.search(
            r"\b(?:heavy|fragile|light)\s+(red|blue|green|yellow|magenta)\s+(?:block|cube|box|object)\b",
            text,
        )
    if m_target:
        target_color = m_target.group(1)

    m_goal = re.search(
        r"\b(?:to|onto|into)\s+(?:the\s+)?(red|blue|green|yellow|magenta)\s+(?:zone|target|pad|area|goal)\b",
        text,
    )
    if m_goal:
        goal_color = m_goal.group(1)
    else:
        found = [c for c in colors if re.search(rf"\b{c}\b", text) and c != target_color]
        if found:
            goal_color = found[0]

    target_material = "standard"
    if any(w in text for w in ("heavy", "sticky", "dense", "weighted")):
        target_material = "heavy"
    elif any(w in text for w in ("delicate block", "fragile block", "egg")):
        target_material = "fragile"

    obs_material = "fragile" if any(w in text for w in ("fragile", "glass", "careful", "soft")) else "rigid"
    return target_color, goal_color, target_material, obs_material


def _estimate_box_from_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robustly estimate 3D box (center, half_extents) from surface point cloud (N, 3)."""
    # Use 3rd-97th percentile in xy to suppress edge grazing pixels; full z top to tabletop z=0
    xy_min = np.percentile(pts[:, :2], 3, axis=0)
    xy_max = np.percentile(pts[:, :2], 97, axis=0)
    z_top = float(np.percentile(pts[:, 2], 98))
    center = np.array(
        [0.5 * (xy_min[0] + xy_max[0]), 0.5 * (xy_min[1] + xy_max[1]), 0.5 * z_top],
        dtype=np.float64,
    )
    half_ext = np.array(
        [
            max(0.5 * (xy_max[0] - xy_min[0]), 0.012),
            max(0.5 * (xy_max[1] - xy_min[1]), 0.012),
            max(0.5 * z_top, 0.015),
        ],
        dtype=np.float64,
    )
    return center, half_ext


def _build_plan_from_detections(
    *,
    instruction: str,
    backend_name: str,
    target_color: str,
    goal_color: str,
    target_center: np.ndarray,
    target_half_size: float,
    goal_center: np.ndarray,
    obstacles: list[GroundedObstacle3D],
    target_material: str,
) -> SemanticScenePlan:
    delta = goal_center[:2] - target_center[:2]
    norm = float(np.linalg.norm(delta))
    push_dir_xy = delta / norm if norm > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
    push_axis = np.array([push_dir_xy[0], push_dir_xy[1], 0.0], dtype=np.float64)

    # Pre-push alignment pose squarely behind target block along push_axis
    standoff = target_half_size + 0.048
    pre_push = np.array(
        [
            target_center[0] - standoff * push_axis[0],
            target_center[1] - standoff * push_axis[1],
            max(float(target_center[2]) + 0.008, 0.042),
        ],
        dtype=np.float64,
    )
    return SemanticScenePlan(
        instruction=instruction,
        backend_name=backend_name,
        target_color=target_color,
        goal_color=goal_color,
        target_center=target_center,
        target_half_size=float(target_half_size),
        goal_center=goal_center,
        obstacles=obstacles,
        target_material=target_material,
        push_axis=push_axis,
        pre_push_pos=pre_push,
    )


class VLMSemanticPlanner(ABC):
    """Abstract Layer-1 semantic planner interface (swappable Gemini / PaliGemma / RGB-D)."""

    @abstractmethod
    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        """Ground a natural-language instruction into 3D scene targets & obstacles."""


class RGBDColorDepthGrounder(VLMSemanticPlanner):
    """Offline vision-language grounder using real rendered RGB + Depth back-projection."""

    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        target_color, goal_color, target_material, obs_material = _parse_instruction_semantics(instruction)

        h, s, v = _rgb_to_hsv_np(rgbd.rgb)
        pts = rgbd.points_world
        valid = rgbd.valid_mask
        # Tabletop workspace ROI (excludes robot base / far background)
        in_table = (
            valid
            & (pts[:, :, 0] >= 0.22)
            & (pts[:, :, 0] <= 0.80)
            & (pts[:, :, 1] >= -0.36)
            & (pts[:, :, 1] <= 0.36)
        )

        # 1. Ground target block (elevated above tabletop z > 0.015 m)
        t_mask = in_table & (pts[:, :, 2] > 0.015) & _color_hue_mask(target_color, h, s, v)
        if int(np.sum(t_mask)) < 4:
            raise RuntimeError(
                f"RGB-D grounder could not locate elevated '{target_color}' target block in camera view."
            )
        t_center, t_half = _estimate_box_from_points(pts[t_mask])
        t_half_size = float(0.5 * (t_half[0] + t_half[1]))

        # 2. Ground target zone (flat painted pad z <= 0.015 m)
        g_mask = in_table & (pts[:, :, 2] <= 0.015) & _color_hue_mask(goal_color, h, s, v)
        if int(np.sum(g_mask)) < 4:
            raise RuntimeError(
                f"RGB-D grounder could not locate flat '{goal_color}' goal zone in camera view."
            )
        g_pts = pts[g_mask]
        g_center = np.array(
            [float(np.median(g_pts[:, 0])), float(np.median(g_pts[:, 1])), float(t_center[2]) + 0.008],
            dtype=np.float64,
        )

        # 3. Ground any elevated obstacle / fragile barrier (cyan glass or other saturated elevated barriers)
        obstacles: list[GroundedObstacle3D] = []
        obs_colors = [("cyan", obs_material), ("magenta", "rigid")]
        for oc_name, mat_tag in obs_colors:
            if oc_name == target_color:
                continue
            o_mask = in_table & (pts[:, :, 2] > 0.020) & _color_hue_mask(oc_name, h, s, v)
            if int(np.sum(o_mask)) >= 6:
                o_center, o_half = _estimate_box_from_points(pts[o_mask])
                obstacles.append(
                    GroundedObstacle3D(
                        name=f"{mat_tag}_{oc_name}_barrier",
                        center=o_center,
                        half_extents=o_half,
                        material_tag=mat_tag,
                    )
                )

        return _build_plan_from_detections(
            instruction=instruction,
            backend_name="rgbd-grounder",
            target_color=target_color,
            goal_color=goal_color,
            target_center=t_center,
            target_half_size=t_half_size,
            goal_center=g_center,
            obstacles=obstacles,
            target_material=target_material,
        )


def _load_env_key(var_name: str, extra_paths: tuple[Path, ...] = ()) -> str | None:
    """Safely load a credential or config value from env / .env files without logging it."""
    val = os.environ.get(var_name)
    if val:
        return val.strip()
    repo_root = Path(__file__).resolve().parent.parent
    for env_path in (repo_root / ".env", Path.home() / ".env", *extra_paths):
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if line.startswith(f"{var_name}="):
                    parsed = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if parsed:
                        return parsed
        except OSError:
            continue
    return None


class GeminiVLMPlanner(VLMSemanticPlanner):
    """Live Gemini Vision Interactions API (``gemini-4-hydrogen``) + exact 3D depth back-projection.

    Sends the real rendered PNG camera frame to Gemini via ``POST /v1/interactions``
    (``Api-Revision: 2026-05-20``) with schema-constrained JSON output to detect
    normalized 2D bounding boxes and material tags, then back-projects each box
    through ``rgbd.points_world`` into exact 3D metric world coordinates.
    Automatically falls back to ``RGBDColorDepthGrounder`` when ``GEMINI_API_KEY``
    is unset or offline (unless ``strict_live=True``).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_sec: float = 25.0,
        strict_live: bool = False,
    ) -> None:
        self.api_key = api_key if api_key is not None else _load_env_key("GEMINI_API_KEY")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
        self.timeout_sec = float(timeout_sec)
        self.strict_live = bool(strict_live)
        self.last_error: str | None = None
        self.last_raw_json: dict | None = None
        self._fallback = RGBDColorDepthGrounder()

    def _backproject_norm_box(
        self, rgbd: RGBDFrame, box_1000: list[float], elevated: bool
    ) -> tuple[np.ndarray, np.ndarray] | None:
        h, w, _ = rgbd.rgb.shape
        y0 = int(np.clip(round(box_1000[0] / 1000.0 * h), 0, h - 1))
        x0 = int(np.clip(round(box_1000[1] / 1000.0 * w), 0, w - 1))
        y1 = int(np.clip(round(box_1000[2] / 1000.0 * h), y0 + 1, h))
        x1 = int(np.clip(round(box_1000[3] / 1000.0 * w), x0 + 1, w))
        crop_pts = rgbd.points_world[y0:y1, x0:x1]
        crop_valid = rgbd.valid_mask[y0:y1, x0:x1]
        _, crop_s, _ = _rgb_to_hsv_np(rgbd.rgb[y0:y1, x0:x1])
        if elevated:
            # Exclude tabletop floor (z <= 1.5 cm) and overhanging Panda links (z > 20 cm)
            base_mask = crop_valid & (crop_pts[:, :, 2] > 0.015) & (crop_pts[:, :, 2] < 0.20)
            # Prefer vivid object/barrier pixels over neutral grey/white robot-arm bleed if present
            sat_mask = base_mask & (crop_s > 0.22)
            mask = sat_mask if int(np.sum(sat_mask)) >= 6 else base_mask
        else:
            base_mask = crop_valid & (crop_pts[:, :, 2] <= 0.015)
            sat_mask = base_mask & (crop_s > 0.22)
            mask = sat_mask if int(np.sum(sat_mask)) >= 6 else base_mask
        if int(np.sum(mask)) < 4:
            return None
        return _estimate_box_from_points(crop_pts[mask])

    @staticmethod
    def _extract_interactions_text(body: dict) -> str:
        """Extract assistant text from a Gemini Interactions API response body."""
        chunks: list[str] = []
        for step in body.get("steps", []):
            if step.get("type") == "model_output":
                for item in step.get("content", []):
                    if item.get("type") == "text" and item.get("text"):
                        chunks.append(str(item["text"]))
        if chunks:
            return "".join(chunks).strip()
        # Fallback if outputs[] shape is returned
        for out in body.get("outputs", []):
            if out.get("type") == "text" and out.get("text"):
                chunks.append(str(out["text"]))
        return "".join(chunks).strip()

    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        self.last_error = None
        self.last_raw_json = None
        if not self.api_key:
            self.last_error = "GEMINI_API_KEY not found"
            if self.strict_live:
                raise RuntimeError(self.last_error)
            return self._fallback.ground_scene(rgbd, instruction)

        prompt = (
            "You are a robotic manipulation VLM grounder looking at a tabletop RGB camera image.\n"
            f'Task instruction: "{instruction}"\n'
            "Locate:\n"
            "1. target_box: tight [ymin, xmin, ymax, xmax] bounding box in 0..1000 coordinates around the target colored 3D block to push.\n"
            "2. goal_box: tight [ymin, xmin, ymax, xmax] bounding box in 0..1000 coordinates around the flat colored target zone pad on the table.\n"
            "3. obstacles: list of any thin/tall barrier or obstacle walls on the table (such as a cyan/teal glass barrier; do NOT include the white/grey robot arm or other non-blocking cubes). Empty list [] if no barrier is present.\n"
            "4. target_material: 'heavy', 'fragile', or 'standard' inferred from the instruction.\n"
            "Return ONLY valid JSON matching the schema."
        )
        schema = {
            "type": "object",
            "properties": {
                "target_box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "target_material": {
                    "type": "string",
                    "enum": ["heavy", "standard", "fragile"],
                },
                "goal_box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "obstacles": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "box": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                            "material": {
                                "type": "string",
                                "enum": ["fragile", "rigid"],
                            },
                        },
                        "required": ["name", "box", "material"],
                    },
                },
            },
            "required": ["target_box", "target_material", "goal_box", "obstacles"],
        }
        png_b64 = base64.b64encode(encode_rgb_png(rgbd.rgb)).decode("ascii")
        payload = {
            "model": self.model_name,
            "store": False,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": png_b64, "mime_type": "image/png"},
            ],
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
        }
        url = "https://generativelanguage.googleapis.com/v1/interactions"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Api-Revision": "2026-05-20",
                    "x-goog-api-key": self.api_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = self._extract_interactions_text(body)
            if not text:
                raise ValueError(f"Empty model output in Interactions response (status={body.get('status')})")
            parsed = json.loads(text)
            self.last_raw_json = parsed

            t_det = self._backproject_norm_box(rgbd, parsed["target_box"], elevated=True)
            g_det = self._backproject_norm_box(rgbd, parsed["goal_box"], elevated=False)
            if t_det is None or g_det is None:
                raise ValueError(f"Back-projection found too few valid depth pixels for VLM boxes: {parsed}")

            t_center, t_half = t_det
            g_center_raw, _ = g_det
            g_center = np.array([g_center_raw[0], g_center_raw[1], float(t_center[2]) + 0.008])

            obs_list: list[GroundedObstacle3D] = []
            for idx, ob in enumerate(parsed.get("obstacles", [])):
                o_det = self._backproject_norm_box(rgbd, ob["box"], elevated=True)
                if o_det is not None:
                    obs_list.append(
                        GroundedObstacle3D(
                            name=str(ob.get("name", f"obstacle_{idx}")),
                            center=o_det[0],
                            half_extents=o_det[1],
                            material_tag=str(ob.get("material", "fragile")),
                        )
                    )

            t_col, g_col, _, _ = _parse_instruction_semantics(instruction)
            return _build_plan_from_detections(
                instruction=instruction,
                backend_name=f"gemini:{self.model_name}",
                target_color=t_col,
                goal_color=g_col,
                target_center=t_center,
                target_half_size=float(0.5 * (t_half[0] + t_half[1])),
                goal_center=g_center,
                obstacles=obs_list,
                target_material=str(parsed.get("target_material", "standard")),
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            self.last_error = f"HTTP {exc.code}: {err_body}"
            if self.strict_live:
                raise RuntimeError(self.last_error) from exc
            return self._fallback.ground_scene(rgbd, instruction)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if self.strict_live:
                raise
            return self._fallback.ground_scene(rgbd, instruction)


class VertexGeminiVLMPlanner(VLMSemanticPlanner):
    """Live Vertex AI Gemini 4 Vision planner using Google Cloud ADC + exact 3D depth back-projection.

    Uses standard Google Cloud Application Default Credentials
    (``~/.config/gcloud/application_default_credentials.json``) and
    ``GOOGLE_CLOUD_PROJECT`` to call ``gemini-4-argon`` (or ``gemini-4-hydrogen``)
    on Vertex AI with real rendered MuJoCo PNG frames and structured JSON bounding
    boxes, then back-projects each 2D box through ``rgbd.points_world`` into 3D.
    """

    def __init__(
        self,
        *,
        project: str | None = None,
        location: str = "global",
        model_name: str | None = None,
        thinking_level: str = "LOW",
        timeout_sec: float = 25.0,
        strict_live: bool = False,
    ) -> None:
        tori_env = (Path.home() / ".tori" / ".env",)
        self.project = project or _load_env_key("GOOGLE_CLOUD_PROJECT", extra_paths=tori_env)
        self.location = location or _load_env_key("GOOGLE_CLOUD_LOCATION", extra_paths=tori_env) or "global"
        self.model_name = model_name or os.environ.get("VERTEX_GEMINI_MODEL", "gemini-4-argon")
        self.thinking_level = thinking_level
        self.timeout_sec = float(timeout_sec)
        self.strict_live = bool(strict_live)
        self._cached_token = ""
        self._token_expires_at = 0.0
        self.last_error: str | None = None
        self.last_raw_json: dict | None = None
        self._helper = GeminiVLMPlanner(api_key="")
        self._fallback = RGBDColorDepthGrounder()

    def _get_adc_access_token(self) -> str:
        now = time.time()
        if self._cached_token and now < self._token_expires_at:
            return self._cached_token
        adc_file = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        if not adc_file.is_file():
            raise RuntimeError("Google Cloud ADC file not found")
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
        self._cached_token = str(tok["access_token"])
        self._token_expires_at = now + float(tok.get("expires_in", 3600)) - 120.0
        return self._cached_token

    @staticmethod
    def _extract_vertex_json(body: dict) -> dict:
        parts = body["candidates"][0]["content"]["parts"]
        chosen = ""
        for part in reversed(parts):
            if not part.get("thought") and part.get("text"):
                chosen = str(part["text"]).strip()
                break
        if not chosen:
            chosen = str(parts[-1]["text"]).strip()
        if chosen.startswith("```"):
            chosen = re.sub(r"^```(?:json)?\s*", "", chosen, flags=re.IGNORECASE)
            chosen = re.sub(r"\s*```$", "", chosen).strip()
        start = chosen.find("{")
        end = chosen.rfind("}")
        if start != -1 and end > start:
            chosen = chosen[start : end + 1]
        # Defensive cleanup for occasional trailing commas before } or ]
        chosen = re.sub(r",\s*([}\]])", r"\1", chosen)
        return json.loads(chosen)

    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        self.last_error = None
        self.last_raw_json = None
        if not self.project:
            self.last_error = "GOOGLE_CLOUD_PROJECT not found"
            if self.strict_live:
                raise RuntimeError(self.last_error)
            return self._fallback.ground_scene(rgbd, instruction)

        prompt = (
            "You are a robotic manipulation VLM grounder looking at a tabletop RGB camera image.\n"
            f'Task instruction: "{instruction}"\n'
            "Locate ONLY using the image and instruction:\n"
            "1. target_box: tight [ymin, xmin, ymax, xmax] bounding box in 0..1000 coordinates around the target colored 3D block to push.\n"
            "2. goal_box: tight [ymin, xmin, ymax, xmax] bounding box in 0..1000 coordinates around the flat colored target zone pad on the table.\n"
            "3. obstacles: list of any thin/tall cyan/teal glass barrier or blocking obstacle walls on the table "
            "(do NOT include the white/grey robot arm or other movable red/blue blocks). Empty list [] if no barrier is visible.\n"
            "4. target_material: 'heavy', 'fragile', or 'standard' inferred from the instruction.\n"
            'Return ONLY valid JSON: {"target_box": [y0,x0,y1,x1], "target_material": "heavy|standard|fragile", '
            '"goal_box": [y0,x0,y1,x1], "obstacles": [{"name": "glass_barrier", "box": [y0,x0,y1,x1], "material": "fragile|rigid"}]}'
        )
        vertex_schema = {
            "type": "OBJECT",
            "properties": {
                "target_box": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                "target_material": {"type": "STRING", "enum": ["heavy", "standard", "fragile"]},
                "goal_box": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                "obstacles": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "name": {"type": "STRING"},
                            "box": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                            "material": {"type": "STRING", "enum": ["fragile", "rigid"]},
                        },
                        "required": ["name", "box", "material"],
                    },
                },
            },
            "required": ["target_box", "target_material", "goal_box", "obstacles"],
        }
        png_b64 = base64.b64encode(encode_rgb_png(rgbd.rgb)).decode("ascii")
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
                "responseMimeType": "application/json",
                "responseSchema": vertex_schema,
                "thinkingConfig": {"thinkingLevel": self.thinking_level},
            },
        }
        host = (
            "https://aiplatform.googleapis.com"
            if self.location == "global"
            else f"https://{self.location}-aiplatform.googleapis.com"
        )
        # Try primary model with 429 backoff, then fast fallback model if quota-throttled
        candidates = [self.model_name]
        if self.model_name != "gemini-4-hydrogen":
            candidates.append("gemini-4-hydrogen")
        if "gemini-3.5-flash-lite" not in candidates:
            candidates.append("gemini-3.5-flash-lite")

        try:
            token = self._get_adc_access_token()
            body = None
            used_model = self.model_name
            last_http_exc: Exception | None = None
            for cand_model in candidates:
                url = (
                    f"{host}/v1beta1/projects/{self.project}/locations/{self.location}"
                    f"/publishers/google/models/{cand_model}:generateContent"
                )
                for attempt in range(2):
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {token}",
                            "x-goog-user-project": self.project,
                        },
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                        used_model = cand_model
                        break
                    except urllib.error.HTTPError as exc:
                        last_http_exc = exc
                        if exc.code == 429 and attempt == 0:
                            time.sleep(2.5)
                            continue
                        if exc.code in (404, 429):
                            break
                        raise
                if body is not None:
                    break
            if body is None:
                if last_http_exc is not None:
                    raise last_http_exc
                raise RuntimeError("Vertex AI returned no response body")
            parsed = self._extract_vertex_json(body)
            self.last_raw_json = parsed

            t_det = self._helper._backproject_norm_box(rgbd, parsed["target_box"], elevated=True)
            g_det = self._helper._backproject_norm_box(rgbd, parsed["goal_box"], elevated=False)
            if t_det is None or g_det is None:
                raise ValueError(f"Back-projection found too few valid depth pixels for VLM boxes: {parsed}")

            t_center, t_half = t_det
            g_center = np.array([g_det[0][0], g_det[0][1], float(t_center[2]) + 0.008], dtype=np.float64)

            obs_list: list[GroundedObstacle3D] = []
            for idx, ob in enumerate(parsed.get("obstacles", [])):
                o_det = self._helper._backproject_norm_box(rgbd, ob["box"], elevated=True)
                if o_det is not None:
                    obs_list.append(
                        GroundedObstacle3D(
                            name=str(ob.get("name", f"obstacle_{idx}")),
                            center=o_det[0],
                            half_extents=o_det[1],
                            material_tag=str(ob.get("material", "fragile")),
                        )
                    )

            t_col, g_col, _, _ = _parse_instruction_semantics(instruction)
            return _build_plan_from_detections(
                instruction=instruction,
                backend_name=f"vertex:{used_model}",
                target_color=t_col,
                goal_color=g_col,
                target_center=t_center,
                target_half_size=float(0.5 * (t_half[0] + t_half[1])),
                goal_center=g_center,
                obstacles=obs_list,
                target_material=str(parsed.get("target_material", "standard")),
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:350]
            self.last_error = f"HTTP {exc.code}: {err_body}"
            if self.strict_live:
                raise RuntimeError(self.last_error) from exc
            return self._fallback.ground_scene(rgbd, instruction)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if self.strict_live:
                raise
            return self._fallback.ground_scene(rgbd, instruction)


class Qwen25VLPlanner(VLMSemanticPlanner):
    """Open-source local/Kaggle GPU VLM planner using ``Qwen/Qwen2.5-VL-3B-Instruct``.

    100% open & ungated on HuggingFace — runs directly on Free Kaggle T4 (16 GB VRAM)
    in fp16 (~6.5 GB VRAM) with ZERO Gemini API dependency and ZERO HuggingFace token!
    Parses Qwen2.5-VL JSON pixel boxes ``[x1, y1, x2, y2]`` (in pixel space) and
    back-projects them through ``rgbd.points_world`` into exact 3D metric world poses.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        strict_live: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.strict_live = bool(strict_live)
        self._model = None
        self._processor = None
        self.last_raw_json: dict | None = None
        self.last_error: str | None = None
        self._helper = GeminiVLMPlanner(api_key="")
        self._fallback = RGBDColorDepthGrounder()

    def _lazy_load(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # type: ignore[import-not-found]

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self._model.eval()
            return True
        except Exception as exc:
            self.last_error = f"LoadError({type(exc).__name__}): {exc}"
            if self.strict_live:
                raise
            return False

    @staticmethod
    def xyxy_pixels_to_norm_yxyx(
        box_xyxy: Sequence[float], width: int, height: int
    ) -> list[float]:
        """Convert Qwen2.5-VL pixel-space [x0, y0, x1, y1] -> normalized 0..1000 [y0, x0, y1, x1]."""
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        # Handle both pixel coords (<= max(W,H)) and 0..1000 coords gracefully
        if max(x1, y1) > max(width, height) * 1.15:
            return [y0, x0, y1, x1]
        return [
            y0 * 1000.0 / max(height, 1),
            x0 * 1000.0 / max(width, 1),
            y1 * 1000.0 / max(height, 1),
            x1 * 1000.0 / max(width, 1),
        ]

    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        self.last_error = None
        self.last_raw_json = None
        if not self._lazy_load():
            return self._fallback.ground_scene(rgbd, instruction)

        h, w, _ = rgbd.rgb.shape
        prompt = (
            f"You are a robotic manipulation vision-language grounder on a {w}x{h} pixel tabletop image.\n"
            f'Instruction: "{instruction}"\n'
            f"Return ONLY valid JSON with pixel bounding boxes [x1, y1, x2, y2] (0<=x<={w}, 0<=y<={h}):\n"
            '{"target_box_xyxy": [x1,y1,x2,y2], "target_material": "heavy|standard|fragile", '
            '"goal_box_xyxy": [x1,y1,x2,y2], '
            '"obstacles": [{"name": "glass_barrier", "box_xyxy": [x1,y1,x2,y2], "material": "fragile|rigid"}]}\n'
            "Include any cyan/teal glass barrier or blocking wall in obstacles (do NOT include the white/grey robot arm). "
            "Use [] if no barrier is visible."
        )
        try:
            import torch  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]

            img = Image.fromarray(rgbd.rgb)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_prompt], images=[img], padding=True, return_tensors="pt"
            ).to(self._model.device)
            with torch.no_grad():
                gen_ids = self._model.generate(**inputs, max_new_tokens=220, do_sample=False)
            trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
            raw_out = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

            start, end = raw_out.find("{"), raw_out.rfind("}")
            if start != -1 and end > start:
                raw_out = raw_out[start : end + 1]
            raw_out = re.sub(r",\s*([}\]])", r"\1", raw_out)
            parsed = json.loads(raw_out)
            self.last_raw_json = parsed

            t_box = self.xyxy_pixels_to_norm_yxyx(parsed["target_box_xyxy"], w, h)
            g_box = self.xyxy_pixels_to_norm_yxyx(parsed["goal_box_xyxy"], w, h)
            t_det = self._helper._backproject_norm_box(rgbd, t_box, elevated=True)
            g_det = self._helper._backproject_norm_box(rgbd, g_box, elevated=False)
            if t_det is None or g_det is None:
                raise ValueError(f"Qwen2.5-VL boxes failed depth back-projection: {parsed}")

            t_center, t_half = t_det
            g_center = np.array([g_det[0][0], g_det[0][1], float(t_center[2]) + 0.008], dtype=np.float64)

            obs_list: list[GroundedObstacle3D] = []
            for idx, ob in enumerate(parsed.get("obstacles", [])):
                obox = self.xyxy_pixels_to_norm_yxyx(ob["box_xyxy"], w, h)
                o_det = self._helper._backproject_norm_box(rgbd, obox, elevated=True)
                if o_det is not None:
                    obs_list.append(
                        GroundedObstacle3D(
                            name=str(ob.get("name", f"obstacle_{idx}")),
                            center=o_det[0],
                            half_extents=o_det[1],
                            material_tag=str(ob.get("material", "fragile")),
                        )
                    )

            t_col, g_col, _, _ = _parse_instruction_semantics(instruction)
            return _build_plan_from_detections(
                instruction=instruction,
                backend_name=f"qwen25vl:{self.model_id}",
                target_color=t_col,
                goal_color=g_col,
                target_center=t_center,
                target_half_size=float(0.5 * (t_half[0] + t_half[1])),
                goal_center=g_center,
                obstacles=obs_list,
                target_material=str(parsed.get("target_material", "standard")),
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if self.strict_live:
                raise
            return self._fallback.ground_scene(rgbd, instruction)


class PaliGemmaVLMPlanner(VLMSemanticPlanner):
    """Plug-in adapter for local/Kaggle PaliGemma 2 (``google/paligemma2-3b-mix-224``).

    When ``transformers`` + ``torch`` weights are loaded on GPU/Kaggle, parses
    PaliGemma ``<locYYYY><locXXXX>...`` detection tokens and back-projects them
    through ``rgbd.points_world``. Falls back cleanly to ``RGBDColorDepthGrounder``
    if PyTorch/Transformers are not installed locally.
    """

    def __init__(self, model_id: str = "google/paligemma2-3b-mix-224", device: str = "cuda") -> None:
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._fallback = RGBDColorDepthGrounder()

    def _lazy_load(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoProcessor, PaliGemmaForConditionalGeneration  # type: ignore[import-not-found]

            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = PaliGemmaForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            ).to(self.device)
            self._model.eval()
            return True
        except Exception:
            return False

    @staticmethod
    def parse_paligemma_loc_tokens(output_text: str) -> list[tuple[str, list[float]]]:
        """Parse PaliGemma ``<loc0000><loc0000><loc1024><loc1024> label`` spans into 0..1000 boxes."""
        pattern = re.compile(
            r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>\s*([^;<\n]+)"
        )
        detections: list[tuple[str, list[float]]] = []
        for y0, x0, y1, x1, label in pattern.findall(output_text):
            box_1000 = [int(v) * 1000.0 / 1024.0 for v in (y0, x0, y1, x1)]
            detections.append((label.strip().lower(), box_1000))
        return detections

    def ground_scene(self, rgbd: RGBDFrame, instruction: str) -> SemanticScenePlan:
        if not self._lazy_load():
            return self._fallback.ground_scene(rgbd, instruction)

        t_col, g_col, t_mat, obs_mat = _parse_instruction_semantics(instruction)
        detect_prompt = f"detect {t_col} block ; {g_col} zone ; cyan barrier"
        try:
            import torch  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]

            img = Image.fromarray(rgbd.rgb)
            inputs = self._processor(text=detect_prompt, images=img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                gen = self._model.generate(**inputs, max_new_tokens=96, do_sample=False)
            decoded = self._processor.decode(gen[0], skip_special_tokens=False)
            dets = self.parse_paligemma_loc_tokens(decoded)

            helper = GeminiVLMPlanner(api_key="")
            t_det, g_det = None, None
            obs_list: list[GroundedObstacle3D] = []
            for label, box in dets:
                if t_col in label and "block" in label and t_det is None:
                    t_det = helper._backproject_norm_box(rgbd, box, elevated=True)
                elif g_col in label and g_det is None:
                    g_det = helper._backproject_norm_box(rgbd, box, elevated=False)
                elif "barrier" in label or "cyan" in label:
                    o_det = helper._backproject_norm_box(rgbd, box, elevated=True)
                    if o_det is not None:
                        obs_list.append(
                            GroundedObstacle3D(
                                name=f"{obs_mat}_barrier",
                                center=o_det[0],
                                half_extents=o_det[1],
                                material_tag=obs_mat,
                            )
                        )
            if t_det is None or g_det is None:
                return self._fallback.ground_scene(rgbd, instruction)

            t_center, t_half = t_det
            g_center = np.array([g_det[0][0], g_det[0][1], float(t_center[2]) + 0.008])
            return _build_plan_from_detections(
                instruction=instruction,
                backend_name=f"paligemma:{self.model_id}",
                target_color=t_col,
                goal_color=g_col,
                target_center=t_center,
                target_half_size=float(0.5 * (t_half[0] + t_half[1])),
                goal_center=g_center,
                obstacles=obs_list,
                target_material=t_mat,
            )
        except Exception:
            return self._fallback.ground_scene(rgbd, instruction)
