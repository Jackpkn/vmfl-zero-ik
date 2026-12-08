"""Abstract VLM backend interface, secret lookup, and shared image/prompt preparation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vmfl_v2.vlm.image_utils import draw_coord_grid_overlay, rgb_to_png_bytes
from vmfl_v2.vlm.prompt import VLMPlanDecision, build_turn_user_prompt

PRIMARY_IMAGE_CAPTION = (
    "Image 1 (PRIMARY calibrated view with 0..1000 coordinate grid — "
    "ALWAYS output target_id or box_yxyx in Image 1 coordinates):"
)
AUX_IMAGE_CAPTION = (
    "Image 2 (AUXILIARY view — inspect 3D height, open/closed containers, "
    "gripper alignment, and physical obstructions):"
)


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


def prepare_turn_inputs(
    *,
    rgb: np.ndarray,
    draw_grid: bool,
    task_prompt: str,
    image_axes: dict[str, str],
    proprio_summary: dict[str, Any],
    last_telemetry: dict[str, Any] | None,
    history: Sequence[dict[str, Any]],
    aux_rgb: np.ndarray | None,
    prior_tasks: Sequence[dict[str, Any]],
    som_detections: Sequence[dict[str, Any]],
    scene_memory: Sequence[dict[str, Any]],
    aux_label: str | None,
) -> tuple[bytes, bytes | None, str, str]:
    """Encode primary/aux PNG bytes and render the per-turn user prompt once cleanly."""
    img = draw_coord_grid_overlay(rgb) if draw_grid else rgb
    png_bytes = rgb_to_png_bytes(img)
    aux_bytes = rgb_to_png_bytes(aux_rgb) if aux_rgb is not None else None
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
    resolved_aux_label = aux_label or AUX_IMAGE_CAPTION
    return png_bytes, aux_bytes, user_text, resolved_aux_label


def png_to_b64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("ascii")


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
    """Resolve an API key or config value from env, repo ``.env``, or ``~/.tori/.env``."""
    for k in keys:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    repo_env = Path(__file__).resolve().parent.parent.parent / ".env"
    home_tori_env = Path.home() / ".tori" / ".env"
    for p in (repo_env, home_tori_env):
        parsed = _load_env_file_vars(p)
        for k in keys:
            if k in parsed and parsed[k]:
                return parsed[k]
    return None
