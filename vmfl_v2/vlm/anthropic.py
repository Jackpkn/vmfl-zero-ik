"""Anthropic Claude Messages Vision API backend (Claude Opus / Sonnet)."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import requests

from vmfl_v2.vlm.base import (
    PRIMARY_IMAGE_CAPTION,
    VLMReasonerBackend,
    _lookup_secret,
    png_to_b64,
    prepare_turn_inputs,
)
from vmfl_v2.vlm.prompt import (
    GENERIC_PHYSICAL_REASONER_PROMPT,
    VLMPlanDecision,
    parse_vlm_json_decision,
)


class AnthropicClaudeBackend(VLMReasonerBackend):
    """Frontier reasoning backend via Anthropic Messages API (``ANTHROPIC_API_KEY``)."""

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
        png_bytes, aux_bytes, user_text, lbl = prepare_turn_inputs(
            rgb=rgb,
            draw_grid=self.draw_grid,
            task_prompt=task_prompt,
            image_axes=image_axes,
            proprio_summary=proprio_summary,
            last_telemetry=last_telemetry,
            history=history,
            aux_rgb=aux_rgb,
            prior_tasks=prior_tasks,
            som_detections=som_detections,
            scene_memory=scene_memory,
            aux_label=aux_label,
        )
        content: list[dict[str, Any]] = [
            {"type": "text", "text": PRIMARY_IMAGE_CAPTION},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_to_b64(png_bytes)}},
        ]
        if aux_bytes is not None:
            content.extend(
                [
                    {"type": "text", "text": lbl},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_to_b64(aux_bytes)}},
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

        resp = None
        for attempt in range(2):
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            if resp.status_code == 200:
                blocks = resp.json().get("content", [])
                texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                return parse_vlm_json_decision("\n".join(texts).strip())
            if resp.status_code in (429, 503, 529) and attempt == 0:
                time.sleep(1.5)
                continue
            break
        assert resp is not None
        raise RuntimeError(f"Anthropic API failed (HTTP {resp.status_code}): {resp.text[:320]}")
