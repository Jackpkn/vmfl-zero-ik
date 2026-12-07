"""Google Cloud Vertex AI & Google AI Studio Gemini Vision backends."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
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
    """Skip Gemini thinking parts (``thought: true``) and return the final answer text."""
    parts = response_body["candidates"][0]["content"]["parts"]
    for part in reversed(parts):
        if isinstance(part, dict) and not part.get("thought") and part.get("text"):
            return str(part["text"])
    return str(parts[-1]["text"])


class VertexAIGeminiBackend(VLMReasonerBackend):
    """Heavy reasoning backend via Google Cloud Vertex AI ``v1beta1`` (ADC or Express Key)."""

    DEFAULT_MODELS: tuple[str, ...] = (
        "gemini-4-argon",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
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
        user_parts: list[dict[str, Any]] = [
            {"text": PRIMARY_IMAGE_CAPTION},
            {"inlineData": {"mimeType": "image/png", "data": png_to_b64(png_bytes)}},
        ]
        if aux_bytes is not None:
            user_parts.extend(
                [
                    {"text": lbl},
                    {"inlineData": {"mimeType": "image/png", "data": png_to_b64(aux_bytes)}},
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

            resp = None
            max_attempts = 2 if cand_model == candidates[0] else 1
            for attempt in range(max_attempts):
                resp = requests.post(url, headers=headers, params=params, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    self._last_served_model = cand_model
                    self._cooldown_until.pop(cand_model, None)
                    return parse_vlm_json_decision(_extract_non_thought_text(resp.json()))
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


class GeminiVisionBackend(VLMReasonerBackend):
    """Heavy reasoning backend via Google AI Studio REST API (``GEMINI_API_KEY``)."""

    DEFAULT_MODELS: tuple[str, ...] = (
        "gemini-4-argon",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-pro-preview",
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        thinking_level: str = "MEDIUM",
        draw_grid: bool = True,
        timeout_s: float = 45.0,
    ) -> None:
        self.model = model or _lookup_secret(("GEMINI_MODEL",)) or self.DEFAULT_MODELS[0]
        self._api_key = api_key or _lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        self.thinking_level = str(thinking_level)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self._last_served_model: str = self.model
        self._cooldown_until: dict[str, float] = {}

    @property
    def name(self) -> str:
        return f"gemini_vision:{self._last_served_model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY")))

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
        if not self._api_key:
            raise RuntimeError("GeminiVisionBackend requires GEMINI_API_KEY in environment or .env.")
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
        parts: list[dict[str, Any]] = [
            {"text": PRIMARY_IMAGE_CAPTION},
            {"inline_data": {"mime_type": "image/png", "data": png_to_b64(png_bytes)}},
        ]
        if aux_bytes is not None:
            parts.extend(
                [
                    {"text": lbl},
                    {"inline_data": {"mime_type": "image/png", "data": png_to_b64(aux_bytes)}},
                ]
            )
        parts.append({"text": user_text})

        candidates = [self.model] + [m for m in self.DEFAULT_MODELS if m != self.model]
        now = time.time()
        ordered = [m for m in candidates if now >= self._cooldown_until.get(m, 0.0)]
        cooled = [m for m in candidates if m not in ordered]
        candidates = ordered + cooled

        last_err = ""
        for cand_model in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
            payload = {
                "system_instruction": {"parts": [{"text": GENERIC_PHYSICAL_REASONER_PROMPT}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": self._generation_config(cand_model),
            }
            resp = None
            max_attempts = 2 if cand_model == candidates[0] else 1
            for attempt in range(max_attempts):
                resp = requests.post(url, params={"key": self._api_key}, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    self._last_served_model = cand_model
                    self._cooldown_until.pop(cand_model, None)
                    return parse_vlm_json_decision(_extract_non_thought_text(resp.json()))
                last_err = f"model={cand_model} HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 503) and attempt + 1 < max_attempts:
                    time.sleep(1.5)
                    continue
                if resp.status_code == 429:
                    self._cooldown_until[cand_model] = time.time() + 45.0
                break
            if resp is not None and resp.status_code not in (404, 429, 503):
                break
        raise RuntimeError(f"Gemini Vision API failed ({last_err})")
