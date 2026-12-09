"""Multi-image VLM clients and resilient streaming JSON parser for ``mem_robot``."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
import time
from typing import Any, Callable, Sequence

import requests

from vmfl_v2.vlm.base import _lookup_secret, png_to_b64
from vmfl_v2.vlm.google import _extract_non_thought_text, _get_gcloud_adc_token, _read_adc_json

_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)
_FENCE_LINE_RE = re.compile(r"^\s*```(?:json)?\s*$", flags=re.IGNORECASE | re.MULTILINE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _scan_first_json_dict(text: str) -> dict[str, Any] | None:
    """Scan ``text`` left-to-right for the first valid JSON object via ``raw_decode``."""
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            repaired = _TRAILING_COMMA_RE.sub(r"\1", text[idx:])
            try:
                obj, _ = decoder.raw_decode(repaired, 0)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        pos = idx + 1


def parse_streaming_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first valid JSON object from prose/markdown-wrapped text."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty VLM response; expected a JSON object.")

    for match in _FENCE_BLOCK_RE.finditer(raw_text):
        parsed = _scan_first_json_dict(match.group(1))
        if parsed is not None:
            return parsed

    cleaned = _FENCE_LINE_RE.sub("", raw_text).strip()
    parsed = _scan_first_json_dict(cleaned)
    if parsed is not None:
        return parsed

    raise ValueError(f"Could not parse a valid JSON object from VLM response: {raw_text[:240]!r}")


def _request_json_with_backoff(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str] | None,
    payload: dict[str, Any],
    timeout_s: float,
    max_attempts: int,
    base_backoff_s: float,
    retry_statuses: tuple[int, ...] = (429, 500, 503),
    provider_name: str = "VLM",
    on_400: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """POST JSON payload with exponential backoff on transient HTTP or network errors."""
    last_err = ""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            resp = requests.post(url, headers=headers, params=params, json=payload, timeout=timeout_s)
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                time.sleep(min(30.0, base_backoff_s * (2**attempt)))
                continue
            break

        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError as exc:
                raise ValueError(f"{provider_name} returned non-JSON 200 body: {resp.text[:240]!r}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"{provider_name} returned unexpected JSON root {type(data).__name__}")
            return data

        last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
        if resp.status_code == 400 and on_400 is not None and on_400(payload):
            continue
        if resp.status_code in retry_statuses and attempt + 1 < attempts:
            time.sleep(min(30.0, base_backoff_s * (2**attempt)))
            continue
        break

    raise RuntimeError(f"{provider_name} request failed ({last_err})")


def _extract_gemini_json(body: dict[str, Any]) -> dict[str, Any]:
    """Extract non-thought text from a Gemini/Vertex response body and parse JSON."""
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"Gemini response missing candidates: {str(body)[:240]}")
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts:
        raise ValueError(f"Gemini response missing content parts: {str(body)[:240]}")

    non_thought_texts = [
        str(p["text"])
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and p.get("text")
    ]
    if not any(t.strip() for t in non_thought_texts):
        raise ValueError(f"Gemini response contained no non-thought text parts: {str(body)[:240]}")

    primary_text = _extract_non_thought_text(body)
    try:
        return parse_streaming_json(primary_text)
    except ValueError:
        if len(non_thought_texts) > 1:
            return parse_streaming_json("\n".join(non_thought_texts))
        raise


def _build_gemini_parts(
    blocks: Sequence[tuple[str, bytes | None]],
    *,
    camel_case: bool,
) -> list[dict[str, Any]]:
    """Convert ordered ``(text, png_bytes)`` blocks into Gemini API content parts."""
    parts: list[dict[str, Any]] = []
    for text, img_bytes in blocks:
        if text:
            parts.append({"text": text})
        if img_bytes is not None:
            b64 = png_to_b64(img_bytes)
            if camel_case:
                parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
            else:
                parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
    if not parts:
        parts.append({"text": "Return STRICT JSON."})
    return parts


def _gemini_generation_config(
    model: str,
    *,
    temperature: float,
    max_tokens: int,
    thinking_level: str,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_tokens),
        "responseMimeType": "application/json",
    }
    m_low = model.lower()
    if any(tok in m_low for tok in ("gemini-4", "gemini-3", "argon", "hydrogen", "carbon")):
        cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        # Thinking tokens share maxOutputTokens on Gemini 3/4 models; guarantee room for JSON output.
        cfg["maxOutputTokens"] = max(int(max_tokens), 12288)
    elif "2.5" in m_low:
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
    return cfg


class MultiImageVLMClient(ABC):
    """Abstract multi-image VLM JSON completion client."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        """Execute one multi-image reasoning call and return the parsed JSON object."""


class VertexMultiImageClient(MultiImageVLMClient):
    """Multi-image Vertex AI Gemini client honoring ``VERTEX_MODEL`` (default ``gemini-3-flash-preview``)."""

    DEFAULT_MODEL = "gemini-3-flash-preview"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        project: str | None = None,
        location: str | None = None,
        thinking_level: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 12288,
        timeout_s: float = 60.0,
        max_attempts: int = 6,
        base_backoff_s: float = 3.0,
    ) -> None:
        self.model = model or _lookup_secret(("VERTEX_MODEL",)) or self.DEFAULT_MODEL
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
        self.thinking_level = str(thinking_level or _lookup_secret(("VERTEX_THINKING_LEVEL",)) or "LOW")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_attempts = int(max_attempts)
        self.base_backoff_s = float(base_backoff_s)
        self._cached_token = ""
        self._token_expires_at = 0.0

    @property
    def name(self) -> str:
        return f"vertex:{self.model}"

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

    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        token, proj = self._get_token_and_project()
        use_adc = bool(token and proj)
        if not use_adc and not self._api_key:
            raise RuntimeError(
                "VertexMultiImageClient requires active Vertex ADC + project or VERTEX_API_KEY."
            )

        headers = {"Content-Type": "application/json"}
        if use_adc:
            loc = self._location
            host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
            url = (
                f"https://{host}/v1beta1/projects/{proj}/locations/{loc}/publishers/google/"
                f"models/{self.model}:generateContent"
            )
            headers["Authorization"] = f"Bearer {token}"
            headers["x-goog-user-project"] = str(proj)
            params: dict[str, str] = {}
        else:
            url = (
                f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/"
                f"{self.model}:generateContent"
            )
            params = {"key": str(self._api_key)}

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": _build_gemini_parts(blocks, camel_case=True)}],
            "generationConfig": _gemini_generation_config(
                self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                thinking_level=self.thinking_level,
            ),
        }
        body = _request_json_with_backoff(
            url,
            headers=headers,
            params=params,
            payload=payload,
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            base_backoff_s=self.base_backoff_s,
            provider_name="Vertex AI",
        )
        return _extract_gemini_json(body)


class GeminiStudioMultiImageClient(MultiImageVLMClient):
    """Multi-image Google AI Studio REST client (``GEMINI_API_KEY``)."""

    DEFAULT_MODEL = "gemini-3-flash-preview"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        thinking_level: str = "MEDIUM",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        timeout_s: float = 45.0,
        max_attempts: int = 3,
        base_backoff_s: float = 1.5,
    ) -> None:
        self.model = model or _lookup_secret(("GEMINI_MODEL",)) or self.DEFAULT_MODEL
        self._api_key = api_key or _lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        self.thinking_level = str(thinking_level)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_attempts = int(max_attempts)
        self.base_backoff_s = float(base_backoff_s)

    @property
    def name(self) -> str:
        return f"gemini:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY")))

    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("GeminiStudioMultiImageClient requires GEMINI_API_KEY or GOOGLE_API_KEY.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": _build_gemini_parts(blocks, camel_case=False)}],
            "generationConfig": _gemini_generation_config(
                self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                thinking_level=self.thinking_level,
            ),
        }
        body = _request_json_with_backoff(
            url,
            headers={"Content-Type": "application/json"},
            params={"key": str(self._api_key)},
            payload=payload,
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            base_backoff_s=self.base_backoff_s,
            provider_name="Gemini Studio",
        )
        return _extract_gemini_json(body)


class AnthropicMultiImageClient(MultiImageVLMClient):
    """Multi-image Anthropic Messages API client."""

    DEFAULT_MODEL = "claude-opus-4-6"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
        base_backoff_s: float = 1.5,
    ) -> None:
        self.model = model or _lookup_secret(("ANTHROPIC_MODEL",)) or self.DEFAULT_MODEL
        self._api_key = api_key or _lookup_secret(("ANTHROPIC_API_KEY",))
        raw_base = base_url or _lookup_secret(("ANTHROPIC_BASE_URL",)) or "https://api.anthropic.com"
        self.base_url = raw_base.rstrip("/")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_attempts = int(max_attempts)
        self.base_backoff_s = float(base_backoff_s)

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("ANTHROPIC_API_KEY",)))

    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("AnthropicMultiImageClient requires ANTHROPIC_API_KEY.")

        content: list[dict[str, Any]] = []
        for text, img_bytes in blocks:
            if text:
                content.append({"type": "text", "text": text})
            if img_bytes is not None:
                content.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": png_to_b64(img_bytes)},
                    }
                )
        if not content:
            content.append({"type": "text", "text": "Return STRICT JSON."})

        url = f"{self.base_url}/messages" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": str(self._api_key),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content}],
        }
        body = _request_json_with_backoff(
            url,
            headers=headers,
            params=None,
            payload=payload,
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            base_backoff_s=self.base_backoff_s,
            retry_statuses=(429, 500, 503, 529),
            provider_name="Anthropic",
        )
        blocks_out = body.get("content", [])
        texts = [
            str(item.get("text", ""))
            for item in blocks_out
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return parse_streaming_json("\n".join(texts).strip())


class OpenAICompatMultiImageClient(MultiImageVLMClient):
    """Multi-image OpenAI-compatible client (OpenAI, OpenRouter, vLLM, Ollama / local Qwen3.5-VL)."""

    DEFAULT_MODEL = "gpt-5"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
        base_backoff_s: float = 1.5,
    ) -> None:
        self.model = model or _lookup_secret(("OPENAI_MODEL", "QWEN_MODEL")) or self.DEFAULT_MODEL
        if api_key is not None:
            self._api_key = api_key.strip() or None
        else:
            self._api_key = _lookup_secret(("OPENAI_API_KEY", "OPENROUTER_API_KEY"))
        raw_base = (
            base_url
            or _lookup_secret(("OPENAI_BASE_URL", "QWEN_BASE_URL", "VLLM_BASE_URL"))
            or "https://api.openai.com/v1"
        )
        self.base_url = raw_base.rstrip("/")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_attempts = int(max_attempts)
        self.base_backoff_s = float(base_backoff_s)

    @property
    def name(self) -> str:
        return f"openai_compat:{self.model}"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("OPENAI_API_KEY", "OPENROUTER_API_KEY", "QWEN_BASE_URL", "VLLM_BASE_URL")))

    def _is_remote_hosted(self) -> bool:
        low = self.base_url.lower()
        return "api.openai.com" in low or "openrouter.ai" in low

    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        if not self._api_key and self._is_remote_hosted():
            raise RuntimeError("OpenAICompatMultiImageClient requires OPENAI_API_KEY for remote endpoints.")

        content: list[dict[str, Any]] = []
        for text, img_bytes in blocks:
            if text:
                content.append({"type": "text", "text": text})
            if img_bytes is not None:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_to_b64(img_bytes)}", "detail": "high"},
                    }
                )
        if not content:
            content.append({"type": "text", "text": "Return STRICT JSON."})

        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        relaxed = {"done": False}

        def _relax_400(p: dict[str, Any]) -> bool:
            if relaxed["done"]:
                return False
            relaxed["done"] = True
            p.pop("max_completion_tokens", None)
            p["max_tokens"] = self.max_tokens
            p.pop("response_format", None)
            return True

        body = _request_json_with_backoff(
            url,
            headers=headers,
            params=None,
            payload=payload,
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            base_backoff_s=self.base_backoff_s,
            provider_name="OpenAI-compat",
            on_400=_relax_400,
        )
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"OpenAI-compat response missing choices: {str(body)[:240]}")
        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        msg_content = msg.get("content")
        if isinstance(msg_content, list):
            raw_text = "\n".join(
                str(part.get("text", ""))
                for part in msg_content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            raw_text = str(msg_content or "")
        return parse_streaming_json(raw_text)


class MockMultiImageClient(MultiImageVLMClient):
    """Deterministic offline mock VLM client for unit and CI verification."""

    def __init__(
        self,
        mock_fn: Callable[[str, Sequence[tuple[str, bytes | None]]], dict[str, Any] | str] | None = None,
        *,
        default_response: dict[str, Any] | None = None,
    ) -> None:
        self._mock_fn = mock_fn
        self._default_response = (
            dict(default_response)
            if default_response is not None
            else {"action": "DONE", "reasoning": "Default mock completion."}
        )
        self.calls: list[tuple[str, list[tuple[str, bytes | None]]]] = []

    @property
    def name(self) -> str:
        return "mock"

    def complete_json(
        self,
        system_prompt: str,
        blocks: Sequence[tuple[str, bytes | None]],
    ) -> dict[str, Any]:
        recorded_blocks = list(blocks)
        self.calls.append((system_prompt, recorded_blocks))
        if self._mock_fn is None:
            return dict(self._default_response)
        result = self._mock_fn(system_prompt, recorded_blocks)
        if isinstance(result, str):
            return parse_streaming_json(result)
        if isinstance(result, dict):
            return dict(result)
        raise ValueError(f"MockMultiImageClient expected dict or str, got {type(result).__name__}")


def create_vlm_client(
    backend: str = "vertex",
    *,
    model: str | None = None,
    mock_fn: Callable[[str, Sequence[tuple[str, bytes | None]]], dict[str, Any] | str] | None = None,
    base_url: str | None = None,
) -> MultiImageVLMClient:
    """Instantiate a configured ``MultiImageVLMClient`` by backend name."""
    key = backend.strip().lower()
    if key == "mock":
        return MockMultiImageClient(mock_fn=mock_fn)
    if key == "vertex":
        return VertexMultiImageClient(model=model)
    if key in ("gemini", "google"):
        return GeminiStudioMultiImageClient(model=model)
    if key in ("anthropic", "claude"):
        return AnthropicMultiImageClient(model=model, base_url=base_url)
    if key in ("openai", "openai_compat"):
        return OpenAICompatMultiImageClient(model=model, base_url=base_url)
    if key in ("qwen", "local_qwen"):
        resolved_model = model or _lookup_secret(("QWEN_MODEL",)) or "Qwen/Qwen3.5-VL-7B-Instruct"
        resolved_base = (
            base_url
            or _lookup_secret(("QWEN_BASE_URL", "VLLM_BASE_URL"))
            or "http://127.0.0.1:8000/v1"
        )
        resolved_key = _lookup_secret(("QWEN_API_KEY",)) or ""
        return OpenAICompatMultiImageClient(
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_base,
        )
    if key == "auto":
        if VertexMultiImageClient.is_available():
            return VertexMultiImageClient(model=model)
        if GeminiStudioMultiImageClient.is_available():
            return GeminiStudioMultiImageClient(model=model)
        if AnthropicMultiImageClient.is_available():
            return AnthropicMultiImageClient(model=model, base_url=base_url)
        if OpenAICompatMultiImageClient.is_available():
            return OpenAICompatMultiImageClient(model=model, base_url=base_url)
        return VertexMultiImageClient(model=model)
    raise ValueError(f"Unknown VLM backend: {backend!r}")
