"""Factory for instantiating pluggable VLM physical reasoning backends."""

from __future__ import annotations

from typing import Sequence

from vmfl_v2.vlm.anthropic import AnthropicClaudeBackend
from vmfl_v2.vlm.base import VLMReasonerBackend
from vmfl_v2.vlm.bedrock import AmazonBedrockVLMBackend
from vmfl_v2.vlm.google import GeminiVisionBackend, VertexAIGeminiBackend
from vmfl_v2.vlm.local_qwen import Qwen25VLBackend
from vmfl_v2.vlm.mock import MockPlannerFn, MockVLMBackend
from vmfl_v2.vlm.openai_compat import OpenAICompatibleVLMBackend
from vmfl_v2.vlm.prompt import VLMPlanDecision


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
        return GeminiVisionBackend(model=model, thinking_level=thinking_level)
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
            return GeminiVisionBackend(model=model, thinking_level=thinking_level)
        if AnthropicClaudeBackend.is_available():
            return AnthropicClaudeBackend(model=model, base_url=base_url)
        if OpenAICompatibleVLMBackend.is_available():
            return OpenAICompatibleVLMBackend(model=model, base_url=base_url)
        if AmazonBedrockVLMBackend.is_available():
            return AmazonBedrockVLMBackend(model=model, region=region)
        return Qwen25VLBackend(model_id=model or "Qwen/Qwen2.5-VL-3B-Instruct")
    raise ValueError(f"Unknown VLM backend mode: {mode!r}")
