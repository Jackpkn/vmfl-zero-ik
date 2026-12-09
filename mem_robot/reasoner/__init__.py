"""Multi-image VLM clients and ablatable memory reasoner for ``mem_robot``."""

from __future__ import annotations

from mem_robot.reasoner.memory_reasoner import ActionDecision, MemoryReasoner
from mem_robot.reasoner.prompts import (
    ALLOWED_ACTIONS,
    ReasoningMode,
    allowed_actions_for_mode,
    build_system_prompt,
    build_turn_user_text,
)
from mem_robot.reasoner.vlm_client import (
    AnthropicMultiImageClient,
    GeminiStudioMultiImageClient,
    MockMultiImageClient,
    MultiImageVLMClient,
    OpenAICompatMultiImageClient,
    VertexMultiImageClient,
    create_vlm_client,
    parse_streaming_json,
)

__all__ = [
    "ALLOWED_ACTIONS",
    "ActionDecision",
    "AnthropicMultiImageClient",
    "GeminiStudioMultiImageClient",
    "MemoryReasoner",
    "MockMultiImageClient",
    "MultiImageVLMClient",
    "OpenAICompatMultiImageClient",
    "ReasoningMode",
    "VertexMultiImageClient",
    "allowed_actions_for_mode",
    "build_system_prompt",
    "build_turn_user_text",
    "create_vlm_client",
    "parse_streaming_json",
]
