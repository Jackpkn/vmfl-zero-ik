"""Modular VLM physical reasoning backends, prompts, image overlays, and factory."""

from vmfl_v2.vlm.anthropic import AnthropicClaudeBackend
from vmfl_v2.vlm.base import VLMReasonerBackend, _load_env_file_vars, _lookup_secret
from vmfl_v2.vlm.bedrock import AmazonBedrockVLMBackend
from vmfl_v2.vlm.factory import create_vlm_backend
from vmfl_v2.vlm.google import GeminiVisionBackend, VertexAIGeminiBackend
from vmfl_v2.vlm.image_utils import (
    _DIGITS_3X5,
    _draw_text_3x5,
    draw_coord_grid_overlay,
    rgb_to_png_bytes,
)
from vmfl_v2.vlm.local_qwen import Qwen25VLBackend
from vmfl_v2.vlm.mock import MockPlannerFn, MockVLMBackend
from vmfl_v2.vlm.openai_compat import OpenAICompatibleVLMBackend
from vmfl_v2.vlm.prompt import (
    GENERIC_PHYSICAL_REASONER_PROMPT,
    VLMPlanDecision,
    build_turn_user_prompt,
    parse_vlm_json_decision,
)

__all__ = [
    "AmazonBedrockVLMBackend",
    "AnthropicClaudeBackend",
    "GENERIC_PHYSICAL_REASONER_PROMPT",
    "GeminiVisionBackend",
    "MockPlannerFn",
    "MockVLMBackend",
    "OpenAICompatibleVLMBackend",
    "Qwen25VLBackend",
    "VLMPlanDecision",
    "VLMReasonerBackend",
    "VertexAIGeminiBackend",
    "build_turn_user_prompt",
    "create_vlm_backend",
    "draw_coord_grid_overlay",
    "parse_vlm_json_decision",
    "rgb_to_png_bytes",
]
