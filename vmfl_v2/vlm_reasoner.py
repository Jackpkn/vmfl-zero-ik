"""Backwards-compatible public facade for the modular ``vmfl_v2.vlm`` package.

All provider adapters, prompts, image utilities, and factory logic now live in concise,
single-responsibility modules under ``vmfl_v2/vlm/``:
  - ``vmfl_v2.vlm.image_utils``   (PNG encoder & 0..1000 coordinate ruler grid)
  - ``vmfl_v2.vlm.prompt``        (system prompt, ``VLMPlanDecision``, JSON parser)
  - ``vmfl_v2.vlm.base``          (``VLMReasonerBackend`` ABC & secret/image prep helpers)
  - ``vmfl_v2.vlm.google``        (``VertexAIGeminiBackend``, ``GeminiVisionBackend``)
  - ``vmfl_v2.vlm.anthropic``     (``AnthropicClaudeBackend``)
  - ``vmfl_v2.vlm.openai_compat`` (``OpenAICompatibleVLMBackend``)
  - ``vmfl_v2.vlm.bedrock``       (``AmazonBedrockVLMBackend``)
  - ``vmfl_v2.vlm.local_qwen``    (``Qwen25VLBackend``)
  - ``vmfl_v2.vlm.mock``          (``MockVLMBackend``)
  - ``vmfl_v2.vlm.factory``       (``create_vlm_backend``)
"""

from vmfl_v2.vlm import (
    AmazonBedrockVLMBackend,
    AnthropicClaudeBackend,
    GENERIC_PHYSICAL_REASONER_PROMPT,
    GeminiVisionBackend,
    MockPlannerFn,
    MockVLMBackend,
    OpenAICompatibleVLMBackend,
    Qwen25VLBackend,
    VLMPlanDecision,
    VLMReasonerBackend,
    VertexAIGeminiBackend,
    _DIGITS_3X5,
    _draw_text_3x5,
    _load_env_file_vars,
    _lookup_secret,
    build_turn_user_prompt,
    create_vlm_backend,
    draw_coord_grid_overlay,
    parse_vlm_json_decision,
    rgb_to_png_bytes,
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
