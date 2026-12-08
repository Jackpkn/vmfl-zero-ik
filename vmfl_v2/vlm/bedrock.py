"""Amazon Bedrock Runtime Converse Vision backend (Bearer Token or AWS IAM / aws login)."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np

from vmfl_v2.vlm.base import (
    PRIMARY_IMAGE_CAPTION,
    VLMReasonerBackend,
    _lookup_secret,
    prepare_turn_inputs,
)
from vmfl_v2.vlm.prompt import (
    GENERIC_PHYSICAL_REASONER_PROMPT,
    VLMPlanDecision,
    parse_vlm_json_decision,
)

_BEDROCK_CACHE_POINT_MARKERS: tuple[str, ...] = ("anthropic.claude", "amazon.nova")


class AmazonBedrockVLMBackend(VLMReasonerBackend):
    """Multimodal vision backend via Amazon Bedrock Runtime Converse API (``boto3``).

    Supports both authentication flows cleanly:
      - **Bedrock API Key (Bearer Token):** ``AWS_BEARER_TOKEN_BEDROCK`` in env or ``.env``
        (isolates botocore config/credentials files so stale ``~/.aws`` profiles never interfere).
      - **Standard AWS Credentials / ``aws login`` / IAM / SSO:** standard boto3 credential chain
        (with ``botocore[crt]`` installed for ``aws login`` sessions).
    """

    DEFAULT_MODELS: tuple[str, ...] = (
        "global.moonshotai.kimi-k3.1",
        "qwen.qwen3-vl-235b-a22b",
        "moonshotai.kimi-k2.5",
        "global.anthropic.claude-sonnet-4-6",
        "global.anthropic.claude-opus-4-6-v1",
        "apac.amazon.nova-pro-v1:0",
        "google.gemma-3-27b-it",
    )

    def __init__(
        self,
        *,
        model: str | None = None,
        region: str | None = None,
        bearer_token: str | None = None,
        enable_cache: bool = True,
        draw_grid: bool = True,
        timeout_s: float = 60.0,
        max_tokens: int = 2048,
    ) -> None:
        self._explicit_model = bool(model)
        self.model = model or _lookup_secret(("BEDROCK_MODEL_ID", "AWS_BEDROCK_MODEL_ID")) or self.DEFAULT_MODELS[0]
        self._bearer_token = bearer_token or _lookup_secret(("AWS_BEARER_TOKEN_BEDROCK",))
        self.region = region or _lookup_secret(("AWS_REGION", "AWS_DEFAULT_REGION")) or self._detect_aws_region()
        self.enable_cache = bool(enable_cache)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self._client: Any = None
        self._last_served_model: str = self.model
        self._blocked_models: set[str] = set()
        self._no_temp_models: set[str] = set()
        self._no_cache_models: set[str] = set()

    @staticmethod
    def _detect_aws_region() -> str:
        try:
            import boto3

            reg = boto3.Session().region_name
            if reg:
                return str(reg)
        except Exception:
            pass
        return "ap-south-1"

    @property
    def name(self) -> str:
        auth_mode = "bearer" if self._bearer_token else "iam"
        return f"bedrock:{self._last_served_model}({self.region},{auth_mode})"

    @classmethod
    def is_available(cls) -> bool:
        return bool(_lookup_secret(("AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID")))

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
            import botocore.session
            from botocore.config import Config
        except ImportError as exc:
            raise RuntimeError(
                'AmazonBedrockVLMBackend requires `boto3` and `botocore[crt]` (install with `uv add boto3 "botocore[crt]"`).'
            ) from exc

        boto_cfg = Config(
            read_timeout=int(self.timeout_s),
            retries={"max_attempts": 5, "mode": "adaptive"},
        )
        if self._bearer_token:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = self._bearer_token
            bc_session = botocore.session.Session()
            bc_session.set_config_variable("config_file", os.devnull)
            bc_session.set_config_variable("credentials_file", os.devnull)
            session = boto3.Session(botocore_session=bc_session)
            self._client = session.client("bedrock-runtime", region_name=self.region, config=boto_cfg)
        else:
            self._client = boto3.client("bedrock-runtime", region_name=self.region, config=boto_cfg)
        return self._client

    @staticmethod
    def _build_system_blocks(model_id: str, *, enable_cache: bool) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = [{"text": GENERIC_PHYSICAL_REASONER_PROMPT}]
        low = model_id.lower()
        if enable_cache and any(marker in low for marker in _BEDROCK_CACHE_POINT_MARKERS):
            blocks.append({"cachePoint": {"type": "default"}})
        return blocks

    @staticmethod
    def _extract_converse_text(response: dict[str, Any]) -> str:
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        texts = [str(b["text"]) for b in blocks if isinstance(b, dict) and "text" in b]
        return "\n".join(texts).strip()

    def _candidate_models(self) -> list[str]:
        if self._explicit_model:
            return [self.model]
        raw = [self._last_served_model, self.model, *self.DEFAULT_MODELS]
        seen: set[str] = set()
        out: list[str] = []
        for m in raw:
            if m not in seen and m not in self._blocked_models:
                seen.add(m)
                out.append(m)
        return out or [self.model]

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
        client = self._get_client()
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
            {"text": PRIMARY_IMAGE_CAPTION},
            {"image": {"format": "png", "source": {"bytes": png_bytes}}},
        ]
        if aux_bytes is not None:
            content.extend(
                [
                    {"text": lbl},
                    {"image": {"format": "png", "source": {"bytes": aux_bytes}}},
                ]
            )
        content.append({"text": user_text})

        last_err = ""
        for cand_model in self._candidate_models():
            use_cache = self.enable_cache and (cand_model not in self._no_cache_models)
            use_temp = cand_model not in self._no_temp_models
            for _ in range(3):
                system_blocks = self._build_system_blocks(cand_model, enable_cache=use_cache)
                inf_cfg: dict[str, Any] = {"maxTokens": self.max_tokens}
                if use_temp:
                    inf_cfg["temperature"] = 0.1
                try:
                    resp = client.converse(
                        modelId=cand_model,
                        system=system_blocks,
                        messages=[{"role": "user", "content": content}],
                        inferenceConfig=inf_cfg,
                    )
                    self._last_served_model = cand_model
                    return parse_vlm_json_decision(self._extract_converse_text(resp))
                except Exception as exc:
                    err_resp = getattr(exc, "response", None)
                    err_code = str(err_resp.get("Error", {}).get("Code", "")) if isinstance(err_resp, dict) else ""
                    err_msg = str(err_resp.get("Error", {}).get("Message", str(exc))) if isinstance(err_resp, dict) else str(exc)
                    last_err = f"model={cand_model} ({err_code or type(exc).__name__}): {err_msg[:260]}"
                    low_msg = err_msg.lower()
                    if use_temp and err_code == "ValidationException" and "temperature" in low_msg:
                        self._no_temp_models.add(cand_model)
                        use_temp = False
                        continue
                    if use_cache and err_code == "ValidationException" and "cache" in low_msg:
                        self._no_cache_models.add(cand_model)
                        use_cache = False
                        continue
                    if err_code in ("UnrecognizedClientException", "ExpiredTokenException") or any(
                        tok in low_msg for tok in ("authentication failed", "expired", "reauthenticate", "aws login")
                    ):
                        raise RuntimeError(
                            f"Amazon Bedrock authentication failed ({last_err}). "
                            "Run `aws login` to refresh your AWS session or set a valid `AWS_BEARER_TOKEN_BEDROCK` in `.env`."
                        ) from exc
                    if err_code in ("ResourceNotFoundException", "AccessDeniedException", "ValidationException") and not self._explicit_model:
                        self._blocked_models.add(cand_model)
                        break
                    raise RuntimeError(f"Amazon Bedrock Converse API failed ({last_err})") from exc

        raise RuntimeError(f"Amazon Bedrock Converse API failed across candidate models ({last_err})")
