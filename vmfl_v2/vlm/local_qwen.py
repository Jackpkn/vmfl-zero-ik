"""Local zero-cost Qwen2.5-VL backend (HuggingFace MPS/CUDA/CPU or local Ollama)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import requests

from vmfl_v2.vlm.base import VLMReasonerBackend, _lookup_secret, png_to_b64
from vmfl_v2.vlm.image_utils import draw_coord_grid_overlay, rgb_to_png_bytes
from vmfl_v2.vlm.prompt import (
    GENERIC_PHYSICAL_REASONER_PROMPT,
    VLMPlanDecision,
    build_turn_user_prompt,
    parse_vlm_json_decision,
)


class Qwen25VLBackend(VLMReasonerBackend):
    """Offline/zero-cost local backend: ``Qwen/Qwen2.5-VL-3B-Instruct`` (MPS/HF) or Ollama."""

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        ollama_model: str = "qwen2.5vl:3b",
        ollama_url: str = "http://127.0.0.1:11434",
        prefer_ollama: bool = False,
        draw_grid: bool = True,
        timeout_s: float = 90.0,
    ) -> None:
        self.model_id = str(model_id)
        self.ollama_model = str(ollama_model)
        self.ollama_url = ollama_url.rstrip("/")
        self.prefer_ollama = bool(prefer_ollama)
        self.draw_grid = bool(draw_grid)
        self.timeout_s = float(timeout_s)
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._hf_device: str = "cpu"

    @property
    def name(self) -> str:
        return f"qwen25vl:{self.ollama_model if self.prefer_ollama else self.model_id}"

    def _ollama_reachable(self) -> bool:
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _decide_via_ollama(
        self, img: np.ndarray, user_text: str, aux_img: np.ndarray | None = None
    ) -> VLMPlanDecision:
        imgs = [png_to_b64(rgb_to_png_bytes(img))]
        if aux_img is not None:
            imgs.append(png_to_b64(rgb_to_png_bytes(aux_img)))
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": GENERIC_PHYSICAL_REASONER_PROMPT},
                {"role": "user", "content": user_text, "images": imgs},
            ],
        }
        resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_s)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama Qwen2.5-VL failed (HTTP {resp.status_code}): {resp.text[:300]}")
        return parse_vlm_json_decision(resp.json()["message"]["content"])

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Qwen25VLBackend local HF inference requires `torch`, `transformers`, and `Pillow` "
                "(or run a local Ollama server with `qwen2.5vl:3b`)."
            ) from exc

        token = _lookup_secret(("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"))
        if torch.backends.mps.is_available():
            self._hf_device = "mps"
            dtype = torch.float16
        elif torch.cuda.is_available():
            self._hf_device = "cuda"
            dtype = torch.bfloat16
        else:
            self._hf_device = "cpu"
            dtype = torch.float32

        self._hf_processor = AutoProcessor.from_pretrained(self.model_id, token=token)
        self._hf_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            token=token,
        ).to(self._hf_device)
        self._hf_model.eval()

    def _decide_via_hf(
        self, img: np.ndarray, user_text: str, aux_img: np.ndarray | None = None
    ) -> VLMPlanDecision:
        self._ensure_hf_loaded()
        import torch
        from PIL import Image

        pil_img = Image.fromarray(img, mode="RGB")
        pil_list = [pil_img]
        content: list[dict[str, Any]] = [{"type": "image", "image": pil_img}]
        if aux_img is not None:
            pil_aux = Image.fromarray(aux_img, mode="RGB")
            pil_list.append(pil_aux)
            content.append({"type": "image", "image": pil_aux})
        content.append({"type": "text", "text": user_text})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": GENERIC_PHYSICAL_REASONER_PROMPT}]},
            {"role": "user", "content": content},
        ]
        prompt_text = self._hf_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_processor(text=[prompt_text], images=pil_list, return_tensors="pt").to(
            self._hf_device
        )
        with torch.no_grad():
            out_ids = self._hf_model.generate(**inputs, max_new_tokens=384, do_sample=False)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        raw_text = self._hf_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return parse_vlm_json_decision(raw_text)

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
        img = draw_coord_grid_overlay(rgb) if self.draw_grid else rgb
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
        if self.prefer_ollama or self._ollama_reachable():
            return self._decide_via_ollama(img, user_text, aux_img=aux_rgb)
        return self._decide_via_hf(img, user_text, aux_img=aux_rgb)
