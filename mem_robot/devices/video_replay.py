"""Offline real-video inspection & rule-extraction CLI over ``MemoryReasoner``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_video_prompt_into_buffer
from mem_robot.reasoner.memory_reasoner import ActionDecision, MemoryReasoner
from mem_robot.reasoner.prompts import ReasoningMode
from mem_robot.reasoner.vlm_client import create_vlm_client
from vmfl_v2.vlm.image_utils import rgb_to_png_bytes


def run_video_replay(
    video_path: str | Path,
    query: str,
    *,
    backend: str = "vertex",
    model: str | None = None,
    fps: float = 1.5,
    max_frames: int = 48,
    mode: ReasoningMode | str = ReasoningMode.MEMORY_REASON_THEN_ACT,
    mock_fn: Callable[[str, Sequence[tuple[str, bytes | None]]], dict[str, Any] | str] | None = None,
) -> dict[str, Any]:
    """Decode a real video or image folder into memory and run temporal VLM reasoning."""
    buffer = KeyframeBuffer()
    frames = load_video_prompt_into_buffer(
        video_path,
        buffer,
        fps=float(fps),
        max_frames=int(max_frames),
        zone_id="demo",
    )
    store = EpisodicStore()
    client = create_vlm_client(backend, model=model, mock_fn=mock_fn)
    reasoner = MemoryReasoner(client, mode=mode)

    current_rgb_png = rgb_to_png_bytes(frames[-1].rgb)
    proprio_summary: dict[str, Any] = {
        "zone_id": "demo",
        "mode": "video_replay",
        "frames_loaded": len(frames),
        "timestamp_s": round(float(frames[-1].timestamp_s), 3),
    }

    execution_log: list[dict[str, Any]] = []
    zoom_window: tuple[float, float] | None = None
    decision: ActionDecision | None = None

    for turn in range(reasoner.max_zooms + 1):
        decision = reasoner.decide_next_action(
            task_prompt=str(query),
            current_rgb_png=current_rgb_png,
            aux_rgb_png=None,
            som_detections=[],
            proprio_summary=proprio_summary,
            execution_log=execution_log,
            memory_buffer=buffer,
            episodic_store=store,
            zoom_window=zoom_window,
            available_zones=("demo",),
        )
        if decision.action != "inspect_memory_window":
            break
        t0 = float(decision.params.get("t_start_s", 0.0))
        t1 = float(decision.params.get("t_end_s", frames[-1].timestamp_s))
        zoom_window = (t0, t1)
        execution_log.append(
            {
                "turn": turn,
                "action": "inspect_memory_window",
                "t_start_s": t0,
                "t_end_s": t1,
            }
        )

    assert decision is not None
    selected_demo = buffer.select_keyframes(max_frames=reasoner.max_demo_frames, source="video_prompt")

    return {
        "video_path": str(Path(video_path)),
        "query": str(query),
        "backend": client.name,
        "mode": reasoner.mode.value,
        "frames_loaded": len(frames),
        "keyframes_selected": len(selected_demo),
        "action": decision.action,
        "reasoning": decision.raw_reasoning,
        "temporal_trace": list(decision.temporal_trace),
        "decision": {
            "action": decision.action,
            "target_id": decision.target_id,
            "box_yxyx": decision.box_yxyx,
            "affordance": decision.affordance,
            "direction": decision.direction,
            "zone_id": decision.zone_id,
            "params": decision.params,
        },
        "episodic_memory": store.to_prompt_dict(),
        "zoom_calls": reasoner.zoom_count,
        "latency_ms": round(float(decision.latency_ms), 2),
        "image_count": int(decision.image_count),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline real-video rule & memory inspection."""
    parser = argparse.ArgumentParser(description="Inspect a real video prompt with mem_robot.")
    parser.add_argument("--video", required=True, help="Path to MP4/MOV/WEBM video or image directory.")
    parser.add_argument("--query", required=True, help="Question or task query over the video.")
    parser.add_argument("--backend", default="vertex", help="VLM backend (vertex, gemini, anthropic, openai, qwen, mock).")
    parser.add_argument("--model", default=None, help="Optional model override.")
    parser.add_argument("--fps", type=float, default=1.5, help="Extraction frame rate (default: 1.5).")
    parser.add_argument("--max-frames", type=int, default=48, help="Max decoded frames to ingest (default: 48).")
    parser.add_argument(
        "--mode",
        default=ReasoningMode.MEMORY_REASON_THEN_ACT.value,
        choices=[m.value for m in ReasoningMode],
        help="Ablation reasoning mode.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_video_replay(
        args.video,
        args.query,
        backend=args.backend,
        model=args.model,
        fps=args.fps,
        max_frames=args.max_frames,
        mode=args.mode,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
