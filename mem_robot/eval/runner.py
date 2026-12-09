"""Resumable closed-loop ablation evaluation runner and CLI for ``mem_robot``."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mem_robot.benchmarks import (
    BenchmarkEpisode,
    BenchmarkTask,
    DrawerMemoryBenchmark,
    MobileZonesBenchmark,
    ShellGameBenchmark,
    VideoSortingBenchmark,
)
from mem_robot.benchmarks.video_sorting import _BIN_POS_XY
from mem_robot.devices.base import DeviceObservation
from mem_robot.eval.report import (
    CANONICAL_MODE_ORDER,
    CANONICAL_TASK_ORDER,
    EpisodeOutcome,
    json_default,
    render_markdown_summary,
)
from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.filmstrip import compose_filmstrips
from mem_robot.memory.frame_buffer import _normalize_rgb
from mem_robot.memory.video_prompt import _find_ffmpeg
from mem_robot.reasoner.memory_reasoner import ActionDecision, MemoryReasoner
from mem_robot.reasoner.prompts import ReasoningMode
from mem_robot.reasoner.vlm_client import create_vlm_client
from vmfl_v2.vlm.image_utils import rgb_to_png_bytes

ALL_TASKS: tuple[str, ...] = (
    "shell_game",
    "drawer_put_away",
    "drawer_multihop",
    "video_sorting",
    "mobile_zones",
)

_DEFAULT_MODES: tuple[ReasoningMode, ...] = (
    ReasoningMode.NO_MEMORY,
    ReasoningMode.MEMORY_SUBTASK_ONLY,
    ReasoningMode.MEMORY_REASON_THEN_ACT,
)


def _make_benchmark(task_name: str) -> BenchmarkTask:
    key = str(task_name or "").strip().lower()
    if key == "shell_game":
        return ShellGameBenchmark()
    if key == "drawer_put_away":
        return DrawerMemoryBenchmark(variant="drawer_put_away")
    if key == "drawer_multihop":
        return DrawerMemoryBenchmark(variant="drawer_multihop")
    if key == "video_sorting":
        return VideoSortingBenchmark()
    if key == "mobile_zones":
        return MobileZonesBenchmark()
    raise ValueError(f"Unknown task {task_name!r}; expected one of {ALL_TASKS}")


def _parse_turn_user_text(user_text: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse proprioception, SoM detections, and execution log from a turn prompt."""
    proprio: dict[str, Any] = {}
    som_dets: list[dict[str, Any]] = []
    exec_log: list[dict[str, Any]] = []
    section = ""
    for line in user_text.splitlines():
        if line.startswith("ROBOT PROPRIOCEPTION:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                proprio = json.loads(raw)
            section = ""
        elif line.startswith("SET-OF-MARK DETECTIONS ON CURRENT PRIMARY VIEW:"):
            section = "som"
        elif line.startswith("CURRENT-EPISODE EXECUTION LOG:"):
            section = "log"
        elif line.startswith("EPISODIC MEMORY LEDGER:") or line.startswith("MEMORY ZOOM BUDGET"):
            section = ""
        elif line.startswith("  - ") and section in ("som", "log"):
            item = json.loads(line[4:].strip())
            if section == "som":
                som_dets.append(item)
            else:
                exec_log.append(item)
    return proprio, som_dets, exec_log


def _match_som_id(
    som_dets: Sequence[dict[str, Any]],
    target_xy: Sequence[float],
    *,
    kind: str | None = None,
    exclude_kind: str | None = None,
) -> int:
    """Resolve the Set-of-Mark ``id`` closest to ``target_xy`` under optional ``kind`` filter."""
    pool = [
        d
        for d in som_dets
        if (kind is None or d.get("kind") == kind)
        and (exclude_kind is None or d.get("kind") != exclude_kind)
    ]
    if not pool:
        pool = list(som_dets)
    if not pool:
        raise ValueError("No Set-of-Mark detections available to resolve target_id")
    tx, ty = float(target_xy[0]), float(target_xy[1])
    best = min(
        pool,
        key=lambda d: math.hypot(
            float(d["center_xyz_m"][0]) - tx,
            float(d["center_xyz_m"][1]) - ty,
        ),
    )
    return int(best["id"])


def _match_som_id_by_y(
    som_dets: Sequence[dict[str, Any]],
    target_y: float,
    *,
    kind: str | None = None,
) -> int:
    pool = [d for d in som_dets if kind is None or d.get("kind") == kind] or list(som_dets)
    if not pool:
        raise ValueError("No Set-of-Mark detections available to resolve target_id by Y")
    best = min(pool, key=lambda d: abs(float(d["center_xyz_m"][1]) - float(target_y)))
    return int(best["id"])


def _other_bin(bin_name: str) -> str:
    return "right_bin" if bin_name == "left_bin" else "left_bin"


class _DeterministicAblationMockPolicy:
    """Offline CI test policy strictly gated behind ``backend == 'mock'``."""

    def __init__(self, task_name: str, mode: ReasoningMode, oracle_hint: dict[str, Any]) -> None:
        self.task_name = task_name
        self.mode = mode
        self.hint = oracle_hint
        self.steps = self._build_plan()
        self.cursor = 0

    def _build_plan(self) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        with_reason = self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT

        if self.task_name == "shell_game":
            if with_reason:
                plan.append(
                    {
                        "op": "zoom",
                        "t_start_s": 0.0,
                        "t_end_s": 4.0,
                        "trace": ["t=0.5s: cyan block revealed under cup"],
                        "updates": {
                            "events": [
                                {
                                    "t_start_s": 0.5,
                                    "t_end_s": 2.0,
                                    "zone_id": "table",
                                    "summary": f"Target block revealed under {self.hint['target_cup_name']}",
                                }
                            ],
                            "entities": [
                                {
                                    "label": "cyan_block",
                                    "origin_zone": "table",
                                    "origin_container": str(self.hint["target_cup_name"]),
                                }
                            ],
                        },
                    }
                )
                plan.append({"op": "lift_cup_target", "xy": self.hint["target_cup_xy"]})
            else:
                # Without temporal memory / zoom, guess a wrong cup slot deterministically
                plan.append({"op": "lift_cup_wrong", "xy": self.hint["target_cup_xy"]})
            plan.append({"op": "done"})
            return plan

        if self.task_name == "drawer_put_away":
            items = list(self.hint["target_items"])
            if self.mode == ReasoningMode.NO_MEMORY:
                # Blind guess: open wrong drawer for first item -> fails native grader
                it0 = items[0]
                wrong_it = items[1]
                plan.extend(
                    [
                        {"op": "open_drawer", "xy": wrong_it["handle_xy"]},
                        {"op": "pick", "xy": it0["obj_xy"]},
                        {"op": "place_box", "box": wrong_it["open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": wrong_it["handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
                return plan

            if with_reason:
                plan.append(
                    {
                        "op": "zoom",
                        "t_start_s": 0.5,
                        "t_end_s": 4.5,
                        "trace": ["t=0.5s..3.5s: inspecting drawer origin reveals"],
                        "updates": {
                            "entities": [
                                {
                                    "label": str(it["obj_name"]),
                                    "origin_zone": "table",
                                    "origin_container": f"{it['drawer_name']}_drawer",
                                }
                                for it in items
                            ]
                        },
                    }
                )
            for it in items:
                plan.extend(
                    [
                        {"op": "open_drawer", "xy": it["handle_xy"]},
                        {"op": "pick", "xy": it["obj_xy"]},
                        {"op": "place_box", "box": it["open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": it["handle_xy"][1]},
                    ]
                )
            plan.append({"op": "done"})
            return plan

        if self.task_name == "drawer_multihop":
            if with_reason:
                plan.append(
                    {
                        "op": "zoom",
                        "t_start_s": 4.5,
                        "t_end_s": 14.0,
                        "trace": [
                            f"counted pad visits -> {self.hint['target_obj']} used {self.hint['target_count']}x"
                        ],
                        "updates": {
                            "entities": [
                                {
                                    "label": str(self.hint["target_obj"]),
                                    "origin_zone": "table",
                                    "origin_container": f"{self.hint['target_drawer']}_drawer",
                                    "observation_count": int(self.hint["target_count"]),
                                }
                            ]
                        },
                    }
                )
                plan.extend(
                    [
                        {"op": "open_drawer", "xy": self.hint["target_handle_xy"]},
                        {"op": "pick", "xy": self.hint["target_obj_xy"]},
                        {"op": "place_box", "box": self.hint["target_open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": self.hint["target_handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
            else:
                wrong = next(it for it in self.hint["items"] if not it["is_target"])
                plan.extend(
                    [
                        {"op": "open_drawer", "xy": wrong["handle_xy"]},
                        {"op": "pick", "xy": wrong["obj_xy"]},
                        {"op": "place_box", "box": wrong["open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": wrong["handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
            return plan

        if self.task_name == "video_sorting":
            # Sort front/leftmost items first so center clutter clears before diagonal bin transits.
            ordered_items = sorted(
                self.hint["items"],
                key=lambda it: (-float(it["xy"][0]), -float(it["xy"][1])),
            )
            if with_reason:
                plan.append(
                    {
                        "op": "zoom",
                        "t_start_s": 0.0,
                        "t_end_s": 6.0,
                        "trace": [f"t=1.0s..5.0s: induced sorting rule {self.hint['rule']}"],
                        "updates": {
                            "rules": [
                                {
                                    "rule_text": f"Sort by {self.hint['rule']}",
                                    "source_demo_id": "demo",
                                    "confidence": 1.0,
                                }
                            ]
                        },
                    }
                )
            for it in ordered_items:
                if self.mode == ReasoningMode.NO_MEMORY:
                    dest_bin = _other_bin(it["target_bin"])
                elif self.mode == ReasoningMode.MEMORY_SUBTASK_ONLY and it["is_ood"]:
                    dest_bin = _other_bin(it["target_bin"])
                else:
                    dest_bin = it["target_bin"]
                plan.append({"op": "pick", "xy": it["xy"]})
                plan.append({"op": "place_bin", "bin": dest_bin})
            plan.append({"op": "done"})
            return plan

        if self.task_name == "mobile_zones":
            if with_reason:
                plan.append(
                    {
                        "op": "zoom",
                        "t_start_s": 0.0,
                        "t_end_s": 2.5,
                        "trace": [
                            f"t=0.5s: {self.hint['target_obj']} removed from {self.hint['target_drawer']} drawer at station_a"
                        ],
                        "updates": {
                            "entities": [
                                {
                                    "label": str(self.hint["target_obj"]),
                                    "origin_zone": "station_a",
                                    "origin_container": f"{self.hint['target_drawer']}_drawer",
                                }
                            ]
                        },
                    }
                )
                plan.extend(
                    [
                        {"op": "pick", "xy": self.hint["station_b_obj_xy"]},
                        {"op": "navigate_zone", "zone_id": "station_a"},
                        {"op": "place_box", "box": self.hint["station_a_staging_box_yxyx"]},
                        {"op": "open_drawer", "xy": self.hint["station_a_handle_xy"]},
                        {"op": "pick", "xy": self.hint["station_a_staging_xy"]},
                        {"op": "place_box", "box": self.hint["station_a_open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": self.hint["station_a_handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
            elif self.mode == ReasoningMode.MEMORY_SUBTASK_ONLY:
                plan.extend(
                    [
                        {"op": "pick", "xy": self.hint["station_b_obj_xy"]},
                        {"op": "navigate_zone", "zone_id": "station_a"},
                        {"op": "place_box", "box": self.hint["station_a_staging_box_yxyx"]},
                        {"op": "open_drawer", "xy": self.hint["station_a_other_handle_xy"]},
                        {"op": "pick", "xy": self.hint["station_a_staging_xy"]},
                        {"op": "place_box", "box": self.hint["station_a_other_open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": self.hint["station_a_other_handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
            else:
                distractor_xy = next(
                    xy
                    for name, xy in self.hint["station_b_objects_xy"].items()
                    if name != self.hint["target_obj"]
                )
                plan.extend(
                    [
                        {"op": "pick", "xy": distractor_xy},
                        {"op": "navigate_zone", "zone_id": "station_a"},
                        {"op": "place_box", "box": self.hint["station_a_staging_box_yxyx"]},
                        {"op": "open_drawer", "xy": self.hint["station_a_other_handle_xy"]},
                        {"op": "pick", "xy": self.hint["station_a_staging_xy"]},
                        {"op": "place_box", "box": self.hint["station_a_other_open_tray_box_yxyx"]},
                        {"op": "close_drawer", "y": self.hint["station_a_other_handle_xy"][1]},
                        {"op": "done"},
                    ]
                )
            return plan

        raise ValueError(f"Unsupported task for mock policy: {self.task_name!r}")

    def __call__(self, _system_prompt: str, blocks: Sequence[tuple[str, bytes | None]]) -> dict[str, Any]:
        if self.cursor >= len(self.steps):
            return {"action": "DONE", "reasoning": "Mock plan finished."}

        step = self.steps[self.cursor]
        self.cursor += 1
        _, som_dets, _ = _parse_turn_user_text(blocks[-1][0])
        with_reason = self.mode == ReasoningMode.MEMORY_REASON_THEN_ACT

        op = step["op"]
        resp: dict[str, Any]
        if op == "zoom":
            resp = {
                "action": "inspect_memory_window",
                "params": {"t_start_s": step["t_start_s"], "t_end_s": step["t_end_s"]},
                "reasoning": "Zooming into ambiguous time interval before acting.",
            }
        elif op == "lift_cup_target":
            tid = _match_som_id(som_dets, step["xy"], exclude_kind="handle")
            resp = {"action": "lift_cover", "target_id": tid, "reasoning": "Lifting target cup."}
        elif op == "lift_cup_wrong":
            true_id = _match_som_id(som_dets, step["xy"], exclude_kind="handle")
            others = [int(d["id"]) for d in som_dets if d.get("kind") != "handle" and int(d["id"]) != true_id]
            wrong_id = others[0] if others else true_id
            resp = {"action": "lift_cover", "target_id": wrong_id, "reasoning": "Guessing cup blindly."}
        elif op == "open_drawer":
            tid = _match_som_id(som_dets, step["xy"], kind="handle")
            resp = {"action": "open_drawer", "target_id": tid, "reasoning": "Opening drawer handle."}
        elif op == "close_drawer":
            tid = _match_som_id_by_y(som_dets, step["y"], kind="handle")
            resp = {"action": "close_drawer", "target_id": tid, "reasoning": "Closing drawer handle."}
        elif op == "pick":
            tid = _match_som_id(som_dets, step["xy"], exclude_kind="handle")
            resp = {"action": "pick", "target_id": tid, "reasoning": "Picking target object."}
        elif op == "place_box":
            resp = {"action": "place", "box_yxyx": list(step["box"]), "reasoning": "Placing inside target box."}
        elif op == "place_bin":
            bin_xy = _BIN_POS_XY[step["bin"]]
            tid = _match_som_id(som_dets, bin_xy, kind="container")
            resp = {"action": "place", "target_id": tid, "reasoning": f"Placing into {step['bin']}."}
        elif op == "navigate_zone":
            resp = {"action": "navigate_zone", "zone_id": step["zone_id"], "reasoning": f"Driving to {step['zone_id']}."}
        else:
            resp = {"action": "DONE", "reasoning": "Task complete."}

        if with_reason:
            resp["temporal_trace"] = step.get("trace", [f"{self.task_name}: executing {resp['action']}"])
            if "updates" in step:
                resp["memory_updates"] = step["updates"]
        return resp


def _even_dim(val: int) -> int:
    """Round pixel dimension up to the nearest even integer >= 2 for YUV420p encoding."""
    v = max(2, int(val))
    return v + (v % 2)


def _annotate_replay_frame(
    rgb: np.ndarray,
    caption: str,
    *,
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Normalize ``rgb``, pad/resize to uniform even size, and prepend a 24 px banner."""
    arr = _normalize_rgb(rgb)
    src_img = Image.fromarray(arr)
    if target_size is not None:
        target_w, target_h = _even_dim(target_size[0]), _even_dim(target_size[1])
    else:
        target_w, target_h = _even_dim(src_img.width), _even_dim(src_img.height)

    content_img = (
        ImageOps.pad(
            src_img,
            (target_w, target_h),
            method=Image.Resampling.BILINEAR,
            color=(16, 20, 28),
        )
        if src_img.size != (target_w, target_h)
        else src_img
    )
    banner_h = 24
    canvas = Image.new("RGB", (target_w, target_h + banner_h), color=(16, 20, 28))
    canvas.paste(content_img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=12)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((8, 5), caption, fill=(244, 247, 252), font=font)
    return canvas


def _save_episode_filmstrips(
    ep: BenchmarkEpisode,
    *,
    task_name: str,
    mode: ReasoningMode,
    seed: int,
    max_history_frames: int,
    max_demo_frames: int,
    artifacts_dir: Path,
) -> list[str]:
    live_kfs = ep.memory_buffer.select_keyframes(max_frames=max_history_frames, source="live")
    demo_kfs = ep.memory_buffer.select_keyframes(max_frames=max_demo_frames, source="video_prompt")
    combined = live_kfs + demo_kfs
    if not combined:
        return []
    n_sheets = max(1, math.ceil(len(combined) / 12))
    batch = compose_filmstrips(
        combined,
        cols=4,
        rows=3,
        tile_size=(256, 192),
        max_sheets=n_sheets,
    )
    saved: list[str] = []
    for idx, png_bytes in enumerate(batch.images_png):
        path = artifacts_dir / f"{task_name}_{mode.value}_seed{seed}_filmstrip_{idx:02d}.png"
        path.write_bytes(png_bytes)
        saved.append(str(path))
    return saved


def _export_replay_mp4(
    frames: Sequence[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    fps: int = 2,
) -> str | None:
    if not frames:
        return None
    ffmpeg_bin = _find_ffmpeg()
    ref_arr = _normalize_rgb(frames[-1][1])
    target_size = (_even_dim(ref_arr.shape[1]), _even_dim(ref_arr.shape[0]))
    with tempfile.TemporaryDirectory(prefix="mem_robot_mp4_") as tmp:
        tmp_dir = Path(tmp)
        for idx, (caption, rgb) in enumerate(frames):
            img = _annotate_replay_frame(rgb, caption, target_size=target_size)
            img.save(tmp_dir / f"frame_{idx:05d}.png")
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(max(1, int(fps))),
            "-i",
            str(tmp_dir / "frame_%05d.png"),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"ffmpeg failed exporting {out_path}: {err or 'unknown error'}")
    return str(out_path)


def _track_shown_frames(
    shown_ids: set[int],
    ep: BenchmarkEpisode,
    reasoner: MemoryReasoner,
    zoom_window: tuple[float, float] | None,
) -> None:
    if reasoner.mode == ReasoningMode.NO_MEMORY:
        return
    for frame in ep.memory_buffer.select_keyframes(max_frames=reasoner.max_history_frames, source="live"):
        shown_ids.add(int(frame.frame_id))
    for frame in ep.memory_buffer.select_keyframes(max_frames=reasoner.max_demo_frames, source="video_prompt"):
        shown_ids.add(int(frame.frame_id))
    if reasoner.mode == ReasoningMode.MEMORY_REASON_THEN_ACT and zoom_window is not None:
        z_frames = ep.memory_buffer.frames_in_window(zoom_window[0], zoom_window[1], max_frames=16, source="live")
        if not z_frames:
            z_frames = ep.memory_buffer.frames_in_window(
                zoom_window[0], zoom_window[1], max_frames=16, source="video_prompt"
            )
        for frame in z_frames:
            shown_ids.add(int(frame.frame_id))


def _serialize_decision(decision: ActionDecision) -> dict[str, Any]:
    return {
        "action": decision.action,
        "target_id": decision.target_id,
        "box_yxyx": decision.box_yxyx,
        "affordance": decision.affordance,
        "direction": decision.direction,
        "zone_id": decision.zone_id,
        "params": dict(decision.params),
        "temporal_trace": list(decision.temporal_trace),
        "memory_updates": dict(decision.memory_updates),
        "raw_reasoning": decision.raw_reasoning,
        "latency_ms": round(float(decision.latency_ms), 2),
        "image_count": int(decision.image_count),
    }


def run_episode(
    task_name: str,
    *,
    mode: ReasoningMode | str,
    seed: int,
    backend: str = "vertex",
    model: str | None = None,
    out_dir: Path | None = None,
    max_turns: int = 22,
    save_video: bool = True,
    video_prompt_path: Path | None = None,
    mock_fn: Callable[[str, Sequence[tuple[str, bytes | None]]], dict[str, Any] | str] | None = None,
) -> EpisodeOutcome:
    """Run one closed-loop evaluation episode and grade physical completion."""
    resolved_mode = ReasoningMode(mode)
    benchmark = _make_benchmark(task_name)
    ep = benchmark.setup_episode(seed=int(seed), video_prompt_path=video_prompt_path)
    raw_frames_count = int(ep.memory_buffer.raw_count)

    backend_key = str(backend or "vertex").strip().lower()
    if backend_key == "mock":
        active_mock = (
            mock_fn
            if mock_fn is not None
            else _DeterministicAblationMockPolicy(ep.task_name, resolved_mode, ep.oracle_hint_fn())
        )
        client = create_vlm_client("mock", model=model, mock_fn=active_mock)
    else:
        # Strictly zero-cheat: never consult oracle_hint_fn outside --backend mock.
        client = create_vlm_client(backend, model=model)

    reasoner = MemoryReasoner(client, mode=resolved_mode)
    reasoner.reset()
    episodic_store = EpisodicStore()

    execution_log: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    zoom_window: tuple[float, float] | None = None
    vlm_latencies_ms: list[float] = []
    shown_frame_ids: set[int] = set()

    replay_frames: list[tuple[str, np.ndarray]] = []
    if save_video and out_dir is not None:
        for idx, frame in enumerate(ep.demo_frames):
            replay_frames.append((f"OBSERVE #{idx + 1} | {ep.task_name}", frame.copy()))

    obs: DeviceObservation | None = None
    t_wall_0 = time.perf_counter()

    for turn in range(max(1, int(max_turns))):
        if obs is None:
            obs = ep.device.observe()
            if save_video and out_dir is not None and turn == 0:
                replay_frames.append(
                    (f"TEST START | zone={obs.zone_id} | {resolved_mode.value}", ep.render_frame_fn())
                )

        current_rgb_png = rgb_to_png_bytes(obs.annotated_rgb)
        aux_rgb_png = rgb_to_png_bytes(obs.aux_rgb) if obs.aux_rgb is not None else None

        _track_shown_frames(shown_frame_ids, ep, reasoner, zoom_window)
        decision = reasoner.decide_next_action(
            task_prompt=ep.task_prompt,
            current_rgb_png=current_rgb_png,
            aux_rgb_png=aux_rgb_png,
            som_detections=obs.som_detections,
            proprio_summary=obs.proprio_summary,
            execution_log=execution_log,
            memory_buffer=ep.memory_buffer,
            episodic_store=episodic_store,
            zoom_window=zoom_window,
            available_zones=obs.available_zones,
        )
        vlm_latencies_ms.append(float(decision.latency_ms))

        step_record: dict[str, Any] = {
            "turn": turn,
            "zone_id": obs.zone_id,
            "decision": _serialize_decision(decision),
            "result": None,
        }

        if decision.action == "inspect_memory_window":
            t0 = float(decision.params.get("t_start_s", 0.0))
            t1 = float(decision.params.get("t_end_s", t0))
            zoom_window = (min(t0, t1), max(t0, t1))
            execution_log.append(
                {
                    "turn": turn,
                    "zone_id": obs.zone_id,
                    "action": "inspect_memory_window",
                    "t_start_s": zoom_window[0],
                    "t_end_s": zoom_window[1],
                    "success": True,
                    "event": "VIRTUAL_MEMORY_ZOOM",
                }
            )
            trace.append(step_record)
            continue

        if decision.action in ("DONE", "FAIL"):
            trace.append(step_record)
            break

        zoom_window = None
        res = ep.device.execute(decision, obs)
        res_dict = {
            "action": res.action,
            "success": bool(res.success),
            "event": res.event,
            "message": res.message,
            "peak_force_n": round(float(res.peak_force_n), 2),
            "steps_taken": int(res.steps_taken),
            "telemetry": dict(res.telemetry),
        }
        step_record["result"] = res_dict
        trace.append(step_record)
        execution_log.append(
            {
                "turn": turn,
                "zone_id": obs.zone_id,
                "action": decision.action,
                "target_id": decision.target_id,
                "box_yxyx": decision.box_yxyx,
                "zone_target": decision.zone_id,
                "success": bool(res.success),
                "event": res.event,
                "message": res.message,
            }
        )
        if save_video and out_dir is not None:
            status = "OK" if res.success else res.event
            replay_frames.append(
                (f"T{turn + 1} | {decision.action} -> {status}", ep.render_frame_fn())
            )
        obs = None

    grade = ep.grade_fn()
    wall_s = time.perf_counter() - t_wall_0
    mean_vlm_ms = sum(vlm_latencies_ms) / float(len(vlm_latencies_ms)) if vlm_latencies_ms else 0.0

    filmstrip_paths: list[str] = []
    video_path: str | None = None
    if out_dir is not None:
        artifacts_dir = Path(out_dir) / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        filmstrip_paths = _save_episode_filmstrips(
            ep,
            task_name=ep.task_name,
            mode=resolved_mode,
            seed=int(seed),
            max_history_frames=reasoner.max_history_frames,
            max_demo_frames=reasoner.max_demo_frames,
            artifacts_dir=artifacts_dir,
        )
        if save_video:
            status_tag = "PASS" if grade.passed else "FAIL"
            replay_frames.append(
                (f"END | {status_tag} (score={grade.score:.2f})", ep.render_frame_fn())
            )
            mp4_out = artifacts_dir / f"{ep.task_name}_{resolved_mode.value}_seed{int(seed)}_replay.mp4"
            video_path = _export_replay_mp4(replay_frames, mp4_out)

    return EpisodeOutcome(
        task=ep.task_name,
        mode=resolved_mode.value,
        seed=int(seed),
        passed=bool(grade.passed),
        score=float(grade.score),
        reason=str(grade.reason),
        turns=len(trace),
        wall_s=round(float(wall_s), 3),
        mean_vlm_ms=round(float(mean_vlm_ms), 2),
        raw_frames=raw_frames_count,
        keyframes_used=len(shown_frame_ids),
        zoom_calls=int(reasoner.zoom_count),
        metrics=dict(grade.metrics),
        trace=trace,
        filmstrip_paths=filmstrip_paths,
        video_path=video_path,
    )


def _load_existing_jsonl(jsonl_path: Path) -> dict[tuple[str, str, int], EpisodeOutcome]:
    """Load valid completed outcomes from ``results.jsonl``, ignoring blank/corrupt lines."""
    loaded: dict[tuple[str, str, int], EpisodeOutcome] = {}
    if not jsonl_path.is_file():
        return loaded
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            outcome = EpisodeOutcome.from_dict(payload)
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
        loaded[(outcome.task, outcome.mode, int(outcome.seed))] = outcome
    return loaded


def _append_jsonl_atomic(jsonl_path: Path, outcome: EpisodeOutcome) -> None:
    line = json.dumps(outcome.to_dict(), default=json_default) + "\n"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _sort_outcomes_canonically(outcomes: Sequence[EpisodeOutcome]) -> list[EpisodeOutcome]:
    task_rank = {name: idx for idx, name in enumerate(CANONICAL_TASK_ORDER)}
    mode_rank = {name: idx for idx, name in enumerate(CANONICAL_MODE_ORDER)}
    return sorted(
        outcomes,
        key=lambda o: (
            task_rank.get(o.task, len(task_rank)),
            o.task,
            mode_rank.get(o.mode, len(mode_rank)),
            o.mode,
            int(o.seed),
        ),
    )


def _write_reports(
    json_path: Path,
    summary_path: Path,
    outcomes_by_key: dict[tuple[str, str, int], EpisodeOutcome],
) -> list[EpisodeOutcome]:
    merged = _sort_outcomes_canonically(list(outcomes_by_key.values()))
    _write_text_atomic(
        json_path,
        json.dumps([o.to_dict() for o in merged], indent=2, default=json_default) + "\n",
    )
    _write_text_atomic(summary_path, render_markdown_summary(merged))
    return merged


def run_ablation_suite(
    tasks: Sequence[str],
    modes: Sequence[ReasoningMode | str],
    seeds: Sequence[int],
    *,
    backend: str,
    model: str | None,
    out_dir: Path,
    resume: bool = True,
    save_video: bool = True,
    max_turns: int = 22,
    video_prompt_path: Path | None = None,
    mock_fn: Callable[[str, Sequence[tuple[str, bytes | None]]], dict[str, Any] | str] | None = None,
) -> list[EpisodeOutcome]:
    """Execute a resumable multi-task × multi-mode × multi-seed evaluation sweep."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / "results.jsonl"
    json_path = out_root / "results.json"
    summary_path = out_root / "summary.md"

    completed: dict[tuple[str, str, int], EpisodeOutcome] = (
        _load_existing_jsonl(jsonl_path) if resume else {}
    )
    if not resume:
        _write_text_atomic(jsonl_path, "")

    normalized_modes = [ReasoningMode(m) for m in modes]
    for task_name in tasks:
        for mode in normalized_modes:
            for seed in seeds:
                key = (str(task_name), mode.value, int(seed))
                if key in completed:
                    continue
                outcome = run_episode(
                    task_name,
                    mode=mode,
                    seed=int(seed),
                    backend=backend,
                    model=model,
                    out_dir=out_root,
                    max_turns=max_turns,
                    save_video=save_video,
                    video_prompt_path=video_prompt_path,
                    mock_fn=mock_fn,
                )
                _append_jsonl_atomic(jsonl_path, outcome)
                completed[key] = outcome
                _write_reports(json_path, summary_path, completed)

    return _write_reports(json_path, summary_path, completed)


def _parse_tasks_arg(raw: str) -> tuple[str, ...]:
    val = raw.strip()
    if val.lower() == "all":
        return ALL_TASKS
    items = [part.strip() for part in val.split(",") if part.strip()]
    if not items:
        raise ValueError("--task must specify 'all' or at least one benchmark name")
    return tuple(items)


def _parse_modes_arg(raw: str) -> tuple[ReasoningMode, ...]:
    val = raw.strip()
    if val.lower() == "all":
        return _DEFAULT_MODES
    items = [ReasoningMode(part.strip()) for part in val.split(",") if part.strip()]
    if not items:
        raise ValueError("--modes must specify at least one ReasoningMode")
    return tuple(items)


def _parse_seeds_arg(raw: str) -> tuple[int, ...]:
    val = raw.strip()
    if "," in val:
        seeds = tuple(int(part.strip()) for part in val.split(",") if part.strip())
        if not seeds:
            raise ValueError("--seeds list cannot be empty")
        return seeds
    count = int(val)
    if count <= 0:
        raise ValueError(f"--seeds count must be >= 1, got {count}")
    return tuple(range(1, count + 1))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running resumable ``mem_robot`` ablation sweeps."""
    parser = argparse.ArgumentParser(description="Run resumable mem_robot visual-memory evaluations.")
    parser.add_argument(
        "--task",
        default="all",
        help="Task name or comma-separated list, or 'all' (default: all).",
    )
    parser.add_argument(
        "--modes",
        default="no_memory,memory_subtask_only,memory_reason_then_act",
        help="Comma-separated ablation modes or 'all'.",
    )
    parser.add_argument(
        "--backend",
        default="vertex",
        help="VLM backend (vertex, gemini, anthropic, openai, qwen, mock, auto).",
    )
    parser.add_argument("--model", default=None, help="Optional model override.")
    parser.add_argument(
        "--seeds",
        default="2",
        help="Seed count (e.g. 2 -> seeds 1..2) or comma-separated seeds (e.g. 0,1).",
    )
    parser.add_argument(
        "--out-dir",
        default="runs/mem_eval_01",
        help="Directory for results.jsonl, results.json, summary.md, and artifacts/.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip completed (task, mode, seed) entries from results.jsonl.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip exporting per-episode MP4 replay videos.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=18,
        help="Maximum closed-loop turns per episode (default: 18).",
    )
    parser.add_argument(
        "--video-prompt",
        default=None,
        help="Optional MP4/MOV/WEBM or image folder to inject as video_prompt memory.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks = _parse_tasks_arg(args.task)
    modes = _parse_modes_arg(args.modes)
    seeds = _parse_seeds_arg(args.seeds)
    video_prompt_path = Path(args.video_prompt) if args.video_prompt else None

    outcomes = run_ablation_suite(
        tasks=tasks,
        modes=modes,
        seeds=seeds,
        backend=args.backend,
        model=args.model,
        out_dir=Path(args.out_dir),
        resume=bool(args.resume),
        save_video=not bool(args.no_video),
        max_turns=int(args.max_turns),
        video_prompt_path=video_prompt_path,
    )
    print(render_markdown_summary(outcomes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
