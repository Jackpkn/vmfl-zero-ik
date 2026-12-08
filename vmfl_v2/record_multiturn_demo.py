"""Record a Continuous Multi-Turn, Multi-Step Complex Demo Video with a Live VLM Backend.

Runs sequential natural-language user prompts on the SAME persistent tabletop state (no resets
between prompts) strictly through ``RealRobotSensorBoundary`` + live VLM reasoning + 3D trajectory
visualization, streaming synchronized HD dual-view OpenGL frames into a single H.264 MP4.

Usage:
    .venv/bin/python -m vmfl_v2.record_multiturn_demo \
        --backend bedrock --model in.moonshotai.kimi-k3.1 \
        --output vmfl_v2/videos/complex_multiturn_multistep_demo.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.kitchen_env import SE3KitchenEnv
from vmfl_v2.motion_viz import MotionVizState
from vmfl_v2.run_live_reasoner import build_scene_config, setup_jammed_drawer_scene
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.video_recorder import DualViewMP4Recorder
from vmfl_v2.vlm_reasoner import VLMPlanDecision, create_vlm_backend

DEFAULT_MULTITURN_PROMPTS: tuple[str, ...] = (
    (
        "Pick up the blue pitcher, pour its liquid into the yellow bowl, and set the blue pitcher "
        "down gently on a clear empty spot on the table."
    ),
    (
        "Now put the purple can onto the dark coaster, and place the red cube inside the yellow bowl."
    ),
    (
        "Finally, pull open the brown drawer using its orange handle, take the green block out from "
        "inside the open drawer, and set it down on a clear empty spot on the table."
    ),
)

_OBSERVATION_Q = np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64)


def record_multiturn_demo(
    *,
    backend_name: str = "bedrock",
    model: str | None = "in.moonshotai.kimi-k3.1",
    prompts: tuple[str, ...] = DEFAULT_MULTITURN_PROMPTS,
    output_path: str | Path = "vmfl_v2/videos/complex_multiturn_multistep_demo.mp4",
    drawer_yaw_deg: float = 0.0,
    jammed_drawer: bool = False,
    max_turns_per_prompt: int = 10,
    timestep: float = 0.002,
    panel_width: int = 512,
    panel_height: int = 384,
    step_stride: int = 25,
    fps: int = 30,
) -> dict[str, Any]:
    """Run all prompts continuously on one live kitchen tabletop and encode a dual-view H.264 MP4."""
    cfg = build_scene_config(drawer_yaw_deg=drawer_yaw_deg, randomize_scene=False, seed=42)
    cfg = replace(cfg, timestep=float(timestep))
    env = SE3KitchenEnv(cfg)
    env.reset(q_init=_OBSERVATION_Q, settle_steps=max(20, int(round(0.05 / cfg.timestep))))
    if jammed_drawer:
        setup_jammed_drawer_scene(env)

    boundary = RealRobotSensorBoundary(env)
    backend = create_vlm_backend(backend_name, model=model)
    viz = MotionVizState(enabled=True, show_obstacles=False, show_debug_extras=False)
    agent = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        img_width=320,
        img_height=240,
        enable_auto_extrinsic_cal=False,
        viz=viz,
    )

    out_path = Path(output_path)
    recorder = DualViewMP4Recorder(
        env,
        out_path,
        task_prompt=f"[1/{len(prompts)}] {prompts[0]}",
        backend_name=backend.name,
        panel_width=panel_width,
        panel_height=panel_height,
        hud_height=52,
        step_stride=step_stride,
        fps=fps,
        viz=viz,
    )
    recorder.start()
    print(f"[demo] Recording -> {out_path} | backend={backend.name} | opengl={recorder._renderer is not None}", flush=True)

    prior_tasks: list[dict[str, Any]] = []
    prompt_reports: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    try:
        for idx, prompt in enumerate(prompts, 1):
            label = f"[{idx}/{len(prompts)}] {prompt}"
            print(f"\n==================== PROMPT {idx}/{len(prompts)} ====================", flush=True)
            print(f"Task> {prompt}", flush=True)
            if idx > 1:
                recorder.set_task_prompt(label, hold_frames=20)
            else:
                recorder.task_prompt = label

            def _on_decision(turn: int, dec: VLMPlanDecision) -> None:
                tid_s = f" id=[{dec.target_id}]" if dec.target_id is not None else ""
                box_s = f" box={[round(v, 0) for v in dec.box_yxyx]}" if dec.box_yxyx is not None else ""
                aff_s = f" aff={dec.affordance_type}" if dec.affordance_type else ""
                dir_s = f" dir={dec.direction}" if dec.direction else ""
                prm_s = f" params={dec.params}" if dec.params else ""
                print(f"[P{idx}:T{turn}] PLAN      | {dec.primitive}{tid_s}{aff_s}{dir_s}{box_s}{prm_s}", flush=True)
                if dec.reasoning:
                    print(f"          REASONING | {dec.reasoning}", flush=True)

            def _on_status(turn: int, prim: str, st: str, detail: str) -> None:
                if st != "WAITING":
                    recorder.update_status(turn, prim, st, detail)
                if st == "WAITING":
                    print(f"[P{idx}:T{turn}] THINKING  | {detail}", flush=True)
                elif st != "RUNNING":
                    print(f"[P{idx}:T{turn}] RESULT    | {prim} -> {st}: {detail}", flush=True)

            t0 = time.perf_counter()
            trace = agent.run_task(
                prompt,
                max_turns=max_turns_per_prompt,
                prior_tasks=prior_tasks,
                on_decision=_on_decision,
                on_turn_status=_on_status,
            )
            dt_s = time.perf_counter() - t0
            last_reason = trace.turns[-1].decision.reasoning[:140] if trace.turns else ""
            prior_tasks.append(
                {
                    "task": prompt,
                    "status": trace.status,
                    "turns": len(trace.turns),
                    "interrupts": list(trace.interrupts_encountered),
                    "outcome": last_reason,
                }
            )
            prompt_reports.append(
                {
                    "prompt_index": idx,
                    "prompt": prompt,
                    "status": trace.status,
                    "turns": len(trace.turns),
                    "interrupts": list(trace.interrupts_encountered),
                    "wall_s": round(dt_s, 1),
                    "sim_steps": trace.total_sim_steps,
                }
            )
            print(
                f"--- Prompt {idx}/{len(prompts)} finished: status={trace.status} | "
                f"turns={len(trace.turns)} | interrupts={trace.interrupts_encountered} | wall={dt_s:.1f}s ---",
                flush=True,
            )
    finally:
        recorder.close()

    # Ground-truth post-hoc audit (strictly AFTER rollout finishes!)
    liq = env.count_liquid_states()
    liquid_in_bowl = int(liq["in_bowl"])
    liquid_in_pitcher = int(liq["in_pitcher"])
    liquid_spilled = int(liq["spilled"])
    drawer_open_m = float(env.drawer_open_m)
    gem_pos = env.body_pos("green_gem").copy()
    coaster_xy = np.array([0.34, -0.22], dtype=np.float64)
    summary = {
        "video_path": str(out_path.resolve()),
        "frames_written": recorder.frames_written,
        "duration_s": round(recorder.frames_written / float(fps), 1),
        "wall_total_s": round(time.perf_counter() - t_all, 1),
        "backend": backend.name,
        "prompts": prompt_reports,
        "final_audit": {
            "drawer_open_cm": round(drawer_open_m * 100.0, 1),
            "liquid_in_bowl": int(liquid_in_bowl),
            "liquid_in_pitcher": int(liquid_in_pitcher),
            "liquid_spilled": int(liquid_spilled),
            "green_gem_xyz": [round(float(v), 3) for v in gem_pos],
            "green_gem_to_coaster_cm": round(float(np.linalg.norm(gem_pos[:2] - coaster_xy)) * 100.0, 1),
            "red_cube_xyz": [round(float(v), 3) for v in env.body_pos("red_cube")],
            "pitcher_xyz": [round(float(v), 3) for v in env.body_pos("pitcher")],
        },
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2))
    print("\n=== DEMO RECORDING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record a complex multi-turn, multi-step real-VLM demo video.")
    parser.add_argument("--backend", default="bedrock")
    parser.add_argument("--model", default="in.moonshotai.kimi-k3.1")
    parser.add_argument("--output", default="vmfl_v2/videos/complex_multiturn_multistep_demo.mp4")
    parser.add_argument("--drawer-yaw-deg", type=float, default=0.0)
    parser.add_argument("--jammed-drawer", action="store_true")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--stride", type=int, default=25)
    args = parser.parse_args(argv)
    record_multiturn_demo(
        backend_name=args.backend,
        model=args.model,
        output_path=args.output,
        drawer_yaw_deg=args.drawer_yaw_deg,
        jammed_drawer=args.jammed_drawer,
        max_turns_per_prompt=args.max_turns,
        step_stride=args.stride,
        fps=args.fps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
