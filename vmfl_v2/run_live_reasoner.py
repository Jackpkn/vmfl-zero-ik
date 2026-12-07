"""CLI Runner for the Zero-Hardcode Closed-Loop Physical Reasoning Stack (vmfl_v2).

Runs ANY open-ended natural-language manipulation prompt through:
  RealRobotSensorBoundary -> Pluggable VLMReasonerBackend (Vertex AI / Gemini / Qwen2.5-VL / Mock)
  -> RGBDAffordanceSynthesizer (RANSAC + PCA) -> 4 Universal SE(3) Force-Motion Primitives (1 kHz MIHC)

Examples:
  # 1. Vertex AI Gemini Vision + MP4 Video Recording
  .venv/bin/python -m vmfl_v2.run_live_reasoner --backend vertex --drawer-yaw-deg 15 \
      --task "Put the red block inside the drawer." --record videos/drawer_place.mp4

  # 2. Live physical EVENT_JAM causal recovery test
  .venv/bin/python -m vmfl_v2.run_live_reasoner --backend vertex --jammed-drawer \
      --task "Close the drawer completely." --record videos/jam_recovery.mp4

  # 3. Unknown randomized scene layout + arbitrary prompt
  .venv/bin/python -m vmfl_v2.run_live_reasoner --backend vertex --randomize-scene --seed 42 \
      --task "Open the drawer and put the purple cylinder on the dark coaster." --record videos/unknown_42.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import mujoco
import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.video_recorder import DualViewMP4Recorder
from vmfl_v2.vlm_reasoner import create_vlm_backend


def setup_jammed_drawer_scene(env: SE3KitchenEnv) -> None:
    """Place a second cube stacked inside an open drawer so closing physically hits the cabinet lip."""
    env.data.qpos[env.drawer_qpos_adr] = 0.085
    mujoco.mj_forward(env.model, env.data)
    tray_c = env.drawer_interior_pos.copy()

    gem_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "green_gem_free")
    gem_adr = int(env.model.jnt_qposadr[gem_jnt])
    env.data.qpos[gem_adr : gem_adr + 3] = np.array([tray_c[0], tray_c[1] - 0.015, 0.033])
    env.data.qpos[gem_adr + 3 : gem_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

    red_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    red_adr = int(env.model.jnt_qposadr[red_jnt])
    env.data.qpos[red_adr : red_adr + 3] = np.array([tray_c[0], tray_c[1] - 0.015, 0.080])
    env.data.qpos[red_adr + 3 : red_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def build_scene_config(
    *,
    drawer_yaw_deg: float | None,
    randomize_scene: bool,
    seed: int,
) -> SE3KitchenConfig:
    """Build either the canonical scene config or a collision-free randomized unknown scene."""
    if not randomize_scene:
        return SE3KitchenConfig(drawer_yaw_deg=0.0 if drawer_yaw_deg is None else float(drawer_yaw_deg))

    rng = np.random.default_rng(int(seed))
    yaw = float(rng.uniform(-22.0, 22.0)) if drawer_yaw_deg is None else float(drawer_yaw_deg)

    # Sample non-overlapping reachable tabletop positions on the pickup side (y < -0.07)
    def _sample_xy(existing: list[tuple[float, float]], x_rng: tuple[float, float], y_rng: tuple[float, float], min_sep: float = 0.095) -> tuple[float, float]:
        for _ in range(200):
            x = float(rng.uniform(*x_rng))
            y = float(rng.uniform(*y_rng))
            if all(np.hypot(x - ex, y - ey) >= min_sep for ex, ey in existing):
                return (round(x, 3), round(y, 3))
        return (round(float(np.mean(x_rng)), 3), round(float(np.mean(y_rng)), 3))

    occupied: list[tuple[float, float]] = [(0.34, -0.22)]  # dark coaster
    red_xy = _sample_xy(occupied, (0.34, 0.50), (-0.18, -0.09))
    occupied.append(red_xy)
    pitcher_xy = _sample_xy(occupied, (0.43, 0.56), (-0.25, -0.14))
    occupied.append(pitcher_xy)
    can_xy = _sample_xy(occupied, (0.50, 0.61), (-0.24, -0.10))
    occupied.append(can_xy)
    bowl_xy = (round(float(rng.uniform(0.54, 0.62)), 3), round(float(rng.uniform(0.11, 0.21)), 3))

    return SE3KitchenConfig(
        drawer_yaw_deg=round(yaw, 1),
        red_cube_pos=red_xy,
        pitcher_pos=pitcher_xy,
        purple_can_pos=can_xy,
        bowl_pos=bowl_xy,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop VLM <-> RGB-D PCA <-> SE(3) MIHC agent.")
    parser.add_argument("--backend", default="auto", choices=("auto", "vertex", "gemini", "anthropic", "openai", "bedrock", "qwen"))
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--base-url", default=None, help="Optional API base URL override")
    parser.add_argument("--aws-region", default=None, help="Optional AWS region for Amazon Bedrock")
    parser.add_argument("--thinking-level", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"))
    parser.add_argument("--task", required=True, help="Open-ended natural-language manipulation goal")
    parser.add_argument("--drawer-yaw-deg", type=float, default=None, help="Unknown drawer rotation angle (deg)")
    parser.add_argument("--jammed-drawer", action="store_true", help="Start with stacked block jamming drawer closure")
    parser.add_argument("--randomize-scene", action="store_true", help="Randomize unknown yaw & tabletop object layout")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for --randomize-scene")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--record", default=None, help="Optional path to save side-by-side H.264 MP4 video")
    parser.add_argument("--video-stride", type=int, default=80, help="Sim steps per recorded video frame (default 80)")
    args = parser.parse_args(argv)

    cfg = build_scene_config(
        drawer_yaw_deg=args.drawer_yaw_deg,
        randomize_scene=args.randomize_scene,
        seed=args.seed,
    )
    env = SE3KitchenEnv(cfg)
    # Park arm in camera-clear starting posture so overhead RGB-D sees the full workspace cleanly
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=40)
    if args.jammed_drawer:
        setup_jammed_drawer_scene(env)

    boundary = RealRobotSensorBoundary(env)
    backend_kwargs: dict[str, Any] = {}
    if args.backend in ("auto", "vertex"):
        backend_kwargs["thinking_level"] = args.thinking_level
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url
    if args.aws_region:
        backend_kwargs["region"] = args.aws_region
    backend = create_vlm_backend(args.backend, model=args.model, **backend_kwargs)
    agent = ClosedLoopPhysicalReasoner(boundary, backend, img_width=400, img_height=300)

    print(f"[vmfl_v2] Backend: {backend.name}")
    print(f"[vmfl_v2] Task:    {args.task}")
    if args.randomize_scene or cfg.drawer_yaw_deg != 0.0:
        print(
            f"[vmfl_v2] Scene:   drawer_yaw={cfg.drawer_yaw_deg}deg "
            f"red={cfg.red_cube_pos} can={cfg.purple_can_pos} pitcher={cfg.pitcher_pos} bowl={cfg.bowl_pos}"
        )

    recorder: DualViewMP4Recorder | None = None
    if args.record:
        recorder = DualViewMP4Recorder(
            env,
            args.record,
            task_prompt=args.task,
            backend_name=backend.name,
            step_stride=args.video_stride,
        )
        recorder.start()

    def _on_status(turn: int, prim: str, st: str, detail: str) -> None:
        if recorder is not None:
            recorder.update_status(turn, prim, st, detail)
        if st != "RUNNING":
            print(f"[vmfl_v2]   turn={turn} {prim} -> {st}: {detail}", flush=True)

    try:
        trace = agent.run_task(
            args.task,
            max_turns=args.max_turns,
            on_turn_status=_on_status,
        )
    finally:
        if recorder is not None:
            recorder.close()

    summary = {
        "backend": trace.backend_name,
        "status": trace.status,
        "interrupts": trace.interrupts_encountered,
        "total_sim_steps": trace.total_sim_steps,
        "video_path": str(Path(args.record).resolve()) if args.record else None,
        "video_frames": recorder.frames_written if recorder is not None else 0,
        "scene_config": {
            "drawer_yaw_deg": cfg.drawer_yaw_deg,
            "red_cube_pos": list(cfg.red_cube_pos),
            "purple_can_pos": list(cfg.purple_can_pos),
            "pitcher_pos": list(cfg.pitcher_pos),
            "bowl_pos": list(cfg.bowl_pos),
            "jammed_drawer": bool(args.jammed_drawer),
        },
        "evaluator_post_run_state": {
            "drawer_open_cm": round(float(env.drawer_open_m) * 100.0, 2),
            "red_cube_xyz": [round(float(x), 3) for x in env.body_pos("red_cube")],
            "green_gem_xyz": [round(float(x), 3) for x in env.body_pos("green_gem")],
            "purple_can_xyz": [round(float(x), 3) for x in env.body_pos("purple_can")],
            "pitcher_xyz": [round(float(x), 3) for x in env.body_pos("blue_pitcher")],
            "liquid_counts": env.count_liquid_states(),
        },
        "turns": [
            {
                "turn": t.turn_index,
                "primitive": t.decision.primitive,
                "reasoning": t.decision.reasoning,
                "box_yxyx": t.decision.box_yxyx,
                "affordance": t.decision.affordance_type,
                "direction": t.decision.direction,
                "synthesized_xyz": (
                    [round(float(x), 3) for x in t.synthesized_pose.position]
                    if t.synthesized_pose
                    else None
                ),
                "event": t.execution.event.value if t.execution else None,
                "message": t.execution.message if t.execution else None,
                "peak_force_n": round(t.execution.peak_force_n, 2) if t.execution else None,
            }
            for t in trace.turns
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0 if trace.status == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
