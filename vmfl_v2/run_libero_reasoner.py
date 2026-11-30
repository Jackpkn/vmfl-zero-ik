"""Official MuJoCo LIBERO Zero-Shot Runner for vmfl_v2 (Zero Training, Zero Hardcoding).

Runs ANY official LIBERO benchmark task (``libero_spatial``, ``libero_goal``, ``libero_object``)
under nominal or official LIBERO-PhysOOD perturbations (``R0_Nominal``, ``R1_CamBump``,
``R2_MassStiction``, ``R3_LatencyCAD``, ``R4_MidShift``) strictly through
``LiberoSensorBoundary`` -> ``VLMReasonerBackend`` -> ``RGBDAffordanceSynthesizer``
-> ``UniversalSE3Primitives`` (500 Hz JOINT_TORQUE + MIHC), with optional side-by-side MP4 video.

Example:
  LIBERO_CONFIG_PATH=.../.libero .../libero_venv/bin/python -m vmfl_v2.run_libero_reasoner \
      --suite libero_spatial --task-id 0 --episode 0 --regime R0_Nominal \
      --backend vertex --record vmfl_v2/videos/libero_01_spatial_bowl_on_plate.mp4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import numpy as np
import torch

from paper_eval.run_libero_physood import REGIMES, LiberoPhysOODController
from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.libero_boundary import LiberoDualViewMP4Recorder, LiberoSensorBoundary
from vmfl_v2.vlm_reasoner import create_vlm_backend


def load_libero_init_states(suite: Any, task_id: int) -> np.ndarray:
    """PyTorch 2.6+ safe loader for official LIBERO init_states pickle arrays."""
    from libero.libero import get_libero_path

    task = suite.get_task(int(task_id))
    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    return torch.load(init_path, weights_only=False)


def run_single_libero_episode(
    *,
    suite_name: str,
    task_id: int,
    episode_idx: int = 0,
    regime: str = "R0_Nominal",
    backend_name: str = "vertex",
    model: str | None = None,
    thinking_level: str = "MEDIUM",
    max_turns: int = 12,
    record_path: str | None = None,
    video_stride: int = 40,
    freeze_extrinsics: bool = False,
    img_width: int = 320,
    img_height: int = 240,
) -> dict[str, Any]:
    """Execute one official LIBERO task episode zero-shot and return full audit summary."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(int(task_id))
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = load_libero_init_states(suite, task_id)
    ep_i = int(episode_idx) % len(init_states)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=img_height,
        camera_widths=img_width,
        camera_depths=True,
        controller="JOINT_TORQUE",
    )
    env.seed(ep_i)
    env.reset()
    env.set_init_state(init_states[ep_i])

    # Build boundary BEFORE applying R2/R3 so nominal robot dynamics & optional frozen extrinsics
    # remain 100% honest (zero cheating on perturbed link mass/friction/camera knock!)
    rs_env = env.env
    ood = LiberoPhysOODController(regime, seed=100 * int(task_id) + ep_i)
    boundary = LiberoSensorBoundary(
        env,
        default_camera_name="agentview",
        default_aux_camera_name="robot0_eye_in_hand",
        freeze_extrinsics=freeze_extrinsics,
    )
    # Official LIBERO 0.4 s gravity-hold settle (matches standard 10 dummy no-op steps so
    # spawned objects drop stably onto the tabletop before Turn 0 camera capture!)
    q_init = boundary.get_proprioception().q.copy()
    for _ in range(200):
        st_s = boundary.get_proprioception()
        tau_s = st_s.h_bias + 65.0 * (q_init - st_s.q) - 14.0 * st_s.qdot
        boundary.step_torque(tau_s, 0.04)
    ood_info = ood.apply_on_reset(rs_env)

    backend_kwargs = {"thinking_level": thinking_level} if backend_name in ("auto", "vertex") else {}
    backend = create_vlm_backend(backend_name, model=model, **backend_kwargs)
    agent = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        camera_name="agentview",
        aux_camera_name="robot0_eye_in_hand",
        img_width=img_width,
        img_height=img_height,
    )

    print(
        f"[vmfl_v2:LIBERO] {suite_name}[{task_id}] ep={ep_i} regime={regime} | "
        f"Backend={backend.name} | Task: {task.language}",
        flush=True,
    )

    recorder: LiberoDualViewMP4Recorder | None = None
    if record_path:
        recorder = LiberoDualViewMP4Recorder(
            env,
            record_path,
            task_prompt=task.language,
            panel_width=img_width,
            panel_height=img_height,
            step_stride=video_stride,
        )
        recorder.start()

    mid_shift_triggered = [False]

    def _post_step() -> None:
        if ood.maybe_apply_mid_shift(rs_env):
            mid_shift_triggered[0] = True
            print("[vmfl_v2:LIBERO]   >>> R4_MidShift triggered mid-flight (+8cm X, -4cm Y)!", flush=True)
        if recorder is not None:
            recorder.on_physics_step()

    boundary.set_post_step_hook(_post_step)

    def _on_status(turn: int, prim: str, st: str, detail: str) -> None:
        if recorder is not None:
            recorder.update_status(turn, prim, st, detail)
        if st != "RUNNING":
            print(f"[vmfl_v2:LIBERO]   turn={turn} {prim} -> {st}: {detail}", flush=True)

    try:
        trace = agent.run_task(task.language, max_turns=max_turns, on_turn_status=_on_status)
        official_success = bool(env.check_success())
    finally:
        if recorder is not None:
            recorder.close()
        env.close()

    return {
        "suite": suite_name,
        "task_id": int(task_id),
        "task_name": task.name,
        "task_language": task.language,
        "episode": ep_i,
        "regime": regime,
        "freeze_extrinsics": bool(freeze_extrinsics),
        "mid_shift_triggered": bool(mid_shift_triggered[0]),
        "ood_info": ood_info,
        "backend": trace.backend_name,
        "agent_status": trace.status,
        "official_libero_success": official_success,
        "interrupts": trace.interrupts_encountered,
        "total_sim_steps": trace.total_sim_steps,
        "video_path": str(Path(record_path).resolve()) if record_path else None,
        "video_frames": recorder.frames_written if recorder is not None else 0,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-shot vmfl_v2 closed-loop reasoner on Official LIBERO.")
    parser.add_argument("--suite", default="libero_spatial", choices=("libero_spatial", "libero_goal", "libero_object"))
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--regime", default="R0_Nominal", choices=tuple(REGIMES))
    parser.add_argument("--backend", default="vertex", choices=("auto", "vertex", "gemini", "qwen"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--thinking-level", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"))
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--record", default=None, help="Optional output H.264 MP4 path")
    parser.add_argument("--video-stride", type=int, default=40)
    parser.add_argument("--freeze-extrinsics", action="store_true", help="Freeze nominal extrinsics during R1_CamBump")
    args = parser.parse_args(argv)

    result = run_single_libero_episode(
        suite_name=args.suite,
        task_id=args.task_id,
        episode_idx=args.episode,
        regime=args.regime,
        backend_name=args.backend,
        model=args.model,
        thinking_level=args.thinking_level,
        max_turns=args.max_turns,
        record_path=args.record,
        video_stride=args.video_stride,
        freeze_extrinsics=args.freeze_extrinsics,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["official_libero_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
