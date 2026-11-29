"""Live 3D VLM-Driven Multi-Turn MuJoCo Playground (Zero Hardcoded Aliases / Color Masks).

Run directly with ``.venv/bin/python`` (automatically launches macOS ``mjpython``
with ``uv`` ``libpython3.12.dylib`` resolved — zero rpath errors!):

  1. Live Interactive VLM Chat (DEFAULT: real live VLM looking at overhead camera PNG!):
       .venv/bin/python vmfl_stack/watch_multi_turn_playground.py
     Type ANY free-form English or Hinglish instruction across turns:
       - "clear whatever is sitting on the green pad and serve the coffee there"
       - "put the tallest bottle on the dark mat"
       - "ab usko yellow tray par rakh de"
       - "stack the purple cube on top of the red block"
       - "what objects do you see on the table?"

  2. Built-in Multi-Turn VLM Demos:
       .venv/bin/python vmfl_stack/watch_multi_turn_playground.py --demo 1
       .venv/bin/python vmfl_stack/watch_multi_turn_playground.py --demo 2

  3. Backend Selection:
       --vlm auto     (DEFAULT: local Ollama VLM if pulled, else live Vertex AI Gemini Vision)
       --vlm ollama   (force local open-source Ollama VLM, e.g. `ollama pull qwen2.5vl:3b`)
       --vlm vertex   (force live Vertex AI Gemini Vision)
       --vlm offline  (legacy offline sandbox fallback without any network/VLM)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import sys
import threading
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_stack.live_vlm_playground import (
    LiveVLMPlaygroundPlanner,
    VLMDrivenMultiTurnAgent,
)
from vmfl_stack.multi_object_playground import (
    MultiObjectPandaEnv,
    MultiObjectPlaygroundConfig,
    ZeroShotMultiTurnAgent,
)


DEMOS: dict[int, tuple[str, list[str]]] = {
    1: (
        "Live VLM 3-Turn Kitchen Serving + Visual Height + Hinglish Multi-Turn Coreference",
        [
            "clear whatever is sitting on the green pad and serve the coffee there",
            "put the tallest bottle on the dark mat",
            "ab usko yellow tray par rakh de",
        ],
    ),
    2: (
        "Live VLM Upright Swap + Physical Cube Stacking",
        [
            "swap the coffee cup and the tall orange bottle",
            "stack the purple block on top of the red block",
        ],
    ),
}


def _ensure_macos_mjpython_trampoline() -> None:
    """Re-exec cleanly inside MuJoCo's native macOS Cocoa trampoline with uv libpython resolved."""
    if platform.system() != "Darwin" or os.environ.get("VMFL_IN_MJPYTHON") == "1":
        return

    spec = importlib.util.find_spec("mujoco")
    if spec is None or spec.origin is None:
        return
    mod_dir = os.path.dirname(spec.origin)
    mj_bin = os.path.join(mod_dir, "MuJoCo_(mjpython).app", "Contents", "MacOS", "mjpython")
    if not os.path.isfile(mj_bin):
        return

    real_py = os.path.realpath(sys.executable)
    real_lib_dir = os.path.realpath(os.path.join(os.path.dirname(real_py), "..", "lib"))
    dylib_name = f"libpython{sys.version_info.major}.{sys.version_info.minor}.dylib"
    dylib_path = os.path.join(real_lib_dir, dylib_name)
    libpython_target = dylib_path if os.path.isfile(dylib_path) else real_py

    env = dict(os.environ)
    env["VMFL_IN_MJPYTHON"] = "1"
    env["MJPYTHON_BIN"] = mj_bin
    env["MJPYTHON_LIBPYTHON"] = libpython_target
    old_dyld = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    dyld_parts = [real_lib_dir] + (old_dyld.split(":") if old_dyld else ["/usr/local/lib", "/usr/lib"])
    env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(dyld_parts)

    new_argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    os.execve(mj_bin, new_argv, env)


def _print_help_banner(backend_label: str) -> None:
    print("=" * 90)
    print("LIVE VLM MULTI-TURN 7-DoF PANDA PLAYGROUND (ZERO HARDCODED ALIASES OR COLOR MASKS)")
    print("=" * 90)
    print(f"Active Brain:     {backend_label}")
    print("Physics Stack:    Real 7-DoF Panda + 2-Finger Friction Gripper + 3D Harmonic VMFL")
    print("                  + Sensorless 7-DoF MIHC (unknown payload ID) + Zero-IK SO(3) RPFC")
    print("Speak naturally:  Any English or Hinglish — describe by color, shape, height, use,")
    print("                  spatial relations, multi-turn pronouns ('usko', 'it'), or ask questions!")
    print("                  Type 'quit' to exit.")
    print("=" * 90, flush=True)


def _print_turn_summary(turn_idx: int, res) -> None:
    err_msg = getattr(res, "error", None) or getattr(res, "parse_error", None)
    if err_msg:
        print(f"  [Turn {turn_idx} ERROR] {err_msg}", flush=True)
        return
    steps = getattr(res, "steps_executed", None)
    if steps is None:
        steps = getattr(res, "skills_executed", [])
    if not steps:
        print(f"  [Turn {turn_idx} REPLY] No robot motion needed.", flush=True)
        return
    w_str = ", ".join(f"{k}={v:.2f}N" for k, v in res.mihc_weights_n.items()) or "none"
    print(
        f"  [Turn {turn_idx} DONE] SUCCESS={res.success} | err={res.target_err_m*100:.1f}cm | "
        f"stack_ok={res.stacked_z_ok} | hit_div={res.arm_hit_divider or res.held_hit_divider} | "
        f"max_tilt={res.max_upright_tilt_deg:.1f}deg | MIHC=[{w_str}] | {res.sim_duration_s:.1f}s sim",
        flush=True,
    )
    print(f"               Steps: {' -> '.join(steps)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 3D VLM Multi-Turn 5-Object Panda Playground")
    parser.add_argument("--demo", type=int, choices=sorted(DEMOS.keys()), default=None, help="Run built-in multi-turn demo (1 or 2)")
    parser.add_argument("--turns", nargs="+", default=None, help="Explicit list of multi-turn instructions")
    parser.add_argument(
        "--vlm",
        choices=("auto", "vertex", "ollama", "offline"),
        default="auto",
        help="VLM brain: auto (local Ollama VLM if installed else Vertex AI Gemini Vision), ollama, vertex, or offline",
    )
    parser.add_argument("--vlm-model", type=str, default=None, help="Optional override model name (Ollama or Vertex)")
    parser.add_argument("--speed", type=float, default=1.2, help="3D playback speed (1.0=real-time, 1.5=faster)")
    parser.add_argument("--headless", action="store_true", help="Run without opening 3D GUI window")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.headless:
        _ensure_macos_mjpython_trampoline()

    planned_turns: list[str] | None = None
    if args.turns:
        planned_turns = list(args.turns)
    elif args.demo is not None:
        title, planned_turns = DEMOS[args.demo]
        print(f"\n[Demo {args.demo}] {title}", flush=True)
    elif args.headless:
        title, planned_turns = DEMOS[1]
        print(f"\n[Headless Default Demo 1] {title}", flush=True)

    env = MultiObjectPandaEnv(MultiObjectPlaygroundConfig())
    if args.vlm == "offline":
        agent = ZeroShotMultiTurnAgent(env, seed=args.seed)
        backend_label = "offline-heuristic (explicit --vlm offline fallback)"
    else:
        planner = LiveVLMPlaygroundPlanner(
            backend=args.vlm,
            ollama_model=args.vlm_model if args.vlm == "ollama" else None,
            vertex_model=args.vlm_model if args.vlm in ("auto", "vertex") else None,
        )
        agent = VLMDrivenMultiTurnAgent(env, planner=planner, seed=args.seed)
        backend_label = f"LIVE VLM -> {planner.active_backend_desc} (zero hardcoded aliases/masks)"

    _print_help_banner(backend_label)

    if args.headless:
        assert planned_turns is not None
        all_ok = True
        for i, instr in enumerate(planned_turns, start=1):
            print(f'\n>>> Turn {i}: "{instr}"', flush=True)
            last_ph = {"s": ""}

            def _hcb(e, k, phase, fz):
                _ = (e, fz)
                if phase != last_ph["s"]:
                    last_ph["s"] = phase
                    print(f"    [{k*0.001:5.2f}s] {phase}", flush=True)

            res = agent.execute_turn(instr, step_callback=_hcb)
            _print_turn_summary(i, res)
            all_ok = all_ok and res.success
        assert all_ok, "One or more multi-turn instructions failed!"
        print("\nALL LIVE VLM MULTI-TURN PLAYGROUND TURNS PASSED!", flush=True)
        return

    # --- Live Interactive 3D MuJoCo Viewer Mode ---
    import mujoco.viewer

    render_stride = 16
    target_frame_dt = (render_stride * env.dt) / max(args.speed, 0.1)
    sync_lock = threading.Lock()
    idle_event = threading.Event()
    stop_event = threading.Event()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # Front-facing view matching overhead_cam left (-Y) / right (+Y) orientation!
        viewer.cam.azimuth = 172.0
        viewer.cam.elevation = -34.0
        viewer.cam.distance = 1.15
        viewer.cam.lookat[:] = np.array([0.47, 0.01, 0.10], dtype=np.float64)
        viewer.sync()
        time.sleep(0.35)

        def _idle_sync_loop() -> None:
            while not stop_event.is_set() and viewer.is_running():
                if idle_event.is_set():
                    with sync_lock:
                        if viewer.is_running():
                            viewer.sync()
                time.sleep(0.03)

        sync_thread = threading.Thread(target=_idle_sync_loop, daemon=True)
        sync_thread.start()

        t_frame = {"last": time.perf_counter()}

        def _run_turn_live(turn_idx: int, instr: str) -> None:
            print(f'\n>>> Turn {turn_idx}: "{instr}"', flush=True)
            last_ph = {"s": ""}

            def _vcb(e, k, phase, fz):
                if phase != last_ph["s"]:
                    last_ph["s"] = phase
                    print(f"    [{k*0.001:5.2f}s] {phase} | MIHC_fz={fz:+.2f}N", flush=True)
                if k % render_stride == 0 and viewer.is_running():
                    with sync_lock:
                        viewer.sync()
                    now = time.perf_counter()
                    sleep_s = target_frame_dt - (now - t_frame["last"])
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    t_frame["last"] = time.perf_counter()

            res = agent.execute_turn(instr, step_callback=_vcb)
            _print_turn_summary(turn_idx, res)

        turn_num = 0
        if planned_turns is not None:
            for instr in planned_turns:
                if not viewer.is_running():
                    break
                turn_num += 1
                _run_turn_live(turn_num, instr)
                time.sleep(0.4)
            print("\n[Viewer] Demo complete! Type another turn below (or 'quit' / close window).", flush=True)

        # Continue into live interactive multi-turn chat on the SAME persistent table!
        while viewer.is_running():
            idle_event.set()
            try:
                user_instr = input(f"\nTurn {turn_num + 1} > ").strip()
            except EOFError:
                break
            finally:
                idle_event.clear()

            if not user_instr or user_instr.lower() in ("q", "quit", "exit"):
                break
            turn_num += 1
            _run_turn_live(turn_num, user_instr)

        stop_event.set()
        sync_thread.join(timeout=0.5)


if __name__ == "__main__":
    main()
