"""Interactive Live 3D MuJoCo Custom-Task Viewer for the 7-DoF Franka Panda Cup Stack.

Run directly with ``.venv/bin/python`` (automatically launches macOS ``mjpython``
with the exact ``uv`` ``libpython3.12.dylib`` trampoline — zero rpath errors!):

    .venv/bin/python vmfl_stack/watch_custom_task.py
    .venv/bin/python vmfl_stack/watch_custom_task.py --task "put the blue cup on the green coaster"
    .venv/bin/python vmfl_stack/watch_custom_task.py --task "put the blue cup on the yellow tray" --cup-mass 0.65
    .venv/bin/python vmfl_stack/watch_custom_task.py --task "cup ko 0.54 0.10 par rakho" --speed 0.8
    .venv/bin/python vmfl_stack/watch_custom_task.py --task "put the blue cup on the green coaster" --miss-once
    .venv/bin/python vmfl_stack/watch_custom_task.py --task "move the red block to the yellow tray"

Inside the live 3D window:
  - Drag with Left/Right mouse to rotate/pan camera; scroll to zoom.
  - Double-click an object + hold Ctrl + Right-Drag to perturb it mid-run!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import platform
import re
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mujoco
import numpy as np

from vmfl_stack.gripper_cup_env import CupSpec, CupWorkcellConfig, PandaGripperCupEnv
from vmfl_stack.long_horizon_cup_agent import LongHorizonCupAgent
from vmfl_stack.workcell_env import BlockSpec, ObstacleSpec3D


def _ensure_macos_mjpython_trampoline(task_text: str) -> None:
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
    dyld_parts = [real_lib_dir]
    if old_dyld:
        dyld_parts.extend(old_dyld.split(":"))
    else:
        dyld_parts.extend(["/usr/local/lib", "/usr/lib"])
    env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(dyld_parts)

    # Pass resolved --task explicitly so interactive prompt is not asked twice
    new_argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    if "--task" not in sys.argv[1:]:
        new_argv.extend(["--task", task_text])
    os.execve(mj_bin, new_argv, env)


@dataclass(frozen=True)
class ParsedCustomTask:
    """Structured task intent parsed from free-form English / Hinglish instruction."""

    raw_text: str
    target_object: str                     # "cup" or "blocker"
    destination: str | tuple[float, float] # "green", "yellow", or (x, y) meters
    inferred_cup_mass: float | None = None
    inferred_miss_once: bool = False


def parse_custom_task(text: str) -> ParsedCustomTask:
    """Parse natural-language English/Hinglish instruction into robot task parameters."""
    low = text.strip().lower()
    if not low:
        return ParsedCustomTask(
            raw_text="put the blue cup on the green coaster",
            target_object="cup",
            destination="green",
        )

    # Determine target object (cup vs red blocker)
    mentions_cup = any(w in low for w in ("cup", "mug", "coffee", "blue", "glass cup", "paani", "chai"))
    mentions_block = any(w in low for w in ("red", "block", "cube", "blocker", "clutter"))
    if mentions_block and not mentions_cup:
        target_object = "blocker"
    else:
        target_object = "cup"

    # Check for explicit numeric tabletop coordinates like "0.54 0.12" or "(0.54, 0.12)"
    coords = re.findall(r"[-+]?\d*\.\d+", low)
    destination: str | tuple[float, float]
    if len(coords) >= 2:
        x_val = float(np.clip(float(coords[0]), 0.36, 0.62))
        y_val = float(np.clip(float(coords[1]), -0.24, 0.24))
        destination = (x_val, y_val)
    elif any(w in low for w in ("yellow", "tray", "peela", "right", "aside")):
        destination = "yellow"
    elif any(w in low for w in ("green", "coaster", "hara", "pad")):
        destination = "green"
    else:
        destination = "yellow" if target_object == "blocker" else "green"

    inferred_mass: float | None = None
    if any(w in low for w in ("empty", "khali", "khaali", "light", "halka")):
        inferred_mass = 0.15
    elif any(w in low for w in ("very heavy", "extra heavy", "bahut bhari")):
        inferred_mass = 0.68
    elif any(w in low for w in ("heavy", "full", "filled", "bhara", "bhari")):
        inferred_mass = 0.52

    inferred_miss = any(w in low for w in ("miss", "retry", "slip", "drop"))
    return ParsedCustomTask(
        raw_text=text.strip(),
        target_object=target_object,
        destination=destination,
        inferred_cup_mass=inferred_mass,
        inferred_miss_once=inferred_miss,
    )


def _parse_xy(s: str) -> tuple[float, float]:
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected 'x,y' coordinate pair, got: {s!r}")
    return (float(parts[0]), float(parts[1]))


def build_config_from_args(args: argparse.Namespace, parsed: ParsedCustomTask) -> CupWorkcellConfig:
    cup_mass = args.cup_mass if args.cup_mass is not None else (parsed.inferred_cup_mass or 0.52)
    cup_xy = _parse_xy(args.cup_pos) if args.cup_pos else (0.46, -0.17)
    cup_spec = CupSpec(pos=(cup_xy[0], cup_xy[1], 0.040), mass=cup_mass)

    blocks = ()
    if not args.no_blocker:
        blk_xy = _parse_xy(args.blocker_pos) if args.blocker_pos else (0.48, 0.18)
        blocks = (
            BlockSpec(
                name="red_blocker",
                color_name="red",
                pos=(blk_xy[0], blk_xy[1], 0.028),
                half_size=0.028,
                mass=0.35,
                friction=0.40,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
        )

    obstacles = ()
    if not args.no_divider:
        obstacles = (
            ObstacleSpec3D(
                name="glass_divider",
                center=(0.46, -0.02, 0.055),
                half_extents=(0.072, 0.012, 0.055),
                rgba=(0.08, 0.82, 0.88, 1.0),
                material_tag="fragile",
            ),
        )

    return CupWorkcellConfig(cup=cup_spec, blocks=blocks, obstacles=obstacles)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Live 3D MuJoCo Custom-Task Runner for 7-DoF Franka Panda Gripper + Cup"
    )
    parser.add_argument("--task", type=str, default="", help="Natural-language task instruction (English/Hinglish)")
    parser.add_argument("--cup-mass", type=float, default=None, help="Cup mass in kg (e.g. 0.15 empty, 0.52 filled)")
    parser.add_argument("--cup-pos", type=str, default="", help="Custom cup xy in meters, e.g. '0.44,-0.17'")
    parser.add_argument("--blocker-pos", type=str, default="", help="Custom red blocker xy, e.g. '0.48,0.18'")
    parser.add_argument("--place-xy", type=str, default="", help="Override placement xy in meters, e.g. '0.54,0.12'")
    parser.add_argument("--no-blocker", action="store_true", help="Remove the red blocking cube")
    parser.add_argument("--no-divider", action="store_true", help="Remove the fragile cyan glass divider")
    parser.add_argument("--miss-once", action="store_true", help="Force Attempt-1 grasp miss to watch live MIHC retry")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (1.0=real-time, 0.5=slow-mo, 2.0=2x)")
    parser.add_argument("--headless", action="store_true", help="Run without opening 3D GUI window")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    task_text = args.task.strip()
    if not task_text and not args.headless:
        print("=" * 82)
        print("7-DoF FRANKA PANDA LIVE 3D CUSTOM-TASK VIEWER (VLM + 3D VMFL + MIHC + ZERO-IK RPFC)")
        print("=" * 82)
        print("Example tasks you can type:")
        print('  1. put the blue cup on the green coaster          (5-step: clears blocker + carries over glass)')
        print('  2. put the blue cup on the yellow tray            (carries cup upright over glass to yellow tray)')
        print('  3. put the empty cup on the green coaster         (3.5x lighter cup, MIHC auto-adapts!)')
        print('  4. put the blue cup on the green coaster and retry (forces grasp miss -> watches MIHC recover!)')
        print('  5. move the red block to the yellow tray          (relocates red clutter cube only)')
        print('  6. put the blue cup at 0.54 0.10                  (custom world tabletop coordinates!)')
        print("-" * 82)
        try:
            task_text = input("Enter your custom task [Enter for #1]: ").strip()
        except EOFError:
            task_text = ""

    if not args.headless:
        _ensure_macos_mjpython_trampoline(task_text or "put the blue cup on the green coaster")

    parsed = parse_custom_task(task_text)
    dest: str | tuple[float, float] = _parse_xy(args.place_xy) if args.place_xy else parsed.destination
    miss_once = bool(args.miss_once or parsed.inferred_miss_once)
    cfg = build_config_from_args(args, parsed)

    print(f'\n[Task]   "{parsed.raw_text}"')
    print(
        f"[Plan]   object={parsed.target_object} | destination={dest} | "
        f"cup_mass={cfg.cup.mass:.2f}kg ({cfg.cup.mass*9.81:.2f}N) | miss_retry_test={miss_once}"
    )

    env = PandaGripperCupEnv(cfg)
    agent = LongHorizonCupAgent(seed=args.seed)
    last_phase = {"name": ""}

    if args.headless:
        def _headless_cb(e: PandaGripperCupEnv, k: int, phase: str, fz: float) -> None:
            _ = (e, k, fz)
            if phase != last_phase["name"]:
                last_phase["name"] = phase
                print(f"  [{k*0.001:5.2f}s] {phase}", flush=True)

        res = agent.run_episode(
            config=cfg,
            scenario_name="custom_task",
            adversarial_first_grasp_miss=miss_once,
            seed=args.seed,
            target_object=parsed.target_object,
            destination=dest,
            env_override=env,
            step_callback=_headless_cb,
        )
    else:
        import mujoco.viewer

        print("[Viewer] Launching live interactive 3D MuJoCo window (close window when done)...", flush=True)
        render_stride = 16  # ~60 FPS at 1 kHz physics
        target_frame_dt = (render_stride * env.dt) / max(args.speed, 0.1)
        t_frame = {"last": time.perf_counter()}

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.azimuth = 132.0
            viewer.cam.elevation = -27.0
            viewer.cam.distance = 1.12
            viewer.cam.lookat[:] = np.array([0.48, 0.02, 0.12], dtype=np.float64)
            viewer.sync()
            time.sleep(0.4)

            def _viewer_cb(e: PandaGripperCupEnv, k: int, phase: str, fz: float) -> None:
                if phase != last_phase["name"]:
                    last_phase["name"] = phase
                    print(
                        f"  [{k*0.001:5.2f}s] {phase} | cup_tilt={e.cup_tilt_deg:.1f}deg | MIHC_fz={fz:+.2f}N",
                        flush=True,
                    )
                if k % render_stride == 0 and viewer.is_running():
                    viewer.sync()
                    now = time.perf_counter()
                    sleep_s = target_frame_dt - (now - t_frame["last"])
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    t_frame["last"] = time.perf_counter()

            res = agent.run_episode(
                config=cfg,
                scenario_name="custom_task",
                adversarial_first_grasp_miss=miss_once,
                seed=args.seed,
                target_object=parsed.target_object,
                destination=dest,
                env_override=env,
                step_callback=_viewer_cb,
            )

            print("\n" + "=" * 82)
            print(f"RESULT: SUCCESS={res.success}  ({len(res.steps_completed)} steps in {res.total_sim_s:.2f}s sim)")
            print(f"  Steps:          {' -> '.join(res.steps_completed)}")
            print(
                f"  Placement:      err={res.final_cup_coaster_dist_m*100:.1f}cm | "
                f"max_tilt={res.max_cup_tilt_deg:.2f}deg | final_tilt={res.final_cup_tilt_deg:.2f}deg"
            )
            print(
                f"  Safety & MIHC:  arm_hit={res.arm_hit_divider} | cup_hit={res.cup_hit_divider} | "
                f"MIHC_weight={res.mihc_estimated_cup_weight_n:.2f}N (true={res.true_cup_weight_n:.2f}N) | "
                f"touchdown={res.mihc_touchdown_triggered} | retries={res.grasp_retry_count}"
            )
            print("=" * 82)
            print("[Viewer] Task complete! Inspect the 3D scene and close the window when finished.", flush=True)
            # Keep 3D viewer alive cleanly until user closes the window
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
        return

    print("\n" + "=" * 82)
    print(f"RESULT: SUCCESS={res.success}  ({len(res.steps_completed)} steps in {res.total_sim_s:.2f}s sim)")
    print(f"  Steps:          {' -> '.join(res.steps_completed)}")
    print(
        f"  Placement:      err={res.final_cup_coaster_dist_m*100:.1f}cm | "
        f"max_tilt={res.max_cup_tilt_deg:.2f}deg | final_tilt={res.final_cup_tilt_deg:.2f}deg"
    )
    print(
        f"  Safety & MIHC:  arm_hit={res.arm_hit_divider} | cup_hit={res.cup_hit_divider} | "
        f"MIHC_weight={res.mihc_estimated_cup_weight_n:.2f}N (true={res.true_cup_weight_n:.2f}N) | "
        f"touchdown={res.mihc_touchdown_triggered} | retries={res.grasp_retry_count}"
    )
    print("=" * 82)
    assert res.success, f"Custom task failed: {parsed.raw_text}"


if __name__ == "__main__":
    main()
