"""Live 3D Interactive SE(3) Kitchen Watcher (Drawer Opening, 12-Bead Coffee Pouring, Live VLM v2 Chat!).

Run directly with ``.venv/bin/python`` (auto-trampolines into macOS ``mjpython``
with ``uv`` ``libpython3.12.dylib`` + single-thread Apple Silicon OpenBLAS!):

  1. Live Interactive Zero-Hardcoding VLM Chat (English or Hinglish!):
       .venv/bin/python vmfl_v2/watch_se3_kitchen.py
     Try saying anything natural:
       - "what do you see on the kitchen table?"
       - "drawer kholo aur coffee bowl mein pour karo"
       - "put the red cube inside the open drawer"
       - "move the purple can to the dark coaster"

  2. Built-in 6-DoF Contact-Rich Showcase Demos (No network needed!):
       .venv/bin/python vmfl_v2/watch_se3_kitchen.py --demo 1   # Full 3-Skill Kitchen (OOD Drawer + 12-Bead Pour + Cube Into Drawer)
       .venv/bin/python vmfl_v2/watch_se3_kitchen.py --demo 2   # Mid-Flight Human Bowl Shift + Live 3D PDE Remorph Pour!
       .venv/bin/python vmfl_v2/watch_se3_kitchen.py --demo 3   # Mid-Carry Catastrophic Slip/Drop MIHC Auto-Recovery!
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import importlib.util
from pathlib import Path
import platform
import sys
import threading
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.live_vlm_v2 import LiveVLMv2Planner, SE3VLMKitchenOrchestrator
from vmfl_v2.se3_skills import SE3KitchenAgent


_DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "kaggle_outputs" / "se3_voxel_weights_v2.npz"


def _ensure_macos_mjpython_trampoline() -> None:
    if platform.system() != "Darwin" or os.environ.get("VMFL_V2_IN_MJPYTHON") == "1":
        return
    spec = importlib.util.find_spec("mujoco")
    if spec is None or spec.origin is None:
        return
    mj_bin = os.path.join(os.path.dirname(spec.origin), "MuJoCo_(mjpython).app", "Contents", "MacOS", "mjpython")
    if not os.path.isfile(mj_bin):
        return
    real_py = os.path.realpath(sys.executable)
    real_lib_dir = os.path.realpath(os.path.join(os.path.dirname(real_py), "..", "lib"))
    dylib_path = os.path.join(real_lib_dir, f"libpython{sys.version_info.major}.{sys.version_info.minor}.dylib")

    env = dict(os.environ)
    env["VMFL_V2_IN_MJPYTHON"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["MJPYTHON_BIN"] = mj_bin
    env["MJPYTHON_LIBPYTHON"] = dylib_path if os.path.isfile(dylib_path) else real_py
    old_dyld = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join([real_lib_dir] + (old_dyld.split(":") if old_dyld else ["/usr/local/lib", "/usr/lib"]))
    os.execve(mj_bin, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)


def _run_showcase_demo(demo_id: int, env: SE3KitchenEnv, agent: SE3KitchenAgent, cb) -> None:
    agent.set_step_callback(cb)
    if demo_id == 1:
        print("\n[Demo 1] Full 3-Skill SE(3) Kitchen: OOD Rotated Drawer -> Real 12-Bead Pour -> Cube Into Open Drawer", flush=True)
        r_d = agent.open_drawer_sensorless(env.drawer_handle_pos.copy(), initial_pull_axis_xy=(0.0, -1.0))
        print(f"  [1/3 DRAWER] success={r_d.success} | open={r_d.opened_m*100:.1f}cm | axis_err={r_d.axis_error_deg:.2f}deg | mean_lat={r_d.mean_lateral_force_n:.2f}N", flush=True)
        r_p = agent.pour_pitcher_into_bowl(np.array(env.config.pitcher_pos), np.array(env.config.bowl_pos))
        print(f"  [2/3 POUR]   success={r_p.success} | beads={r_p.beads_in_bowl}/{r_p.beads_total} | MIHC_drop={r_p.mihc_weight_drop_n:.2f}N | hit_div={r_p.arm_hit_divider or r_p.pitcher_hit_divider}", flush=True)
        r_c = agent.pick_and_place_6dof(
            np.array(env.config.red_cube_pos),
            np.array([env.drawer_interior_pos[0], env.drawer_interior_pos[1], 0.015]),
            body_name_for_eval="red_cube",
        )
        print(f"  [3/3 CUBE]   success={r_c.success} | err={r_c.target_err_m*100:.1f}cm | wrist_cam={r_c.wrist_cam_refined} | MIHC={r_c.mihc_weight_n:.2f}N", flush=True)
    elif demo_id == 2:
        print("\n[Demo 2] Live Mid-Flight Human Bowl Shift (6.3 cm) + 3D Harmonic PDE Remorph + 12-Bead Pour", flush=True)
        r_p = agent.pour_pitcher_into_bowl(
            np.array(env.config.pitcher_pos),
            np.array(env.config.bowl_pos),
            human_disturbance_xy=(0.56, 0.22),
            enable_live_remorph=True,
        )
        print(f"  [POUR + HUMAN SHIFT] success={r_p.success} | beads={r_p.beads_in_bowl}/{r_p.beads_total} | remorphed={r_p.human_disturbance_remorphed} | MIHC_drop={r_p.mihc_weight_drop_n:.2f}N", flush=True)
    elif demo_id == 3:
        print("\n[Demo 3] Mid-Carry Catastrophic Slip/Drop -> Sensorless MIHC Catch -> Live RGB-D Re-Grasp!", flush=True)
        r_s = agent.pick_and_place_6dof(
            np.array(env.config.red_cube_pos),
            np.array([0.46, 0.14, 0.0]),
            body_name_for_eval="red_cube",
            inject_mid_carry_slip=True,
            enable_slip_recovery=True,
        )
        print(f"  [SLIP RECOVERY] success={r_s.success} | slip_recovered={r_s.slip_detected_and_recovered} | err={r_s.target_err_m*100:.1f}cm", flush=True)
    elif demo_id == 4:
        print("\n[Demo 4] Hard Drawer Height-Constraint Test: Stack -> Physical Ceiling Jam (MIHC Catch + Auto-Reopen) -> Unstack & Clear -> Flush Close!", flush=True)
        r_op = agent.open_drawer_sensorless(env.drawer_handle_pos.copy(), initial_pull_axis_xy=(0.0, -1.0))
        print(f"  [1/5 OPEN]        open={r_op.opened_m*100:.1f}cm | axis_err={r_op.axis_error_deg:.2f}deg", flush=True)
        gem_p = env.body_pos("green_gem")
        agent.pick_and_place_6dof(np.array(env.config.red_cube_pos), np.array([gem_p[0], gem_p[1], gem_p[2] + 0.022]), body_name_for_eval="red_cube")
        print("  [2/5 STACKED]     Deliberately stacked red cube on hidden green cube (10.2cm > 8.9cm ceiling!)", flush=True)
        h1 = env.drawer_handle_pos.copy()
        in1 = np.array(env.config.drawer_pos) - h1[:2]; in1 /= np.linalg.norm(in1)
        r_jam = agent.close_drawer_sensorless(h1, inward_close_axis_xy=(in1[0], in1[1]), expected_stroke_m=env.drawer_open_m, reopen_on_jam=True)
        print(f"  [3/5 JAM CATCH]   jammed={r_jam.jammed} | peak_resist={r_jam.peak_resistance_n:.1f}N | auto_reopened={r_jam.final_open_m*100:.1f}cm", flush=True)
        # Recover: unstack red cube to coaster, remove green cube to table, put red cube flat in drawer, close flush!
        red_p = env.body_pos("red_cube")
        agent.pick_and_place_6dof(red_p[:2], np.array([0.34, -0.22, 0.0]), pick_z_height=float(red_p[2]) + 0.024, pick_bottom_z=float(red_p[2]) - 0.024, enable_wrist_refine=False)
        gem_p2 = env.body_pos("green_gem")
        agent.pick_and_place_6dof(gem_p2[:2], np.array([0.36, -0.10, 0.0]), pick_z_height=0.054, pick_bottom_z=0.010, enable_wrist_refine=False)
        red_p2 = env.body_pos("red_cube")
        agent.pick_and_place_6dof(red_p2[:2], np.array([env.drawer_interior_pos[0], env.drawer_interior_pos[1], 0.012]), body_name_for_eval="red_cube")
        print("  [4/5 RECOVERED]   Unstacked red cube, cleared green cube, placed red cube flat inside drawer!", flush=True)
        h2 = env.drawer_handle_pos.copy()
        in2 = np.array(env.config.drawer_pos) - h2[:2]; in2 /= np.linalg.norm(in2)
        r_cls = agent.close_drawer_sensorless(h2, inward_close_axis_xy=(in2[0], in2[1]), expected_stroke_m=env.drawer_open_m, reopen_on_jam=True)
        print(f"  [5/5 FLUSH CLOSE] success={r_cls.success} | jammed={r_cls.jammed} | final_open={r_cls.final_open_m*100:.2f}cm | peak_resist={r_cls.peak_resistance_n:.1f}N", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 3D SE(3)-VMFL-MIHC Kitchen Playground")
    parser.add_argument("--demo", type=int, choices=(1, 2, 3, 4), default=None, help="Run built-in 6-DoF physics showcase (1-4)")
    parser.add_argument("--turns", nargs="+", default=None, help="Run explicit Live VLM v2 English/Hinglish turns")
    parser.add_argument("--vlm", choices=("auto", "vertex", "ollama"), default="auto")
    parser.add_argument("--drawer-yaw", type=float, default=14.0, help="Unknown drawer slide angle in degrees (default: 14 deg OOD!)")
    parser.add_argument("--verify-visual", action="store_true", help="Enable post-turn VLM visual self-verification")
    parser.add_argument("--speed", type=float, default=1.2)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    if not args.headless:
        _ensure_macos_mjpython_trampoline()

    cfg = SE3KitchenConfig(drawer_yaw_deg=args.drawer_yaw, drawer_frictionloss=4.5)
    env = SE3KitchenEnv(cfg)
    w_path = _DEFAULT_WEIGHTS if _DEFAULT_WEIGHTS.is_file() else None
    agent = SE3KitchenAgent(env, weights_npz=w_path, seed=42)
    planner = LiveVLMv2Planner(backend=args.vlm)
    orch = SE3VLMKitchenOrchestrator(env, agent, planner, visual_self_verify=args.verify_visual)

    print("=" * 92)
    print("VMFL v2 — UNIFIED SE(3) 6-DoF ARTICULATED KITCHEN & PHYSICAL POURING WORKCELL")
    print("=" * 92)
    print(f"Live VLM Brain:   {planner.active_backend_desc} (zero hardcoded aliases / color masks)")
    print(f"3D Voxel PDE-Net: {'Kaggle T4 128-Scene GPU Weights' if w_path else 'Calibrated Analytic Prior'}")
    print(f"Drawer Setup:     Unknown yaw={cfg.drawer_yaw_deg:+.1f}deg, rail friction={cfg.drawer_frictionloss:.1f}N")
    print("6-DoF Skills:     Sensorless Drawer Opening | Real 12-Bead SO(3) Pour | Wrist-Cam Pick/Place")
    print("=" * 92, flush=True)

    if args.headless:
        last_ph = {"s": ""}

        def _hcb(e, k, phase, fz):
            _ = (e, fz)
            if phase != last_ph["s"]:
                last_ph["s"] = phase
                print(f"    [{k*0.001:5.2f}s] {phase}", flush=True)

        if args.demo is not None:
            _run_showcase_demo(args.demo, env, agent, _hcb)
            return
        turns = args.turns or ["red block ko drawer ke andar rakh kar band kar do"]
        all_ok = True
        for i, t in enumerate(turns, start=1):
            print(f'\n>>> Turn {i}: "{t}"', flush=True)
            out = orch.execute_goal_closed_loop(t, step_callback=_hcb)
            print(f"  [Turn {i} DONE] success={out.success} | skills={out.skills_log} | err={out.error}", flush=True)
            all_ok = all_ok and out.success
        assert all_ok, "One or more Live VLM v2 turns failed!"
        print("\nALL LIVE VLM v2 SE(3) KITCHEN TURNS PASSED!", flush=True)
        return

    import mujoco.viewer

    render_stride = 16
    target_frame_dt = (render_stride * env.dt) / max(args.speed, 0.1)
    sync_lock = threading.Lock()
    idle_event = threading.Event()
    stop_event = threading.Event()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.azimuth = 172.0
        viewer.cam.elevation = -34.0
        viewer.cam.distance = 1.18
        viewer.cam.lookat[:] = np.array([0.46, 0.02, 0.10], dtype=np.float64)
        viewer.sync()
        time.sleep(0.35)

        def _idle_loop() -> None:
            while not stop_event.is_set() and viewer.is_running():
                if idle_event.is_set():
                    with sync_lock:
                        if viewer.is_running():
                            viewer.sync()
                time.sleep(0.03)

        t_sync = threading.Thread(target=_idle_loop, daemon=True)
        t_sync.start()
        t_frame = {"last": time.perf_counter()}
        last_ph = {"s": ""}

        def _vcb(e, k, phase, fz):
            if phase != last_ph["s"]:
                last_ph["s"] = phase
                print(f"    [{k*0.001:5.2f}s] {phase} | MIHC_fz={fz:+.2f}N", flush=True)
            if k % render_stride == 0 and viewer.is_running():
                with sync_lock:
                    viewer.sync()
                now = time.perf_counter()
                slp = target_frame_dt - (now - t_frame["last"])
                if slp > 0.0:
                    time.sleep(slp)
                t_frame["last"] = time.perf_counter()

        if args.demo is not None:
            _run_showcase_demo(args.demo, env, agent, _vcb)
            print("\n[Viewer] Showcase complete! Type a natural English/Hinglish turn below (or 'quit').", flush=True)
        elif args.turns:
            for i, t in enumerate(args.turns, start=1):
                if not viewer.is_running():
                    break
                print(f'\n>>> Turn {i}: "{t}"', flush=True)
                out = orch.execute_goal_closed_loop(t, step_callback=_vcb)
                print(f"  [Turn {i} DONE] success={out.success} | skills={out.skills_log}", flush=True)

        turn_num = len(args.turns or [])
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
            print(f'\n>>> Turn {turn_num}: "{user_instr}"', flush=True)
            out = orch.execute_goal_closed_loop(user_instr, step_callback=_vcb)
            print(f"  [Turn {turn_num} DONE] success={out.success} | skills={out.skills_log}", flush=True)

        stop_event.set()
        t_sync.join(timeout=0.5)


if __name__ == "__main__":
    main()
