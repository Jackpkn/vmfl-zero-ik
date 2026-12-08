"""Live Interactive 3D MuJoCo Session with Real Closed-Loop VLM Reasoning.

Zero hardcoded task plans or scripted policies: type any open-ended, complex,
multi-step natural-language instruction at the ``Task>`` prompt, and the real
VLM backend (Vertex AI Gemini / Gemini Vision / local Qwen2.5-VL) perceives the
live tabletop strictly through raw dual-view RGB-D cameras + 1 kHz MIHC force
telemetry, plans each SE(3) primitive dynamically, recovers from physical faults,
and retains state across follow-up turns in the same live 3D MuJoCo window.

Usage on macOS (automatically re-execs under ``mjpython`` for interactive GUI):
    .venv/bin/python -m vmfl_v2.interactive_session --scene kitchen
    .venv/bin/python -m vmfl_v2.interactive_session --scene kitchen --jammed-drawer
    .venv/bin/python -m vmfl_v2.interactive_session --scene clutter
    .venv/bin/python -m vmfl_v2.interactive_session --scene zoo
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401 (single-thread BLAS before NumPy)

import mujoco
import mujoco.viewer
import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner, EpisodeTrace
from vmfl_v2.kitchen_env import SE3KitchenEnv
from vmfl_v2.motion_viz import MotionVizState, render_motion_viz_into_scene
from vmfl_v2.run_live_reasoner import build_scene_config, setup_jammed_drawer_scene
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.video_recorder import DualViewMP4Recorder
from vmfl_v2.vlm_reasoner import VLMPlanDecision, VLMReasonerBackend, create_vlm_backend


AVAILABLE_SCENES: tuple[str, ...] = ("kitchen", "clutter", "zoo", "cloth")
_OBSERVATION_Q = np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64)


@dataclass
class SceneSpecOptions:
    """Configuration for constructing an interactive tabletop scene."""

    scene: str = "kitchen"
    drawer_yaw_deg: float | None = None
    jammed_drawer: bool = False
    randomize_scene: bool = False
    seed: int = 42
    regime: str = "S0_Nominal"
    timestep: float = 0.002


def build_interactive_env(opts: SceneSpecOptions) -> Any:
    """Construct a live physical MuJoCo workcell for ``kitchen``, ``clutter``, or ``zoo``."""
    sc = opts.scene.strip().lower()
    dt = max(0.0005, min(0.004, float(opts.timestep)))
    if sc == "kitchen":
        cfg = build_scene_config(
            drawer_yaw_deg=opts.drawer_yaw_deg,
            randomize_scene=opts.randomize_scene,
            seed=opts.seed,
        )
        cfg = replace(cfg, timestep=dt)
        env = SE3KitchenEnv(cfg)
        env.reset(q_init=_OBSERVATION_Q, settle_steps=max(20, int(round(0.04 / dt))))
        if opts.jammed_drawer:
            setup_jammed_drawer_scene(env)
        return env

    from sim2real.object_zoo import Sim2RealWorkcellEnv, ZooPlacement
    from sim2real.run_benchmark import REGIME_PRESETS, _build_scenario_config

    noise_cfg, mismatch_cfg = REGIME_PRESETS[opts.regime]
    if sc == "clutter":
        placements, _, dist_mgr, include_bowl, _ = _build_scenario_config(
            "dense_clutter",
            opts.regime,
            seed=opts.seed,
        )
        env = Sim2RealWorkcellEnv(
            placements,
            sensor_noise=noise_cfg,
            physics_mismatch=mismatch_cfg,
            disturbances=dist_mgr,
            include_target_bowl=include_bowl,
            seed=opts.seed,
            timestep=dt,
        )
        env.reset(q_init=_OBSERVATION_Q, settle_steps=max(25, int(round(0.05 / dt))))
        return env

    if sc == "zoo":
        rng = np.random.default_rng(int(opts.seed))
        yaw_mug = float(rng.uniform(-30.0, 30.0)) if opts.randomize_scene else 25.0
        yaw_drawer = (
            float(opts.drawer_yaw_deg)
            if opts.drawer_yaw_deg is not None
            else (float(rng.uniform(-15.0, 15.0)) if opts.randomize_scene else 0.0)
        )
        placements = [
            ZooPlacement("tall_glass", "glass_", (0.44, -0.23, 0.0), params={"sliding_mu": 0.28, "mass_kg": 0.26}),
            ZooPlacement("mug_with_handle", "mug_", (0.58, -0.17, 0.0), yaw_deg=yaw_mug),
            ZooPlacement("stackable_bowls", "bowls_", (0.42, -0.02, 0.0), params={"gap_m": 0.015}),
            ZooPlacement("heavy_vs_hollow_box", "box_", (0.59, 0.07, 0.0), params={"mass_kg": 0.65}),
            ZooPlacement(
                "blocked_drawer",
                "drawer_",
                (0.35, 0.24, 0.0),
                yaw_deg=yaw_drawer,
                params={"blocked_fraction": 0.85, "rail_damping": 5.5, "rail_frictionloss": 2.2, "enable_stop_block": False},
            ),
            ZooPlacement("soft_cloth", "cloth_", (0.50, -0.07, 0.0), params={"total_mass_kg": 0.12}),
        ]
        env = Sim2RealWorkcellEnv(
            placements,
            sensor_noise=noise_cfg,
            physics_mismatch=mismatch_cfg,
            include_target_bowl=True,
            target_bowl_pos=(0.56, 0.21),
            seed=opts.seed,
            timestep=dt,
        )
        env.reset(q_init=_OBSERVATION_Q, settle_steps=max(25, int(round(0.05 / dt))))
        return env

    if sc == "cloth":
        rng = np.random.default_rng(int(opts.seed))
        cloth_yaw = float(rng.uniform(-25.0, 25.0)) if opts.randomize_scene else 0.0
        placements = [
            ZooPlacement(
                "soft_cloth",
                "towel_",
                (0.46, -0.02, 0.0),
                yaw_deg=cloth_yaw,
                params={
                    "n_x": 6,
                    "n_y": 3,
                    "patch_step_x": 0.034,
                    "patch_step_y": 0.036,
                    "total_mass_kg": 0.22,
                    "bend_stiffness": 0.0004,
                    "bend_damping": 0.008,
                    "bend_frictionloss": 0.0018,
                    "thickness_z": 0.0080,
                    "body_rgba": (0.16, 0.52, 0.84, 1.0),
                    "wing_rgba": (0.14, 0.48, 0.78, 1.0),
                    "hem_rgba": (0.09, 0.34, 0.68, 1.0),
                },
            ),
        ]
        env = Sim2RealWorkcellEnv(
            placements,
            sensor_noise=noise_cfg,
            physics_mismatch=mismatch_cfg,
            include_target_bowl=False,
            seed=opts.seed,
            timestep=dt,
        )
        env.reset(q_init=_OBSERVATION_Q, settle_steps=max(25, int(round(0.05 / dt))))
        return env

    raise ValueError(f"Unknown scene {opts.scene!r}; choose from {AVAILABLE_SCENES}")


class InteractiveMuJoCoViewer:
    """Thread-safe passive 3D MuJoCo viewer that stays interactive during VLM thinking and user input."""

    def __init__(
        self,
        env: Any,
        *,
        speed: float = 2.0,
        sync_stride: int | None = None,
        viz: MotionVizState | None = None,
    ) -> None:
        self.env = env
        self.speed = max(0.05, float(speed))
        if sync_stride is None:
            self.sync_stride = max(1, int(round(0.032 / max(float(env.dt), 1e-4))))
        else:
            self.sync_stride = max(1, int(sync_stride))
        self.viz = viz
        self._viewer: Any = None
        self._orig_step: Any = None
        self._orig_capture_rgbd: Any = None
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._keepalive_thread: threading.Thread | None = None
        self._steps = 0
        self._last_wall = time.perf_counter()

    def is_running(self) -> bool:
        return self._viewer is not None and bool(self._viewer.is_running())

    def start(self) -> None:
        try:
            self._viewer = mujoco.viewer.launch_passive(self.env.model, self.env.data)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Interactive 3D viewer requires macOS `mjpython` (`{exc}`). "
                "Launch via `.venv/bin/python -m vmfl_v2.interactive_session` or pass `--headless`."
            ) from exc

        self._viewer.cam.lookat[:] = [0.46, 0.0, 0.14]
        self._viewer.cam.azimuth = 135.0
        self._viewer.cam.elevation = -28.0
        self._viewer.cam.distance = 1.15

        self._orig_step = self.env.step
        self._orig_capture_rgbd = getattr(self.env, "capture_rgbd", None)
        self._steps = 0
        self._last_wall = time.perf_counter()
        target_dt = (self.sync_stride * float(self.env.dt)) / self.speed

        def _wrapped_step(tau_arm: np.ndarray, gripper_half_target: float):
            with self._lock:
                out = self._orig_step(tau_arm, gripper_half_target)
                self._steps += 1
                if self._steps % self.sync_stride == 0:
                    if not self.is_running():
                        raise KeyboardInterrupt("MuJoCo viewer window closed by user.")
                    if self.viz is not None:
                        render_motion_viz_into_scene(self._viewer.user_scn, self.viz)
                    self._viewer.sync()
                    now = time.perf_counter()
                    remain = target_dt - (now - self._last_wall)
                    if remain > 0.0005:
                        time.sleep(remain)
                    self._last_wall = time.perf_counter()
                return out

        self.env.step = _wrapped_step  # type: ignore[method-assign]
        if self._orig_capture_rgbd is not None:
            def _wrapped_capture(*args: Any, **kwargs: Any):
                with self._lock:
                    return self._orig_capture_rgbd(*args, **kwargs)
            self.env.capture_rgbd = _wrapped_capture  # type: ignore[method-assign]
        with self._lock:
            self._viewer.sync()

        self._stop_evt.clear()
        self._keepalive_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
        self._keepalive_thread.start()

    def _keepalive_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self._lock.acquire(blocking=False):
                try:
                    if self._viewer is not None and self._viewer.is_running():
                        if self.viz is not None:
                            render_motion_viz_into_scene(self._viewer.user_scn, self.viz)
                        self._viewer.sync()
                except Exception:
                    pass
                finally:
                    self._lock.release()
            time.sleep(0.10)

    def sync_now(self) -> None:
        with self._lock:
            if self._viewer is not None and self._viewer.is_running():
                if self.viz is not None:
                    render_motion_viz_into_scene(self._viewer.user_scn, self.viz)
                self._viewer.sync()

    def close(self) -> None:
        self._stop_evt.set()
        if self._keepalive_thread is not None:
            self._keepalive_thread.join(timeout=0.5)
            self._keepalive_thread = None
        with self._lock:
            if self._orig_step is not None:
                self.env.step = self._orig_step  # type: ignore[method-assign]
                self._orig_step = None
            if self._orig_capture_rgbd is not None:
                self.env.capture_rgbd = self._orig_capture_rgbd  # type: ignore[method-assign]
                self._orig_capture_rgbd = None
            if self._viewer is not None:
                try:
                    self._viewer.close()
                finally:
                    self._viewer = None


class InteractiveRobotSession:
    """Stateful multi-turn VLM <-> 1 kHz SE(3) physical reasoning session."""

    def __init__(
        self,
        backend: VLMReasonerBackend,
        scene_opts: SceneSpecOptions,
        *,
        headless: bool = False,
        speed: float = 2.0,
        img_width: int = 280,
        img_height: int = 210,
        max_turns: int = 24,
        record_path: str | None = None,
        video_stride: int = 80,
        enable_viz: bool = True,
    ) -> None:
        self.backend = backend
        self.scene_opts = scene_opts
        self.headless = bool(headless)
        self.speed = float(speed)
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.max_turns = int(max_turns)
        self.record_path = record_path
        self.video_stride = int(video_stride)
        self.viz = MotionVizState(enabled=bool(enable_viz and (not headless or bool(record_path))))

        self.env: Any = None
        self.boundary: RealRobotSensorBoundary | None = None
        self.agent: ClosedLoopPhysicalReasoner | None = None
        self.viewer: InteractiveMuJoCoViewer | None = None
        self.recorder: DualViewMP4Recorder | None = None
        self.session_tasks: list[dict[str, Any]] = []

        self._init_scene()

    def _init_scene(self) -> None:
        self.close_io()
        self.env = build_interactive_env(self.scene_opts)
        denoise = self.scene_opts.regime != "S0_Nominal"
        self.boundary = RealRobotSensorBoundary(self.env, denoise_depth=denoise)
        self.agent = ClosedLoopPhysicalReasoner(
            self.boundary,
            self.backend,
            img_width=self.img_width,
            img_height=self.img_height,
            viz=self.viz,
        )
        self.viz.clear_turn()
        self.session_tasks.clear()

        if self.record_path:
            self.recorder = DualViewMP4Recorder(
                self.env,
                self.record_path,
                task_prompt=f"Interactive {self.scene_opts.scene}",
                backend_name=self.backend.name,
                step_stride=self.video_stride,
                viz=self.viz,
            )
            self.recorder.start()

        if not self.headless:
            self.viewer = InteractiveMuJoCoViewer(self.env, speed=self.speed, viz=self.viz)
            self.viewer.start()

    def close_io(self) -> None:
        if self.recorder is not None:
            try:
                self.recorder.close()
            finally:
                self.recorder = None
        if self.viewer is not None:
            try:
                self.viewer.close()
            finally:
                self.viewer = None

    def close(self) -> None:
        self.close_io()

    def reset_scene(self, *, randomize: bool = False, jammed: bool | None = None, scene: str | None = None) -> None:
        if scene is not None:
            self.scene_opts.scene = scene
        if randomize:
            self.scene_opts.randomize_scene = True
            self.scene_opts.seed += 1
        if jammed is not None:
            self.scene_opts.jammed_drawer = jammed
        self._init_scene()

    def execute_user_task(self, task_prompt: str, *, max_turns: int | None = None) -> EpisodeTrace:
        assert self.agent is not None
        turns_cap = int(self.max_turns if max_turns is None else max_turns)
        if self.recorder is not None:
            self.recorder.set_task_prompt(task_prompt, hold_frames=12)

        def _on_decision(turn: int, dec: VLMPlanDecision) -> None:
            tid_str = f" id=[{dec.target_id}]" if dec.target_id is not None else ""
            box_str = f" box={[round(v, 0) for v in dec.box_yxyx]}" if dec.box_yxyx is not None else ""
            aff_str = f" aff={dec.affordance_type}" if dec.affordance_type else ""
            dir_str = f" dir={dec.direction}" if dec.direction else ""
            prm_str = f" params={dec.params}" if dec.params else ""
            print(f"[T{turn}] PLAN      | {dec.primitive}{tid_str}{aff_str}{dir_str}{box_str}{prm_str} ({self.backend.name})", flush=True)
            if dec.reasoning:
                print(f"     REASONING | {dec.reasoning}", flush=True)

        def _on_status(turn: int, prim: str, st: str, detail: str) -> None:
            if self.recorder is not None and st != "WAITING":
                self.recorder.update_status(turn, prim, st, detail)
            if st == "WAITING":
                print(f"[T{turn}] THINKING  | {detail}", flush=True)
            elif st != "RUNNING":
                print(f"[T{turn}] RESULT    | {prim} -> {st}: {detail}", flush=True)

        def _should_stop() -> bool:
            return self.viewer is not None and not self.viewer.is_running()

        trace = self.agent.run_task(
            task_prompt,
            max_turns=turns_cap,
            prior_tasks=self.session_tasks,
            on_decision=_on_decision,
            on_turn_status=_on_status,
            should_stop=_should_stop,
        )
        if self.viewer is not None:
            self.viewer.sync_now()

        last_reason = trace.turns[-1].decision.reasoning[:140] if trace.turns else ""
        self.session_tasks.append(
            {
                "task": task_prompt,
                "status": trace.status,
                "turns": len(trace.turns),
                "interrupts": list(trace.interrupts_encountered),
                "outcome": last_reason,
            }
        )
        return trace

    def run_repl(self) -> int:
        self._print_banner()
        try:
            while True:
                if self.viewer is not None and not self.viewer.is_running():
                    print("MuJoCo viewer window closed.")
                    break
                try:
                    raw = input("\nTask> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting interactive session.")
                    break
                if not raw:
                    continue
                if raw.startswith("/"):
                    if not self._handle_command(raw):
                        break
                    continue

                t0 = time.perf_counter()
                try:
                    trace = self.execute_user_task(raw)
                except KeyboardInterrupt:
                    print("\nTask interrupted cleanly.")
                    if self.viewer is not None and not self.viewer.is_running():
                        break
                    continue
                except Exception as exc:
                    print(f"[ERROR] {exc}", flush=True)
                    continue
                dt_s = time.perf_counter() - t0
                print(
                    f"--- Completed: status={trace.status} | turns={len(trace.turns)} | "
                    f"interrupts={trace.interrupts_encountered} | wall={dt_s:.1f}s ---",
                    flush=True,
                )
        finally:
            self.close()
        return 0

    def _print_banner(self) -> None:
        print("\n======================================================================")
        print(f" Live Zero-Hardcode Closed-Loop Robot Console ({self.backend.name})")
        print(f" Active Scene: {self.scene_opts.scene} | Max Turns/Task: {self.max_turns}")
        print("======================================================================")
        print("Type ANY complex multi-step natural-language instruction and press Enter.")
        print("Follow-up commands continue on the live tabletop state (no reset unless you ask).")
        print("Commands: /scene kitchen|clutter|zoo|cloth | /viz | /reset | /randomize | /jam | /clear | /history | /quit")
        if self.viz.enabled:
            print("3D Trajectories ON: cyan=PDE path | gold=RRT escape | violet=fold arc | mint=executed trail (use `/viz full` for OBBs/forces)")
        if self.scene_opts.scene == "kitchen":
            print("Kitchen tabletop: angled drawer, liquid-filled blue pitcher, bowl, red cube, green gem, purple can, coaster.")
        elif self.scene_opts.scene == "clutter":
            print("Clutter tabletop: 10 packed objects (green box, tall glass, 2 mugs, 2 stacked bowls, 4 boxes).")
        elif self.scene_opts.scene == "zoo":
            print("Zoo tabletop: tall glass, handled mug, stacked bowls, cargo box, drawer, soft cloth, receiving bowl.")
        elif self.scene_opts.scene == "cloth":
            print("Cloth folding tabletop: foldable soft blue towel (20x11 cm) with cream end hems — try 'Fold the cloth in half'!")

    def _handle_command(self, cmd_line: str) -> bool:
        parts = cmd_line.split()
        cmd = parts[0].lower()
        if cmd in ("/quit", "/exit", "/q"):
            return False
        if cmd == "/help":
            self._print_banner()
            return True
        if cmd == "/history":
            if not self.session_tasks:
                print("(No completed tasks in this session yet.)")
            for idx, item in enumerate(self.session_tasks, 1):
                print(f"  {idx}. [{item['status']} in {item['turns']}t] {item['task']}")
            return True
        if cmd == "/viz":
            if len(parts) >= 2 and parts[1].lower() == "full":
                self.viz.enabled = True
                self.viz.show_obstacles = not self.viz.show_obstacles
                self.viz.show_debug_extras = self.viz.show_obstacles
                mode = "FULL (trajectories + OBBs + forces)" if self.viz.show_obstacles else "TRAJECTORIES ONLY"
                print(f"3D visualization mode: {mode}.")
            else:
                self.viz.enabled = not self.viz.enabled
                print(f"3D trajectory visualization {'ENABLED' if self.viz.enabled else 'DISABLED'}.")
            if self.viewer is not None:
                self.viewer.sync_now()
            return True
        if cmd == "/clear":
            assert self.agent is not None
            self.agent.primitives.release_and_clear_view()
            if self.viewer is not None:
                self.viewer.sync_now()
            print("Gripper opened and arm retracted to camera-clear observation pose.")
            return True
        if cmd == "/reset":
            self.reset_scene()
            print(f"Reset scene '{self.scene_opts.scene}' cleanly.")
            return True
        if cmd == "/randomize":
            self.reset_scene(randomize=True)
            print(f"Randomized scene '{self.scene_opts.scene}' (seed={self.scene_opts.seed}).")
            return True
        if cmd == "/jam":
            if self.scene_opts.scene != "kitchen":
                print("Switching to 'kitchen' scene with stacked block jamming drawer closure...")
            self.reset_scene(scene="kitchen", jammed=True)
            print("Jammed-drawer scene ready. Give any task (e.g. close the drawer cleanly).")
            return True
        if cmd == "/max-turns" and len(parts) >= 2:
            try:
                self.max_turns = max(1, int(parts[1]))
                print(f"Max turns per task set to {self.max_turns}.")
            except ValueError:
                print("Usage: /max-turns <integer>")
            return True
        if cmd == "/scene" and len(parts) >= 2:
            target = parts[1].lower()
            if target not in AVAILABLE_SCENES:
                print(f"Unknown scene {target!r}. Choose from: {', '.join(AVAILABLE_SCENES)}")
                return True
            self.reset_scene(scene=target, jammed=False)
            self._print_banner()
            return True
        print(f"Unknown command {cmd_line!r}. Type /help for options.")
        return True


def _maybe_reexec_mjpython_macos(argv: list[str]) -> None:
    """Re-exec under macOS ``mjpython`` when launching the interactive 3D GUI."""
    if "--headless" in argv:
        return
    if sys.platform != "darwin" or "MJPYTHON_BIN" in os.environ or os.environ.get("_VMFL_INTERACTIVE_MJPYTHON") == "1":
        return
    mjpython = Path(sys.executable).parent / "mjpython"
    if not mjpython.exists():
        mjpython = Path(sys.executable).resolve().parent / "mjpython"
    if not mjpython.exists():
        return
    env = os.environ.copy()
    py_lib = str(Path(sys.base_prefix) / "lib")
    prev_dyld = env.get("DYLD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = f"{py_lib}:{prev_dyld}" if prev_dyld else py_lib
    env["_VMFL_INTERACTIVE_MJPYTHON"] = "1"
    os.execvpe(str(mjpython), [str(mjpython), "-m", "vmfl_v2.interactive_session", *argv], env)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _maybe_reexec_mjpython_macos(raw_argv)

    parser = argparse.ArgumentParser(
        description="Live zero-hardcode interactive 3D MuJoCo console with real VLM physical reasoning."
    )
    parser.add_argument("--scene", default="kitchen", choices=list(AVAILABLE_SCENES))
    parser.add_argument("--backend", default="auto", choices=("auto", "vertex", "gemini", "anthropic", "openai", "bedrock", "qwen"))
    parser.add_argument("--model", default=None, help="Optional VLM model override (e.g. global.anthropic.claude-sonnet-4-6, claude-opus-4-6, gemini-4-argon)")
    parser.add_argument("--base-url", default=None, help="Optional API base URL override for OpenAI-compatible or Anthropic endpoints")
    parser.add_argument("--aws-region", default=None, help="Optional AWS region for Amazon Bedrock (e.g. ap-south-1, us-east-1)")
    parser.add_argument("--thinking-level", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"))
    parser.add_argument("--drawer-yaw-deg", type=float, default=None, help="Unknown drawer rotation angle (deg)")
    parser.add_argument("--jammed-drawer", action="store_true", help="Start kitchen scene with jammed drawer")
    parser.add_argument("--randomize-scene", action="store_true", help="Randomize unknown object poses & yaw")
    parser.add_argument("--regime", default="S0_Nominal", help="Sim2Real stress regime for clutter/zoo scenes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=2.0, help="Live 3D playback speed (e.g. 1.0 or 2.0)")
    parser.add_argument("--timestep", type=float, default=0.002, help="Physics timestep in seconds (0.002 = 500 Hz interactive, 0.001 = 1 kHz)")
    parser.add_argument("--max-turns", type=int, default=24, help="Max closed-loop turns per user task")
    parser.add_argument("--task", default=None, help="Optional initial natural-language task to run immediately")
    parser.add_argument("--stay-open", action="store_true", help="Drop into interactive Task> REPL after --task finishes")
    parser.add_argument("--headless", action="store_true", help="Run without interactive 3D GUI window")
    parser.add_argument("--no-viz", action="store_true", help="Disable live 3D motion-planning, OBB, and MIHC force overlays")
    parser.add_argument("--record", default=None, help="Optional dual-view H.264 MP4 output path")
    args = parser.parse_args(raw_argv)

    backend_kwargs: dict[str, Any] = {}
    if args.backend in ("auto", "vertex"):
        backend_kwargs["thinking_level"] = args.thinking_level
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url
    if args.aws_region:
        backend_kwargs["region"] = args.aws_region
    backend = create_vlm_backend(args.backend, model=args.model, **backend_kwargs)

    opts = SceneSpecOptions(
        scene=args.scene,
        drawer_yaw_deg=args.drawer_yaw_deg,
        jammed_drawer=bool(args.jammed_drawer),
        randomize_scene=bool(args.randomize_scene),
        seed=int(args.seed),
        regime=str(args.regime),
        timestep=float(args.timestep),
    )
    session = InteractiveRobotSession(
        backend,
        opts,
        headless=bool(args.headless),
        speed=float(args.speed),
        max_turns=int(args.max_turns),
        record_path=args.record,
        enable_viz=(not bool(args.no_viz)),
    )

    if args.task:
        try:
            trace = session.execute_user_task(args.task)
            print(
                f"--- Completed: status={trace.status} | turns={len(trace.turns)} | "
                f"interrupts={trace.interrupts_encountered} ---",
                flush=True,
            )
        except BaseException:
            session.close()
            raise
        if args.stay_open:
            return session.run_repl()
        session.close()
        return 0 if trace.status == "DONE" else 1

    return session.run_repl()


if __name__ == "__main__":
    raise SystemExit(main())
