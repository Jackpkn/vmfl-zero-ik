"""Live Interactive 3D MuJoCo Viewer Runner for Sim-to-Real Zoo & Closed-Loop Control.

Allows inspecting either:
  1. ``--zoo`` showcase mode: all 6 MjSpec objects together on the Panda tabletop to orbit/drag.
  2. Full closed-loop rollout mode (default): watches the Panda arm actually execute each
     scenario live inside the interactive MuJoCo 3D GUI window at configurable playback speed.

Usage on macOS (must launch via ``mjpython`` for interactive Cocoa/OpenGL windows):
    .venv/bin/mjpython -m sim2real.view_live --scenario mug_with_handle
    .venv/bin/mjpython -m sim2real.view_live --scenario all --speed 1.0
    .venv/bin/mjpython -m sim2real.view_live --zoo
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time
from typing import Iterator, Sequence

import mujoco
import mujoco.viewer
import numpy as np

from sim2real.object_zoo import OBJECT_CATEGORIES, Sim2RealWorkcellEnv, ZooPlacement, build_scenario_spec
from sim2real.run_benchmark import ALL_SCENARIOS, REGIME_PRESETS, run_episode


class PassiveViewerSession:
    """Streams live simulation steps into ``mujoco.viewer.launch_passive`` at real-time speed."""

    def __init__(
        self,
        env: Sim2RealWorkcellEnv,
        *,
        speed: float = 1.0,
        sync_stride: int = 16,
        hold_end_s: float = 1.5,
        title: str = "",
    ) -> None:
        self.env = env
        self.speed = max(0.05, float(speed))
        self.sync_stride = max(1, int(sync_stride))
        self.hold_end_s = max(0.0, float(hold_end_s))
        self.title = title
        self._viewer = None
        self._orig_step = None
        self._steps = 0
        self._last_wall = time.perf_counter()

    def update_status(self, turn: int, primitive: str, status: str, detail: str = "") -> None:
        print(f"[T{turn}] {primitive:<28} | {status:<8} | {detail}")

    def __enter__(self) -> PassiveViewerSession:
        try:
            self._viewer = mujoco.viewer.launch_passive(self.env.model, self.env.data)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Interactive MuJoCo GUI requires `.venv/bin/mjpython -m sim2real.view_live ...` on macOS ({exc})."
            ) from exc

        # Frame workcell cleanly in 3/4 view
        self._viewer.cam.lookat[:] = [0.46, 0.0, 0.14]
        self._viewer.cam.azimuth = 135.0
        self._viewer.cam.elevation = -28.0
        self._viewer.cam.distance = 1.15
        self._orig_step = self.env.step
        self._steps = 0
        self._last_wall = time.perf_counter()
        target_dt = (self.sync_stride * float(self.env.dt)) / self.speed

        def _wrapped_step(tau_arm: np.ndarray, gripper_half_target: float):
            out = self._orig_step(tau_arm, gripper_half_target)
            self._steps += 1
            if self._steps % self.sync_stride == 0:
                if not self._viewer.is_running():
                    raise KeyboardInterrupt("MuJoCo viewer window closed by user.")
                self._viewer.sync()
                now = time.perf_counter()
                remain = target_dt - (now - self._last_wall)
                if remain > 0.0005:
                    time.sleep(remain)
                self._last_wall = time.perf_counter()
            return out

        self.env.step = _wrapped_step  # type: ignore[method-assign]
        self._viewer.sync()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig_step is not None:
            self.env.step = self._orig_step  # type: ignore[method-assign]
            self._orig_step = None
        if self._viewer is not None:
            try:
                if exc_type is None and self.hold_end_s > 0.0 and self._viewer.is_running():
                    t_end = time.perf_counter() + self.hold_end_s
                    while self._viewer.is_running() and time.perf_counter() < t_end:
                        self._viewer.sync()
                        time.sleep(0.02)
            finally:
                self._viewer.close()
                self._viewer = None


def launch_zoo_showcase() -> None:
    """Open all 6 programmatic zoo objects simultaneously in interactive 3D MuJoCo viewer."""
    spec = build_scenario_spec(
        [
            ZooPlacement("tall_glass", "glass_", (0.44, -0.24, 0.0)),
            ZooPlacement("mug_with_handle", "mug_", (0.58, -0.18, 0.0), yaw_deg=25.0),
            ZooPlacement("stackable_bowls", "bowls_", (0.44, -0.02, 0.0)),
            ZooPlacement("heavy_vs_hollow_box", "box_", (0.60, 0.14, 0.0), params={"mass_kg": 1.80}),
            ZooPlacement("blocked_drawer", "drawer_", (0.35, 0.26, 0.0)),
            ZooPlacement("soft_cloth", "cloth_", (0.52, -0.04, 0.0)),
        ]
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


def run_live_scenarios(
    scenarios: Sequence[str],
    *,
    regime: str = "S0_Nominal",
    speed: float = 1.0,
    seed: int = 42,
    vlm_mode: str = "mock",
    vlm_model: str | None = None,
    hold_end_s: float = 1.5,
) -> None:
    """Run closed-loop episodes one by one inside the interactive MuJoCo 3D viewer."""
    for sc in scenarios:
        print(f"\n=== Live MuJoCo Viewer: {sc} ({regime}) ===")

        @contextmanager
        def _factory(env: Sim2RealWorkcellEnv, prompt: str, backend_name: str) -> Iterator[PassiveViewerSession]:
            sess = PassiveViewerSession(
                env,
                speed=speed,
                hold_end_s=hold_end_s,
                title=f"{sc} [{regime}] ({backend_name})",
            )
            with sess as active:
                yield active

        try:
            card = run_episode(
                sc,
                regime,
                seed=seed,
                vlm_mode=vlm_mode,
                vlm_model=vlm_model,
                env_context_factory=_factory,
            )
            print(f"Result: pass={card.passed} | wall={card.wall_time_s}s | fmax={card.peak_force_n}N | {card.reason}")
        except KeyboardInterrupt:
            print("Viewer closed by user.")
            break


def _maybe_reexec_mjpython_macos() -> None:
    """Ensure macOS runs inside MuJoCo's Cocoa trampoline with uv's libpython path resolved."""
    if sys.platform != "darwin" or "MJPYTHON_BIN" in os.environ or os.environ.get("_SIM2REAL_MJPYTHON") == "1":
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
    env["_SIM2REAL_MJPYTHON"] = "1"
    os.execvpe(str(mjpython), [str(mjpython), "-m", "sim2real.view_live", *sys.argv[1:]], env)


def main() -> None:
    _maybe_reexec_mjpython_macos()
    parser = argparse.ArgumentParser(description="Live Interactive 3D MuJoCo Viewer for sim2real")
    parser.add_argument(
        "--scenario",
        nargs="+",
        default=["mug_with_handle"],
        help=f"Scenario(s) from {ALL_SCENARIOS} or 'all'",
    )
    parser.add_argument("--regime", default=None, choices=list(REGIME_PRESETS))
    parser.add_argument("--speed", type=float, default=1.0, help="Realtime playback factor (e.g. 0.5 slow-mo, 1.0 realtime)")
    parser.add_argument("--hold-s", type=float, default=2.0, help="Seconds to pause on final state after completion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vlm", default="mock", choices=["mock", "gemini", "vertex", "qwen", "auto"])
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--zoo", action="store_true", help="Inspect all 6 zoo objects simultaneously without control")
    args = parser.parse_args()

    if args.zoo:
        launch_zoo_showcase()
        return

    chosen = list(ALL_SCENARIOS) if "all" in args.scenario else args.scenario
    for s in chosen:
        if s not in ALL_SCENARIOS:
            parser.error(f"Unknown scenario {s!r}; choose from {ALL_SCENARIOS} or 'all'")
    regime = args.regime or ("S5_FullGauntlet" if chosen == ["gauntlet"] else "S0_Nominal")
    try:
        run_live_scenarios(
            chosen,
            regime=regime,
            speed=args.speed,
            seed=args.seed,
            vlm_mode=args.vlm,
            vlm_model=args.vlm_model,
            hold_end_s=args.hold_s,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
