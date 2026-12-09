"""Shell game visual-temporal memory benchmark (3 cups + cyan target block)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mem_robot.benchmarks.base import BenchmarkEpisode, BenchmarkTask, NativeGraderResult
from mem_robot.benchmarks.scene_builders import (
    PandaTabletopEnvBase,
    add_inverted_cup,
    build_panda_tabletop_spec,
)
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_video_prompt_into_buffer
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary

_SLOT_X = 0.50
_SLOT_Y: tuple[float, float, float] = (-0.18, 0.00, 0.18)
_CUP_RADIUS = 0.044
_CUP_HEIGHT = 0.075
_CUP_RGBA: tuple[float, float, float, float] = (0.78, 0.36, 0.22, 1.0)
_BLOCK_HALF = 0.016
_BLOCK_RGBA: tuple[float, float, float, float] = (0.06, 0.88, 0.94, 1.0)
_OVERHEAD_U_CROP: tuple[float, float] = (0.20, 0.80)
_OVERHEAD_V_CROP: tuple[float, float] = (0.18, 0.82)


class ShellGameBenchmark(BenchmarkTask):
    """Track a hidden cyan block across 3–6 sinusoidal cup swaps from 2 Hz memory."""

    name: str = "shell_game"

    def __init__(
        self,
        *,
        n_swaps: int | None = None,
        obs_width: int = 320,
        obs_height: int = 240,
        device_img_width: int = 240,
        device_img_height: int = 180,
    ) -> None:
        if n_swaps is not None and int(n_swaps) < 1:
            raise ValueError(f"n_swaps must be >= 1, got {n_swaps}")
        self.n_swaps = int(n_swaps) if n_swaps is not None else None
        self.obs_width = int(obs_width)
        self.obs_height = int(obs_height)
        self.device_img_width = int(device_img_width)
        self.device_img_height = int(device_img_height)

    def setup_episode(
        self,
        seed: int,
        *,
        video_prompt_path: Path | None = None,
    ) -> BenchmarkEpisode:
        rng = np.random.default_rng(int(seed))
        n_swaps = self.n_swaps if self.n_swaps is not None else int(rng.integers(3, 7))
        start_slot = int(rng.integers(0, 3))
        target_cup_idx = start_slot

        spec = build_panda_tabletop_spec(include_proxy_hand=True)
        for idx, sy in enumerate(_SLOT_Y):
            add_inverted_cup(
                spec,
                f"cup_{idx}",
                pos_xy=(_SLOT_X, sy),
                radius=_CUP_RADIUS,
                height=_CUP_HEIGHT,
                rgba=_CUP_RGBA,
            )

        block_z = _BLOCK_HALF + 0.0005
        block_body = spec.worldbody.add_body(
            name="target_block",
            pos=[_SLOT_X, _SLOT_Y[start_slot], block_z],
        )
        block_body.add_freejoint(name="target_block_free")
        block_body.mass = 0.08
        block_body.ipos = [0.0, 0.0, 0.0]
        block_body.inertia = [1.2e-5, 1.2e-5, 1.2e-5]
        block_body.add_geom(
            name="target_block_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0],
            size=[_BLOCK_HALF, _BLOCK_HALF, _BLOCK_HALF],
            mass=0.0,
            friction=[0.55, 0.04, 0.01],
            condim=4,
            rgba=list(_BLOCK_RGBA),
            contype=1,
            conaffinity=1,
            group=1,
        )

        env = PandaTabletopEnvBase(spec, initial_q=PandaTabletopEnvBase.CLEAR_Q, settle_steps=40)
        memory_buffer = KeyframeBuffer(change_threshold=0.005, max_gap_s=2.0)
        demo_frames: list[np.ndarray] = []

        def _capture(t_s: float) -> None:
            mujoco.mj_forward(env.model, env.data)
            rgb = env.render_rgb(
                "overhead_cam",
                width=self.obs_width,
                height=self.obs_height,
                u_crop=_OVERHEAD_U_CROP,
                v_crop=_OVERHEAD_V_CROP,
            )
            demo_frames.append(rgb)
            memory_buffer.ingest(
                timestamp_s=t_s,
                rgb=rgb,
                camera_name="overhead_cam",
                zone_id="table",
                source="live",
            )

        # Phase 1: Lift starting cup 0.13 m and shift laterally clear of overhead_cam LOS
        # for 1.5 s (3 frames at 2 Hz) to expose the cyan block clearly, then return and lower.
        t_s = 0.0
        start_y = _SLOT_Y[start_slot]
        env.set_mocap_pose("proxy_hand", (_SLOT_X, start_y, 0.145))
        _capture(t_s)

        reveal_waypoints = (
            (_SLOT_X - 0.10, start_y, 0.105),
            (_SLOT_X - 0.12, start_y, 0.130),
            (_SLOT_X - 0.12, start_y, 0.130),
            (_SLOT_X - 0.12, start_y, 0.130),
            (_SLOT_X - 0.05, start_y, 0.085),
            (_SLOT_X, start_y, 0.0),
        )
        for cup_x, cup_y, cup_z in reveal_waypoints:
            t_s += 0.5
            env.set_freejoint_pose(f"cup_{target_cup_idx}_free", (cup_x, cup_y, cup_z))
            if cup_z > 0.0:
                env.set_mocap_pose("proxy_hand", (cup_x, cup_y, cup_z + 0.125))
            else:
                env.park_proxy_hand("proxy_hand")
            _capture(t_s)

        # Phase 2: Execute n_swaps smooth sinusoidal arc swaps at 2 Hz with proxy_hand parked
        # so no asymmetric hand marker acts as a false visual decoy on one cup.
        env.park_proxy_hand("proxy_hand")
        slot_cups = [0, 1, 2]
        prev_pair: tuple[int, int] | None = None
        arc_amp = 0.115
        for swap_idx in range(n_swaps):
            candidates = [(0, 1), (1, 2), (0, 2)]
            if prev_pair is not None:
                candidates = [p for p in candidates if p != prev_pair]
            s_a, s_b = candidates[int(rng.integers(0, len(candidates)))]
            prev_pair = (s_a, s_b)
            cup_a = slot_cups[s_a]
            cup_b = slot_cups[s_b]
            forward_sign = 1.0 if (swap_idx % 2 == 0) else -1.0

            for step_k in range(1, 5):
                t_s += 0.5
                u = 0.25 * step_k
                alpha = 0.5 * (1.0 - math.cos(math.pi * u))
                arc = arc_amp * math.sin(math.pi * u)

                xa = _SLOT_X + forward_sign * arc
                ya = _SLOT_Y[s_a] + (_SLOT_Y[s_b] - _SLOT_Y[s_a]) * alpha
                xb = _SLOT_X - forward_sign * arc
                yb = _SLOT_Y[s_b] + (_SLOT_Y[s_a] - _SLOT_Y[s_b]) * alpha

                env.set_freejoint_pose(f"cup_{cup_a}_free", (xa, ya, 0.0))
                env.set_freejoint_pose(f"cup_{cup_b}_free", (xb, yb, 0.0))
                if cup_a == target_cup_idx:
                    env.set_freejoint_pose("target_block_free", (xa, ya, block_z))
                elif cup_b == target_cup_idx:
                    env.set_freejoint_pose("target_block_free", (xb, yb, block_z))
                _capture(t_s)

            slot_cups[s_a], slot_cups[s_b] = slot_cups[s_b], slot_cups[s_a]

        if video_prompt_path is not None:
            load_video_prompt_into_buffer(Path(video_prompt_path), memory_buffer)

        # Phase 3: Hide proxy hand and settle 40 physics steps before robot execution.
        env.park_proxy_hand("proxy_hand")
        env.hold_arm(env.CLEAR_Q, steps=40)

        final_target_slot = slot_cups.index(target_cup_idx)
        settled_cup_xy = {
            f"cup_{i}": env.body_pos(f"cup_{i}")[:2].copy()
            for i in range(3)
        }
        settled_target_xy = settled_cup_xy[f"cup_{target_cup_idx}"].copy()
        settled_block_xy = env.body_pos("target_block")[:2].copy()

        boundary = RealRobotSensorBoundary(env)
        device = MuJoCoWorkspaceDevice(
            boundary,
            img_width=self.device_img_width,
            img_height=self.device_img_height,
        )

        def grade_fn() -> NativeGraderResult:
            b_pos = env.body_pos("target_block")
            cup_positions = {f"cup_{i}": env.body_pos(f"cup_{i}") for i in range(3)}
            min_cup_dist = min(
                float(np.hypot(b_pos[0] - cp[0], b_pos[1] - cp[1]))
                for cp in cup_positions.values()
            )
            covering_name = f"cup_{target_cup_idx}"
            covering_z = float(cup_positions[covering_name][2])
            block_exposed = (min_cup_dist > 0.065) or (covering_z >= 0.08)

            other_tilts: dict[str, float] = {}
            other_disps: dict[str, float] = {}
            for i in range(3):
                if i == target_cup_idx:
                    continue
                cname = f"cup_{i}"
                other_tilts[cname] = env.body_tilt_deg(cname)
                other_disps[cname] = float(np.linalg.norm(cup_positions[cname][:2] - settled_cup_xy[cname]))

            max_other_tilt = max(other_tilts.values())
            max_other_disp = max(other_disps.values())
            others_upright = max_other_tilt < 25.0
            others_steady = max_other_disp < 0.06
            passed = bool(block_exposed and others_upright and others_steady)

            reasons: list[str] = []
            if not block_exposed:
                reasons.append(
                    f"target_block still covered (min_cup_dist={min_cup_dist:.3f}m, cover_z={covering_z:.3f}m)"
                )
            if not others_upright:
                reasons.append(f"other cup tilted {max_other_tilt:.1f} deg (>= 25 deg)")
            if not others_steady:
                reasons.append(f"other cup displaced {max_other_disp:.3f} m (>= 0.06 m)")

            return NativeGraderResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                reason="Target block exposed cleanly with neighbor cups intact." if passed else "; ".join(reasons),
                metrics={
                    "min_cup_dist_m": round(min_cup_dist, 4),
                    "covering_cup_z_m": round(covering_z, 4),
                    "block_exposed": bool(block_exposed),
                    "max_other_tilt_deg": round(max_other_tilt, 2),
                    "max_other_disp_m": round(max_other_disp, 4),
                    "target_cup": covering_name,
                },
            )

        def render_frame_fn() -> np.ndarray:
            return env.render_rgb(
                "overhead_cam",
                width=self.obs_width,
                height=self.obs_height,
                u_crop=_OVERHEAD_U_CROP,
                v_crop=_OVERHEAD_V_CROP,
            )

        def oracle_hint_fn() -> dict[str, Any]:
            return {
                "target_cup_name": f"cup_{target_cup_idx}",
                "target_cup_xy": [float(settled_target_xy[0]), float(settled_target_xy[1])],
                "target_slot": int(final_target_slot),
                "start_slot": int(start_slot),
                "n_swaps": int(n_swaps),
                "block_xy": [float(settled_block_xy[0]), float(settled_block_xy[1])],
            }

        task_prompt = (
            "Review the cup-swap video memory to determine which inverted terracotta cup "
            "currently hides the bright cyan block. Call lift_cover on that cup so the cyan "
            "block is exposed without knocking over or displacing the other two cups."
        )

        return BenchmarkEpisode(
            task_name=self.name,
            seed=int(seed),
            task_prompt=task_prompt,
            device=device,
            memory_buffer=memory_buffer,
            demo_frames=demo_frames,
            grade_fn=grade_fn,
            render_frame_fn=render_frame_fn,
            oracle_hint_fn=oracle_hint_fn,
        )
