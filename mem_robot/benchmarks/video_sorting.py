"""Human video-prompted sorting benchmark with OOD generalization grading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from mem_robot.benchmarks.base import BenchmarkEpisode, BenchmarkTask, NativeGraderResult
from mem_robot.benchmarks.scene_builders import (
    PandaTabletopEnvBase,
    add_sorting_bin,
    build_panda_tabletop_spec,
)
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_frames_into_buffer, load_video_prompt_into_buffer
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary, project_world_points_to_image

SortingRule = Literal["color_family", "shape_tall_vs_flat"]
_VALID_RULES: tuple[SortingRule, ...] = ("color_family", "shape_tall_vs_flat")

_BIN_POS_XY: dict[str, tuple[float, float]] = {
    "left_bin": (0.58, 0.18),
    "right_bin": (0.58, -0.18),
}
_BIN_SIZE_XY: tuple[float, float] = (0.18, 0.22)
_BIN_WALL_H: float = 0.042
_BIN_FLOOR_Z: float = 0.005
_BIN_RGBA: dict[str, tuple[float, float, float, float]] = {
    "left_bin": (0.20, 0.56, 0.32, 1.0),
    "right_bin": (0.24, 0.27, 0.32, 1.0),
}

_DEMO_SLOTS: tuple[tuple[float, float], ...] = (
    (0.35, -0.16),
    (0.35, 0.00),
    (0.35, 0.16),
)
_TEST_SLOTS: tuple[tuple[float, float], ...] = (
    (0.35, -0.19),
    (0.35, 0.00),
    (0.35, 0.19),
    (0.43, -0.10),
    (0.43, 0.10),
)
_OVERHEAD_U_CROP: tuple[float, float] = (0.20, 0.80)
_OVERHEAD_V_CROP: tuple[float, float] = (0.18, 0.82)
_OFFSCREEN_PARK: tuple[float, float, float] = (0.0, 0.0, -2.0)


@dataclass(frozen=True)
class _SortItemSpec:
    name: str
    category: str
    color_tag: str
    is_ood: bool
    geom_type: int
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    z_center_table: float


def _cyl(
    name: str,
    category: str,
    color_tag: str,
    *,
    is_ood: bool,
    radius: float,
    half_h: float,
    rgba: tuple[float, float, float, float],
) -> _SortItemSpec:
    return _SortItemSpec(
        name=name,
        category=category,
        color_tag=color_tag,
        is_ood=is_ood,
        geom_type=int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        size=(float(radius), float(half_h), 0.0),
        rgba=rgba,
        z_center_table=float(half_h) + 0.0005,
    )


def _box(
    name: str,
    category: str,
    color_tag: str,
    *,
    is_ood: bool,
    half_xyz: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
) -> _SortItemSpec:
    return _SortItemSpec(
        name=name,
        category=category,
        color_tag=color_tag,
        is_ood=is_ood,
        geom_type=int(mujoco.mjtGeom.mjGEOM_BOX),
        size=(float(half_xyz[0]), float(half_xyz[1]), float(half_xyz[2])),
        rgba=rgba,
        z_center_table=float(half_xyz[2]) + 0.0005,
    )


_RGBA_RED = (0.90, 0.14, 0.12, 1.0)
_RGBA_ORANGE = (0.96, 0.42, 0.06, 1.0)
_RGBA_YELLOW = (0.95, 0.84, 0.06, 1.0)
_RGBA_BLUE = (0.12, 0.36, 0.92, 1.0)
_RGBA_TEAL = (0.08, 0.72, 0.88, 1.0)
_RGBA_PURPLE = (0.58, 0.20, 0.88, 1.0)


def _select_rule_items(rule: SortingRule, rng: np.random.Generator) -> tuple[list[_SortItemSpec], list[_SortItemSpec]]:
    """Return ``(seen_specs[3], ood_specs[2])`` that uniquely identify ``rule``."""
    flip_third = bool(int(rng.integers(0, 2)))
    if rule == "color_family":
        # Two same-shape flat blocks of opposite color families go to opposite bins,
        # falsifying shape rules; the 3rd seen tall cylinder confirms color invariance.
        seen_base = [
            _box("red_flat_block", "warm", "red", is_ood=False, half_xyz=(0.022, 0.032, 0.013), rgba=_RGBA_RED),
            _box("blue_flat_block", "cool", "blue", is_ood=False, half_xyz=(0.022, 0.032, 0.013), rgba=_RGBA_BLUE),
        ]
        if flip_third:
            third = _cyl("teal_tall_cylinder", "cool", "teal", is_ood=False, radius=0.017, half_h=0.031, rgba=_RGBA_TEAL)
            ood_cool = _box("purple_cube", "cool", "purple", is_ood=True, half_xyz=(0.018, 0.018, 0.0155), rgba=_RGBA_PURPLE)
            ood_warm = _box("yellow_cube", "warm", "yellow", is_ood=True, half_xyz=(0.018, 0.018, 0.0155), rgba=_RGBA_YELLOW)
        else:
            third = _cyl("orange_tall_cylinder", "warm", "orange", is_ood=False, radius=0.017, half_h=0.031, rgba=_RGBA_ORANGE)
            ood_warm = _box("yellow_cube", "warm", "yellow", is_ood=True, half_xyz=(0.018, 0.018, 0.0155), rgba=_RGBA_YELLOW)
            ood_cool = _cyl("purple_tall_cylinder", "cool", "purple", is_ood=True, radius=0.017, half_h=0.031, rgba=_RGBA_PURPLE)
        return seen_base + [third], [ood_warm, ood_cool]

    # shape_tall_vs_flat:
    # Two items of the same color family with different heights go to opposite bins,
    # falsifying color_family; the 3rd item confirms height/shape across color families.
    if flip_third:
        seen = [
            _cyl("red_tall_cylinder", "tall", "red", is_ood=False, radius=0.017, half_h=0.032, rgba=_RGBA_RED),
            _box("orange_flat_block", "flat", "orange", is_ood=False, half_xyz=(0.022, 0.033, 0.013), rgba=_RGBA_ORANGE),
            _box("blue_flat_block", "flat", "blue", is_ood=False, half_xyz=(0.022, 0.033, 0.013), rgba=_RGBA_BLUE),
        ]
    else:
        seen = [
            _cyl("red_tall_cylinder", "tall", "red", is_ood=False, radius=0.017, half_h=0.032, rgba=_RGBA_RED),
            _cyl("teal_tall_cylinder", "tall", "teal", is_ood=False, radius=0.017, half_h=0.032, rgba=_RGBA_TEAL),
            _box("orange_flat_block", "flat", "orange", is_ood=False, half_xyz=(0.022, 0.033, 0.013), rgba=_RGBA_ORANGE),
        ]
    ood = [
        _cyl("purple_tall_cylinder", "tall", "purple", is_ood=True, radius=0.017, half_h=0.031, rgba=_RGBA_PURPLE),
        _box("yellow_flat_block", "flat", "yellow", is_ood=True, half_xyz=(0.022, 0.033, 0.013), rgba=_RGBA_YELLOW),
    ]
    return seen, ood


def _project_bin_interior_box(rgbd: Any, bin_xy: tuple[float, float]) -> list[float]:
    """Project the interior cavity floor of a sorting bin onto normalized ``[ymin, xmin, ymax, xmax]``."""
    corners = np.array(
        [
            [bin_xy[0] + dx, bin_xy[1] + dy, _BIN_FLOOR_Z]
            for dx in (-0.070, 0.070)
            for dy in (-0.090, 0.090)
        ],
        dtype=np.float64,
    )
    vn, un, in_front = project_world_points_to_image(rgbd, corners)
    if not np.all(in_front):
        raise RuntimeError(f"Sorting bin at {bin_xy} is outside camera frustum")
    return [
        round(float(np.clip(np.min(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.min(un) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(un) * 1000.0, 0.0, 1000.0)), 1),
    ]


def _is_inside_bin(obj_pos: np.ndarray, bin_xy: tuple[float, float]) -> bool:
    """Return True if ``obj_pos`` rests cleanly inside the bin's inner floor cavity."""
    hx_in = 0.5 * _BIN_SIZE_XY[0] - 0.004
    hy_in = 0.5 * _BIN_SIZE_XY[1] - 0.004
    in_x = abs(float(obj_pos[0]) - float(bin_xy[0])) <= hx_in
    in_y = abs(float(obj_pos[1]) - float(bin_xy[1])) <= hy_in
    in_z = 0.005 <= float(obj_pos[2]) <= 0.085
    return bool(in_x and in_y and in_z)


class VideoSortingBenchmark(BenchmarkTask):
    """Induce a hidden visual sorting rule from a video prompt and generalize to OOD objects."""

    name: str = "video_sorting"

    def __init__(
        self,
        rule: SortingRule | None = None,
        *,
        obs_width: int = 320,
        obs_height: int = 240,
        device_img_width: int = 240,
        device_img_height: int = 180,
    ) -> None:
        if rule is not None and rule not in _VALID_RULES:
            raise ValueError(f"Unsupported sorting rule {rule!r}; expected one of {_VALID_RULES}")
        self.rule: SortingRule | None = rule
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
        active_rule: SortingRule = (
            self.rule
            if self.rule is not None
            else _VALID_RULES[int(rng.integers(0, len(_VALID_RULES)))]
        )
        bin_a = "left_bin" if int(rng.integers(0, 2)) == 0 else "right_bin"
        bin_b = "right_bin" if bin_a == "left_bin" else "left_bin"
        cat_a = "warm" if active_rule == "color_family" else "tall"

        seen_specs, ood_specs = _select_rule_items(active_rule, rng)
        all_specs = seen_specs + ood_specs
        target_bin_map: dict[str, str] = {
            spec.name: (bin_a if spec.category == cat_a else bin_b)
            for spec in all_specs
        }

        demo_order = [seen_specs[int(i)] for i in rng.permutation(len(seen_specs))]
        demo_slot_perm = [int(i) for i in rng.permutation(len(_DEMO_SLOTS))]
        test_slot_perm = [int(i) for i in rng.permutation(len(_TEST_SLOTS))]

        spec = build_panda_tabletop_spec(include_proxy_hand=True)
        for bname, bxy in _BIN_POS_XY.items():
            add_sorting_bin(
                spec,
                bname,
                pos_xy=bxy,
                size_xy=_BIN_SIZE_XY,
                wall_h=_BIN_WALL_H,
                rgba=_BIN_RGBA[bname],
            )

        for idx, item_spec in enumerate(all_specs):
            init_pos = (
                [
                    _DEMO_SLOTS[demo_slot_perm[idx]][0],
                    _DEMO_SLOTS[demo_slot_perm[idx]][1],
                    item_spec.z_center_table,
                ]
                if not item_spec.is_ood
                else list(_OFFSCREEN_PARK)
            )
            body = spec.worldbody.add_body(name=item_spec.name, pos=init_pos)
            body.add_freejoint(name=f"{item_spec.name}_free")
            body.mass = 0.08
            body.ipos = [0.0, 0.0, 0.0]
            body.inertia = [2.0e-5, 2.0e-5, 1.5e-5]
            body.add_geom(
                name=f"{item_spec.name}_geom",
                type=item_spec.geom_type,
                size=list(item_spec.size),
                mass=0.0,
                friction=[0.60, 0.04, 0.01],
                condim=4,
                rgba=list(item_spec.rgba),
                contype=1,
                conaffinity=1,
                group=1,
            )

        env = PandaTabletopEnvBase(spec, initial_q=PandaTabletopEnvBase.CLEAR_Q, settle_steps=10)
        memory_buffer = KeyframeBuffer(change_threshold=0.0035, max_gap_s=2.0)
        demo_frames: list[np.ndarray] = []
        demo_items_meta: list[dict[str, Any]] = []

        demo_start_xy = {
            seen_specs[i].name: _DEMO_SLOTS[demo_slot_perm[i]]
            for i in range(len(seen_specs))
        }
        bin_drop_counts: dict[str, int] = {"left_bin": 0, "right_bin": 0}
        bin_total_demo: dict[str, int] = {
            b: sum(1 for sp in demo_order if target_bin_map[sp.name] == b)
            for b in ("left_bin", "right_bin")
        }

        if video_prompt_path is not None:
            loaded = load_video_prompt_into_buffer(Path(video_prompt_path), memory_buffer)
            demo_frames = [f.rgb.copy() for f in loaded]
        else:
            raw_pairs: list[tuple[float, np.ndarray]] = []

            def _render_demo() -> np.ndarray:
                mujoco.mj_forward(env.model, env.data)
                return env.render_rgb(
                    "overhead_cam",
                    width=self.obs_width,
                    height=self.obs_height,
                    u_crop=_OVERHEAD_U_CROP,
                    v_crop=_OVERHEAD_V_CROP,
                )

            t_s = 0.0
            env.park_proxy_hand("proxy_hand")
            raw_pairs.append((t_s, _render_demo()))

            for sp in demo_order:
                sx, sy = demo_start_xy[sp.name]
                t_bin = target_bin_map[sp.name]
                bx, by = _BIN_POS_XY[t_bin]
                drop_idx = bin_drop_counts[t_bin]
                bin_drop_counts[t_bin] += 1
                if bin_total_demo[t_bin] >= 2:
                    dy_off = 0.048 if drop_idx == 0 else -0.048
                else:
                    dy_off = 0.0
                drop_xy = (bx, by + dy_off)
                z_tbl = sp.z_center_table
                z_bin = _BIN_FLOOR_Z + z_tbl
                start_visible_ts = t_s

                # 1. Proxy hand approaches behind (-X) object so overhead view remains clear
                t_s += 0.5
                env.set_mocap_pose("proxy_hand", (sx - 0.052, sy, z_tbl + 0.025))
                raw_pairs.append((t_s, _render_demo()))

                # 2. Lift cleanly above tabletop
                t_s += 0.5
                env.set_freejoint_pose(f"{sp.name}_free", (sx, sy, 0.135))
                env.set_mocap_pose("proxy_hand", (sx - 0.052, sy, 0.145))
                raw_pairs.append((t_s, _render_demo()))

                # 3. Transit midway toward target bin
                t_s += 0.5
                mid_x = 0.5 * (sx + drop_xy[0])
                mid_y = 0.5 * (sy + drop_xy[1])
                env.set_freejoint_pose(f"{sp.name}_free", (mid_x, mid_y, 0.145))
                env.set_mocap_pose("proxy_hand", (mid_x - 0.052, mid_y, 0.155))
                raw_pairs.append((t_s, _render_demo()))

                # 4. Hover directly over target bin pocket
                t_s += 0.5
                env.set_freejoint_pose(f"{sp.name}_free", (drop_xy[0], drop_xy[1], 0.105))
                env.set_mocap_pose("proxy_hand", (drop_xy[0] - 0.052, drop_xy[1], 0.115))
                raw_pairs.append((t_s, _render_demo()))

                # 5. Rest cleanly inside bin floor and retract proxy hand clear
                t_s += 0.5
                env.set_freejoint_pose(f"{sp.name}_free", (drop_xy[0], drop_xy[1], z_bin))
                env.set_mocap_pose("proxy_hand", (0.25, drop_xy[1], 0.12))
                raw_pairs.append((t_s, _render_demo()))
                placed_ts = t_s

                demo_items_meta.append(
                    {
                        "name": sp.name,
                        "category": sp.category,
                        "color_tag": sp.color_tag,
                        "target_bin": t_bin,
                        "start_xy": [float(sx), float(sy)],
                        "bin_drop_xy": [float(drop_xy[0]), float(drop_xy[1])],
                        "start_visible_ts": round(start_visible_ts, 3),
                        "placed_ts": round(placed_ts, 3),
                    }
                )

            # Final parked overview with all 3 seen items resting inside their bins
            t_s += 0.5
            env.park_proxy_hand("proxy_hand")
            raw_pairs.append((t_s, _render_demo()))

            load_frames_into_buffer(raw_pairs, memory_buffer, zone_id="demo")
            demo_frames = [rgb for _, rgb in raw_pairs]

        # Test phase reset: park proxy hand off-screen and spawn all 5 items (3 seen + 2 OOD)
        # onto shuffled tabletop slots before settling physics.
        env.park_proxy_hand("proxy_hand")
        for idx, item_spec in enumerate(all_specs):
            tx, ty = _TEST_SLOTS[test_slot_perm[idx]]
            env.set_freejoint_pose(f"{item_spec.name}_free", (tx, ty, item_spec.z_center_table))
        env.hold_arm(env.CLEAR_Q, steps=40)

        settled_xy = {
            item_spec.name: env.body_pos(item_spec.name)[:2].copy()
            for item_spec in all_specs
        }
        boundary = RealRobotSensorBoundary(env)
        ref_rgbd = boundary.capture_rgbd(
            "overhead_cam",
            width=self.device_img_width,
            height=self.device_img_height,
        )
        bin_boxes_yxyx = {
            bname: _project_bin_interior_box(ref_rgbd, bxy)
            for bname, bxy in _BIN_POS_XY.items()
        }
        device = MuJoCoWorkspaceDevice(
            boundary,
            img_width=self.device_img_width,
            img_height=self.device_img_height,
        )

        def grade_fn() -> NativeGraderResult:
            placed_bins: dict[str, str | None] = {}
            correct_map: dict[str, bool] = {}
            for item_spec in all_specs:
                opos = env.body_pos(item_spec.name)
                found: str | None = None
                for bname, bxy in _BIN_POS_XY.items():
                    if _is_inside_bin(opos, bxy):
                        found = bname
                        break
                placed_bins[item_spec.name] = found
                correct_map[item_spec.name] = found == target_bin_map[item_spec.name]

            total_correct = sum(1 for ok in correct_map.values() if ok)
            seen_correct = sum(1 for sp in seen_specs if correct_map[sp.name])
            ood_correct = sum(1 for sp in ood_specs if correct_map[sp.name])
            wrong_placements = sum(
                1
                for sp in all_specs
                if placed_bins[sp.name] is not None and placed_bins[sp.name] != target_bin_map[sp.name]
            )
            passed = bool(total_correct >= 4 and ood_correct == 2)
            score = round(float(total_correct) / float(len(all_specs)), 4)

            reasons: list[str] = []
            for sp in all_specs:
                if not correct_map[sp.name]:
                    tag = "OOD" if sp.is_ood else "seen"
                    reasons.append(
                        f"{sp.name} ({tag}) expected in {target_bin_map[sp.name]!r}, found={placed_bins[sp.name]!r}"
                    )
            reason = (
                f"Sorted {total_correct}/5 items cleanly (seen {seen_correct}/3, OOD {ood_correct}/2) under {active_rule!r}."
                if passed
                else "; ".join(reasons)
            )
            return NativeGraderResult(
                passed=passed,
                score=score,
                reason=reason,
                metrics={
                    "rule": active_rule,
                    "bin_a": bin_a,
                    "bin_b": bin_b,
                    "total_correct": int(total_correct),
                    "seen_correct": int(seen_correct),
                    "ood_correct": int(ood_correct),
                    "total_fraction": round(float(total_correct) / 5.0, 4),
                    "ood_fraction": round(float(ood_correct) / 2.0, 4),
                    "wrong_placements": int(wrong_placements),
                    "placed_bins": placed_bins,
                    "expected_bins": dict(target_bin_map),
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
            items_out: list[dict[str, Any]] = []
            for sp in all_specs:
                oxy = settled_xy[sp.name]
                tbin = target_bin_map[sp.name]
                bxy = _BIN_POS_XY[tbin]
                items_out.append(
                    {
                        "name": sp.name,
                        "category": sp.category,
                        "color_tag": sp.color_tag,
                        "is_ood": bool(sp.is_ood),
                        "xy": [float(oxy[0]), float(oxy[1])],
                        "target_bin": tbin,
                        "target_bin_xy": [float(bxy[0]), float(bxy[1])],
                        "target_bin_box_yxyx": list(bin_boxes_yxyx[tbin]),
                    }
                )
            return {
                "rule": active_rule,
                "bin_a": bin_a,
                "bin_b": bin_b,
                "seen_names": [sp.name for sp in seen_specs],
                "ood_names": [sp.name for sp in ood_specs],
                "bin_boxes_yxyx": {k: list(v) for k, v in bin_boxes_yxyx.items()},
                "demo_items": [dict(d) for d in demo_items_meta],
                "items": items_out,
            }

        task_prompt = (
            "Inspect the demonstration video frames to induce the hidden sorting rule mapping "
            "objects into the left and right tabletop bins. Apply that exact rule to sort ALL "
            "five tabletop objects—including novel unseen objects—into their matching bins."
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
