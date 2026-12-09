"""Multi-drawer origin recall and multi-hop counting benchmarks (Tasks 2 & 3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from mem_robot.benchmarks.base import BenchmarkEpisode, BenchmarkTask, NativeGraderResult
from mem_robot.benchmarks.scene_builders import (
    PandaTabletopEnvBase,
    add_sliding_drawer,
    build_panda_tabletop_spec,
)
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_video_prompt_into_buffer
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary, project_world_points_to_image

DrawerVariant = Literal["drawer_put_away", "drawer_multihop"]
_VALID_VARIANTS: frozenset[str] = frozenset({"drawer_put_away", "drawer_multihop"})

_DRAWER_SLOTS: tuple[tuple[str, float], ...] = (
    ("left", 0.19),
    ("center", 0.00),
    ("right", -0.19),
)
_DRAWER_Y: dict[str, float] = dict(_DRAWER_SLOTS)
_DRAWER_CABINET_X = 0.63
_DRAWER_SLIDE_MAX = 0.14
_DRAWER_HANDLE_X_CLOSED = _DRAWER_CABINET_X - 0.101
_DRAWER_TRAY_OPEN_X = _DRAWER_CABINET_X - _DRAWER_SLIDE_MAX
_DRAWER_TRAY_OPEN_TARGET_X = _DRAWER_CABINET_X - 0.135
_DRAWER_TRAY_FLOOR_Z = 0.009

_STAGING_X = 0.31
_STAGING_Y: dict[str, float] = {
    "left": 0.18,
    "center": 0.00,
    "right": -0.18,
}
_USE_PAD_XY: tuple[float, float] = (0.40, 0.00)
_USE_PAD_RADIUS = 0.042
_OVERHEAD_U_CROP: tuple[float, float] = (0.20, 0.80)
_OVERHEAD_V_CROP: tuple[float, float] = (0.18, 0.82)


@dataclass(frozen=True)
class _ObjectSpec:
    name: str
    geom_type: int
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    z_center_table: float


_OBJECT_SPECS: tuple[_ObjectSpec, ...] = (
    _ObjectSpec(
        name="red_cube",
        geom_type=int(mujoco.mjtGeom.mjGEOM_BOX),
        size=(0.017, 0.017, 0.017),
        rgba=(0.90, 0.14, 0.12, 1.0),
        z_center_table=0.0175,
    ),
    _ObjectSpec(
        name="blue_cylinder",
        geom_type=int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        size=(0.018, 0.022, 0.0),
        rgba=(0.12, 0.36, 0.92, 1.0),
        z_center_table=0.0225,
    ),
    _ObjectSpec(
        name="yellow_block",
        geom_type=int(mujoco.mjtGeom.mjGEOM_BOX),
        size=(0.019, 0.016, 0.015),
        rgba=(0.95, 0.85, 0.06, 1.0),
        z_center_table=0.0155,
    ),
)
_OBJ_BY_NAME: dict[str, _ObjectSpec] = {spec.name: spec for spec in _OBJECT_SPECS}


def _set_drawer_slide(env: PandaTabletopEnvBase, drawer_name: str, qpos_m: float) -> None:
    """Set a drawer's slide joint position and zero its slide velocity."""
    jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"drawer_{drawer_name}_slide")
    if jid < 0:
        raise KeyError(f"Unknown drawer slide joint for {drawer_name!r}")
    qadr = int(env.model.jnt_qposadr[jid])
    dadr = int(env.model.jnt_dofadr[jid])
    env.data.qpos[qadr] = float(qpos_m)
    env.data.qvel[dadr] = 0.0


def _is_inside_tray(obj_pos: np.ndarray, tray_pos: np.ndarray) -> bool:
    """Return True if ``obj_pos`` rests inside a drawer tray's interior cavity."""
    in_x = abs(float(obj_pos[0]) - float(tray_pos[0])) <= 0.055
    in_y = abs(float(obj_pos[1]) - float(tray_pos[1])) <= 0.052
    in_z = 0.008 <= float(obj_pos[2]) <= 0.065
    return bool(in_x and in_y and in_z)


def _project_open_tray_box(rgbd: Any, drawer_y: float) -> list[float]:
    """Project the expected open drawer interior onto normalized ``[ymin, xmin, ymax, xmax]``."""
    corners = np.array(
        [
            [_DRAWER_TRAY_OPEN_TARGET_X + dx, drawer_y + dy_off, _DRAWER_TRAY_FLOOR_Z]
            for dx in (-0.036, 0.036)
            for dy_off in (-0.036, 0.036)
        ],
        dtype=np.float64,
    )
    vn, un, in_front = project_world_points_to_image(rgbd, corners)
    if not np.all(in_front):
        raise RuntimeError(f"Open drawer tray at y={drawer_y:.3f} is outside camera frustum")
    return [
        round(float(np.clip(np.min(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.min(un) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(vn) * 1000.0, 0.0, 1000.0)), 1),
        round(float(np.clip(np.max(un) * 1000.0, 0.0, 1000.0)), 1),
    ]


class DrawerMemoryBenchmark(BenchmarkTask):
    """Remember drawer origins and per-object usage counts across 2 Hz visual history."""

    name: str = "drawer_memory"

    def __init__(
        self,
        variant: DrawerVariant = "drawer_multihop",
        *,
        obs_width: int = 320,
        obs_height: int = 240,
        device_img_width: int = 240,
        device_img_height: int = 180,
    ) -> None:
        if variant not in _VALID_VARIANTS:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of {sorted(_VALID_VARIANTS)}")
        self.variant: DrawerVariant = variant
        self.name = str(variant)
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
        obj_names = [spec.name for spec in _OBJECT_SPECS]
        drawer_names = [slot_name for slot_name, _ in _DRAWER_SLOTS]

        shuffled_drawers = [str(d) for d in rng.permutation(drawer_names)]
        obj_to_drawer: dict[str, str] = dict(zip(obj_names, shuffled_drawers))
        drawer_to_obj: dict[str, str] = {d: o for o, d in obj_to_drawer.items()}

        shuffled_counts = [int(c) for c in rng.permutation([1, 2, 3])]
        usage_counts: dict[str, int] = dict(zip(obj_names, shuffled_counts))
        target_count = int(rng.choice([1, 2, 3]))
        target_obj = next(oname for oname, cnt in usage_counts.items() if cnt == target_count)
        target_drawer = obj_to_drawer[target_obj]

        use_sequence: list[str] = [oname for oname in obj_names for _ in range(usage_counts[oname])]
        rng.shuffle(use_sequence)

        spec = build_panda_tabletop_spec(include_proxy_hand=True)
        for dname, dy in _DRAWER_SLOTS:
            add_sliding_drawer(
                spec,
                f"drawer_{dname}",
                pos_xyz=(_DRAWER_CABINET_X, dy, 0.0),
                max_slide=_DRAWER_SLIDE_MAX,
            )

        for obj_spec in _OBJECT_SPECS:
            orig_d = obj_to_drawer[obj_spec.name]
            body = spec.worldbody.add_body(
                name=obj_spec.name,
                pos=[_DRAWER_CABINET_X, _DRAWER_Y[orig_d], _DRAWER_TRAY_FLOOR_Z + obj_spec.z_center_table],
            )
            body.add_freejoint(name=f"{obj_spec.name}_free")
            body.mass = 0.08
            body.ipos = [0.0, 0.0, 0.0]
            body.inertia = [1.2e-5, 1.2e-5, 1.2e-5]
            body.add_geom(
                name=f"{obj_spec.name}_geom",
                type=obj_spec.geom_type,
                size=list(obj_spec.size),
                mass=0.0,
                friction=[0.60, 0.04, 0.01],
                condim=4,
                rgba=list(obj_spec.rgba),
                contype=1,
                conaffinity=1,
                group=1,
            )

        pad_body = spec.worldbody.add_body(
            name="use_pad",
            pos=[_USE_PAD_XY[0], _USE_PAD_XY[1], 0.0004],
        )
        pad_body.add_geom(
            name="use_pad_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[_USE_PAD_RADIUS, 0.0004, 0.0],
            rgba=[0.12, 0.82, 0.42, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
        )

        env = PandaTabletopEnvBase(spec, initial_q=PandaTabletopEnvBase.CLEAR_Q, settle_steps=20)
        for dname, _ in _DRAWER_SLOTS:
            _set_drawer_slide(env, dname, 0.0)
            oname = drawer_to_obj[dname]
            obj_spec = _OBJ_BY_NAME[oname]
            env.set_freejoint_pose(
                f"{oname}_free",
                (_DRAWER_CABINET_X, _DRAWER_Y[dname], _DRAWER_TRAY_FLOOR_Z + obj_spec.z_center_table),
            )

        memory_buffer = KeyframeBuffer(change_threshold=0.0050, max_gap_s=4.5)
        demo_frames: list[np.ndarray] = []

        def _capture(ts: float) -> None:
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
                timestamp_s=ts,
                rgb=rgb,
                camera_name="overhead_cam",
                zone_id="table",
                source="live",
            )

        t_s = 0.0
        env.park_proxy_hand("proxy_hand")
        _capture(t_s)

        # Stage 1: Reveal each object inside its open drawer, move to staging slot, close drawer.
        open_drawer_events: list[dict[str, Any]] = []
        for dname, dy in _DRAWER_SLOTS:
            oname = drawer_to_obj[dname]
            obj_spec = _OBJ_BY_NAME[oname]
            sy = _STAGING_Y[dname]
            z_tray = _DRAWER_TRAY_FLOOR_Z + obj_spec.z_center_table
            z_table = obj_spec.z_center_table

            t_s += 0.5
            _set_drawer_slide(env, dname, _DRAWER_SLIDE_MAX)
            env.set_freejoint_pose(f"{oname}_free", (_DRAWER_TRAY_OPEN_X, dy, z_tray))
            env.set_mocap_pose("proxy_hand", (0.35, dy, 0.12))
            _capture(t_s)
            open_drawer_events.append(
                {
                    "drawer_name": dname,
                    "obj_name": oname,
                    "timestamp_s": round(t_s, 3),
                    "open_tray_xy": [_DRAWER_TRAY_OPEN_X, dy],
                }
            )

            t_s += 0.5
            env.set_freejoint_pose(f"{oname}_free", (_STAGING_X, sy, z_table))
            env.set_mocap_pose("proxy_hand", (_STAGING_X - 0.04, sy, 0.09))
            _capture(t_s)

            t_s += 0.5
            _set_drawer_slide(env, dname, 0.0)
            env.set_mocap_pose("proxy_hand", (0.24, 0.0, 0.11))
            _capture(t_s)

        # Stage 2: Discrete lift (>= 0.10 m) -> 1.0 s hold on use_pad -> 1.0 s return to staging slot.
        use_events: list[dict[str, Any]] = []
        for oname in use_sequence:
            orig_d = obj_to_drawer[oname]
            sy = _STAGING_Y[orig_d]
            obj_spec = _OBJ_BY_NAME[oname]
            z_table = obj_spec.z_center_table

            t_s += 0.5
            env.set_freejoint_pose(f"{oname}_free", (_STAGING_X, sy, 0.12))
            env.set_mocap_pose("proxy_hand", (_STAGING_X - 0.01, sy, 0.145))
            _capture(t_s)

            pad_timestamps: list[float] = []
            hand_pad_y = -0.09 if sy >= 0.0 else 0.09
            for _ in range(2):
                t_s += 0.5
                env.set_freejoint_pose(f"{oname}_free", (_USE_PAD_XY[0], _USE_PAD_XY[1], z_table))
                env.set_mocap_pose("proxy_hand", (0.43, hand_pad_y, 0.10))
                _capture(t_s)
                pad_timestamps.append(round(t_s, 3))

            for _ in range(2):
                t_s += 0.5
                env.set_freejoint_pose(f"{oname}_free", (_STAGING_X, sy, z_table))
                env.set_mocap_pose("proxy_hand", (0.24, 0.0, 0.11))
                _capture(t_s)

            use_events.append(
                {
                    "obj_name": oname,
                    "origin_drawer": orig_d,
                    "pad_timestamps_s": pad_timestamps,
                }
            )

        if video_prompt_path is not None:
            load_video_prompt_into_buffer(Path(video_prompt_path), memory_buffer)

        # Phase 3: Park proxy hand off-screen and settle 40 physics steps before robot execution.
        env.park_proxy_hand("proxy_hand")
        env.hold_arm(env.CLEAR_Q, steps=40)

        settled_obj_xy = {
            obj_spec.name: env.body_pos(obj_spec.name)[:2].copy()
            for obj_spec in _OBJECT_SPECS
        }
        boundary = RealRobotSensorBoundary(env)
        ref_rgbd = boundary.capture_rgbd(
            "overhead_cam",
            width=self.device_img_width,
            height=self.device_img_height,
        )
        open_tray_boxes = {
            dname: _project_open_tray_box(ref_rgbd, dy)
            for dname, dy in _DRAWER_SLOTS
        }

        device = MuJoCoWorkspaceDevice(
            boundary,
            img_width=self.device_img_width,
            img_height=self.device_img_height,
            default_drawer_open_dir="-x",
        )

        def grade_fn() -> NativeGraderResult:
            drawer_qpos = {
                dname: round(float(env.joint_qpos(f"drawer_{dname}_slide")), 4)
                for dname, _ in _DRAWER_SLOTS
            }
            tray_positions = {
                dname: env.body_pos(f"drawer_{dname}_tray")
                for dname, _ in _DRAWER_SLOTS
            }

            obj_in_drawer: dict[str, str | None] = {}
            for obj_spec in _OBJECT_SPECS:
                opos = env.body_pos(obj_spec.name)
                found: str | None = None
                for dname, _ in _DRAWER_SLOTS:
                    if _is_inside_tray(opos, tray_positions[dname]):
                        found = dname
                        break
                obj_in_drawer[obj_spec.name] = found

            wrong_placements = 0
            for oname, placed_d in obj_in_drawer.items():
                if placed_d is None:
                    continue
                if placed_d != obj_to_drawer[oname]:
                    wrong_placements += 1
                elif self.variant == "drawer_multihop" and oname != target_obj:
                    wrong_placements += 1

            if self.variant == "drawer_put_away":
                correct_objs = {
                    oname: (obj_in_drawer[oname] == orig_d)
                    for oname, orig_d in obj_to_drawer.items()
                }
                all_inside = all(correct_objs.values())
                all_closed = all(q <= 0.03 for q in drawer_qpos.values())
                passed = bool(all_inside and all_closed and wrong_placements == 0)

                reasons: list[str] = []
                for oname, orig_d in obj_to_drawer.items():
                    if not correct_objs[oname]:
                        reasons.append(f"{oname} not inside origin drawer {orig_d!r} (found={obj_in_drawer[oname]!r})")
                for dname, qval in drawer_qpos.items():
                    if qval > 0.03:
                        reasons.append(f"drawer {dname!r} still open (slide_qpos={qval:.3f} m > 0.03 m)")
                if wrong_placements > 0:
                    reasons.append(f"{wrong_placements} wrong-drawer placement(s)")

                return NativeGraderResult(
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    reason="All 3 objects returned to origin drawers and closed cleanly." if passed else "; ".join(reasons),
                    metrics={
                        "variant": self.variant,
                        "obj_to_drawer": dict(obj_to_drawer),
                        "obj_in_drawer": obj_in_drawer,
                        "drawer_qpos": drawer_qpos,
                        "wrong_placements": int(wrong_placements),
                        "all_drawers_closed": bool(all_closed),
                        "correct_count": int(sum(1 for ok in correct_objs.values() if ok)),
                    },
                )

            in_target = obj_in_drawer[target_obj] == target_drawer
            target_closed = drawer_qpos[target_drawer] <= 0.03
            passed = bool(in_target and target_closed and wrong_placements == 0)

            reasons = []
            if not in_target:
                reasons.append(
                    f"target {target_obj!r} (count={target_count}) not inside target drawer {target_drawer!r} "
                    f"(found={obj_in_drawer[target_obj]!r})"
                )
            if not target_closed:
                reasons.append(
                    f"target drawer {target_drawer!r} still open (slide_qpos={drawer_qpos[target_drawer]:.3f} m > 0.03 m)"
                )
            if wrong_placements > 0:
                reasons.append(f"{wrong_placements} wrong-drawer or non-target placement(s)")

            return NativeGraderResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                reason=(
                    f"Target {target_obj!r} (used {target_count}x) returned to {target_drawer!r} drawer and closed."
                    if passed
                    else "; ".join(reasons)
                ),
                metrics={
                    "variant": self.variant,
                    "target_obj": target_obj,
                    "target_drawer": target_drawer,
                    "target_count": int(target_count),
                    "usage_counts": dict(usage_counts),
                    "obj_to_drawer": dict(obj_to_drawer),
                    "obj_in_drawer": obj_in_drawer,
                    "in_target_drawer": bool(in_target),
                    "drawer_qpos": drawer_qpos,
                    "wrong_placements": int(wrong_placements),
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
            items: list[dict[str, Any]] = []
            for obj_spec in _OBJECT_SPECS:
                oname = obj_spec.name
                dname = obj_to_drawer[oname]
                dy = _DRAWER_Y[dname]
                oxy = settled_obj_xy[oname]
                is_tgt = True if self.variant == "drawer_put_away" else (oname == target_obj)
                items.append(
                    {
                        "obj_name": oname,
                        "drawer_name": dname,
                        "count": int(usage_counts[oname]),
                        "is_target": bool(is_tgt),
                        "obj_xy": [float(oxy[0]), float(oxy[1])],
                        "handle_xy": [float(_DRAWER_HANDLE_X_CLOSED), float(dy)],
                        "open_tray_xy": [float(_DRAWER_TRAY_OPEN_TARGET_X), float(dy)],
                        "open_tray_box_yxyx": list(open_tray_boxes[dname]),
                    }
                )
            target_items = [it for it in items if it["is_target"]]
            primary = next(it for it in items if it["obj_name"] == target_obj)
            return {
                "variant": self.variant,
                "target_obj": target_obj,
                "target_drawer": target_drawer,
                "target_count": int(target_count),
                "target_obj_xy": list(primary["obj_xy"]),
                "target_handle_xy": list(primary["handle_xy"]),
                "target_open_tray_xy": list(primary["open_tray_xy"]),
                "target_open_tray_box_yxyx": list(primary["open_tray_box_yxyx"]),
                "usage_counts": dict(usage_counts),
                "obj_to_drawer": dict(obj_to_drawer),
                "use_pad_xy": [float(_USE_PAD_XY[0]), float(_USE_PAD_XY[1])],
                "open_drawer_events": [dict(ev) for ev in open_drawer_events],
                "use_events": [dict(ev) for ev in use_events],
                "items": items,
                "target_items": target_items,
            }

        if self.variant == "drawer_put_away":
            task_prompt = (
                "Review the observation video memory to determine which of the three drawers each "
                "tabletop object originally came from. Open the matching drawer, place each object "
                "back inside its original drawer, and close every drawer."
            )
        else:
            times_word = "time" if target_count == 1 else "times"
            task_prompt = (
                f"Review the observation video memory to determine which object was placed onto the "
                f"center green pad exactly {target_count} {times_word}, and which drawer that object "
                f"originally came from. Open ONLY that object's original drawer, place ONLY that object "
                f"inside it, and close the drawer."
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
