from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from mem_robot.benchmarks.base import BenchmarkEpisode, BenchmarkTask, NativeGraderResult
from mem_robot.benchmarks.scene_builders import (
    PandaTabletopEnvBase,
    add_proxy_hand,
    add_sliding_drawer,
    add_sorting_bin,
    build_panda_tabletop_spec,
)
from mem_robot.benchmarks.drawer_memory import DrawerMemoryBenchmark
from mem_robot.benchmarks.mobile_zones import MobileZonesBenchmark
from mem_robot.benchmarks.shell_game import ShellGameBenchmark
from mem_robot.benchmarks.video_sorting import VideoSortingBenchmark
from mem_robot.devices.mobile_mujoco import MobileMuJoCoDevice, MobileRobotSensorBoundary
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice, extract_handle_som_detections
from mem_robot.reasoner.memory_reasoner import ActionDecision
from vmfl_v2.esdf_grid import VoxelESDF3D
from vmfl_v2.sensor_boundary import (
    RealRobotSensorBoundary,
    _FORBIDDEN_SIM_ATTRS,
    project_world_points_to_image,
)
from vmfl_v2.universal_primitives import PhysicalEvent


def test_shell_game_observation_records_swaps_and_grades_physical_lift():
    bench = ShellGameBenchmark(n_swaps=4)
    ep = bench.setup_episode(seed=7)
    assert ep.memory_buffer.raw_count >= 14
    assert ep.memory_buffer.keyframe_count >= 5

    # Before lifting any cup, grader must fail
    pre = ep.grade_fn()
    assert not pre.passed

    # Device sees 3 distinct cups via pure RGB-D SoM (zero cheating)
    obs = ep.device.observe()
    assert len(obs.som_detections) >= 3

    # Lifting the true cup (using oracle_hint strictly inside this test) passes native physical grader
    hint = ep.oracle_hint_fn()
    # Find SoM badge closest to hinted slot purely by visual centroid X/Y match in test harness
    target_xy = np.array(hint["target_cup_xy"])
    best_det = min(obs.som_objects, key=lambda d: float(np.linalg.norm(d.center_xyz[:2] - target_xy)))
    res = ep.device.lift_cover(target_id=best_det.mark_id, obs=obs)
    assert res.success, res.message
    post = ep.grade_fn()
    assert post.passed, post.reason


def test_benchmark_contracts_zero_cheat_and_random_swaps():
    with pytest.raises(TypeError):
        BenchmarkTask()  # type: ignore[abstract]

    bench = ShellGameBenchmark()
    assert bench.name == "shell_game"
    ep = bench.setup_episode(seed=1)
    assert isinstance(ep, BenchmarkEpisode)
    assert ep.task_name == "shell_game"
    assert ep.seed == 1
    assert "cyan" in ep.task_prompt.lower()
    assert 3 <= ep.oracle_hint_fn()["n_swaps"] <= 6
    assert len(ep.demo_frames) == ep.memory_buffer.raw_count
    live_rgb = ep.render_frame_fn()
    assert live_rgb.shape == ep.demo_frames[0].shape
    assert live_rgb.dtype == np.uint8

    for forbidden in sorted(_FORBIDDEN_SIM_ATTRS) + ["custom_xpos", "cup_geom_id"]:
        with pytest.raises(PermissionError):
            getattr(ep.device, forbidden)


def test_shell_game_wrong_cup_fails_grader():
    bench = ShellGameBenchmark(n_swaps=3)
    ep = bench.setup_episode(seed=1)
    obs = ep.device.observe()
    target_xy = np.array(ep.oracle_hint_fn()["target_cup_xy"])

    wrong_det = max(obs.som_objects, key=lambda d: float(np.linalg.norm(d.center_xyz[:2] - target_xy)))
    wrong_res = ep.device.lift_cover(target_id=wrong_det.mark_id, obs=obs)
    assert wrong_res.success, wrong_res.message
    wrong_grade = ep.grade_fn()
    assert isinstance(wrong_grade, NativeGraderResult)
    assert not wrong_grade.passed
    assert wrong_grade.score == 0.0
    assert wrong_grade.metrics["block_exposed"] is False


@pytest.mark.parametrize("seed", [1, 13])
def test_shell_game_multiple_seeds(seed: int):
    bench = ShellGameBenchmark(n_swaps=3)
    ep = bench.setup_episode(seed=seed)
    obs = ep.device.observe()
    assert len(obs.som_objects) == 3

    target_xy = np.array(ep.oracle_hint_fn()["target_cup_xy"])
    best_det = min(obs.som_objects, key=lambda d: float(np.linalg.norm(d.center_xyz[:2] - target_xy)))
    res = ep.device.lift_cover(target_id=best_det.mark_id, obs=obs)
    assert res.success, res.message
    post = ep.grade_fn()
    assert post.passed, post.reason
    assert post.score == 1.0
    assert post.metrics["max_other_tilt_deg"] < 25.0
    assert post.metrics["max_other_disp_m"] < 0.06


def _count_cyan_pixels(rgb: np.ndarray) -> int:
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    return int(np.count_nonzero((g > 150) & (b > 165) & (r < 90)))


def test_shell_game_reveal_exposes_cyan_block_across_all_slots():
    bench = ShellGameBenchmark(n_swaps=3)
    seen_slots: set[int] = set()
    for seed in (11, 1, 0):
        ep = bench.setup_episode(seed=seed)
        start_slot = int(ep.oracle_hint_fn()["start_slot"])
        seen_slots.add(start_slot)

        raw_frames = ep.memory_buffer.frames_in_window(-1e9, 1e9, max_frames=100, source="live")
        assert len(raw_frames) == len(ep.demo_frames)
        reveal_raw = [f for f in raw_frames if 0.5 - 1e-6 <= f.timestamp_s <= 2.0 + 1e-6]
        swap_raw = [f for f in raw_frames if f.timestamp_s >= 3.5 - 1e-6]
        assert len(reveal_raw) >= 3
        assert len(swap_raw) >= 6
        assert all(_count_cyan_pixels(f.rgb) >= 25 for f in reveal_raw), (
            f"slot={start_slot} reveal cyan px={[ _count_cyan_pixels(f.rgb) for f in reveal_raw ]}"
        )
        assert all(_count_cyan_pixels(f.rgb) <= 2 for f in swap_raw), (
            f"slot={start_slot} swap cyan px={[ _count_cyan_pixels(f.rgb) for f in swap_raw ]}"
        )

        keyframes = ep.memory_buffer.select_keyframes(max_frames=32, source="live")
        reveal_kf = [f for f in keyframes if 0.5 - 1e-6 <= f.timestamp_s <= 2.0 + 1e-6]
        swap_kf = [f for f in keyframes if f.timestamp_s >= 3.5 - 1e-6]
        assert len(reveal_kf) >= 1
        assert all(_count_cyan_pixels(f.rgb) >= 25 for f in reveal_kf)
        assert all(_count_cyan_pixels(f.rgb) <= 2 for f in swap_kf)

    assert seen_slots == {0, 1, 2}


def test_reusable_scene_builders_drawer_handles_bins_and_env_contract():
    spec = build_panda_tabletop_spec(include_proxy_hand=False)
    add_proxy_hand(spec)
    for i, dy in enumerate((-0.19, 0.0, 0.19)):
        add_sliding_drawer(spec, f"drawer_{i}", pos_xyz=(0.62, dy, 0.0))
    add_sorting_bin(spec, "bin_warm", pos_xy=(0.35, -0.18), rgba=(0.82, 0.24, 0.20, 1.0))
    add_sorting_bin(spec, "bin_cool", pos_xy=(0.35, 0.18), rgba=(0.20, 0.45, 0.88, 1.0))

    env = PandaTabletopEnvBase(spec, initial_q=PandaTabletopEnvBase.CLEAR_Q, settle_steps=20)
    for attr in (
        "q",
        "qdot",
        "finger_width_m",
        "compute_arm_dynamics",
        "capture_rgbd",
        "step",
        "reset",
        "arm_qpos_adr",
        "arm_dof_adr",
        "ee_site_id",
        "HOME_Q",
        "q_min",
        "q_max",
        "torque_limit",
        "dt",
    ):
        assert hasattr(env, attr)

    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    obs = dev.observe()
    handles = extract_handle_som_detections(obs.rgbd, boundary.get_proprioception())
    assert len(handles) == 3
    som_handles = [d for d in obs.som_detections if d.get("kind") == "handle"]
    assert len(som_handles) == 3

    mid_handle = min(
        (o for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"),
        key=lambda o: abs(float(o.center_xyz[1])),
    )
    open_res = dev.open_drawer(target_id=mid_handle.mark_id, pull_distance_m=0.13, obs=obs)
    assert open_res.success, open_res.message
    assert env.joint_qpos("drawer_1_slide") > 0.08

    obs_open = dev.observe()
    mid_handle_open = min(
        (o for o, d in zip(obs_open.som_objects, obs_open.som_detections) if d.get("kind") == "handle"),
        key=lambda o: abs(float(o.center_xyz[1])),
    )
    close_res = dev.close_drawer(target_id=mid_handle_open.mark_id, push_distance_m=0.13, obs=obs_open)
    assert close_res.success, close_res.message
    assert env.joint_qpos("drawer_1_slide") < 0.025


def _count_object_pixels_in_roi(
    rgb: np.ndarray,
    rgbd,
    center_xy: tuple[float, float],
    half_xy: float,
    obj_name: str,
) -> int:
    """Count pixels matching ``obj_name``'s hue strictly inside a projected tabletop ROI."""
    pts = np.array(
        [
            [center_xy[0] + sx * half_xy, center_xy[1] + sy * half_xy, z]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for z in (0.0, 0.05)
        ],
        dtype=np.float64,
    )
    vn, un, in_front = project_world_points_to_image(rgbd, pts)
    assert np.all(in_front)
    h_img, w_img = rgb.shape[:2]
    r0 = max(0, int(np.floor(float(np.min(vn)) * h_img)))
    r1 = min(h_img, int(np.ceil(float(np.max(vn)) * h_img)))
    c0 = max(0, int(np.floor(float(np.min(un)) * w_img)))
    c1 = min(w_img, int(np.ceil(float(np.max(un)) * w_img)))
    patch = rgb[r0:r1, c0:c1]
    if patch.size == 0:
        return 0
    r = patch[:, :, 0].astype(np.int32)
    g = patch[:, :, 1].astype(np.int32)
    b = patch[:, :, 2].astype(np.int32)
    if obj_name == "red_cube":
        mask = (r > 150) & (g < 85) & (b < 85)
    elif obj_name == "blue_cylinder":
        mask = (b > 150) & (r < 85) & (g < 135)
    elif obj_name == "yellow_block":
        mask = (r > 165) & (g > 140) & (b < 60)
    else:
        raise ValueError(f"Unknown object {obj_name!r}")
    return int(np.count_nonzero(mask))


def test_drawer_memory_separates_three_brass_handles_and_grades_multihop():
    bench = DrawerMemoryBenchmark(variant="drawer_multihop")
    ep = bench.setup_episode(seed=3)
    assert ep.memory_buffer.raw_count >= 24
    obs = ep.device.observe()
    handle_dets = [d for d in obs.som_detections if d.get("kind") == "handle"]
    obj_dets = [d for d in obs.som_detections if d.get("kind") != "handle"]
    assert len(handle_dets) == 3, f"Expected 3 distinct drawer handles, got {handle_dets}"
    assert len(obj_dets) >= 3

    # Execute open -> pick -> place -> close using oracle coordinates strictly in test harness
    hint = ep.oracle_hint_fn()
    target_obj_xy = np.array(hint["target_obj_xy"])
    target_handle_xy = np.array(hint["target_handle_xy"])
    h_det = min(
        [o for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_handle_xy)),
    )
    assert ep.device.open_drawer(target_id=h_det.mark_id, obs=obs).success

    obs2 = ep.device.observe()
    o_det = min(
        [o for o, d in zip(obs2.som_objects, obs2.som_detections) if d.get("kind") != "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_obj_xy)),
    )
    assert ep.device.pick(target_id=o_det.mark_id, obs=obs2).success

    obs3 = ep.device.observe()
    _ = np.array(hint["target_open_tray_xy"])
    place_res = ep.device.place(box_yxyx=hint["target_open_tray_box_yxyx"], obs=obs3)
    assert place_res.success

    obs4 = ep.device.observe()
    h_det_open = min(
        [o for o, d in zip(obs4.som_objects, obs4.som_detections) if d.get("kind") == "handle"],
        key=lambda o: abs(o.center_xyz[1] - target_handle_xy[1]),
    )
    assert ep.device.close_drawer(target_id=h_det_open.mark_id, obs=obs4).success

    post = ep.grade_fn()
    assert post.passed, post.reason


def test_drawer_memory_start_som_separates_three_handles_and_three_objects():
    bench = DrawerMemoryBenchmark(variant="drawer_multihop")
    assert bench.name == "drawer_multihop"
    ep = bench.setup_episode(seed=1)
    assert ep.task_name == "drawer_multihop"
    assert len(ep.demo_frames) == ep.memory_buffer.raw_count

    for forbidden in sorted(_FORBIDDEN_SIM_ATTRS) + ["custom_xpos", "drawer_geom_id"]:
        with pytest.raises(PermissionError):
            getattr(ep.device, forbidden)

    obs = ep.device.observe()
    handle_pairs = [(o, d) for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"]
    object_pairs = [(o, d) for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "object"]
    assert len(handle_pairs) == 3, f"Expected 3 handles, got {obs.som_detections}"
    handle_ys = sorted(float(o.center_xyz[1]) for o, _ in handle_pairs)
    assert handle_ys[0] == pytest.approx(-0.19, abs=0.025)
    assert handle_ys[1] == pytest.approx(0.0, abs=0.025)
    assert handle_ys[2] == pytest.approx(0.19, abs=0.025)

    hint = ep.oracle_hint_fn()
    for item in hint["items"]:
        obj_xy = np.array(item["obj_xy"])
        matched = [o for o, _ in object_pairs if float(np.linalg.norm(o.center_xyz[:2] - obj_xy)) < 0.045]
        assert len(matched) == 1, f"Object {item['obj_name']} at {obj_xy} missing non-handle SoM badge: {obs.som_detections}"


def test_drawer_memory_observation_visibility_inside_drawers_and_on_use_pad():
    bench = DrawerMemoryBenchmark(variant="drawer_multihop")
    seen_targets: set[int] = set()
    for seed in (0, 1, 2):
        ep = bench.setup_episode(seed=seed)
        hint = ep.oracle_hint_fn()
        seen_targets.add(int(hint["target_count"]))
        assert set(hint["usage_counts"].values()) == {1, 2, 3}
        assert set(hint["obj_to_drawer"].values()) == {"left", "center", "right"}

        # Capture calibrated overhead geometry matching demo frames for ROI projection
        rgbd_ref = ep.device.observe().rgbd
        raw_frames = ep.memory_buffer.frames_in_window(-1e9, 1e9, max_frames=200, source="live")
        assert len(raw_frames) == ep.memory_buffer.raw_count >= 24

        keyframes = ep.memory_buffer.select_keyframes(max_frames=24, source="live")
        kf_by_ts = {round(f.timestamp_s, 3): f for f in keyframes}
        raw_by_ts = {round(f.timestamp_s, 3): f for f in raw_frames}

        # 1. Each object must be clearly visible inside its open drawer before extraction
        for open_ev in hint["open_drawer_events"]:
            ts = round(float(open_ev["timestamp_s"]), 3)
            tray_xy = (float(open_ev["open_tray_xy"][0]), float(open_ev["open_tray_xy"][1]))
            obj_name = str(open_ev["obj_name"])
            assert ts in raw_by_ts
            assert ts in kf_by_ts, f"seed={seed} open drawer frame t={ts}s dropped from 24 keyframes"
            px_raw = _count_object_pixels_in_roi(raw_by_ts[ts].rgb, rgbd_ref, tray_xy, 0.048, obj_name)
            assert px_raw >= 35, f"seed={seed} {obj_name} occluded in open drawer t={ts}s (px={px_raw})"

        # 2. Each discrete use event on central use_pad must be clearly visible across its 1.0 s (2-frame) hold
        pad_xy = (float(hint["use_pad_xy"][0]), float(hint["use_pad_xy"][1]))
        for use_ev in hint["use_events"]:
            t_hold = [round(float(t), 3) for t in use_ev["pad_timestamps_s"]]
            obj_name = str(use_ev["obj_name"])
            assert len(t_hold) == 2
            for ts in t_hold:
                px_pad = _count_object_pixels_in_roi(raw_by_ts[ts].rgb, rgbd_ref, pad_xy, 0.042, obj_name)
                assert px_pad >= 35, f"seed={seed} {obj_name} occluded on use_pad t={ts}s (px={px_pad})"
            assert any(ts in kf_by_ts for ts in t_hold), (
                f"seed={seed} use event {obj_name} @ {t_hold} missing from 24 keyframes"
            )

    assert seen_targets == {1, 2, 3}


def test_drawer_memory_multihop_rejects_wrong_drawer_and_unclosed_drawer():
    bench = DrawerMemoryBenchmark(variant="drawer_multihop")
    # Case A: Place target object into the WRONG drawer and close -> must fail grader
    ep_wrong = bench.setup_episode(seed=3)
    assert not ep_wrong.grade_fn().passed
    obs = ep_wrong.device.observe()
    hint = ep_wrong.oracle_hint_fn()
    target_obj_xy = np.array(hint["target_obj_xy"])
    target_drawer = hint["target_drawer"]
    wrong_item = next(it for it in hint["items"] if it["drawer_name"] != target_drawer)
    wrong_handle_xy = np.array(wrong_item["handle_xy"])

    h_wrong = min(
        [o for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - wrong_handle_xy)),
    )
    assert ep_wrong.device.open_drawer(target_id=h_wrong.mark_id, obs=obs).success
    obs2 = ep_wrong.device.observe()
    o_det = min(
        [o for o, d in zip(obs2.som_objects, obs2.som_detections) if d.get("kind") != "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_obj_xy)),
    )
    assert ep_wrong.device.pick(target_id=o_det.mark_id, obs=obs2).success
    obs3 = ep_wrong.device.observe()
    assert ep_wrong.device.place(box_yxyx=wrong_item["open_tray_box_yxyx"], obs=obs3).success
    obs4 = ep_wrong.device.observe()
    h_wrong_open = min(
        [o for o, d in zip(obs4.som_objects, obs4.som_detections) if d.get("kind") == "handle"],
        key=lambda o: abs(o.center_xyz[1] - wrong_handle_xy[1]),
    )
    assert ep_wrong.device.close_drawer(target_id=h_wrong_open.mark_id, obs=obs4).success
    wrong_grade = ep_wrong.grade_fn()
    assert not wrong_grade.passed
    assert wrong_grade.score == 0.0
    assert wrong_grade.metrics["wrong_placements"] >= 1

    # Case B: Place target object into CORRECT drawer but leave drawer OPEN -> must fail grader
    ep_open = bench.setup_episode(seed=3)
    obs_b1 = ep_open.device.observe()
    hint_b = ep_open.oracle_hint_fn()
    t_obj_xy = np.array(hint_b["target_obj_xy"])
    t_handle_xy = np.array(hint_b["target_handle_xy"])
    h_corr = min(
        [o for o, d in zip(obs_b1.som_objects, obs_b1.som_detections) if d.get("kind") == "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - t_handle_xy)),
    )
    assert ep_open.device.open_drawer(target_id=h_corr.mark_id, obs=obs_b1).success
    obs_b2 = ep_open.device.observe()
    o_corr = min(
        [o for o, d in zip(obs_b2.som_objects, obs_b2.som_detections) if d.get("kind") != "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - t_obj_xy)),
    )
    assert ep_open.device.pick(target_id=o_corr.mark_id, obs=obs_b2).success
    obs_b3 = ep_open.device.observe()
    assert ep_open.device.place(box_yxyx=hint_b["target_open_tray_box_yxyx"], obs=obs_b3).success
    unclosed_grade = ep_open.grade_fn()
    assert not unclosed_grade.passed
    assert unclosed_grade.metrics["in_target_drawer"] is True
    assert unclosed_grade.metrics["drawer_qpos"][hint_b["target_drawer"]] > 0.03


def test_drawer_memory_put_away_grades_all_three_objects_and_drawers():
    bench = DrawerMemoryBenchmark(variant="drawer_put_away")
    assert bench.name == "drawer_put_away"
    ep = bench.setup_episode(seed=2)
    assert ep.task_name == "drawer_put_away"
    assert not ep.grade_fn().passed

    hint = ep.oracle_hint_fn()
    assert len(hint["target_items"]) == 3

    for idx, item in enumerate(hint["target_items"]):
        obj_xy = np.array(item["obj_xy"])
        handle_xy = np.array(item["handle_xy"])
        obs = ep.device.observe()
        h_det = min(
            [o for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"],
            key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - handle_xy)),
        )
        assert ep.device.open_drawer(target_id=h_det.mark_id, obs=obs).success

        obs2 = ep.device.observe()
        o_det = min(
            [o for o, d in zip(obs2.som_objects, obs2.som_detections) if d.get("kind") != "handle"],
            key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - obj_xy)),
        )
        assert ep.device.pick(target_id=o_det.mark_id, obs=obs2).success

        obs3 = ep.device.observe()
        assert ep.device.place(box_yxyx=item["open_tray_box_yxyx"], obs=obs3).success

        if idx < 2:
            obs4 = ep.device.observe()
            h_open = min(
                [o for o, d in zip(obs4.som_objects, obs4.som_detections) if d.get("kind") == "handle"],
                key=lambda o: abs(o.center_xyz[1] - handle_xy[1]),
            )
            assert ep.device.close_drawer(target_id=h_open.mark_id, obs=obs4).success
        else:
            # Before closing the final 3rd drawer, grader must still reject
            partial_grade = ep.grade_fn()
            assert not partial_grade.passed
            obs4 = ep.device.observe()
            h_open = min(
                [o for o, d in zip(obs4.som_objects, obs4.som_detections) if d.get("kind") == "handle"],
                key=lambda o: abs(o.center_xyz[1] - handle_xy[1]),
            )
            assert ep.device.close_drawer(target_id=h_open.mark_id, obs=obs4).success

    final_grade = ep.grade_fn()
    assert final_grade.passed, final_grade.reason
    assert final_grade.score == 1.0
    assert final_grade.metrics["wrong_placements"] == 0
    for dname in ("left", "center", "right"):
        assert final_grade.metrics["drawer_qpos"][dname] <= 0.03


def test_video_sorting_loads_demo_prompt_and_grades_seen_plus_ood_items():
    bench = VideoSortingBenchmark()
    ep = bench.setup_episode(seed=5)
    demo_kfs = ep.memory_buffer.select_keyframes(max_frames=20, source="video_prompt")
    assert len(demo_kfs) >= 6
    obs = ep.device.observe()
    # 5 tabletop objects + 2 bins visible
    assert len(obs.som_detections) >= 5

    # Physically place all 5 objects into their ground-truth target bins strictly inside this test
    hint = ep.oracle_hint_fn()
    for item in hint["items"]:
        obs_cur = ep.device.observe()
        obj_xy = np.array(item["xy"])
        o_det = min(obs_cur.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - obj_xy)))
        assert ep.device.pick(target_id=o_det.mark_id, obs=obs_cur).success
        obs_after = ep.device.observe()
        assert ep.device.place(box_yxyx=item["target_bin_box_yxyx"], obs=obs_after).success

    post = ep.grade_fn()
    assert post.passed, post.reason
    assert post.metrics["total_correct"] == 5
    assert post.metrics["ood_correct"] == 2


def _count_roi_hue_pixels(
    rgb: np.ndarray,
    rgbd,
    center_xy: tuple[float, float],
    half_xy: float,
    color_tag: str,
) -> int:
    """Count pixels of ``color_tag`` inside a projected tabletop ROI."""
    pts = np.array(
        [
            [center_xy[0] + sx * half_xy, center_xy[1] + sy * half_xy, z]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for z in (0.0, 0.065)
        ],
        dtype=np.float64,
    )
    vn, un, in_front = project_world_points_to_image(rgbd, pts)
    assert np.all(in_front)
    h_img, w_img = rgb.shape[:2]
    r0 = max(0, int(np.floor(float(np.min(vn)) * h_img)))
    r1 = min(h_img, int(np.ceil(float(np.max(vn)) * h_img)))
    c0 = max(0, int(np.floor(float(np.min(un)) * w_img)))
    c1 = min(w_img, int(np.ceil(float(np.max(un)) * w_img)))
    patch = rgb[r0:r1, c0:c1]
    if patch.size == 0:
        return 0
    r = patch[:, :, 0].astype(np.int32)
    g = patch[:, :, 1].astype(np.int32)
    b = patch[:, :, 2].astype(np.int32)
    if color_tag == "red":
        mask = (r > 150) & (g < 85) & (b < 85)
    elif color_tag == "blue":
        mask = (b > 150) & (r < 85) & (g < 135)
    elif color_tag == "orange":
        mask = (r > 160) & (g >= 60) & (g < 140) & (b < 60)
    elif color_tag == "teal":
        mask = (g > 125) & (b > 145) & (r < 75)
    elif color_tag == "yellow":
        mask = (r > 165) & (g > 140) & (b < 60)
    elif color_tag == "purple":
        mask = (r > 95) & (b > 145) & (g < 90)
    else:
        raise ValueError(f"Unknown color_tag {color_tag!r}")
    return int(np.count_nonzero(mask))


def test_video_sorting_som_no_false_handles_zero_cheat_and_real_mp4(tmp_path: Path):
    bench = VideoSortingBenchmark()
    assert bench.name == "video_sorting"

    seen_rules: set[str] = set()
    for seed in range(6):
        ep_s = bench.setup_episode(seed=seed)
        seen_rules.add(ep_s.oracle_hint_fn()["rule"])
    assert seen_rules == {"color_family", "shape_tall_vs_flat"}

    for rule in ("color_family", "shape_tall_vs_flat"):
        rb = VideoSortingBenchmark(rule=rule)
        ep = rb.setup_episode(seed=2)
        assert ep.task_name == "video_sorting"
        assert ep.seed == 2
        prompt_l = ep.task_prompt.lower()
        for leak in ("color_family", "shape_tall_vs_flat", "warm", "cool", "tall", "cylinder", "flat"):
            assert leak not in prompt_l, f"Prompt leaked hidden rule term {leak!r}: {ep.task_prompt}"

        for forbidden in sorted(_FORBIDDEN_SIM_ATTRS) + ["custom_xpos", "bin_geom_id"]:
            with pytest.raises(PermissionError):
                getattr(ep.device, forbidden)

        assert 16 <= len(ep.demo_frames) <= 20
        assert ep.memory_buffer.raw_count == len(ep.demo_frames)
        live_rgb = ep.render_frame_fn()
        assert live_rgb.shape == ep.demo_frames[0].shape
        assert live_rgb.dtype == np.uint8

        obs = ep.device.observe()
        assert obs.aux_rgb is not None
        assert extract_handle_som_detections(obs.rgbd, ep.device.boundary.get_proprioception()) == []
        assert all(d.get("kind") != "handle" for d in obs.som_detections), obs.som_detections

        container_dets = [(o, d) for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "container"]
        obj_dets = [(o, d) for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "object"]
        assert len(container_dets) == 2, f"Expected 2 bins, got {obs.som_detections}"
        assert len(obj_dets) == 5, f"Expected 5 tabletop objects, got {obs.som_detections}"

        hint = ep.oracle_hint_fn()
        assert hint["rule"] == rule
        assert len(hint["seen_names"]) == 3
        assert len(hint["ood_names"]) == 2
        assert set(hint["seen_names"]).isdisjoint(set(hint["ood_names"]))
        for item in hint["items"]:
            xy = np.array(item["xy"])
            assert 0.33 <= xy[0] <= 0.45 and -0.25 <= xy[1] <= 0.25
            matched = [o for o, _ in obj_dets if float(np.linalg.norm(o.center_xyz[:2] - xy)) < 0.035]
            assert len(matched) == 1, f"{item['name']} missing clean SoM detection at {xy}"

        # Verify demo frames show 3 seen items clearly (unoccluded by proxy_hand) & end inside bins
        demo_raw = ep.memory_buffer.frames_in_window(-1e9, 1e9, max_frames=32, source="video_prompt")
        assert len(demo_raw) == len(ep.demo_frames)
        assert all(f.source == "video_prompt" for f in demo_raw)
        demo_kfs = ep.memory_buffer.select_keyframes(max_frames=20, source="video_prompt")
        assert len(demo_kfs) >= 10

        for d_item in hint["demo_items"]:
            color_tag = str(d_item["color_tag"])
            start_xy = (float(d_item["start_xy"][0]), float(d_item["start_xy"][1]))
            bin_drop_xy = (float(d_item["bin_drop_xy"][0]), float(d_item["bin_drop_xy"][1]))
            t_start = round(float(d_item["start_visible_ts"]), 3)
            t_placed = round(float(d_item["placed_ts"]), 3)
            raw_by_ts = {round(f.timestamp_s, 3): f for f in demo_raw}
            assert _count_roi_hue_pixels(raw_by_ts[t_start].rgb, obs.rgbd, start_xy, 0.042, color_tag) >= 25
            assert _count_roi_hue_pixels(raw_by_ts[t_placed].rgb, obs.rgbd, bin_drop_xy, 0.042, color_tag) >= 25
            assert _count_roi_hue_pixels(demo_raw[-1].rgb, obs.rgbd, bin_drop_xy, 0.042, color_tag) >= 25

    # Verify real .mp4 video_prompt_path ingestion into source="video_prompt"
    frames_dir = tmp_path / "demo_mp4_src"
    frames_dir.mkdir()
    src_ep = VideoSortingBenchmark(rule="color_family").setup_episode(seed=1)
    for idx, frame_rgb in enumerate(src_ep.demo_frames):
        Image.fromarray(frame_rgb).save(frames_dir / f"frame_{idx:03d}.png")
    mp4_path = tmp_path / "sorting_prompt.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "2",
            "-i",
            str(frames_dir / "frame_%03d.png"),
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )
    ep_mp4 = VideoSortingBenchmark(rule="color_family").setup_episode(seed=1, video_prompt_path=mp4_path)
    mp4_kfs = ep_mp4.memory_buffer.select_keyframes(max_frames=32, source="video_prompt")
    assert len(mp4_kfs) >= 6
    assert all(f.source == "video_prompt" for f in mp4_kfs)
    assert ep_mp4.memory_buffer.raw_count == len(ep_mp4.demo_frames)


def test_video_sorting_alternate_rule_physical_ood_and_wrong_ood_rejection():
    seed_default_rule = VideoSortingBenchmark().setup_episode(seed=5).oracle_hint_fn()["rule"]
    alt_rule = "shape_tall_vs_flat" if seed_default_rule == "color_family" else "color_family"

    # Case A: Wrong OOD placement (even with 4/5 total correct -> ood_correct=1 -> MUST fail!)
    bench_alt = VideoSortingBenchmark(rule=alt_rule)
    ep_wrong_ood = bench_alt.setup_episode(seed=4)
    assert not ep_wrong_ood.grade_fn().passed
    hint_w = ep_wrong_ood.oracle_hint_fn()
    seen_items = [it for it in hint_w["items"] if not it["is_ood"]]
    ood_items = [it for it in hint_w["items"] if it["is_ood"]]
    assert len(seen_items) == 3 and len(ood_items) == 2

    for idx, item in enumerate(seen_items + ood_items):
        obs_cur = ep_wrong_ood.device.observe()
        obj_xy = np.array(item["xy"])
        o_det = min(obs_cur.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - obj_xy)))
        assert ep_wrong_ood.device.pick(target_id=o_det.mark_id, obs=obs_cur).success
        obs_after = ep_wrong_ood.device.observe()
        # Deliberately misplace the final OOD item into the opposite bin
        if item is ood_items[-1]:
            other_bin = "right_bin" if item["target_bin"] == "left_bin" else "left_bin"
            box = hint_w["bin_boxes_yxyx"][other_bin]
        else:
            box = item["target_bin_box_yxyx"]
        assert ep_wrong_ood.device.place(box_yxyx=box, obs=obs_after).success

    wrong_post = ep_wrong_ood.grade_fn()
    assert not wrong_post.passed
    assert wrong_post.metrics["total_correct"] == 4
    assert wrong_post.metrics["ood_correct"] == 1
    assert wrong_post.score < 1.0

    # Case B: Full 5/5 correct on alternate rule -> MUST pass with total_correct=5, ood_correct=2
    ep_ok = bench_alt.setup_episode(seed=4)
    hint_ok = ep_ok.oracle_hint_fn()
    for item in hint_ok["items"]:
        obs_cur = ep_ok.device.observe()
        obj_xy = np.array(item["xy"])
        o_det = min(obs_cur.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - obj_xy)))
        assert ep_ok.device.pick(target_id=o_det.mark_id, obs=obs_cur).success
        obs_after = ep_ok.device.observe()
        assert ep_ok.device.place(box_yxyx=item["target_bin_box_yxyx"], obs=obs_after).success

    ok_post = ep_ok.grade_fn()
    assert ok_post.passed, ok_post.reason
    assert ok_post.metrics["total_correct"] == 5
    assert ok_post.metrics["ood_correct"] == 2
    assert ok_post.score == 1.0


def test_mobile_zones_enforces_partial_observability_and_retains_object_during_drive():
    bench = MobileZonesBenchmark()
    ep = bench.setup_episode(seed=11)
    zones_seen = {f.zone_id for f in ep.memory_buffer.select_keyframes(max_frames=32, source="live")}
    assert zones_seen == {"station_a", "station_b"}

    # Test starts at station_b; camera MUST only see station_b (no drawer handles visible!)
    obs_b = ep.device.observe()
    assert obs_b.zone_id == "station_b"
    assert len([d for d in obs_b.som_detections if d.get("kind") == "handle"]) == 0

    hint = ep.oracle_hint_fn()
    target_xy = np.array(hint["station_b_obj_xy"])
    o_det = min(obs_b.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_xy)))
    assert ep.device.pick(target_id=o_det.mark_id, obs=obs_b).success

    # Drive 2.0 m to station_a while physically holding the object in the gripper
    nav_res = ep.device.navigate_zone("station_a")
    assert nav_res.success, nav_res.message
    obs_a = ep.device.observe()
    assert obs_a.zone_id == "station_a"
    assert obs_a.proprio_summary["holding_likely"] is True

    # Stage held item on station_a staging pad, open origin drawer, place inside, and close drawer
    assert ep.device.place(box_yxyx=hint["station_a_staging_box_yxyx"], obs=obs_a).success
    obs_a2 = ep.device.observe()
    h_xy = np.array(hint["station_a_handle_xy"])
    h_det = min([o for o, d in zip(obs_a2.som_objects, obs_a2.som_detections) if d.get("kind") == "handle"],
                key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - h_xy)))
    assert ep.device.open_drawer(target_id=h_det.mark_id, obs=obs_a2).success

    obs_a3 = ep.device.observe()
    staged_xy = np.array(hint["station_a_staging_xy"])
    o_det2 = min([o for o, d in zip(obs_a3.som_objects, obs_a3.som_detections) if d.get("kind") != "handle"],
                 key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - staged_xy)))
    assert ep.device.pick(target_id=o_det2.mark_id, obs=obs_a3).success

    obs_a4 = ep.device.observe()
    assert ep.device.place(box_yxyx=hint["station_a_open_tray_box_yxyx"], obs=obs_a4).success

    obs_a5 = ep.device.observe()
    h_det_open = min([o for o, d in zip(obs_a5.som_objects, obs_a5.som_detections) if d.get("kind") == "handle"],
                     key=lambda o: abs(o.center_xyz[1] - h_xy[1]))
    assert ep.device.close_drawer(target_id=h_det_open.mark_id, obs=obs_a5).success

    post = ep.grade_fn()
    assert post.passed, post.reason


def test_mobile_zones_partial_observability_zero_cheat_and_memory_visibility(tmp_path: Path):
    bench = MobileZonesBenchmark()
    assert bench.name == "mobile_zones"

    with pytest.raises(TypeError):
        MobileMuJoCoDevice("not_a_boundary")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MobileRobotSensorBoundary("not_an_env")  # type: ignore[arg-type]

    seen_drawers: set[str] = set()
    seen_objs: set[str] = set()
    for seed in (0, 1, 2):
        ep = bench.setup_episode(seed=seed)
        assert ep.task_name == "mobile_zones"
        assert ep.seed == seed
        assert len(ep.demo_frames) == ep.memory_buffer.raw_count >= 8
        live_rgb = ep.render_frame_fn()
        assert live_rgb.shape == ep.demo_frames[0].shape
        assert live_rgb.dtype == np.uint8

        hint = ep.oracle_hint_fn()
        target_obj = str(hint["target_obj"])
        target_drawer = str(hint["target_drawer"])
        seen_objs.add(target_obj)
        seen_drawers.add(target_drawer)
        assert target_obj not in ep.task_prompt.lower()
        assert "origin drawer" in ep.task_prompt.lower() or "original drawer" in ep.task_prompt.lower()

        # Verify zero-cheat boundary on both device and mobile boundary
        for target_obj_guard in (ep.device, ep.device.boundary):
            for forbidden in sorted(_FORBIDDEN_SIM_ATTRS) + ["custom_xpos", "base_geom_id"]:
                with pytest.raises(PermissionError):
                    getattr(target_obj_guard, forbidden)
            with pytest.raises(AttributeError):
                getattr(target_obj_guard, "nonexistent_mobile_field")

        # At station_b, both overhead and front cameras MUST be completely blind to station_a
        obs_b = ep.device.observe()
        assert obs_b.zone_id == "station_b"
        assert obs_b.available_zones == ("station_a", "station_b")
        pts_b = obs_b.rgbd.points_world[obs_b.rgbd.valid_mask]
        assert pts_b.shape[0] > 0 and float(np.min(pts_b[:, 1])) > 1.0
        front_b = ep.device.boundary.capture_rgbd("front_cam", 160, 120)
        fpts_b = front_b.points_world[front_b.valid_mask]
        assert fpts_b.shape[0] > 0 and float(np.min(fpts_b[:, 1])) > 1.0
        assert [d for d in obs_b.som_detections if d.get("kind") == "handle"] == []
        for oname, oxy in hint["station_b_objects_xy"].items():
            matched = [o for o in obs_b.som_objects if float(np.linalg.norm(o.center_xyz[:2] - np.array(oxy))) < 0.045]
            assert len(matched) == 1, f"seed={seed} {oname} at {oxy} missing at station_b"

        # Navigate empty to station_a via execute() -> verify station_a visibility & bounds shift
        nav_a = ep.device.execute(ActionDecision(action="navigate_zone", zone_id="station_a"), obs_b)
        assert nav_a.success, nav_a.message
        assert nav_a.telemetry["peak_speed_mps"] <= 0.50
        assert ep.device.boundary.workspace_bounds[1] == pytest.approx((-0.34, 0.34), abs=0.01)

        obs_a = ep.device.observe()
        assert obs_a.zone_id == "station_a"
        pts_a = obs_a.rgbd.points_world[obs_a.rgbd.valid_mask]
        assert pts_a.shape[0] > 0 and float(np.max(pts_a[:, 1])) < 1.0
        front_a = ep.device.boundary.capture_rgbd("front_cam", 160, 120)
        fpts_a = front_a.points_world[front_a.valid_mask]
        assert fpts_a.shape[0] > 0 and float(np.max(fpts_a[:, 1])) < 1.65

        handle_ys = sorted(float(o.center_xyz[1]) for o, d in zip(obs_a.som_objects, obs_a.som_detections) if d.get("kind") == "handle")
        assert len(handle_ys) == 2
        assert handle_ys[0] == pytest.approx(-0.16, abs=0.025)
        assert handle_ys[1] == pytest.approx(0.16, abs=0.025)

        # Verify keyframe memory shows target object inside station_a open drawer and on station_b desk
        raw_frames = ep.memory_buffer.frames_in_window(-1e9, 1e9, max_frames=64, source="live")
        raw_by_ts = {round(f.timestamp_s, 3): f for f in raw_frames}
        kf_by_ts = {round(f.timestamp_s, 3): f for f in ep.memory_buffer.select_keyframes(max_frames=32, source="live")}
        t_open = round(float(hint["station_a_reveal_ts"]), 3)
        t_b = round(float(hint["station_b_final_ts"]), 3)
        assert t_open in kf_by_ts and kf_by_ts[t_open].zone_id == "station_a"
        assert t_b in kf_by_ts and kf_by_ts[t_b].zone_id == "station_b"
        tray_xy = (float(hint["station_a_open_reveal_xy"][0]), float(hint["station_a_open_reveal_xy"][1]))
        b_xy = (float(hint["station_b_obj_xy"][0]), float(hint["station_b_obj_xy"][1]))
        assert _count_object_pixels_in_roi(raw_by_ts[t_open].rgb, obs_a.rgbd, tray_xy, 0.048, target_obj) >= 35
        assert _count_object_pixels_in_roi(raw_by_ts[t_b].rgb, obs_b.rgbd, b_xy, 0.048, target_obj) >= 35

        bad_nav = ep.device.navigate_zone("station_z")
        assert bad_nav.success is False and bad_nav.event == "EVENT_INVALID_ACTION"
        same_nav = ep.device.navigate_zone("station_a")
        assert same_nav.success is True and same_nav.steps_taken == 0

    assert seen_drawers == {"left", "right"}
    assert seen_objs == {"red_cube", "blue_cylinder", "yellow_block"}

    # Verify video_prompt_path ingestion works cleanly alongside live patrol memory
    frames_dir = tmp_path / "mobile_prompt_src"
    frames_dir.mkdir()
    src_ep = bench.setup_episode(seed=0)
    for idx, frame_rgb in enumerate(src_ep.demo_frames[:4]):
        Image.fromarray(frame_rgb).save(frames_dir / f"f_{idx:03d}.png")
    mp4 = tmp_path / "mobile_prompt.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "2", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
        capture_output=True,
    )
    ep_vp = bench.setup_episode(seed=0, video_prompt_path=mp4)
    assert len(ep_vp.memory_buffer.select_keyframes(max_frames=16, source="video_prompt")) >= 2
    assert {f.zone_id for f in ep_vp.memory_buffer.select_keyframes(max_frames=32, source="live")} == {"station_a", "station_b"}


def test_mobile_zones_rejects_wrong_drawer_and_unclosed_drawer():
    bench = MobileZonesBenchmark()
    # Seed 0 selects yellow_block -> right drawer (also covering right-drawer & yellow_block end-to-end).
    ep = bench.setup_episode(seed=0)
    assert not ep.grade_fn().passed
    hint = ep.oracle_hint_fn()
    assert hint["target_drawer"] == "right"

    obs_b = ep.device.observe()
    target_xy = np.array(hint["station_b_obj_xy"])
    o_det = min(obs_b.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_xy)))
    assert ep.device.pick(target_id=o_det.mark_id, obs=obs_b).success

    nav_res = ep.device.navigate_zone("station_a")
    assert nav_res.success, nav_res.message
    assert nav_res.telemetry["peak_speed_mps"] <= 0.50

    obs_a = ep.device.observe()
    assert obs_a.proprio_summary["holding_likely"] is True
    assert ep.device.place(box_yxyx=hint["station_a_staging_box_yxyx"], obs=obs_a).success

    # Case A: Open WRONG drawer, place target inside WRONG drawer, close -> MUST fail grader
    obs_a2 = ep.device.observe()
    wrong_h_xy = np.array(hint["station_a_other_handle_xy"])
    h_wrong = min(
        [o for o, d in zip(obs_a2.som_objects, obs_a2.som_detections) if d.get("kind") == "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - wrong_h_xy)),
    )
    assert ep.device.open_drawer(target_id=h_wrong.mark_id, obs=obs_a2).success
    obs_a3 = ep.device.observe()
    staged_xy = np.array(hint["station_a_staging_xy"])
    o_staged = min(
        [o for o, d in zip(obs_a3.som_objects, obs_a3.som_detections) if d.get("kind") != "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - staged_xy)),
    )
    assert ep.device.pick(target_id=o_staged.mark_id, obs=obs_a3).success
    obs_a4 = ep.device.observe()
    assert ep.device.place(box_yxyx=hint["station_a_other_open_tray_box_yxyx"], obs=obs_a4).success
    obs_a5 = ep.device.observe()
    h_wrong_open = min(
        [o for o, d in zip(obs_a5.som_objects, obs_a5.som_detections) if d.get("kind") == "handle"],
        key=lambda o: abs(o.center_xyz[1] - wrong_h_xy[1]),
    )
    assert ep.device.close_drawer(target_id=h_wrong_open.mark_id, obs=obs_a5).success

    wrong_grade = ep.grade_fn()
    assert not wrong_grade.passed
    assert wrong_grade.score == 0.0
    assert wrong_grade.metrics["wrong_placements"] >= 1

    # Case B: Fresh episode (seed=0) placed in CORRECT drawer but left OPEN -> MUST fail; then close -> MUST pass!
    ep2 = bench.setup_episode(seed=0)
    hint2 = ep2.oracle_hint_fn()
    obs2_b = ep2.device.observe()
    o2_det = min(obs2_b.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - np.array(hint2["station_b_obj_xy"]))))
    assert ep2.device.pick(target_id=o2_det.mark_id, obs=obs2_b).success
    assert ep2.device.navigate_zone("station_a").success
    obs2_a = ep2.device.observe()
    assert ep2.device.place(box_yxyx=hint2["station_a_staging_box_yxyx"], obs=obs2_a).success

    obs2_a2 = ep2.device.observe()
    corr_h_xy = np.array(hint2["station_a_handle_xy"])
    h_corr = min(
        [o for o, d in zip(obs2_a2.som_objects, obs2_a2.som_detections) if d.get("kind") == "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - corr_h_xy)),
    )
    assert ep2.device.open_drawer(target_id=h_corr.mark_id, obs=obs2_a2).success
    obs2_a3 = ep2.device.observe()
    o2_staged = min(
        [o for o, d in zip(obs2_a3.som_objects, obs2_a3.som_detections) if d.get("kind") != "handle"],
        key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - np.array(hint2["station_a_staging_xy"]))),
    )
    assert ep2.device.pick(target_id=o2_staged.mark_id, obs=obs2_a3).success
    obs2_a4 = ep2.device.observe()
    assert ep2.device.place(box_yxyx=hint2["station_a_open_tray_box_yxyx"], obs=obs2_a4).success

    unclosed_grade = ep2.grade_fn()
    assert not unclosed_grade.passed
    assert unclosed_grade.metrics["in_target_drawer"] is True
    assert unclosed_grade.metrics["drawer_qpos"][hint2["target_drawer"]] > 0.03

    obs2_a5 = ep2.device.observe()
    h_corr_open = min(
        [o for o, d in zip(obs2_a5.som_objects, obs2_a5.som_detections) if d.get("kind") == "handle"],
        key=lambda o: abs(o.center_xyz[1] - corr_h_xy[1]),
    )
    assert ep2.device.close_drawer(target_id=h_corr_open.mark_id, obs=obs2_a5).success
    final_grade = ep2.grade_fn()
    assert final_grade.passed, final_grade.reason


def test_mobile_zones_aux_fusion_and_esdf_shift_at_station_b():
    bench = MobileZonesBenchmark()
    ep = bench.setup_episode(seed=0)

    obs_b = ep.device.observe()
    proprio_b = ep.device.boundary.get_proprioception()
    aux_rgb_b, aux_fg_pts_b = ep.device._capture_aux(proprio_b)
    assert aux_rgb_b is not None
    assert aux_fg_pts_b is not None
    assert aux_fg_pts_b.shape[0] > 50
    assert float(np.mean(aux_fg_pts_b[:, 1])) == pytest.approx(2.0, abs=0.35)

    _obbs_b, esdf_b = ep.device.synthesizer.extract_scene_obbs_and_esdf(
        obs_b.rgbd,
        proprio_b,
        extra_points_world=aux_fg_pts_b,
    )
    assert isinstance(esdf_b, VoxelESDF3D)
    assert int(np.count_nonzero(esdf_b.occ)) > 20
    assert float(esdf_b.origin[1]) > 1.0
    assert float(esdf_b.max_corner[1]) > 2.4

    nav_a = ep.device.navigate_zone("station_a")
    assert nav_a.success, nav_a.message
    obs_a = ep.device.observe()
    proprio_a = ep.device.boundary.get_proprioception()
    _aux_rgb_a, aux_fg_pts_a = ep.device._capture_aux(proprio_a)
    assert aux_fg_pts_a is not None
    assert aux_fg_pts_a.shape[0] > 50
    _obbs_a, esdf_a = ep.device.synthesizer.extract_scene_obbs_and_esdf(
        obs_a.rgbd,
        proprio_a,
        extra_points_world=aux_fg_pts_a,
    )
    assert isinstance(esdf_a, VoxelESDF3D)
    assert int(np.count_nonzero(esdf_a.occ)) > 20
    assert float(esdf_a.origin[1]) < 0.0


def test_mobile_zones_pre_drive_lift_abort_and_full_slip_cleanup(monkeypatch):
    bench = MobileZonesBenchmark()
    ep = bench.setup_episode(seed=0)
    prim = ep.device.primitives
    st_base = ep.device.boundary.get_proprioception()

    def _populate_held_state() -> None:
        prim._held_grip_half_m = 0.012
        prim._estimated_payload_n = 1.4
        prim._last_grasp_affordance = "top_grasp"
        prim._held_handle_axis_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        prim._held_bottom_offset_m = 0.025
        prim._held_obj_center_offset_local = np.array([0.005, -0.004, 0.01], dtype=np.float64)
        prim._held_payload_local_spheres = [(np.zeros(3, dtype=np.float64), 0.03)]
        prim._held_obj_points_world = np.ones((8, 3), dtype=np.float64)

    low_pos = np.array([float(st_base.ee_pos[0]), float(st_base.ee_pos[1]), float(prim._table_z) + 0.03])
    st_held_low = replace(st_base, ee_pos=low_pos, finger_width_m=0.028)
    nav_called = False

    def _forbid_boundary_nav(*args, **kwargs):
        nonlocal nav_called
        nav_called = True
        return {"success": True}

    _populate_held_state()
    monkeypatch.setattr(ep.device.boundary, "get_proprioception", lambda **kw: st_held_low)
    monkeypatch.setattr(ep.device.boundary, "navigate_zone", _forbid_boundary_nav)
    monkeypatch.setattr(
        prim,
        "_harmonic_transit",
        lambda *args, **kwargs: (PhysicalEvent.EVENT_UNEXPECTED_CONTACT, st_held_low, None, 18.0, 42),
    )

    abort_res = ep.device.navigate_zone("station_a")
    assert not abort_res.success
    assert abort_res.event == PhysicalEvent.EVENT_UNEXPECTED_CONTACT.value
    assert not nav_called
    assert prim._estimated_payload_n == pytest.approx(1.4)

    monkeypatch.setattr(
        prim,
        "_harmonic_transit",
        lambda *args, **kwargs: (PhysicalEvent.EVENT_SLIP, replace(st_held_low, finger_width_m=0.001), None, 0.5, 19),
    )
    slip_lift_res = ep.device.navigate_zone("station_a")
    assert not slip_lift_res.success
    assert slip_lift_res.event == PhysicalEvent.EVENT_SLIP.value
    assert not nav_called
    def _assert_held_state_cleared() -> None:
        assert prim._held_grip_half_m == pytest.approx(0.04)
        assert prim._estimated_payload_n == pytest.approx(0.0)
        assert prim._last_grasp_affordance == ""
        assert prim._held_handle_axis_local is None
        assert prim._held_bottom_offset_m == pytest.approx(0.0)
        assert np.allclose(prim._held_obj_center_offset_local, 0.0)
        assert prim._held_payload_local_spheres == []
        assert prim._held_obj_points_world is None

    _assert_held_state_cleared()

    # Also verify boundary drive slip clears all 8 held-state attributes when pre-drive lift succeeds.
    _populate_held_state()
    st_high = replace(
        st_base,
        ee_pos=np.array([float(st_base.ee_pos[0]), float(st_base.ee_pos[1]), float(prim._table_z) + 0.28]),
        finger_width_m=0.028,
    )
    monkeypatch.setattr(ep.device.boundary, "get_proprioception", lambda **kw: st_high)
    monkeypatch.setattr(
        ep.device.boundary,
        "navigate_zone",
        lambda *args, **kwargs: {
            "success": False,
            "event": PhysicalEvent.EVENT_SLIP.value,
            "message": "Simulated carry slip during drive.",
            "steps_taken": 50,
        },
    )
    drive_slip_res = ep.device.navigate_zone("station_a")
    assert not drive_slip_res.success
    assert drive_slip_res.event == PhysicalEvent.EVENT_SLIP.value
    _assert_held_state_cleared()
