from __future__ import annotations

import numpy as np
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
from mem_robot.benchmarks.shell_game import ShellGameBenchmark
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice, extract_handle_som_detections
from vmfl_v2.sensor_boundary import (
    RealRobotSensorBoundary,
    _FORBIDDEN_SIM_ATTRS,
    project_world_points_to_image,
)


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
