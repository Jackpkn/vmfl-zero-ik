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
from mem_robot.benchmarks.shell_game import ShellGameBenchmark
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice, extract_handle_som_detections
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary, _FORBIDDEN_SIM_ATTRS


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
