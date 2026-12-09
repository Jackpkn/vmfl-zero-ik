from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
import pytest

from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.rgbd_affordance import TablePlane
from vmfl_v2.sensor_boundary import (
    RealRobotSensorBoundary,
    SanitizedRGBDFrame,
    _FORBIDDEN_SIM_ATTRS,
    project_world_points_to_image,
)
from mem_robot.reasoner.memory_reasoner import ActionDecision
from mem_robot.devices.base import ActionResult, DeviceObservation, RobotWorkspaceDevice
from mem_robot.devices.mujoco_device import (
    MuJoCoWorkspaceDevice,
    extract_handle_som_detections,
)
from mem_robot.devices.video_replay import main as video_replay_main, run_video_replay


def _make_overhead_rgbd(
    *,
    width: int = 240,
    height: int = 180,
    table_z: float = 0.0,
) -> SanitizedRGBDFrame:
    """Build a calibrated synthetic overhead RGB-D frame for pure-perception tests."""
    cam_pos = np.array([0.50, 0.0, 1.20], dtype=np.float64)
    # Camera looks straight down (-Z), +u = +Y, +v = +X (matching overhead workspace)
    cam_mat = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    fovy_deg = 45.0
    half_h = math.tan(0.5 * math.radians(fovy_deg))
    half_w = half_h * (width / height)

    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    v = (np.arange(height, dtype=np.float64) + 0.5) / height
    uu, vv = np.meshgrid(u, v)
    x_cam = (uu - 0.5) * (2.0 * half_w)
    y_cam = (0.5 - vv) * (2.0 * half_h)
    z_cam = -np.ones_like(x_cam)
    rays_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    rays_w = rays_cam @ cam_mat.T
    t_hit = (table_z - cam_pos[2]) / rays_w[:, :, 2]
    pts_w = cam_pos[None, None, :] + t_hit[:, :, None] * rays_w
    depth = t_hit * np.linalg.norm(rays_cam, axis=-1)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    valid = np.ones((height, width), dtype=bool)
    return SanitizedRGBDFrame(
        rgb=rgb,
        depth=depth,
        points_world=pts_w,
        valid_mask=valid,
        cam_pos=cam_pos,
        cam_mat=cam_mat,
        fovy_deg=fovy_deg,
        camera_name="overhead_cam",
        timestamp_s=0.0,
    )


def _paint_box_patch(
    rgbd: SanitizedRGBDFrame,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_height: float,
    color_rgb: tuple[int, int, int],
) -> None:
    pts = rgbd.points_world
    mask = (
        (pts[:, :, 0] >= x_range[0])
        & (pts[:, :, 0] <= x_range[1])
        & (pts[:, :, 1] >= y_range[0])
        & (pts[:, :, 1] <= y_range[1])
    )
    rgbd.rgb[mask] = np.array(color_rgb, dtype=np.uint8)
    rgbd.points_world[mask, 2] = z_height
    rgbd.depth[mask] = rgbd.cam_pos[2] - z_height


def _world_box_yxyx(rgbd: SanitizedRGBDFrame, center_xyz: np.ndarray, half_xyz: tuple[float, float, float]) -> list[float]:
    hx, hy, hz = half_xyz
    corners = center_xyz[None, :] + np.array(
        [
            [sx * hx, sy * hy, sz * hz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    vn, un, _ = project_world_points_to_image(rgbd, corners)
    return [
        float(np.clip(np.min(vn) * 1000.0 - 10.0, 0.0, 999.0)),
        float(np.clip(np.min(un) * 1000.0 - 10.0, 0.0, 999.0)),
        float(np.clip(np.max(vn) * 1000.0 + 10.0, 1.0, 1000.0)),
        float(np.clip(np.max(un) * 1000.0 + 10.0, 1.0, 1000.0)),
    ]


def test_mujoco_device_enforces_zero_cheat_boundary_and_observes_som():
    env = SE3KitchenEnv(SE3KitchenConfig())
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    obs = dev.observe()
    assert obs.zone_id == "table"
    assert obs.annotated_rgb.shape == (180, 240, 3)
    assert len(obs.som_detections) >= 1
    assert all("id" in d and "mean_rgb" in d and "size_cm" in d for d in obs.som_detections)
    for forbidden in ("env", "model", "data", "body_pos", "geom_ids"):
        with pytest.raises(PermissionError):
            getattr(dev, forbidden)


def test_video_replay_real_mp4_offline_with_mock(tmp_path: Path):
    frames_dir = tmp_path / "f"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((96, 128, 3), (220 if i < 3 else 40, 80, 40 if i < 3 else 220), dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"f_{i:03d}.png")
    mp4 = tmp_path / "human_sort.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "2", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
        capture_output=True,
    )
    out = run_video_replay(
        mp4,
        "What sorting rule is shown?",
        backend="mock",
        mock_fn=lambda _sys, _blk: {
            "temporal_trace": ["t=0.0s: red item -> left bin", "t=1.5s: blue item -> right bin"],
            "memory_updates": {"rules": [{"rule_text": "warm -> left, cool -> right", "source_demo_id": "human_sort"}]},
            "action": "DONE",
        },
    )
    assert out["frames_loaded"] >= 2
    assert "warm -> left" in out["episodic_memory"]["rules"][0]["rule_text"]


def test_device_rejects_raw_env_and_blocks_all_forbidden_sim_attrs():
    env = SE3KitchenEnv(SE3KitchenConfig())
    with pytest.raises(TypeError):
        MuJoCoWorkspaceDevice(env)  # type: ignore[arg-type]

    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=160, img_height=120)
    for attr in sorted(_FORBIDDEN_SIM_ATTRS) + ["custom_xpos", "cup_geom_id"]:
        with pytest.raises(PermissionError):
            getattr(dev, attr)
    with pytest.raises(AttributeError):
        getattr(dev, "nonexistent_public_field")


def test_extract_handle_som_separates_three_brass_handles_and_rejects_large_or_low_patches():
    rgbd = _make_overhead_rgbd(width=240, height=180, table_z=0.0)
    table_plane = TablePlane(
        normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        offset=0.0,
        noise_sigma_m=0.0015,
        inlier_ratio=1.0,
    )
    # 3 compact brass drawer handles spaced 19 cm apart along Y (y = +0.19, 0.00, -0.19)
    for hy in (-0.19, 0.0, 0.19):
        _paint_box_patch(
            rgbd,
            x_range=(0.515, 0.540),
            y_range=(hy - 0.032, hy + 0.032),
            z_height=0.055,
            color_rgb=(215, 170, 50),
        )
    # Large warm-gold bowl/mat (> 9 cm) -> must NOT be classified as a handle
    _paint_box_patch(
        rgbd,
        x_range=(0.30, 0.45),
        y_range=(-0.07, 0.07),
        z_height=0.045,
        color_rgb=(215, 170, 50),
    )
    # Flat brass-colored sticker on the table (<= table_z + 0.01) -> must be ignored
    _paint_box_patch(
        rgbd,
        x_range=(0.64, 0.66),
        y_range=(-0.03, 0.03),
        z_height=0.004,
        color_rgb=(215, 170, 50),
    )

    handles = extract_handle_som_detections(rgbd, None, table_plane)
    assert len(handles) == 3, f"Expected 3 distinct handles, got {handles}"
    ys = sorted(float(h.center_xyz[1]) for h in handles)
    assert ys[0] == pytest.approx(-0.19, abs=0.02)
    assert ys[1] == pytest.approx(0.0, abs=0.02)
    assert ys[2] == pytest.approx(0.19, abs=0.02)
    assert all(float(np.max(h.extent_xyz)) <= 0.095 for h in handles)


def test_extract_handle_som_rejects_yellow_tabletop_blocks():
    rgbd = _make_overhead_rgbd(width=240, height=180, table_z=0.0)
    table_plane = TablePlane(
        normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        offset=0.0,
        noise_sigma_m=0.0015,
        inlier_ratio=1.0,
    )
    # 1 compact brass drawer handle (6.0 x 2.5 cm, z=0.055) -> must be detected
    _paint_box_patch(
        rgbd,
        x_range=(0.515, 0.540),
        y_range=(-0.030, 0.030),
        z_height=0.055,
        color_rgb=(215, 170, 50),
    )
    # Compact yellow block on table (3.6 x 3.0 cm, z=0.030) -> must NOT be detected as handle
    _paint_box_patch(
        rgbd,
        x_range=(0.300, 0.336),
        y_range=(-0.195, -0.165),
        z_height=0.030,
        color_rgb=(225, 195, 16),
    )
    # Low elongated yellow block on table (5.5 x 2.4 cm, z=0.022) -> must NOT be detected as handle
    _paint_box_patch(
        rgbd,
        x_range=(0.350, 0.405),
        y_range=(0.150, 0.174),
        z_height=0.022,
        color_rgb=(225, 195, 16),
    )

    handles = extract_handle_som_detections(rgbd, None, table_plane)
    assert len(handles) == 1, f"Expected only 1 real handle, got {handles}"
    assert float(handles[0].center_xyz[0]) == pytest.approx(0.527, abs=0.015)


def test_mujoco_device_merges_handle_som_without_id_collisions():
    env = SE3KitchenEnv(
        SE3KitchenConfig(
            bowl_pos=(0.43, 0.16),
            purple_can_pos=(0.45, -0.15),
            pitcher_pos=(0.35, -0.22),
            n_liquid_beads=0,
        )
    )
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    orig_capture = boundary.capture_rgbd

    def capture_with_brass_handles(camera_name: str = "overhead_cam", width: int = 320, height: int = 240) -> SanitizedRGBDFrame:
        frame = orig_capture(camera_name=camera_name, width=width, height=height)
        if camera_name == "overhead_cam":
            for hy in (-0.19, 0.0, 0.19):
                _paint_box_patch(
                    frame,
                    x_range=(0.560, 0.585),
                    y_range=(hy - 0.030, hy + 0.030),
                    z_height=0.056,
                    color_rgb=(220, 175, 45),
                )
        return frame

    boundary.capture_rgbd = capture_with_brass_handles  # type: ignore[method-assign]
    obs = dev.observe()
    ids = [d["id"] for d in obs.som_detections]
    obj_ids = [o.mark_id for o in obs.som_objects]
    assert ids == list(range(1, len(obs.som_detections) + 1))
    assert ids == obj_ids
    handle_dets = [d for d in obs.som_detections if d.get("kind") == "handle"]
    non_handle_dets = [d for d in obs.som_detections if d.get("kind") in ("object", "container")]
    assert len(handle_dets) == 3
    assert len(non_handle_dets) >= 1
    assert len(obs.som_detections) == len(handle_dets) + len(non_handle_dets)


def test_mujoco_device_pick_place_and_drawer_open_close_physics():
    env = SE3KitchenEnv(SE3KitchenConfig(drawer_yaw_deg=0.0, n_liquid_beads=0))
    # Clear arm away from camera view initially
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=20)
    boundary = RealRobotSensorBoundary(env)
    # SE3KitchenEnv drawer opens along -Y; verify configurable default_drawer_open_dir
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180, default_drawer_open_dir="-y")
    assert dev.default_drawer_open_dir == "-y"

    # 1. Pick red_cube by matching SoM object and place onto clear coaster spot
    obs1 = dev.observe()
    assert obs1.proprio_summary["holding_likely"] is False
    cube_xy = env.body_pos("red_cube")[:2].copy()
    cube_det = min(obs1.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - cube_xy)))
    pick_res = dev.pick(target_id=cube_det.mark_id, affordance="body_pinch", obs=obs1)
    assert pick_res.success, pick_res.message

    obs2 = dev.observe()
    assert obs2.proprio_summary["holding_likely"] is True
    target_spot = np.array([0.34, -0.22, 0.002], dtype=np.float64)
    target_box = _world_box_yxyx(obs2.rgbd, target_spot, (0.045, 0.045, 0.005))
    place_res = dev.place(box_yxyx=target_box, upright_lock=True, obs=obs2)
    assert place_res.success, place_res.message
    cube_after = env.body_pos("red_cube")
    assert float(np.linalg.norm(cube_after[:2] - target_spot[:2])) < 0.065

    # 2. Open drawer along default_drawer_open_dir (-y) then close drawer along opposite (+y)
    obs3 = dev.observe()
    assert obs3.proprio_summary["holding_likely"] is False
    handle_box = _world_box_yxyx(obs3.rgbd, env.drawer_handle_pos.copy(), (0.032, 0.015, 0.015))
    open_res = dev.open_drawer(box_yxyx=handle_box, pull_distance_m=0.14, obs=obs3)
    assert open_res.success, open_res.message
    assert env.drawer_open_m > 0.08

    obs4 = dev.observe()
    handle_box_open = _world_box_yxyx(obs4.rgbd, env.drawer_handle_pos.copy(), (0.032, 0.015, 0.015))
    close_res = dev.close_drawer(box_yxyx=handle_box_open, push_distance_m=0.14, obs=obs4)
    assert close_res.success, close_res.message
    assert env.drawer_open_m < 0.025


def test_mujoco_device_lift_cover_exposes_area_without_bumping_neighbor():
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0))
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=20)
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    assert MuJoCoWorkspaceDevice(boundary).default_drawer_open_dir == "-x"

    obs = dev.observe()
    can_start = env.body_pos("purple_can").copy()
    neighbor_start = env.body_pos("red_cube").copy()
    can_det = min(obs.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - can_start[:2])))
    res = dev.lift_cover(target_id=can_det.mark_id, lift_height_m=0.14, obs=obs)
    assert res.success, res.message

    can_end = env.body_pos("purple_can")
    neighbor_end = env.body_pos("red_cube")
    assert float(np.linalg.norm(can_end[:2] - can_start[:2])) >= 0.10
    assert float(np.linalg.norm(neighbor_end[:2] - neighbor_start[:2])) < 0.03


def test_device_execute_dispatch_and_validation_errors():
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0))
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=160, img_height=120)
    obs = dev.observe()

    done_res = dev.execute(ActionDecision(action="DONE", raw_reasoning="All complete."), obs)
    assert isinstance(done_res, ActionResult)
    assert done_res.success is True and done_res.event == "DONE"

    zoom_res = dev.execute(ActionDecision(action="inspect_memory_window", params={"t_start_s": 1.0, "t_end_s": 3.0}), obs)
    assert zoom_res.success is True and zoom_res.event == "VIRTUAL_MEMORY_ZOOM"

    bad_target = dev.execute(ActionDecision(action="pick", target_id=999), obs)
    assert bad_target.success is False and bad_target.event == "EVENT_INVALID_ACTION"

    bad_dir = dev.open_drawer(box_yxyx=[200, 200, 250, 250], direction="invalid_dir", obs=obs)
    assert bad_dir.success is False and bad_dir.event == "EVENT_INVALID_ACTION"

    bad_nav = dev.execute(ActionDecision(action="navigate_zone", zone_id="station_z"), obs)
    assert bad_nav.success is False and bad_nav.event == "EVENT_INVALID_ACTION"


def test_shifted_x_and_narrow_workspace_bounds_in_free_slot_and_lateral_spot():
    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0))
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=160, img_height=120)

    # 1. Workspace shifted along +X (and +Y), like a remote mobile station
    dev.synthesizer.workspace_xy_bounds = ((2.24, 2.74), (1.66, 2.34))
    fg_shifted = np.array([[2.50, 2.00, 0.04], [2.52, 2.02, 0.04]], dtype=np.float64)
    slot_x = dev._free_slot_in_workspace(fg_shifted, table_z=0.0, held_radius_m=0.03)
    assert slot_x.is_valid is True
    assert 2.24 <= float(slot_x.world_xyz[0]) <= 2.74
    assert 1.66 <= float(slot_x.world_xyz[1]) <= 2.34
    assert float(np.hypot(slot_x.world_xyz[0] - 2.50, slot_x.world_xyz[1] - 2.00)) >= 0.05

    lat_x = dev._choose_free_lateral_spot(
        origin_pos=np.array([2.50, 2.00, 0.04], dtype=np.float64),
        est_table_z=0.0,
        non_held_fg=fg_shifted,
    )
    assert 2.24 <= float(lat_x[0]) <= 2.74
    assert 1.66 <= float(lat_x[1]) <= 2.34
    assert float(np.hypot(lat_x[0] - 2.50, lat_x[1] - 2.00)) >= 0.12

    # 2. Narrow X bounds (span 0.08 m < 0.10 m) -> must never invert x0 >= x1 or crash
    dev.synthesizer.workspace_xy_bounds = ((0.40, 0.48), (-0.34, 0.34))
    fg_narrow = np.array([[0.44, 0.00, 0.04]], dtype=np.float64)
    slot_n = dev._free_slot_in_workspace(fg_narrow, table_z=0.0, held_radius_m=0.025)
    assert 0.40 <= float(slot_n.world_xyz[0]) <= 0.48
    assert -0.34 <= float(slot_n.world_xyz[1]) <= 0.34

    lat_n = dev._choose_free_lateral_spot(
        origin_pos=np.array([0.44, 0.00, 0.04], dtype=np.float64),
        est_table_z=0.0,
        non_held_fg=fg_narrow,
    )
    assert 0.40 <= float(lat_n[0]) <= 0.48
    assert -0.34 <= float(lat_n[1]) <= 0.34
    assert float(np.hypot(lat_n[0] - 0.44, lat_n[1] - 0.00)) >= 0.12

    # 3. Ultra-narrow bounds in BOTH X and Y (span 0.08 m x 0.08 m) -> must not crash or invert
    dev.synthesizer.workspace_xy_bounds = ((0.40, 0.48), (-0.04, 0.04))
    slot_tiny = dev._free_slot_in_workspace(fg_narrow, table_z=0.0, held_radius_m=0.025)
    assert 0.40 <= float(slot_tiny.world_xyz[0]) <= 0.48
    assert -0.04 <= float(slot_tiny.world_xyz[1]) <= 0.04

    lat_tiny = dev._choose_free_lateral_spot(
        origin_pos=np.array([0.44, 0.00, 0.04], dtype=np.float64),
        est_table_z=0.0,
        non_held_fg=fg_narrow,
    )
    assert 0.40 <= float(lat_tiny[0]) <= 0.48
    assert -0.04 <= float(lat_tiny[1]) <= 0.04


def test_mujoco_device_default_minus_x_drawer_via_execute_and_free_slot_place():
    # Rotate SE3KitchenEnv drawer -90 deg so it opens along -X (matching default_drawer_open_dir="-x")
    env = SE3KitchenEnv(
        SE3KitchenConfig(
            drawer_pos=(0.60, 0.0),
            drawer_yaw_deg=-90.0,
            divider_center=(0.68, -0.28, 0.055),
            bowl_pos=(0.45, 0.24),
            purple_can_pos=(0.48, -0.22),
            red_cube_pos=(0.35, -0.14),
            pitcher_pos=(0.35, 0.18),
            n_liquid_beads=0,
        )
    )
    env.reset(q_init=np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64), settle_steps=20)
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    assert dev.default_drawer_open_dir == "-x"

    obs1 = dev.observe()
    hbox = _world_box_yxyx(obs1.rgbd, env.drawer_handle_pos.copy(), (0.015, 0.032, 0.015))
    open_res = dev.execute(
        ActionDecision(action="open_drawer", box_yxyx=hbox, params={"pull_distance_m": 0.14}),
        obs1,
    )
    assert open_res.success, open_res.message
    assert env.drawer_open_m > 0.08

    obs2 = dev.observe()
    hbox_open = _world_box_yxyx(obs2.rgbd, env.drawer_handle_pos.copy(), (0.015, 0.032, 0.015))
    close_res = dev.execute(
        ActionDecision(action="close_drawer", box_yxyx=hbox_open, params={"push_distance_m": 0.14}),
        obs2,
    )
    assert close_res.success, close_res.message
    assert env.drawer_open_m < 0.025

    # Pick red_cube and place using use_free_slot=True via execute()
    obs3 = dev.observe()
    cube_xy = env.body_pos("red_cube")[:2].copy()
    cube_det = min(obs3.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - cube_xy)))
    assert dev.execute(ActionDecision(action="pick", target_id=cube_det.mark_id, affordance="body_pinch"), obs3).success
    obs4 = dev.observe()
    assert obs4.proprio_summary["holding_likely"] is True
    assert dev.execute(ActionDecision(action="place", params={"use_free_slot": True}), obs4).success
    obs5 = dev.observe()
    assert obs5.proprio_summary["holding_likely"] is False


def test_video_replay_cli_and_zoom_roundtrip_and_errors(tmp_path: Path, capsys):
    frames_dir = tmp_path / "f"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((64, 80, 3), i * 40, dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"f_{i:03d}.png")
    mp4 = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "2", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
        capture_output=True,
    )

    calls = {"n": 0}

    def zoom_then_done(_sys, blocks):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "temporal_trace": ["t=0.0s: checking window"],
                "action": "inspect_memory_window",
                "params": {"t_start_s": 0.0, "t_end_s": 2.0},
            }
        assert any("ZOOM FILMSTRIP" in txt and img is not None for txt, img in blocks)
        return {
            "temporal_trace": ["t=1.0s: brightness increases"],
            "memory_updates": {"rules": [{"rule_text": "bright -> right", "source_demo_id": "clip"}]},
            "action": "DONE",
        }

    out = run_video_replay(mp4, "Describe transition", backend="mock", mock_fn=zoom_then_done)
    assert calls["n"] == 2
    assert out["zoom_calls"] == 1
    assert out["action"] == "DONE"

    rc = video_replay_main(["--video", str(mp4), "--query", "Rule?", "--backend", "mock"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["frames_loaded"] >= 2
    assert captured["action"] == "DONE"

    with pytest.raises(FileNotFoundError):
        run_video_replay(tmp_path / "missing.mp4", "Rule?", backend="mock")
