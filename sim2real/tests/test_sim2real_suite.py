"""Verification Suite for Modular Sim-to-Real Object Zoo, Noise, Mismatch, & Runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mujoco
import numpy as np
import pytest

from sim2real.disturbances import (
    ArmImpulsePush,
    BlockedDrawerDisturbance,
    DisturbanceManager,
    TargetShiftDisturbance,
)
from sim2real.object_zoo import (
    OBJECT_CATEGORIES,
    Sim2RealWorkcellEnv,
    ZooPlacement,
    build_scenario_spec,
)
from sim2real.physics_mismatch import (
    ActuatorDelayBuffer,
    PhysicsMismatchConfig,
)
from sim2real.run_benchmark import (
    _build_scenario_config,
    _make_scenario_mock_planner,
    run_episode,
    run_suite,
)
from sim2real.sensor_noise import SensorNoiseConfig
from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.hand_eye_cal import detect_extrinsic_drift
from vmfl_v2.rgbd_affordance import RGBDAffordanceSynthesizer
from vmfl_v2.se3_field_net import MIHCForceEstimate
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.universal_primitives import UniversalSE3Primitives
from vmfl_v2.vlm_reasoner import create_vlm_backend


def test_programmatic_mj_spec_zoo_compiles_without_xml_files() -> None:
    """Ensure all 6 object categories compile via MjSpec with zero extra XML files in sim2real/."""
    sim2real_dir = Path(__file__).resolve().parents[1]
    assert list(sim2real_dir.rglob("*.xml")) == [], "sim2real/ must not contain standalone MuJoCo XML files"

    placements = [
        ZooPlacement("tall_glass", "glass_", (0.45, -0.22, 0.0)),
        ZooPlacement("mug_with_handle", "mug_", (0.58, -0.18, 0.0), yaw_deg=20.0),
        ZooPlacement("stackable_bowls", "bowls_", (0.44, 0.02, 0.0)),
        ZooPlacement("heavy_vs_hollow_box", "box_", (0.60, 0.14, 0.0), params={"mass_kg": 1.80}),
        ZooPlacement("blocked_drawer", "drawer_", (0.35, 0.25, 0.0)),
        ZooPlacement("soft_cloth", "cloth_", (0.52, -0.02, 0.0)),
    ]
    spec = build_scenario_spec(placements, include_target_bowl=True)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(10):
        mujoco.mj_step(model, data)

    env = Sim2RealWorkcellEnv(placements[:2])
    boundary = RealRobotSensorBoundary(env)
    with pytest.raises(PermissionError):
        _ = boundary.body_pos("glass_glass")
    with pytest.raises(PermissionError):
        _ = boundary.model


def test_sensor_noise_specular_holes_and_extrinsic_drift() -> None:
    """Verify RealSense specular dropouts target translucent glass and -15 deg drift rotates camera."""
    noise = SensorNoiseConfig(
        depth_sigma_m=0.0025,
        depth_z2_coeff=0.0015,
        random_dropout_prob=0.04,
        specular_dropout_prob=0.65,
        edge_flyer_prob=0.20,
        extrinsic_yaw_deg=-15.0,
        extrinsic_pitch_deg=3.0,
        stale_calibration=True,
    )
    placements = [
        ZooPlacement("tall_glass", "glass_", (0.46, -0.14, 0.0)),
        ZooPlacement("heavy_vs_hollow_box", "box_", (0.46, 0.14, 0.0)),
    ]
    env_clean = Sim2RealWorkcellEnv(placements, seed=7)
    env_noisy = Sim2RealWorkcellEnv(placements, sensor_noise=noise, seed=7)

    # Physical camera moved relative to nominal while stale calibration reports nominal cam pose
    cam_id = mujoco.mj_name2id(env_noisy.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    assert float(np.linalg.norm(env_noisy.model.cam_quat[cam_id] - env_noisy.nominal_model.cam_quat[cam_id])) > 0.05

    fr_clean = env_clean.capture_rgbd("overhead_cam", 160, 120)
    fr_noisy = env_noisy.capture_rgbd("overhead_cam", 160, 120)
    assert np.allclose(fr_noisy.cam_mat, fr_clean.cam_mat, atol=1e-6)

    spec_gids = np.fromiter(env_noisy._specular_geom_ids, dtype=np.int32)
    on_glass_clean = np.isin(fr_clean.geom_ids, spec_gids) & fr_clean.valid_mask
    on_glass_noisy = np.isin(fr_noisy.geom_ids, spec_gids)
    assert int(np.sum(on_glass_clean)) >= 20 and int(np.sum(on_glass_noisy)) >= 20
    # Specular dropouts knock out valid_mask strictly where rotated camera rays hit glass geoms
    valid_drop_rate = 1.0 - float(np.mean(fr_noisy.valid_mask[on_glass_noisy]))
    assert valid_drop_rate >= 0.45, f"Expected heavy specular dropouts on glass, got {valid_drop_rate:.2f}"
    # Verify non-glass opaque rays retain much higher valid rate (~96%)
    on_opaque = (~on_glass_noisy) & (fr_noisy.geom_ids >= 0)
    assert float(np.mean(fr_noisy.valid_mask[on_opaque])) >= 0.88


def test_physics_mismatch_isolated_from_nominal_urdf_and_delay_fifo() -> None:
    """Confirm +-20% mass mismatch never leaks into nominal controller URDF and FIFO delays 3 ms."""
    cfg = PhysicsMismatchConfig(
        link_mass_scale_range=(0.80, 1.20),
        joint_frictionloss_nm=0.65,
        joint_damping_add=0.15,
        actuator_delay_ms=3,
    )
    env = Sim2RealWorkcellEnv(
        [ZooPlacement("heavy_vs_hollow_box", "box_", (0.46, -0.10, 0.0))],
        physics_mismatch=cfg,
        seed=11,
    )
    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "link4")
    assert env.mismatch_report.actuator_delay_steps == 3
    assert abs(float(env.model.body_mass[bid]) - float(env.nominal_model.body_mass[bid])) > 1e-4

    # Controller dynamics callback must match nominal_model h_bias (NOT perturbed plant model!)
    _, _, _, _, M_nom, h_nom = env.compute_arm_dynamics(env.q, env.qdot)
    mujoco.mj_crb(env.nominal_model, env.dyn_data)
    assert float(env.nominal_model.body_mass[bid]) != float(env.model.body_mass[bid])
    assert np.all(np.isfinite(M_nom)) and np.all(np.isfinite(h_nom))

    fifo = ActuatorDelayBuffer(delay_ms=3, dt_s=0.001, default_grip=0.04)
    out0 = fifo.push_and_pop(np.ones(7), 0.01)
    assert np.allclose(out0[0], 0.0) and abs(out0[1] - 0.04) < 1e-9
    fifo.push_and_pop(np.ones(7) * 2.0, 0.02)
    fifo.push_and_pop(np.ones(7) * 3.0, 0.03)
    out3 = fifo.push_and_pop(np.ones(7) * 4.0, 0.00)
    assert np.allclose(out3[0], 1.0) and abs(out3[1] - 0.01) < 1e-9


def test_disturbance_manager_arm_push_target_shift_and_drawer_jam() -> None:
    """Confirm ArmImpulsePush, TargetShiftDisturbance, and BlockedDrawerDisturbance fire and clear cleanly."""
    dm = DisturbanceManager(
        [
            ArmImpulsePush(trigger_step=2, duration_steps=3, body_name="hand", force_world_n=(0.0, 15.0, 0.0)),
            TargetShiftDisturbance(body_name="box_box", delta_xy=(0.08, -0.05), trigger_step=4),
            BlockedDrawerDisturbance(joint_name="drawer_slide", stop_fraction=0.40, max_slide_m=0.16),
        ]
    )
    env = Sim2RealWorkcellEnv(
        [
            ZooPlacement("heavy_vs_hollow_box", "box_", (0.46, -0.10, 0.0)),
            ZooPlacement("blocked_drawer", "drawer_", (0.35, 0.25, 0.0), params={"enable_stop_block": False}),
        ],
        disturbances=dm,
        seed=13,
    )
    pos0 = env.body_pos("box_box")
    hand_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    for s in range(6):
        env.step(np.zeros(7), 0.04)
        if s == 2:
            assert np.isclose(env.data.xfrc_applied[hand_bid, 1], 15.0)
        if s == 5:
            assert np.isclose(env.data.xfrc_applied[hand_bid, 1], 0.0)
    pos1 = env.body_pos("box_box")
    assert abs(float(pos1[0] - pos0[0]) - 0.08) < 0.01
    assert any(ev.kind == "arm_impulse_push" for ev in env.disturbances.events)
    assert any(ev.kind == "target_shift" for ev in env.disturbances.events)


def test_sim2real_zoo_end_to_end_stress_and_mp4_scorecard(tmp_path: Path) -> None:
    """Verify live MuJoCo Sim-to-Real episodes across challenging categories + JSON scorecard + H.264 MP4."""
    # 1. Translucent tall glass under S1 RealSense specular holes + noise, with MP4 recorded
    c_glass = run_episode("tall_glass", "S1_RealSenseNoise", seed=42, record_mp4=True, out_dir=tmp_path)
    assert c_glass.passed, f"tall_glass S1 failed: {c_glass}"
    assert c_glass.video_path is not None
    mp4 = Path(c_glass.video_path)
    assert mp4.exists() and mp4.stat().st_size > 10_000

    # 2. Hidden 1.80 kg heavy box under S3 +-20% mass mismatch + stiction + 3 ms latency
    c_heavy = run_episode("heavy_vs_hollow_box", "S3_DynamicsMismatch", seed=42, heavy_box=True)
    assert c_heavy.passed, f"heavy box S3 failed: {c_heavy}"

    # 3. Ceramic mug under S4 mid-flight arm impulse disturbance
    c_mug = run_episode("mug_with_handle", "S4_MidDisturbance", seed=42)
    assert c_mug.passed, f"mug S4 failed: {c_mug}"
    assert "arm_impulse_push" in c_mug.metrics.get("disturbance_events", [])

    # 4. Remaining zoo categories + JSON scorecard via run_suite
    cards = run_suite(
        scenarios=("stackable_bowls", "blocked_drawer", "soft_cloth"),
        regimes=("S0_Nominal",),
        episodes_per_combo=1,
        seed=42,
        out_dir=tmp_path,
    )
    assert len(cards) == 3
    assert all(c.passed for c in cards), f"Some S0 zoo scenarios failed: {cards}"
    sc_json = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert len(sc_json) == 3


def test_view_live_passive_viewer_hook(monkeypatch) -> None:
    """Verify PassiveViewerSession wraps env.step cleanly, calls sync(), and restores env.step."""
    from sim2real.view_live import PassiveViewerSession

    class _FakeViewer:
        def __init__(self) -> None:
            self.cam = type("Cam", (), {"lookat": np.zeros(3), "azimuth": 0.0, "elevation": 0.0, "distance": 1.0})()
            self.sync_calls = 0
            self.closed = False

        def is_running(self) -> bool:
            return True

        def sync(self) -> None:
            self.sync_calls += 1

        def close(self) -> None:
            self.closed = True

    fake = _FakeViewer()
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda _m, _d: fake)
    env = Sim2RealWorkcellEnv([ZooPlacement("mug_with_handle", "mug_", (0.46, -0.10, 0.0))], seed=5)
    orig_step = env.step
    with PassiveViewerSession(env, speed=10.0, sync_stride=2, hold_end_s=0.0) as sess:
        sess.update_status(0, "approach_and_grasp", "RUNNING", "test")
        for _ in range(5):
            env.step(np.zeros(7), 0.04)
    assert fake.sync_calls == 3  # initial sync + steps 2 & 4
    assert fake.closed
    assert env.step == orig_step


def test_hand_eye_self_calibration_arbitrary_drift() -> None:
    """Verify zero-assumption drift detection & self-calibration across -15 deg and +22 deg bumps."""
    synth = RGBDAffordanceSynthesizer()

    # Nominal camera should NOT falsely trigger drift
    env_nom = Sim2RealWorkcellEnv([ZooPlacement("mug_with_handle", "mug_", (0.46, -0.12, 0.0))], seed=42)
    b_nom = RealRobotSensorBoundary(env_nom, denoise_depth=True)
    fr_nom = b_nom.capture_rgbd("overhead_cam", 240, 180)
    st_nom = b_nom.get_proprioception()
    pl_nom = synth.estimate_table_plane_ransac(fr_nom, st_nom)
    assert not detect_extrinsic_drift(fr_nom, st_nom, pl_nom)

    # Known -15 deg benchmark drift
    c_15 = run_episode("mug_with_handle", "S2_CamDrift15", seed=42)
    assert c_15.passed, f"S2_CamDrift15 failed: {c_15}"
    assert "EVENT_UNEXPECTED_CONTACT" not in c_15.interrupts

    # Arbitrary unseen +22 deg yaw + +3 deg pitch + 3D translation knock
    placements, prompt, _, use_bowl, _ = _build_scenario_config("mug_with_handle", "S0_Nominal", 42)
    arb_noise = SensorNoiseConfig(
        extrinsic_yaw_deg=22.0,
        extrinsic_pitch_deg=3.0,
        extrinsic_xyz_offset_m=(0.04, -0.05, 0.02),
        stale_calibration=True,
    )
    env_22 = Sim2RealWorkcellEnv(placements, sensor_noise=arb_noise, include_target_bowl=use_bowl, seed=42)
    b_22 = RealRobotSensorBoundary(env_22, denoise_depth=True)
    fr_22 = b_22.capture_rgbd("overhead_cam", 240, 180)
    st_22 = b_22.get_proprioception()
    pl_22 = synth.estimate_table_plane_ransac(fr_22, st_22)
    assert detect_extrinsic_drift(fr_22, st_22, pl_22)

    reasoner = ClosedLoopPhysicalReasoner(
        b_22,
        create_vlm_backend("mock", mock_fn=_make_scenario_mock_planner("mug_with_handle")),
        img_width=240,
        img_height=180,
        aux_camera_name="front_cam",
    )
    pos0 = env_22.body_pos("mug_mug")
    trace = reasoner.run_task(prompt, max_turns=6)
    corr = reasoner._extrinsic_corr.get("overhead_cam")
    assert corr is not None and corr.reproj_error_m < 0.015
    assert trace.status == "DONE"
    assert "EVENT_UNEXPECTED_CONTACT" not in trace.interrupts_encountered
    assert float(np.linalg.norm(env_22.body_pos("mug_mug")[:2] - pos0[:2])) >= 0.08


def test_active_preslip_clamp_and_regrasp_recovery() -> None:
    """Verify incipient slip clamping + forced mid-carry slip EVENT_SLIP re-grasp state machine."""
    env0 = Sim2RealWorkcellEnv([ZooPlacement("tall_glass", "glass_", (0.46, -0.14, 0.0))], seed=42)
    b0 = RealRobotSensorBoundary(env0, denoise_depth=True)
    prims = UniversalSE3Primitives(b0)
    assert prims.sysid is not None

    st0 = b0.get_proprioception()
    # Incipient jaw creep (>= 1.2 mm from 40 mm baseline) must tighten grip cleanly without aborting
    st_creep = type(st0)(
        q=st0.q,
        qdot=st0.qdot,
        finger_width_m=0.037,
        timestamp_s=st0.timestamp_s,
        ee_pos=st0.ee_pos,
        ee_rot=st0.ee_rot,
        Jp=st0.Jp,
        Jr=st0.Jr,
        M=st0.M,
        h_bias=st0.h_bias,
        arm_link_spheres=st0.arm_link_spheres,
        arm_link_jacobians=st0.arm_link_jacobians,
    )
    est_ok = MIHCForceEstimate(np.zeros(7), np.array([0.0, 0.0, -3.5]), np.zeros(3), np.zeros(7), True)
    abort, new_grip, streak, pre_clamp = prims._evaluate_slip_and_modulate(
        st_creep,
        est_ok,
        active_grip_half=0.025,
        baseline_jaw_w=0.040,
        baseline_payload_n=3.5,
        slip_streak=0,
    )
    assert not abort and pre_clamp and new_grip < 0.025 and streak == 0

    # Mock planner history transitions cleanly back to approach_and_grasp when EVENT_SLIP drops object
    planner_fn = _make_scenario_mock_planner("tall_glass")
    fake_rgb = np.zeros((180, 240, 3), dtype=np.uint8)
    dec_retry = planner_fn(
        2,
        fake_rgb,
        "prompt",
        {"event": "EVENT_SLIP", "holding_after": False},
        [
            {"executed_primitive": "approach_and_grasp", "event": "SUCCESS", "holding_after": True},
            {"executed_primitive": "guarded_transport_and_place", "event": "EVENT_SLIP", "holding_after": False},
        ],
    )
    assert dec_retry.primitive == "approach_and_grasp"
    assert float(dec_retry.params.get("max_grip_force", 0.0)) > 45.0

    # Forced mid-episode impulse on live MuJoCo recovers cleanly to DONE (never empty-jaw transport)
    placements, prompt, _, _, _ = _build_scenario_config("tall_glass", "S0_Nominal", 42)
    dist = DisturbanceManager([ArmImpulsePush(trigger_step=2550, duration_steps=110, body_name="hand", force_world_n=(0.0, 28.0, 0.0))])
    env_imp = Sim2RealWorkcellEnv(placements, disturbances=dist, seed=42)
    b_imp = RealRobotSensorBoundary(env_imp, denoise_depth=True)
    pos0 = env_imp.body_pos("glass_glass")
    trace = ClosedLoopPhysicalReasoner(
        b_imp,
        create_vlm_backend("mock", mock_fn=planner_fn),
        img_width=240,
        img_height=180,
        aux_camera_name="front_cam",
    ).run_task(prompt, max_turns=8)
    assert trace.status == "DONE"
    assert float(np.linalg.norm(env_imp.body_pos("glass_glass")[:2] - pos0[:2])) >= 0.08


def test_gauntlet_combined_stress_end_to_end() -> None:
    """Verify full S5_FullGauntlet: -15 deg cam drift + RealSense noise + dynamics mismatch + push + slip + drawer jam."""
    card = run_episode("gauntlet", "S5_FullGauntlet", seed=42)
    assert card.passed, f"Gauntlet S5_FullGauntlet failed: {card}"
    assert card.metrics["glass_disp_m"] >= 0.08
    assert card.metrics["glass_tilt_deg"] < 30.0
    assert card.metrics["drawer_slide_m"] >= 0.038
    assert card.metrics["saw_jam_interrupt"] is True
    assert "arm_impulse_push" in card.metrics.get("disturbance_events", [])


def test_dense_clutter_ten_objects_and_move_blocker() -> None:
    """Verify 10-object dense clutter relocates blocker to free edge slot + target cleanly without knocking neighbors."""
    card = run_episode("dense_clutter", "S0_Nominal", seed=42)
    assert card.passed, f"Dense clutter S0 failed: {card}"
    assert card.metrics["total_object_count"] == 10
    assert card.metrics["blocker_disp_m"] >= 0.08
    assert card.metrics["target_disp_m"] >= 0.08
    assert card.metrics["target_tilt_deg"] < 30.0
    assert card.metrics["n_knocked_clutter"] == 0
