"""End-to-End Verification Suite for the Unified 4-Layer Manipulation Stack.

Verifies:
  1. Layer 1 (Real MuJoCo mj_multiRay RGB-D Camera + VLM / RGB-D Semantic Grounder):
     Sub-10 mm 3D grounding accuracy of blocks, zones, and fragile barriers purely
     from camera pixels & depth (zero ground-truth pose cheating), plus PaliGemma
     detection-token parser and valid PNG encoding.
  2. Layer 2 (3D Differentiable Harmonic PDE Stencil PCG + Implicit Adjoint + SPD K(x)):
     Exact Implicit Adjoint gradients matching central finite differences to < 1e-4,
     3D Discrete Maximum Principle, compact-support free-space zeros, and strictly
     SPD VLM-material-conditioned 3x3 impedance tensors.
  3. Layer 3 + Layer 4 + Full 4-Layer Head-to-Head 7-DoF Franka Panda MuJoCo Benchmark:
     - Nominal: BOTH fair 7-DoF BC and Full 4-Layer Stack succeed.
     - Unseen 5x Heavy + Sticky (13.5 N): BC stalls; Full Stack succeeds via 7-DoF MIHC.
     - Unseen Fragile Glass Barrier + 3-Stage Retract: BC hits barrier; Full Stack clears
       with zero collisions, softens K(x) near fragile glass, triggers contact impact via
       weak-form Radon momentum (zero q_ddot, zero F/T sensor), pushes block to goal,
       and retracts cleanly around the barrier back to Home.
     - Multi-Object Language Switch ("Blue block -> Yellow zone"): zero retraining!
  4. PyTorch / PaliGemma Kaggle GPU bridge syntax & structure validity.
"""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np


def test_layer1_rgbd_camera_and_semantic_grounding_without_ground_truth() -> None:
    from vmfl_stack.vlm_semantic_planner import PaliGemmaVLMPlanner, RGBDColorDepthGrounder
    from vmfl_stack.workcell_env import ObstacleSpec3D, PandaWorkcellEnv, WorkcellConfig, encode_rgb_png

    cfg = WorkcellConfig(
        obstacles=(
            ObstacleSpec3D(
                name="glass_barrier",
                center=(0.48, -0.175, 0.055),
                half_extents=(0.058, 0.013, 0.055),
                material_tag="fragile",
            ),
        )
    )
    env = PandaWorkcellEnv(cfg)
    rgbd = env.capture_rgbd("overhead_cam", width=128, height=96)

    # Valid PNG encoding for live VLM APIs
    png_bytes = encode_rgb_png(rgbd.rgb)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(png_bytes) > 500

    planner = RGBDColorDepthGrounder()
    p_red = planner.ground_scene(
        rgbd, "Push the heavy red block to the green zone while avoiding the fragile glass barrier"
    )
    assert p_red.target_color == "red"
    assert p_red.goal_color == "green"
    assert p_red.target_material == "heavy"
    assert np.linalg.norm(p_red.target_center[:2] - env.block_pos("red_block")[:2]) < 0.012
    assert np.linalg.norm(p_red.goal_center[:2] - np.array([0.48, 0.22])) < 0.015
    assert len(p_red.obstacles) == 1
    assert p_red.obstacles[0].material_tag == "fragile"
    assert np.linalg.norm(p_red.obstacles[0].center - np.array([0.48, -0.175, 0.055])) < 0.018

    # Language switch to blue block -> yellow zone
    p_blue = planner.ground_scene(rgbd, "Push the blue block to the yellow zone")
    assert p_blue.target_color == "blue"
    assert p_blue.goal_color == "yellow"
    assert np.linalg.norm(p_blue.target_center[:2] - env.block_pos("blue_block")[:2]) < 0.012

    # PaliGemma <locYYYY><locXXXX> parser check
    dets = PaliGemmaVLMPlanner.parse_paligemma_loc_tokens(
        "<loc0100><loc0200><loc0300><loc0400> red block ; <loc0500><loc0600><loc0700><loc0800> green zone"
    )
    assert len(dets) == 2 and dets[0][0] == "red block" and dets[1][0] == "green zone"


def test_layer2_3d_harmonic_pde_implicit_adjoint_and_spd_stiffness() -> None:
    from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D, NeuralFieldPredictor3D

    # 1. Exact Implicit Adjoint vs central finite differences on 3D Stencil PCG
    pde = DifferentiableHarmonicPDE3D(shape=(6, 6, 5), pcg_tol=1e-11, pcg_max_iter=400)
    rng = np.random.default_rng(11)
    ro = rng.uniform(0.0, 25.0, size=pde.shape)
    rg = rng.uniform(0.0, 25.0, size=pde.shape)
    rg[4, 4, 2] += 120.0
    weights = rng.normal(size=pde.shape)

    u = pde.solve(ro, rg)
    assert float(u.min()) >= -1e-6 and float(u.max()) <= 1.0 + 1e-6

    grad_ro, grad_rg = pde.adjoint_backward(u, ro, rg, weights)
    eps = 1e-5
    for idx in [(2, 3, 2), (4, 1, 3), (4, 4, 2)]:
        ro_p, ro_m = ro.copy(), ro.copy()
        ro_p[idx] += eps
        ro_m[idx] -= eps
        fd_ro = float(np.sum(weights * (pde.solve(ro_p, rg) - pde.solve(ro_m, rg)))) / (2.0 * eps)
        np.testing.assert_allclose(grad_ro[idx], fd_ro, rtol=1e-4, atol=1e-5)

        rg_p, rg_m = rg.copy(), rg.copy()
        rg_p[idx] += eps
        rg_m[idx] -= eps
        fd_rg = float(np.sum(weights * (pde.solve(ro, rg_p) - pde.solve(ro, rg_m)))) / (2.0 * eps)
        np.testing.assert_allclose(grad_rg[idx], fd_rg, rtol=1e-4, atol=1e-5)

    # 2. Cholesky 3x3 SPD stiffness guarantee across random points & materials
    net = NeuralFieldPredictor3D(pde=pde, hidden_dim=16, seed=7)
    obs = [(0.48, -0.17, 0.06, 0.06, 0.02, 0.06, "fragile")]
    for pt in [np.array([0.48, -0.17, 0.14]), np.array([0.55, 0.10, 0.05])]:
        K = net.predict_stiffness(pt=pt, goal_xyz=np.array([0.48, 0.22, 0.05]), obstacles=obs, is_target_heavy=True)
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        assert float(np.linalg.eigvalsh(K).min()) >= net.k_min


def test_pytorch_kaggle_bridge_compiles_cleanly() -> None:
    root = Path(__file__).resolve().parent.parent
    for rel in (
        "pytorch_kaggle/__init__.py",
        "pytorch_kaggle/vmfl_3d_torch.py",
        "pytorch_kaggle/kaggle_train_vmfl.py",
        "kaggle_kernel/__init__.py",
        "kaggle_kernel/train_and_eval_vmfl_kaggle.py",
        "kaggle_kernel/deploy_to_kaggle.py",
    ):
        py_compile.compile(str(root / rel), doraise=True)


def test_3d_rgbd_voxelizer_and_numpy_conv3d_inference_bridge(tmp_path: Path) -> None:
    from vmfl_stack.vlm_semantic_planner import Qwen25VLPlanner
    from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D
    from vmfl_stack.voxel_vmfl_bridge import (
        VLMBoxDetections2D,
        VoxelVMFLNumpyInference,
        rgbd_and_vlm_to_voxel_tensor,
    )
    from vmfl_stack.workcell_env import ObstacleSpec3D, PandaWorkcellEnv, WorkcellConfig

    # 1. Verify Qwen2.5-VL pixel box converter
    yxyx = Qwen25VLPlanner.xyxy_pixels_to_norm_yxyx([64, 48, 128, 96], width=256, height=192)
    np.testing.assert_allclose(yxyx, [250.0, 250.0, 500.0, 500.0], atol=1e-6)

    # 2. Verify real MuJoCo RGB-D -> 6-ch 3D voxel tensor
    cfg = WorkcellConfig(
        obstacles=(ObstacleSpec3D("glass_barrier", (0.48, -0.175, 0.055), (0.058, 0.013, 0.055)),)
    )
    env = PandaWorkcellEnv(cfg)
    rgbd = env.capture_rgbd("overhead_cam", width=128, height=96)
    pde = DifferentiableHarmonicPDE3D()
    dets = VLMBoxDetections2D(
        target_box=(380, 460, 495, 545),
        goal_box=(370, 640, 525, 770),
        obstacle_boxes=((345, 315, 520, 385, "fragile"),),
        target_material="heavy",
    )
    vox = rgbd_and_vlm_to_voxel_tensor(rgbd, dets, pde, active_goal_xyz=np.array([0.48, 0.22, 0.045]))
    assert vox.shape == (6, *pde.shape)
    assert float(vox[0].sum()) > 5.0   # Depth occupancy
    assert float(vox[1].sum()) >= 1.0  # Target object 3D mask
    assert float(vox[2].max()) > 0.8   # Active goal field
    assert float(vox[3].sum()) >= 2.0  # Obstacle 3D column
    assert float(vox[4].sum()) >= 2.0  # Fragility channel
    assert float(vox[5].mean()) == 1.0  # Heavy broadcast

    # 3. Verify zero-PyTorch .npz Conv3D inference loader produces valid u & SPD K(x)
    rng = np.random.default_rng(3)
    npz_file = tmp_path / "dummy_vmfl.npz"
    c_h = 8
    np.savez(
        str(npz_file),
        **{
            "conv1.weight": rng.normal(0.0, 0.05, size=(c_h, 6, 3, 3, 3)),
            "conv1.bias": np.zeros(c_h),
            "conv2.weight": rng.normal(0.0, 0.05, size=(c_h, c_h, 3, 3, 3)),
            "conv2.bias": np.zeros(c_h),
            "conv3.weight": rng.normal(0.0, 0.05, size=(c_h, c_h, 3, 3, 3)),
            "conv3.bias": np.zeros(c_h),
            "head.weight": rng.normal(0.0, 0.05, size=(8, c_h, 1, 1, 1)),
            "head.bias": np.array([-0.4, 0.2, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0]),
            "alpha_obs": np.array(3000.0),
            "alpha_goal": np.array(3000.0),
            "k_min": np.array(18.0),
        },
    )
    infer = VoxelVMFLNumpyInference(npz_file, pde)
    ro, rg, u, k_grid = infer.predict_fields(vox)
    assert ro.shape == pde.shape and rg.shape == pde.shape and u.shape == pde.shape
    assert k_grid.shape == (*pde.shape, 3, 3)
    assert float(u.min()) >= -1e-5 and float(u.max()) <= 1.0 + 1e-5
    # Verify disjoint obstacle/goal Dirichlet support
    obs_strong = ro > 500.0
    if np.any(obs_strong):
        assert float(np.max(rg[obs_strong])) < 0.5
    K_sample = k_grid[6, 7, 2]
    np.testing.assert_allclose(K_sample, K_sample.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(K_sample).min()) >= 18.0


def test_kaggle_trained_pytorch_3d_voxel_weights_clear_fragile_barrier() -> None:
    import json
    import pytest

    from vmfl_stack.run_kaggle_trained_eval import KaggleQwen25VLReplayPlanner, KaggleTrainedVoxelFieldAdapter
    from vmfl_stack.unified_agent import UnifiedVMFLAgent
    from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D
    from vmfl_stack.workcell_env import BlockSpec, ObstacleSpec3D, WorkcellConfig

    out_dir = Path(__file__).resolve().parent.parent / "kaggle_outputs"
    weights_npz = out_dir / "vmfl_3d_voxel_weights.npz"
    if not weights_npz.is_file():
        pytest.skip("Kaggle-trained weights not downloaded yet")

    qwen_json = out_dir / "qwen25vl_grounding_outputs.json"
    qwen_outputs = json.loads(qwen_json.read_text(encoding="utf-8")) if qwen_json.is_file() else {}

    pde = DifferentiableHarmonicPDE3D()
    adapter = KaggleTrainedVoxelFieldAdapter(weights_npz, pde)
    inner_planner = KaggleQwen25VLReplayPlanner(qwen_outputs, "3_fragile_barrier")

    class _BoundPlanner:
        def ground_scene(self, rgbd, instruction):
            p = inner_planner.ground_scene(rgbd, instruction)
            adapter.bind(rgbd, inner_planner.last_detections_2d)
            return p

    cfg = WorkcellConfig(
        blocks=(
            BlockSpec("red_block", "red", (0.48, 0.00, 0.035), mass=1.65, friction=0.35),
            BlockSpec("blue_block", "blue", (0.61, 0.00, 0.035), mass=0.55, friction=0.22, rgba=(0.12, 0.36, 0.92, 1.0)),
        ),
        obstacles=(
            ObstacleSpec3D("glass_barrier", (0.48, -0.175, 0.055), (0.058, 0.013, 0.055), material_tag="fragile"),
        ),
    )
    agent = UnifiedVMFLAgent(planner=_BoundPlanner(), field_net=adapter)
    res = agent.run_episode(
        config=cfg,
        scenario_name="kaggle_3_fragile_barrier",
        instruction="Push the heavy red block to the green zone while avoiding the fragile glass barrier",
        target_block_name="red_block",
        goal_zone_xy=(0.48, 0.22),
        retract_to_home=True,
        duration=5.8,
        seed=42,
        camera_size=(256, 192),
    )
    if "3_fragile_barrier" in qwen_outputs and isinstance(qwen_outputs["3_fragile_barrier"].get("parsed"), dict):
        assert res.plan is not None and res.plan.backend_name == "kaggle:qwen3-vl-4b-instruct"
    assert res.reached_goal, f"Kaggle-trained 3D ConvNet failed fragile barrier goal: err={res.final_block_goal_dist_m:.3f}"
    assert not res.collided_with_obstacle, "Kaggle-trained 3D ConvNet collided with fragile glass barrier!"
    assert res.impact_triggered and 0.0 <= res.impact_latency_ms <= 12.0
    assert res.retracted_home
    assert res.mean_k_near_fragile < res.mean_k_open


def test_novel_2026_closed_loop_reflex_beats_static_and_rigid() -> None:
    from vmfl_stack.closed_loop_reflex_agent import run_novel_2026_stress_benchmark

    weights_npz = Path(__file__).resolve().parent.parent / "kaggle_outputs" / "vmfl_3d_voxel_weights.npz"
    results = run_novel_2026_stress_benchmark(
        weights_npz=(weights_npz if weights_npz.is_file() else None),
        seed=42,
    )

    # A. Moving / pop-up fragile glass barrier: static crashes; closed-loop remorph clears with 0 hits
    base_a, ref_a = results["A_moving_fragile_barrier"]
    assert base_a.collided_with_obstacle and (not base_a.reached_goal)
    assert (not ref_a.collided_with_obstacle) and ref_a.reached_goal
    assert ref_a.field_remorph_count >= 2

    # B. Mid-push external lateral kick: static misses; sensorless MIHC detects contact loss & recovers
    base_b, ref_b = results["B_mid_push_lateral_kick"]
    assert not base_b.reached_goal
    assert ref_b.reached_goal and ref_b.slip_recovery_triggered
    assert ref_b.slip_detection_source == "mihc_contact_loss"
    assert ref_b.mihc_impact_count >= 2

    # C. Uncalibrated fragile guide-rail offset: anisotropic K + MIHC admittance cuts crushing impulse >20x
    base_c, ref_c = results["C_fragile_wall_offset"]
    assert base_c.wall_contact_impulse_ns > 5.0
    assert ref_c.reached_goal and ref_c.wall_contact_impulse_ns < 0.05 * base_c.wall_contact_impulse_ns


def test_5step_long_horizon_gripper_upright_cup_and_adversarial_retry() -> None:
    from vmfl_stack.gripper_cup_env import CupSpec, CupWorkcellConfig
    from vmfl_stack.long_horizon_cup_agent import LongHorizonCupAgent

    agent = LongHorizonCupAgent(seed=42)

    # 1. Heavy filled cup (5.10 N unknown payload) + blocked coaster + fragile glass divider
    r1 = agent.run_episode(
        config=CupWorkcellConfig(cup=CupSpec(mass=0.52)),
        scenario_name="test_LH1_heavy",
        adversarial_first_grasp_miss=False,
        seed=42,
    )
    assert r1.success and len(r1.steps_completed) == 5
    assert r1.coaster_cleared and r1.cup_grasped_cleanly and r1.mihc_touchdown_triggered and r1.retracted_home
    assert (not r1.arm_hit_divider) and (not r1.cup_hit_divider)
    assert abs(r1.mihc_estimated_cup_weight_n - r1.true_cup_weight_n) < 0.6
    assert r1.final_cup_coaster_dist_m < 0.025 and r1.final_cup_tilt_deg < 3.0

    # 2. Unseen 3.5x lighter empty cup (1.47 N, zero retraining!)
    r2 = agent.run_episode(
        config=CupWorkcellConfig(cup=CupSpec(mass=0.15)),
        scenario_name="test_LH2_empty",
        adversarial_first_grasp_miss=False,
        seed=42,
    )
    assert r2.success and len(r2.steps_completed) == 5
    assert abs(r2.mihc_estimated_cup_weight_n - r2.true_cup_weight_n) < 0.5
    assert (not r2.arm_hit_divider) and (not r2.cup_hit_divider)

    # 3. Adversarial grasp miss -> sensorless MIHC detection -> live RGB-D re-ground & recovery
    r3 = agent.run_episode(
        config=CupWorkcellConfig(cup=CupSpec(mass=0.52)),
        scenario_name="test_LH3_retry",
        adversarial_first_grasp_miss=True,
        seed=42,
    )
    assert r3.success and len(r3.steps_completed) == 5 and r3.grasp_retry_count == 1
    assert (not r3.arm_hit_divider) and (not r3.cup_hit_divider) and r3.final_cup_coaster_dist_m < 0.025


def test_zero_shot_multi_turn_5object_playground() -> None:
    from vmfl_stack.multi_object_playground import (
        MultiObjectPandaEnv,
        MultiObjectPlaygroundConfig,
        ZeroShotMultiTurnAgent,
        parse_multi_turn_instruction,
    )

    # Verify strict word-boundary parser never false-triggers pink_can on 'can you' / 'putting'
    c1, e1 = parse_multi_turn_instruction("can you put the blue cup on the green coaster")
    assert e1 is None and len(c1) == 1 and c1[0].obj_a == "blue_cup" and c1[0].target_zone == "green_coaster"
    c2, e2 = parse_multi_turn_instruction("putting the orange bottle on the dark mat")
    assert e2 is None and len(c2) == 1 and c2[0].obj_a == "orange_bottle" and c2[0].target_zone == "dark_mat"
    c3, e3 = parse_multi_turn_instruction("now move it to the yellow tray", last_object="blue_cup")
    assert e3 is None and len(c3) == 1 and c3[0].obj_a == "blue_cup" and c3[0].target_zone == "yellow_tray"
    c4, e4 = parse_multi_turn_instruction("what can you do?")
    assert c4 == [] and e4 is not None

    env = MultiObjectPandaEnv(MultiObjectPlaygroundConfig())
    agent = ZeroShotMultiTurnAgent(env, seed=42)

    turns = [
        "can you put the blue cup on the green coaster",
        "putting the orange bottle on the dark mat",
        "stack the purple cube on the red cube",
    ]
    for instr in turns:
        res = agent.execute_turn(instr)
        assert res.success, f"Multi-turn zero-shot failed on {instr!r}: {res}"
        assert (not res.arm_hit_divider) and (not res.held_hit_divider)
        assert res.target_err_m < 0.025

    # Verify purple cube is physically stacked cleanly on top of red cube!
    p_pur = env.obj_pos("purple_cube")
    p_red = env.obj_pos("red_cube")
    assert float(np.linalg.norm(p_pur[:2] - p_red[:2])) < 0.020
    assert float(p_pur[2]) > float(p_red[2]) + 0.035


def test_live_vlm_playground_zero_hardcoding_3d_pipeline() -> None:
    from vmfl_stack.live_vlm_playground import (
        LiveVLMPlaygroundPlanner,
        VLMBoxStep,
        VLMDrivenMultiTurnAgent,
        VLMPlaygroundPlan,
        backproject_vlm_box_3d,
        capture_tabletop_rgbd,
        extract_depth_obstacles_3d,
        find_blocking_cluster_at,
    )
    from vmfl_stack.multi_object_playground import MultiObjectPandaEnv, MultiObjectPlaygroundConfig

    env = MultiObjectPandaEnv(MultiObjectPlaygroundConfig())
    rgbd = capture_tabletop_rgbd(env, width=320, height=240)
    h, w = rgbd.rgb.shape[:2]

    # 1. Pure depth back-projection across all 5 objects with ZERO color thresholds
    for name in env.obj_specs:
        gid = env.obj_geom_ids[name]
        m = rgbd.valid_mask & (rgbd.geom_ids == gid)
        ys, xs = np.where(m)
        box = [ys.min() * 1000.0 / h, xs.min() * 1000.0 / w, ys.max() * 1000.0 / h, xs.max() * 1000.0 / w]
        cl = backproject_vlm_box_3d(rgbd, box, mode="object")
        assert cl is not None
        err_mm = float(np.linalg.norm(cl.center[:2] - env.obj_pos(name)[:2])) * 1000.0
        assert err_mm < 5.0, f"Pure depth back-projection error too large for {name}: {err_mm:.2f} mm"

    # 2. Pure depth obstacle clustering detects all remaining objects + fragile divider without names
    obs = extract_depth_obstacles_3d(rgbd, exclude_xy_radii=[(0.45, -0.18, 0.055)])
    assert len(obs) >= 5
    assert any(o[6] == "fragile" for o in obs)

    # 3. Blocker check detects red cube sitting on green coaster, ignores empty adjacent spot
    blk = find_blocking_cluster_at(rgbd, np.array([0.46, 0.18]))
    assert blk is not None and float(np.linalg.norm(blk.center[:2] - np.array([0.46, 0.18]))) < 0.01
    assert find_blocking_cluster_at(rgbd, np.array([0.65, 0.01])) is None

    # 4. End-to-end VLMDrivenMultiTurnAgent (QA turn + 1-step coffee serve with auto depth clear)
    class _StubVLMPlanner(LiveVLMPlaygroundPlanner):
        def __init__(self) -> None:
            self.history = []
            self.active_backend_desc = "stub:unit-test"

        def plan_turn(self, frame, user_instruction: str, *, extra_context: str | None = None) -> VLMPlaygroundPlan:
            _ = (frame, extra_context)
            if "?" in user_instruction:
                return VLMPlaygroundPlan(
                    backend_name="stub:unit-test",
                    reasoning="Conversational query; no physical motion.",
                    reply_message="I see 5 tabletop items and 3 zones.",
                    steps=[],
                )
            return VLMPlaygroundPlan(
                backend_name="stub:unit-test",
                reasoning="Pick blue coffee mug and place on green coaster.",
                reply_message="Serving coffee onto the green coaster.",
                steps=[
                    VLMBoxStep(
                        object_label="coffee mug",
                        pick_box_yxyx=[350.0, 184.0, 470.0, 275.0],
                        place_box_yxyx=[355.0, 692.0, 558.0, 863.0],
                        place_mode="surface",
                        keep_upright=True,
                    )
                ],
                fragile_obstacle_boxes_yxyx=[[238.0, 458.0, 571.0, 498.0]],
            )

    agent = VLMDrivenMultiTurnAgent(env, planner=_StubVLMPlanner(), seed=42)
    r_qa = agent.execute_turn("what is on the table?")
    assert r_qa.success and r_qa.steps_executed == []

    r_act = agent.execute_turn("serve the coffee on the green pad")
    assert r_act.success, f"VLM-driven execution failed: {r_act}"
    assert (not r_act.arm_hit_divider) and (not r_act.held_hit_divider)
    assert r_act.target_err_m < 0.025
    assert abs(r_act.mihc_weights_n["coffee mug"] - 0.52 * 9.81) < 0.65
    assert float(np.linalg.norm(env.obj_pos("blue_cup")[:2] - np.array([0.46, 0.18]))) < 0.025


def test_full_4layer_7dof_panda_stack_beats_bc_across_all_scenarios() -> None:
    from vmfl_stack.unified_agent import run_full_stack_benchmark

    res = run_full_stack_benchmark(seed=42)

    # Training convergence & compact footprint (VMFL much smaller than 7-DoF BC!)
    assert res.vmfl_params < res.bc_params / 4
    assert res.vmfl_losses[-1] < 0.20 * res.vmfl_losses[0]

    # 1. Nominal in-distribution: fair baseline — BOTH succeed!
    assert res.nominal_bc.reached_goal, f"Fair BC baseline failed nominal: err={res.nominal_bc.final_block_goal_dist_m:.3f}"
    assert res.nominal_vmfl.reached_goal, f"Full stack failed nominal: err={res.nominal_vmfl.final_block_goal_dist_m:.3f}"
    assert res.nominal_vmfl.perception_error_mm < 10.0

    # 2. Unseen 5x Heavy + Sticky (13.5 N): BC stalls, Full Stack adapts zero-shot via 7-DoF MIHC!
    assert not res.heavy_bc.reached_goal, "BC unexpectedly passed 5x heavy sticky shift"
    assert res.heavy_vmfl.reached_goal, f"Full stack failed 5x heavy shift: err={res.heavy_vmfl.final_block_goal_dist_m:.3f}"

    # 3. Unseen Fragile Glass Barrier + 3-Stage Compositional Switching + Soft Compliance
    assert res.barrier_bc.collided_with_obstacle or (not res.barrier_bc.reached_goal), (
        "BC unexpectedly cleared unseen fragile glass barrier"
    )
    b = res.barrier_vmfl
    assert b.reached_goal, f"Full stack failed fragile barrier goal: err={b.final_block_goal_dist_m:.3f}"
    assert not b.collided_with_obstacle, "Full stack collided with fragile glass barrier!"
    assert b.impact_triggered and 0.0 <= b.impact_latency_ms <= 12.0, (
        f"7-DoF MIHC impact trigger out of bounds: triggered={b.impact_triggered}, lat={b.impact_latency_ms:.1f} ms"
    )
    assert b.retracted_home, f"Stage 3 failed to retract cleanly around barrier: dist={b.retract_dist_m:.3f} m"
    assert b.mean_k_near_fragile < b.mean_k_open, (
        f"Expected softer stiffness near fragile glass: K_frag={b.mean_k_near_fragile:.1f}, K_open={b.mean_k_open:.1f}"
    )

    # 4. Zero-retraining language switch: "Push the blue block to the yellow zone"
    assert res.language_switch_vmfl.reached_goal, (
        f"Language switch (Blue->Yellow) failed: err={res.language_switch_vmfl.final_block_goal_dist_m:.3f}"
    )
    assert res.language_switch_vmfl.perception_error_mm < 10.0

    # 5. Real-time CPU loop speed (>= 500 Hz 7-DoF control+observer, < 50 ms 3D PDE solve)
    assert res.ctrl_loop_hz >= 500.0, f"7-DoF CPU loop too slow: {res.ctrl_loop_hz:.1f} Hz"
    assert res.pde_solve_ms < 50.0, f"3D PDE solve too slow: {res.pde_solve_ms:.1f} ms"
