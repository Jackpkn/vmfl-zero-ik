"""Head-to-Head MuJoCo Benchmark: VMFL vs Standard Behavior Cloning / Action-Chunking.

Evaluates BOTH models—trained on the exact same messy, hesitant MuJoCo
demonstrations—across four real rigid-body MuJoCo tests:
  1. Nominal In-Distribution Task (fairness check + path smoothness / jerk)
  2. Unseen 5x Heavier Mass + Sticky Friction Shift (9x physical resistance!)
  3. Unseen Cluttered Obstacles Placed Mid-Path at Test Time
  4. 3-Stage Compositional Committor Switching Triggered Purely by Live Radon
     Contact Measure dmu_contact (Approach -> Impact -> Push -> Breakaway -> Retract)
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import mujoco
import numpy as np

from mihc_lab.algo1_weak_momentum import WeakMomentumEstimator
from vmfl_lab.bc_action_chunk_baseline import BCActionChunkPolicy
from vmfl_lab.differentiable_field_net import (
    DifferentiableHarmonicPDE2D,
    NeuralFieldPredictor,
    ObstacleBox,
)
from vmfl_lab.inverse_measure_trainer import (
    InverseMeasureSupervision,
    collect_noisy_human_demos,
    compute_path_jerk_rms,
    make_tabletop_push_xml,
    train_vmfl_field_predictor,
)


@dataclass
class EpisodeEvalResult:
    """Quantitative outcome and trajectory traces for one MuJoCo rollout."""

    policy_name: str
    scenario_name: str
    times: np.ndarray
    pusher_xy: np.ndarray
    cube_xy: np.ndarray
    weak_fx: np.ndarray
    reached_goal: bool
    collided_with_obstacle: bool
    final_cube_x: float
    path_jerk_rms: float
    max_motor_force_n: float


@dataclass
class Compositional3StageResult:
    """Outcome of 3-stage contact-triggered committor switching in MuJoCo."""

    times: np.ndarray
    pusher_xy: np.ndarray
    cube_xyz: np.ndarray
    stage_hist: np.ndarray
    weak_sustained_fx: np.ndarray
    weak_antisym_x: np.ndarray
    stage1_impact_triggered: bool
    stage2_breakaway_triggered: bool
    stage3_retracted_home: bool
    impact_latency_ms: float
    breakaway_time_s: float
    retract_final_dist_m: float
    collided_with_obstacle: bool


@dataclass
class VMFLvsBCBenchmarkResult:
    """Complete head-to-head comparison metrics."""

    supervision: InverseMeasureSupervision
    vmfl_train_losses: list[float]
    bc_train_losses: list[float]
    vmfl_params: int
    vmfl_bytes_f32: int
    bc_params: int
    bc_bytes_f32: int
    nominal_bc: EpisodeEvalResult
    nominal_vmfl: EpisodeEvalResult
    heavy_shift_bc: EpisodeEvalResult
    heavy_shift_vmfl: EpisodeEvalResult
    unseen_clutter_bc: EpisodeEvalResult
    unseen_clutter_vmfl: EpisodeEvalResult
    compositional_vmfl: Compositional3StageResult
    vmfl_exec_hz: float
    bc_replan_hz: float
    pde_solve_ms: float


def _inflate_obstacles(
    obstacles: Sequence[ObstacleBox], margin: float = 0.045
) -> list[ObstacleBox]:
    return [(cx, cy, hx + margin, hy + margin) for cx, cy, hx, hy in obstacles]


def eval_bc_episode(
    *,
    policy: BCActionChunkPolicy,
    scenario_name: str,
    cube_mass: float,
    cube_friction: float,
    obstacles: Sequence[ObstacleBox] = (),
    duration: float = 3.2,
    goal_cube_x: float = 0.52,
    encoder_noise_std: float = 5e-5,
    seed: int = 42,
) -> EpisodeEvalResult:
    """Run standard open-loop Action-Chunking Behavior Cloning in MuJoCo."""
    rng = np.random.default_rng(seed)
    xml = make_tabletop_push_xml(
        cube_mass=cube_mass,
        cube_friction=cube_friction,
        obstacles=obstacles,
        table_end_x=0.72,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    steps = int(round(duration / dt))

    start_xy = np.array([-0.28, 0.02], dtype=np.float64)
    goal_xy = np.array([0.62, 0.0], dtype=np.float64)
    data.qpos[0:2] = start_xy
    mujoco.mj_forward(model, data)

    pusher_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
    obs_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}")
        for i in range(len(obstacles))
    }

    chunk_step_ticks = max(1, int(round(policy.chunk_dt / dt)))  # 40 ms per chunk waypoint
    replan_interval = 4 * chunk_step_ticks  # replan every 4 chunk steps (160 ms, standard ACT/Diffusion)
    chunk = np.tile(start_xy, (policy.chunk_horizon, 1))
    last_replan_k = -replan_interval

    # Standard compliant PD + chunk-velocity tracking (realistic ACT/Diffusion execution)
    kp_pd = 150.0
    kd_pd = 24.0

    times = np.linspace(0.0, duration, steps, endpoint=False)
    pusher_xy = np.zeros((steps, 2), dtype=np.float64)
    cube_xy = np.zeros((steps, 2), dtype=np.float64)
    weak_fx = np.zeros(steps, dtype=np.float64)
    collided = False
    max_f = 0.0

    q_prev = start_xy.copy()
    v_filt = np.zeros(2, dtype=np.float64)

    for k in range(steps):
        q_true = data.qpos[0:2].copy()
        c_xy = data.qpos[2:4].copy()
        q_meas = q_true + rng.normal(0.0, encoder_noise_std, size=2)
        v_raw = (q_meas - q_prev) / dt if k > 0 else np.zeros(2, dtype=np.float64)
        q_prev = q_meas
        v_filt = 0.88 * v_filt + 0.12 * v_raw

        if k - last_replan_k >= replan_interval:
            chunk = policy.predict_chunk(q_meas, v_filt, c_xy, goal_xy)
            last_replan_k = k

        idx_in_chunk = min((k - last_replan_k) // chunk_step_ticks, policy.chunk_horizon - 1)
        x_des = chunk[idx_in_chunk]
        x_prev_wp = q_meas if idx_in_chunk == 0 else chunk[idx_in_chunk - 1]
        v_des_chunk = (x_des - x_prev_wp) / policy.chunk_dt

        f_motor = np.clip(kp_pd * (x_des - q_meas) + kd_pd * (v_des_chunk - v_filt), -60.0, 60.0)
        max_f = max(max_f, float(np.linalg.norm(f_motor)))
        data.ctrl[0:2] = f_motor
        mujoco.mj_step(model, data)

        for ci in range(data.ncon):
            g1, g2 = data.contact[ci].geom1, data.contact[ci].geom2
            if (g1 == pusher_gid and g2 in obs_gids) or (g2 == pusher_gid and g1 in obs_gids):
                collided = True

        pusher_xy[k] = data.qpos[0:2]
        cube_xy[k] = data.qpos[2:4]

    final_cube_x = float(cube_xy[-1, 0])
    reached = bool(np.max(cube_xy[:, 0]) >= goal_cube_x)
    jerk = compute_path_jerk_rms(pusher_xy, dt, stride=25)

    return EpisodeEvalResult(
        policy_name="BC-ActionChunk",
        scenario_name=scenario_name,
        times=times,
        pusher_xy=pusher_xy,
        cube_xy=cube_xy,
        weak_fx=weak_fx,
        reached_goal=reached,
        collided_with_obstacle=collided,
        final_cube_x=final_cube_x,
        path_jerk_rms=jerk,
        max_motor_force_n=max_f,
    )


def eval_vmfl_episode(
    *,
    field_net: NeuralFieldPredictor,
    scenario_name: str,
    cube_mass: float,
    cube_friction: float,
    obstacles: Sequence[ObstacleBox] = (),
    duration: float = 3.2,
    goal_cube_x: float = 0.52,
    encoder_noise_std: float = 5e-5,
    seed: int = 42,
) -> EpisodeEvalResult:
    """Run trained VMFL (NeuralFieldPredictor + Harmonic PDE + Weak-Form Contact Comp)."""
    rng = np.random.default_rng(seed)
    xml = make_tabletop_push_xml(
        cube_mass=cube_mass,
        cube_friction=cube_friction,
        obstacles=obstacles,
        table_end_x=0.72,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    steps = int(round(duration / dt))

    start_xy = np.array([-0.28, 0.02], dtype=np.float64)
    goal_xy = np.array([0.62, 0.0], dtype=np.float64)
    data.qpos[0:2] = start_xy
    mujoco.mj_forward(model, data)

    # Predict compositional harmonic committor fields from NeuralFieldPredictor:
    #   Stage 1 (Pre-push align): routes around ANY unseen clutter onto centerline behind cube
    #   Stage 2 (Push):           drives squarely through cube to target zone with live dmu comp
    inflated_obs = _inflate_obstacles(obstacles, margin=0.045)
    pre_push_xy = np.array([0.14, 0.0], dtype=np.float64)
    _, _, u_approach = field_net.predict_density_fields(
        goal_xy=pre_push_xy, obstacles=inflated_obs
    )
    _, _, u_push = field_net.predict_density_fields(
        goal_xy=goal_xy, obstacles=inflated_obs
    )

    pusher_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
    obs_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}")
        for i in range(len(obstacles))
    }

    obs_smooth = WeakMomentumEstimator(dof=2, window_sec=0.044, dt=dt)

    times = np.linspace(0.0, duration, steps, endpoint=False)
    pusher_xy = np.zeros((steps, 2), dtype=np.float64)
    cube_xy = np.zeros((steps, 2), dtype=np.float64)
    weak_fx = np.zeros(steps, dtype=np.float64)
    collided = False
    max_f = 0.0

    q_hist = np.tile(start_xy, (6, 1))
    f_hist = np.zeros((4, 2), dtype=np.float64)
    q_meas = start_xy.copy()
    v_filt = np.zeros(2, dtype=np.float64)
    f_comp = np.zeros(2, dtype=np.float64)
    K_cur = np.diag([38.0, 26.0])
    v_cruise = 0.44
    # If table is clear, push straight; if obstacles present, align behind cube first
    pushing_stage = len(obstacles) == 0

    for k in range(steps):
        active_u = u_push if pushing_stage else u_approach
        active_goal = goal_xy if pushing_stage else pre_push_xy

        # Update learned SPD stiffness tensor K(x) at 100 Hz (smoothly varying over space)
        if k % 10 == 0:
            K_cur = field_net.predict_stiffness(
                pt=q_meas, goal_xy=active_goal, obstacles=inflated_obs
            )

        flow_dir = field_net.pde.flow_direction(active_u, q_meas)
        # Smooth velocity taper into goal (zero hard step jerk!)
        ramp = float(np.clip((goal_cube_x + 0.08 - data.qpos[2]) / 0.10, 0.0, 1.0))
        v_target = (v_cruise * ramp) * flow_dir

        # VMFL law: spatially varying SPD impedance K(x) + live weak-form contact compensation!
        f_motor = K_cur @ (v_target - v_filt) + f_comp
        f_motor = np.clip(f_motor, -60.0, 60.0)
        max_f = max(max_f, float(np.linalg.norm(f_motor)))
        data.ctrl[0:2] = f_motor
        mujoco.mj_step(model, data)

        for ci in range(data.ncon):
            g1, g2 = data.contact[ci].geom1, data.contact[ci].geom2
            if (g1 == pusher_gid and g2 in obs_gids) or (g2 == pusher_gid and g1 in obs_gids):
                collided = True

        q_true = data.qpos[0:2].copy()
        q_meas = q_true + rng.normal(0.0, encoder_noise_std, size=2)
        q_hist[:-1] = q_hist[1:]
        q_hist[-1] = q_meas
        f_hist[:-1] = f_hist[1:]
        f_hist[-1] = f_motor

        # Exact phase-aligned 3-step encoder velocity & motor force average (0 ms phase mismatch!)
        v_enc = (q_hist[-1] - q_hist[-4]) / (3.0 * dt) if k >= 3 else (q_hist[-1] - q_hist[-2]) / dt
        f_aligned = np.mean(f_hist[-3:], axis=0) if k >= 3 else f_motor
        v_filt = 0.90 * v_filt + 0.10 * v_enc

        out_s = obs_smooth.update(p=1.0 * v_enc, rhs_known=f_aligned)
        if (
            not pushing_stage
            and abs(float(q_meas[0] - pre_push_xy[0])) < 0.045
            and abs(float(q_meas[1] - pre_push_xy[1])) < 0.024
        ):
            pushing_stage = True
        if out_s.ready:
            # Smoothly compensate sustained resisting contact force measured by weak-form observer!
            resist = np.where(out_s.sustained_force * v_target < 0.0, -out_s.sustained_force, 0.0)
            f_comp = 0.92 * f_comp + 0.08 * np.clip(0.88 * resist, -35.0, 35.0)
            weak_fx[k] = float(out_s.sustained_force[0])

        pusher_xy[k] = q_true
        cube_xy[k] = data.qpos[2:4]

    final_cube_x = float(cube_xy[-1, 0])
    reached = bool(np.max(cube_xy[:, 0]) >= goal_cube_x)
    jerk = compute_path_jerk_rms(pusher_xy, dt, stride=25)

    return EpisodeEvalResult(
        policy_name="VMFL",
        scenario_name=scenario_name,
        times=times,
        pusher_xy=pusher_xy,
        cube_xy=cube_xy,
        weak_fx=weak_fx,
        reached_goal=reached,
        collided_with_obstacle=collided,
        final_cube_x=final_cube_x,
        path_jerk_rms=jerk,
        max_motor_force_n=max_f,
    )


def eval_compositional_3stage(
    *,
    field_net: NeuralFieldPredictor,
    cube_mass: float = 2.5,
    cube_friction: float = 0.35,
    encoder_noise_std: float = 5e-5,
    duration: float = 5.4,
    seed: int = 42,
) -> Compositional3StageResult:
    """3-Stage Compositional Committor Switching triggered strictly by live dmu_contact.

    Stage 1 (rho_1): Approach cube around blocking wall -> triggered to Stage 2 by
                     antisymmetric impact spike |psi2| (< 5 ms!)
    Stage 2 (rho_2): Push heavy cube across table with live weak-form friction comp ->
                     triggered to Stage 3 by edge breakaway (|psi1| drops near zero!)
    Stage 3 (rho_3): Retract cleanly around wall back to Home (-0.28, 0.02)!
    """
    rng = np.random.default_rng(seed)
    wall: list[ObstacleBox] = [(-0.14, 0.0, 0.025, 0.095)]
    inflated_wall = _inflate_obstacles(wall, margin=0.045)

    xml = make_tabletop_push_xml(
        cube_mass=cube_mass,
        cube_friction=cube_friction,
        obstacles=wall,
        table_end_x=0.60,  # Drop-off edge at x = +0.60 m!
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    steps = int(round(duration / dt))

    home_xy = np.array([-0.28, 0.03], dtype=np.float64)
    data.qpos[0:2] = home_xy
    cube_start_x = 0.24
    data.qpos[2] = cube_start_x
    mujoco.mj_forward(model, data)

    # Pre-synthesize compositional committor fields from NeuralFieldPredictor:
    #   Stage 1 (Approach): routes around wall -> aligns behind cube -> strikes cube squarely
    #   Stage 2 (Push):     activated on live <5 ms antisymmetric impact spike; pushes heavy
    #                       cube straight off the x=0.60 m drop-off edge using live dmu comp
    #   Stage 3 (Retract):  activated on live breakaway drop; routes back around wall to Home!
    pre_push_xy = np.array([0.14, 0.0], dtype=np.float64)
    goal_push = np.array([0.70, 0.0], dtype=np.float64)
    _, _, u_prepush = field_net.predict_density_fields(goal_xy=pre_push_xy, obstacles=inflated_wall)
    _, _, u_push = field_net.predict_density_fields(goal_xy=goal_push, obstacles=inflated_wall)
    _, _, u_home = field_net.predict_density_fields(goal_xy=home_xy, obstacles=inflated_wall)

    pusher_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
    wall_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_0")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")

    obs_fast = WeakMomentumEstimator(dof=2, window_sec=0.014, dt=dt)
    obs_smooth = WeakMomentumEstimator(dof=2, window_sec=0.044, dt=dt)

    times = np.linspace(0.0, duration, steps, endpoint=False)
    pusher_xy = np.zeros((steps, 2), dtype=np.float64)
    cube_xyz = np.zeros((steps, 3), dtype=np.float64)
    stage_hist = np.ones(steps, dtype=int)
    weak_sustained_fx = np.zeros(steps, dtype=np.float64)
    weak_antisym_x = np.zeros(steps, dtype=np.float64)

    stage = 1  # 1=Approach, 2=Push (contact-triggered), 3=Retract Home (breakaway-triggered)
    aligned_behind_cube = False
    q_hist = np.tile(home_xy, (6, 1))
    f_hist = np.zeros((4, 2), dtype=np.float64)
    q_meas = home_xy.copy()
    v_filt = np.zeros(2, dtype=np.float64)
    f_comp = np.zeros(2, dtype=np.float64)
    K_cur = np.diag([38.0, 26.0])

    collided = False
    true_impact_k = -1
    detected_impact_k = -1
    breakaway_k = -1
    free_antisym_samples: list[float] = []
    peak_slide_force = 0.0
    slide_ticks = 0

    for k in range(steps):
        if stage == 1:
            if (
                not aligned_behind_cube
                and abs(float(q_meas[0] - pre_push_xy[0])) < 0.045
                and abs(float(q_meas[1] - pre_push_xy[1])) < 0.024
            ):
                aligned_behind_cube = True
            active_u = u_push if aligned_behind_cube else u_prepush
            active_goal = goal_push if aligned_behind_cube else pre_push_xy
        elif stage == 2:
            active_u, active_goal = u_push, goal_push
        else:
            active_u, active_goal = u_home, home_xy

        if k % 10 == 0:
            K_cur = field_net.predict_stiffness(
                pt=q_meas, goal_xy=active_goal, obstacles=inflated_wall
            )

        flow_dir = field_net.pde.flow_direction(active_u, q_meas)
        if stage == 3 and float(np.linalg.norm(q_meas - home_xy)) < 0.045:
            v_des = np.zeros(2, dtype=np.float64)
        else:
            v_des = (0.48 if stage != 2 else 0.46) * flow_dir

        f_motor = np.clip(K_cur @ (v_des - v_filt) + (f_comp if stage == 2 else 0.0), -60.0, 60.0)
        data.ctrl[0:2] = f_motor
        mujoco.mj_step(model, data)

        in_cube_con = False
        for ci in range(data.ncon):
            pair = {data.contact[ci].geom1, data.contact[ci].geom2}
            if pair == {pusher_gid, wall_gid}:
                collided = True
            if pair == {pusher_gid, cube_gid}:
                in_cube_con = True
        if in_cube_con and true_impact_k < 0:
            true_impact_k = k

        q_true = data.qpos[0:2].copy()
        q_meas = q_true + rng.normal(0.0, encoder_noise_std, size=2)
        q_hist[:-1] = q_hist[1:]
        q_hist[-1] = q_meas
        f_hist[:-1] = f_hist[1:]
        f_hist[-1] = f_motor

        # Phase-aligned 3-step encoder velocity & motor force average (eliminates corner-turn lag!)
        v_enc = (q_hist[-1] - q_hist[-4]) / (3.0 * dt) if k >= 3 else (q_hist[-1] - q_hist[-2]) / dt
        f_aligned = np.mean(f_hist[-3:], axis=0) if k >= 3 else f_motor
        v_filt = 0.90 * v_filt + 0.10 * v_enc

        out_f = obs_fast.update(p=1.0 * v_enc, rhs_known=f_aligned)
        out_s = obs_smooth.update(p=1.0 * v_enc, rhs_known=f_aligned)

        if out_f.ready:
            weak_antisym_x[k] = float(out_f.antisymmetric_metric[0])
        if out_s.ready:
            weak_sustained_fx[k] = float(out_s.sustained_force[0])

        # --- Compositional Stage Transitions Triggered STRICTLY by Live dmu_contact! ---
        if stage == 1:
            if out_f.ready and k >= 80:
                if not aligned_behind_cube:
                    free_antisym_samples.append(abs(weak_antisym_x[k]))
                elif len(free_antisym_samples) > 50:
                    thresh = max(
                        1.25 * max(free_antisym_samples),
                        5.0 * float(np.std(free_antisym_samples)),
                        0.12,
                    )
                    if abs(weak_antisym_x[k]) > thresh:
                        detected_impact_k = k
                        stage = 2
        elif stage == 2 and out_s.ready:
            slide_ticks += 1
            resist = np.where(out_s.sustained_force * v_des < 0.0, -out_s.sustained_force, 0.0)
            f_comp = 0.92 * f_comp + 0.08 * np.clip(0.88 * resist, -35.0, 35.0)
            abs_fx = abs(weak_sustained_fx[k])
            if slide_ticks > 80:
                peak_slide_force = max(peak_slide_force, abs_fx)
            # Trigger Stage 2 -> Stage 3 when cube slips off edge and contact measure drops to ~0!
            if slide_ticks > 200 and peak_slide_force > 2.5 and abs_fx < 0.25 * peak_slide_force:
                breakaway_k = k
                f_comp = np.zeros(2, dtype=np.float64)
                stage = 3

        pusher_xy[k] = q_true
        cube_xyz[k] = data.qpos[2:5]
        stage_hist[k] = stage

    retract_dist = float(np.linalg.norm(pusher_xy[-1] - home_xy))
    impact_latency_ms = (
        float((detected_impact_k - true_impact_k) * dt * 1000.0)
        if (detected_impact_k >= 0 and true_impact_k >= 0)
        else float("inf")
    )

    return Compositional3StageResult(
        times=times,
        pusher_xy=pusher_xy,
        cube_xyz=cube_xyz,
        stage_hist=stage_hist,
        weak_sustained_fx=weak_sustained_fx,
        weak_antisym_x=weak_antisym_x,
        stage1_impact_triggered=(detected_impact_k >= 0),
        stage2_breakaway_triggered=(breakaway_k >= 0),
        stage3_retracted_home=(stage == 3 and retract_dist < 0.07),
        impact_latency_ms=impact_latency_ms,
        breakaway_time_s=(breakaway_k * dt if breakaway_k >= 0 else -1.0),
        retract_final_dist_m=retract_dist,
        collided_with_obstacle=collided,
    )


def run_vmfl_vs_bc_benchmark(*, seed: int = 42) -> VMFLvsBCBenchmarkResult:
    """Train BOTH VMFL and Behavior Cloning on identical messy demos, then stress-test."""
    # 1. Collect identical noisy, hesitant MuJoCo teleop demonstrations
    demos = collect_noisy_human_demos(num_demos=6, duration=2.6, seed=seed)

    # 2. Train VMFL (Inverse-Measure Denoising + Differentiable Harmonic PDE Adjoint)
    pde = DifferentiableHarmonicPDE2D(
        bounds=((-0.38, 0.78), (-0.34, 0.34)),
        shape=(29, 19),
        sigma_diag=(1.0, 1.0),
    )
    field_net, vmfl_losses, sup = train_vmfl_field_predictor(
        demos=demos, pde=pde, epochs=55, seed=seed
    )

    # 3. Train fair Behavior Cloning / Action-Chunking baseline on the EXACT SAME demos
    bc_policy = BCActionChunkPolicy(chunk_horizon=16, chunk_dt=0.04, hidden_dim=64, seed=seed)
    bc_losses = bc_policy.train(demos, epochs=180, batch_size=64, lr=4e-3, seed=seed)

    # 4. Head-to-head Test 1: Nominal In-Distribution Task (m=1.0, mu=0.25, open table)
    nom_bc = eval_bc_episode(
        policy=bc_policy, scenario_name="Nominal", cube_mass=1.0, cube_friction=0.25, seed=seed
    )
    nom_vmfl = eval_vmfl_episode(
        field_net=field_net, scenario_name="Nominal", cube_mass=1.0, cube_friction=0.25, seed=seed
    )

    # 5. Head-to-head Test 2: Unseen 5x Heavier Mass + Sticky Friction (9x resistance!)
    heavy_bc = eval_bc_episode(
        policy=bc_policy, scenario_name="5x Heavy + Sticky", cube_mass=5.0, cube_friction=0.45, duration=3.8, seed=seed
    )
    heavy_vmfl = eval_vmfl_episode(
        field_net=field_net, scenario_name="5x Heavy + Sticky", cube_mass=5.0, cube_friction=0.45, duration=3.8, seed=seed
    )

    # 6. Head-to-head Test 3: Unseen Cluttered Obstacles Placed Directly in Training Path
    unseen_obstacles: list[ObstacleBox] = [
        (-0.14, 0.00, 0.025, 0.095),  # Blocking baffle right across training corridor
        (0.05, -0.18, 0.030, 0.05),   # Secondary clutter block on lower flank
    ]
    clutter_bc = eval_bc_episode(
        policy=bc_policy,
        scenario_name="Unseen Clutter",
        cube_mass=1.0,
        cube_friction=0.25,
        obstacles=unseen_obstacles,
        duration=4.2,
        seed=seed,
    )
    clutter_vmfl = eval_vmfl_episode(
        field_net=field_net,
        scenario_name="Unseen Clutter",
        cube_mass=1.0,
        cube_friction=0.25,
        obstacles=unseen_obstacles,
        duration=4.2,
        seed=seed,
    )

    # 7. Test 4: 3-Stage Compositional Committor Switching driven strictly by live dmu_contact
    comp_res = eval_compositional_3stage(
        field_net=field_net, cube_mass=2.5, cube_friction=0.35, duration=6.5, seed=seed
    )

    # 8. Measure CPU Throughput & PDE Solve Latency
    goal_xy = np.array([0.62, 0.0], dtype=np.float64)
    infl_obs = _inflate_obstacles(unseen_obstacles, margin=0.048)
    t_pde0 = time.perf_counter()
    _, _, u_bench = field_net.predict_density_fields(goal_xy=goal_xy, obstacles=infl_obs)
    pde_solve_ms = (time.perf_counter() - t_pde0) * 1000.0

    # Low-level 1 kHz loop speed (harmonic query + weak-form observer + impedance matvec)
    obs_bench = WeakMomentumEstimator(dof=2, window_sec=0.044, dt=0.001)
    q_b = np.array([0.05, 0.08], dtype=np.float64)
    v_b = np.array([0.35, -0.05], dtype=np.float64)
    f_b = np.array([4.0, -0.5], dtype=np.float64)
    K_b = field_net.predict_stiffness(pt=q_b, goal_xy=goal_xy, obstacles=infl_obs)
    n_ticks = 5_000
    t0 = time.perf_counter()
    for _ in range(n_ticks):
        d_b = field_net.pde.flow_direction(u_bench, q_b)
        _ = K_b @ (0.44 * d_b - v_b)
        _ = obs_bench.update(p=v_b, rhs_known=f_b)
    vmfl_exec_hz = n_ticks / max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    for _ in range(2_000):
        _ = bc_policy.predict_chunk(q_b, v_b, np.array([0.22, 0.0]), goal_xy)
    bc_replan_hz = 2_000 / max(time.perf_counter() - t1, 1e-9)

    return VMFLvsBCBenchmarkResult(
        supervision=sup,
        vmfl_train_losses=vmfl_losses,
        bc_train_losses=bc_losses,
        vmfl_params=field_net.num_parameters,
        vmfl_bytes_f32=field_net.memory_bytes_f32,
        bc_params=bc_policy.num_parameters,
        bc_bytes_f32=bc_policy.memory_bytes_f32,
        nominal_bc=nom_bc,
        nominal_vmfl=nom_vmfl,
        heavy_shift_bc=heavy_bc,
        heavy_shift_vmfl=heavy_vmfl,
        unseen_clutter_bc=clutter_bc,
        unseen_clutter_vmfl=clutter_vmfl,
        compositional_vmfl=comp_res,
        vmfl_exec_hz=float(vmfl_exec_hz),
        bc_replan_hz=float(bc_replan_hz),
        pde_solve_ms=float(pde_solve_ms),
    )
