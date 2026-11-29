"""Unified 4-Layer Manipulation Agent (VLM + 3D VMFL + 7-DoF MIHC + Zero-IK RPFC)
and Head-to-Head 7-DoF Franka Panda MuJoCo Benchmark Suite.

Connects all four novel layers with ZERO ground-truth pose cheating:
  Layer 1 (VLM / RGB-D):    Real MuJoCo mj_multiRay RGB-D camera -> 3D semantic plan
  Layer 2 (3D VMFL PDE):    Compact-support C^1 ReLU^2 3D densities + Stencil PCG + SPD K(x)
  Layer 3 (7-DoF MIHC):     Zero-q_ddot weak-form Radon momentum observer + live contact trigger
  Layer 4 (7-DoF RPFC):     Zero-IK Riemannian covariant operational-space torque controller
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np

from vmfl_stack.bc_7dof_baseline import BC7DoFActionChunkPolicy, PandaDemo7DoF
from vmfl_stack.mihc_7dof_observer import MIHC7DoFObserver
from vmfl_stack.rpfc_7dof_controller import RPFC7DoFController
from vmfl_stack.vlm_semantic_planner import (
    GroundedObstacle3D,
    RGBDColorDepthGrounder,
    SemanticScenePlan,
    VLMSemanticPlanner,
)
from vmfl_stack.vmfl_3d_field_net import (
    DifferentiableHarmonicPDE3D,
    NeuralFieldPredictor3D,
    ObstacleBox3D,
    box3d_sdf_and_normal,
    train_3d_field_predictor,
)
from vmfl_stack.workcell_env import (
    BlockSpec,
    ObstacleSpec3D,
    PandaWorkcellEnv,
    RGBDFrame,
    WorkcellConfig,
    ZoneSpec,
)


def compute_3d_jerk_rms(positions: np.ndarray, dt: float, stride: int = 25) -> float:
    """Compute RMS 3D jerk ||d^3 x / dt^3|| over subsampled EE trajectory."""
    pts = positions[::stride]
    if len(pts) < 5:
        return 0.0
    h = dt * stride
    j = np.diff(pts, n=3, axis=0) / (h**3)
    return float(np.sqrt(np.mean(np.sum(j * j, axis=1))))


def _inflate_grounded_obstacles(
    obstacles: Sequence[GroundedObstacle3D],
    margin_xyz: tuple[float, float, float] = (0.044, 0.020, 0.024),
) -> list[ObstacleBox3D]:
    mx, my, mz = margin_xyz
    return [
        (
            float(o.center[0]),
            float(o.center[1]),
            float(o.center[2]),
            float(o.half_extents[0]) + mx,
            float(o.half_extents[1]) + my,
            float(o.half_extents[2]) + mz,
            o.material_tag,
        )
        for o in obstacles
    ]


@dataclass
class FullStackEpisodeResult:
    """Complete telemetry and quantitative outcome of one 7-DoF Panda rollout."""

    policy_name: str
    scenario_name: str
    instruction: str
    target_block_name: str
    goal_zone_xy: np.ndarray
    times: np.ndarray
    ee_pos: np.ndarray                 # (T, 3)
    block_pos: np.ndarray              # (T, 3)
    stage_hist: np.ndarray             # (T,) int
    weak_force_axis: np.ndarray        # (T,) N along push axis
    weak_impulse_axis: np.ndarray      # (T,) antisymmetric impulse along push axis
    reached_goal: bool
    final_block_goal_dist_m: float
    collided_with_obstacle: bool
    ee_jerk_rms: float
    impact_triggered: bool
    impact_latency_ms: float
    retracted_home: bool
    retract_dist_m: float
    mean_k_near_fragile: float
    mean_k_open: float
    perception_error_mm: float
    pde_solve_ms: float
    rgbd_overhead: RGBDFrame | None = None
    rgbd_front: RGBDFrame | None = None
    plan: SemanticScenePlan | None = None


@dataclass
class FullStackBenchmarkResult:
    """Complete head-to-head results across all 4 language-guided 7-DoF Panda scenarios."""

    vmfl_params: int
    vmfl_bytes_f32: int
    vmfl_losses: list[float]
    bc_params: int
    bc_bytes_f32: int
    bc_losses: list[float]
    raw_demo_jerk_rms: float
    nominal_bc: FullStackEpisodeResult
    nominal_vmfl: FullStackEpisodeResult
    heavy_bc: FullStackEpisodeResult
    heavy_vmfl: FullStackEpisodeResult
    barrier_bc: FullStackEpisodeResult
    barrier_vmfl: FullStackEpisodeResult
    language_switch_vmfl: FullStackEpisodeResult
    ctrl_loop_hz: float
    pde_solve_ms: float


def collect_7dof_noisy_demos(
    *,
    num_demos: int = 4,
    duration: float = 2.4,
    seed: int = 42,
) -> list[PandaDemo7DoF]:
    """Collect noisy, hesitant open-table 7-DoF Panda demos (Red Block -> Green Zone)."""
    rng = np.random.default_rng(seed)
    demos: list[PandaDemo7DoF] = []

    for d_idx in range(num_demos):
        cfg = WorkcellConfig()  # Nominal open table: red_block 0.55 kg, mu=0.22, no obstacles
        env = PandaWorkcellEnv(cfg)
        ctrl = RPFC7DoFController(env.q_min, env.q_max, env.HOME_Q, env.torque_limit)
        obs = MIHC7DoFObserver(dt=env.dt)

        # Slight randomized starting joint perturbation around HOME_Q
        q0 = env.HOME_Q + rng.normal(0.0, 0.015, size=7)
        env.reset(q0)
        _, _, _, _, M0, _ = env.compute_arm_dynamics(env.q, env.qdot)
        obs.reset(q_init=env.q, M_init=M0)

        steps = int(round(duration / env.dt))
        times = np.linspace(0.0, duration, steps, endpoint=False)
        q_log = np.zeros((steps, 7), dtype=np.float64)
        qd_log = np.zeros((steps, 7), dtype=np.float64)
        ee_log = np.zeros((steps, 3), dtype=np.float64)
        blk_log = np.zeros((steps, 3), dtype=np.float64)
        tau_log = np.zeros((steps, 7), dtype=np.float64)

        wobble_freq = float(rng.uniform(2.6, 3.8))
        wobble_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        hes_center = float(rng.uniform(0.45, 0.70))
        K_demo = np.diag([80.0, 80.0, 90.0])
        goal_pos = np.array([0.48, 0.22, 0.044], dtype=np.float64)

        contact_ee = np.array([0.48, -0.05, 0.044], dtype=np.float64)
        contact_found = False

        for k in range(steps):
            t = times[k]
            q_cur, qd_cur = env.q, env.qdot
            ee_p, ee_r, Jp, Jr, M, h = env.compute_arm_dynamics(q_cur, qd_cur)

            # Human-style teleop velocity: hesitates mid-approach + lateral wobble on x/z
            hes_scale = 0.25 if abs(t - hes_center) < 0.12 else 1.0
            wobble_x = 0.018 * np.sin(2.0 * np.pi * wobble_freq * t + wobble_phase)
            wobble_z = 0.010 * np.cos(2.0 * np.pi * (wobble_freq * 0.8) * t)
            target_x = 0.48 + wobble_x
            target_z = 0.044 + (wobble_z if ee_p[1] < -0.07 else 0.0)
            vy = 0.28 * hes_scale if ee_p[1] < 0.185 else 0.0
            v_des = np.array(
                [3.0 * (target_x - ee_p[0]), vy, 3.0 * (target_z - ee_p[2])],
                dtype=np.float64,
            )
            vn = float(np.linalg.norm(v_des))
            if vn > 0.34:
                v_des *= 0.34 / vn

            tau = ctrl.compute_torque(
                q=q_cur, qdot=qd_cur, ee_rot=ee_r, Jp=Jp, Jr=Jr, M=M, h_bias=h, v_des=v_des, K_spd=K_demo
            )
            env.step_torque(tau)

            # Inverse-measure automatic contact onset extraction from weak-form momentum observer
            out = obs.update_from_env(
                q_meas=env.q, tau_applied=tau, compute_arm_dynamics=env.compute_arm_dynamics
            )
            if (not contact_found) and out.ready_smooth and out.ee_force_sustained[1] < -0.85:
                contact_ee = env.ee_pos.copy()
                contact_found = True

            q_log[k] = q_cur
            qd_log[k] = qd_cur
            ee_log[k] = ee_p
            blk_log[k] = env.block_pos("red_block")
            tau_log[k] = tau

        demos.append(
            PandaDemo7DoF(
                times=times,
                q=q_log,
                qdot=qd_log,
                ee_pos=ee_log,
                block_pos=blk_log,
                goal_pos=goal_pos,
                tau=tau_log,
                contact_ee_pos=contact_ee,
                raw_ee_jerk=compute_3d_jerk_rms(ee_log, env.dt, stride=25),
            )
        )
    return demos


def eval_bc_7dof_episode(
    *,
    policy: BC7DoFActionChunkPolicy,
    config: WorkcellConfig,
    scenario_name: str,
    instruction: str,
    target_block_name: str = "red_block",
    goal_zone_xy: tuple[float, float] = (0.48, 0.21),
    duration: float = 2.8,
    encoder_noise_std: float = 5e-5,
    seed: int = 42,
) -> FullStackEpisodeResult:
    """Evaluate fair 7-DoF Action-Chunking BC baseline (joint PD + velocity FF + gravity comp)."""
    rng = np.random.default_rng(seed)
    env = PandaWorkcellEnv(config)
    steps = int(round(duration / env.dt))
    times = np.linspace(0.0, duration, steps, endpoint=False)

    ee_log = np.zeros((steps, 3), dtype=np.float64)
    blk_log = np.zeros((steps, 3), dtype=np.float64)
    stage_log = np.ones(steps, dtype=int)
    goal_3d = np.array([goal_zone_xy[0], goal_zone_xy[1], 0.044], dtype=np.float64)

    chunk_ticks = max(int(round(policy.chunk_dt / env.dt)), 1)
    replan_every = 4 * chunk_ticks  # Receding-horizon replan every 160 ms (standard ACT cadence)
    # Inertia-matched joint PD gains (strong enough for nominal 0.55kg block; no live force comp)
    kp_j = np.array([105.0, 105.0, 85.0, 85.0, 22.0, 18.0, 12.0], dtype=np.float64)
    kd_j = np.array([13.0, 13.0, 10.5, 10.5, 2.0, 1.5, 1.0], dtype=np.float64)

    chunk = np.tile(env.q, (policy.chunk_horizon, 1))
    q_chunk_start = env.q.copy()
    q_des = env.q.copy()
    chunk_step = 0
    hit_obs = False

    q_meas = env.q.copy()
    q_hist = np.tile(q_meas, (6, 1))
    qd_filt = np.zeros(7, dtype=np.float64)

    for k in range(steps):
        ee_p, _, _, _, _, h = env.compute_arm_dynamics(q_meas, qd_filt)
        blk_p = env.block_pos(target_block_name)

        if k == 0 or chunk_step >= replan_every:
            raw_chunk = policy.predict_joint_chunk(q_meas, qd_filt, ee_p, blk_p, goal_3d)
            chunk = np.clip(raw_chunk, env.q_min[None, :] + 0.05, env.q_max[None, :] - 0.05)
            q_chunk_start = q_des.copy()
            chunk_step = 0

        idx = min(chunk_step // chunk_ticks, policy.chunk_horizon - 1)
        frac = (chunk_step % chunk_ticks) / float(chunk_ticks)
        q_prev_wp = q_chunk_start if idx == 0 else chunk[idx - 1]
        q_next_wp = chunk[idx]
        q_des = (1.0 - frac) * q_prev_wp + frac * q_next_wp
        qd_des = (q_next_wp - q_prev_wp) / policy.chunk_dt
        chunk_step += 1

        # Standard open-loop joint impedance tracking (nominal PD gains + gravity comp)
        tau = h + kp_j * (q_des - q_meas) + kd_j * (qd_des - qd_filt)
        info = env.step_torque(tau)
        if info["hit_obstacle"]:
            hit_obs = True

        q_meas = env.q + rng.normal(0.0, encoder_noise_std, size=7)
        q_hist[:-1] = q_hist[1:]
        q_hist[-1] = q_meas
        qd_enc = (q_hist[-1] - q_hist[-4]) / (3.0 * env.dt) if k >= 3 else (q_hist[-1] - q_hist[-2]) / env.dt
        qd_filt = 0.55 * qd_filt + 0.45 * qd_enc

        ee_log[k] = env.ee_pos
        blk_log[k] = env.block_pos(target_block_name)

    final_blk = blk_log[-1]
    dist_goal = float(np.linalg.norm(final_blk[:2] - np.array(goal_zone_xy)))
    reached = bool(dist_goal < 0.085)

    return FullStackEpisodeResult(
        policy_name="7-DoF BC (Action-Chunk)",
        scenario_name=scenario_name,
        instruction=instruction,
        target_block_name=target_block_name,
        goal_zone_xy=np.array(goal_zone_xy, dtype=np.float64),
        times=times,
        ee_pos=ee_log,
        block_pos=blk_log,
        stage_hist=stage_log,
        weak_force_axis=np.zeros(steps, dtype=np.float64),
        weak_impulse_axis=np.zeros(steps, dtype=np.float64),
        reached_goal=reached,
        final_block_goal_dist_m=dist_goal,
        collided_with_obstacle=hit_obs,
        ee_jerk_rms=compute_3d_jerk_rms(ee_log, env.dt, stride=25),
        impact_triggered=False,
        impact_latency_ms=float("inf"),
        retracted_home=False,
        retract_dist_m=float("inf"),
        mean_k_near_fragile=0.0,
        mean_k_open=0.0,
        perception_error_mm=0.0,
        pde_solve_ms=0.0,
    )


class UnifiedVMFLAgent:
    """Full 4-Layer Agent: Layer 1 (VLM/RGB-D) + Layer 2 (3D VMFL) + Layer 3 (MIHC) + Layer 4 (RPFC)."""

    def __init__(
        self,
        planner: VLMSemanticPlanner,
        field_net: NeuralFieldPredictor3D,
    ) -> None:
        self.planner = planner
        self.field_net = field_net

    def run_episode(
        self,
        *,
        config: WorkcellConfig,
        scenario_name: str,
        instruction: str,
        target_block_name: str,
        goal_zone_xy: tuple[float, float],
        retract_to_home: bool = False,
        duration: float = 3.8,
        encoder_noise_std: float = 5e-5,
        seed: int = 42,
        capture_front_view: bool = False,
        camera_size: tuple[int, int] = (128, 96),
    ) -> FullStackEpisodeResult:
        """Execute full 4-layer VLM + 3D VMFL + 7-DoF MIHC + Zero-IK RPFC closed-loop episode."""
        rng = np.random.default_rng(seed)
        env = PandaWorkcellEnv(config)
        home_ee = env.ee_pos.copy()

        # --- LAYER 1 (1-5 Hz Async): Real MuJoCo RGB-D Camera -> VLM Semantic Grounding ---
        cam_w, cam_h = camera_size
        rgbd_overhead = env.capture_rgbd("overhead_cam", width=cam_w, height=cam_h)
        rgbd_front = env.capture_rgbd("front_cam", width=cam_w, height=cam_h) if capture_front_view else None
        plan = self.planner.ground_scene(rgbd_overhead, instruction)

        # Measure perception accuracy purely for reporting (agent ONLY uses `plan`!)
        true_blk_pos = env.block_pos(target_block_name)
        perc_err_mm = float(np.linalg.norm(plan.target_center[:2] - true_blk_pos[:2]) * 1000.0)

        # --- LAYER 2 (20-50 Hz): 3D VMFL Neural Field Predictor + 3D Stencil PCG Harmonic PDE ---
        infl_obs = _inflate_grounded_obstacles(plan.obstacles)
        is_heavy = plan.target_material == "heavy"
        push_axis = plan.push_axis
        push_z = float(plan.target_center[2]) + 0.010

        # Pre-push alignment pose & final push target (all derived from VLM/RGB-D `plan`!)
        pre_push_pos = plan.pre_push_pos.copy()
        push_end_pos = np.array(
            [
                plan.goal_center[0] - 0.030 * push_axis[0],
                plan.goal_center[1] - 0.030 * push_axis[1],
                push_z,
            ],
            dtype=np.float64,
        )

        t_pde0 = time.perf_counter()
        _, _, u_prepush = self.field_net.predict_density_fields(
            goal_xyz=pre_push_pos, obstacles=infl_obs, is_target_heavy=is_heavy
        )
        pde_solve_ms = (time.perf_counter() - t_pde0) * 1000.0
        _, _, u_push = self.field_net.predict_density_fields(
            goal_xyz=push_end_pos, obstacles=infl_obs, is_target_heavy=is_heavy
        )
        u_home = None
        if retract_to_home:
            _, _, u_home = self.field_net.predict_density_fields(
                goal_xyz=home_ee, obstacles=infl_obs, is_target_heavy=False
            )

        # --- LAYER 3 (1 kHz): 7-DoF MIHC Weak-Form Radon Momentum Observer ---
        obs = MIHC7DoFObserver(dt=env.dt)
        _, _, _, _, M0, _ = env.compute_arm_dynamics(env.q, env.qdot)
        obs.reset(q_init=env.q, M_init=M0)

        # --- LAYER 4 (1 kHz): Zero-IK 7-DoF Riemannian Geodesic Controller ---
        ctrl = RPFC7DoFController(env.q_min, env.q_max, env.HOME_Q, env.torque_limit)

        steps = int(round(duration / env.dt))
        times = np.linspace(0.0, duration, steps, endpoint=False)
        ee_log = np.zeros((steps, 3), dtype=np.float64)
        blk_log = np.zeros((steps, 3), dtype=np.float64)
        stage_log = np.ones(steps, dtype=int)
        weak_f_log = np.zeros(steps, dtype=np.float64)
        weak_imp_log = np.zeros(steps, dtype=np.float64)

        stage = 1  # 1=Approach/Align, 2=Push (contact-triggered!), 3=Retract Home
        aligned_prepush = False
        aligned_ticks = 0
        q_meas = env.q.copy()
        qd_filt = np.zeros(7, dtype=np.float64)
        f_comp = np.zeros(3, dtype=np.float64)
        K_cur = np.diag([75.0, 75.0, 85.0])

        hit_obs = False
        true_hit_k = -1
        det_hit_k = -1
        free_imp_samples: list[float] = []
        k_frag_vals: list[float] = []
        k_open_vals: list[float] = []
        hold_at_goal_ticks = 0

        # Lateral normal perpendicular to horizontal push_axis
        lat_axis = np.array([-push_axis[1], push_axis[0], 0.0], dtype=np.float64)

        for k in range(steps):
            ee_p, ee_r, Jp, Jr, M, h = env.compute_arm_dynamics(q_meas, qd_filt)

            # Select active 3D harmonic committor field
            if stage == 1:
                if not aligned_prepush:
                    err_pre = ee_p - pre_push_pos
                    if float(np.linalg.norm(err_pre[:2])) < 0.034 and abs(float(err_pre[2])) < 0.030:
                        aligned_prepush = True
                active_u = u_push if aligned_prepush else u_prepush
                active_goal = push_end_pos if aligned_prepush else pre_push_pos
            elif stage == 2:
                active_u = u_push
                active_goal = push_end_pos
            else:
                active_u = u_home if u_home is not None else u_prepush
                active_goal = home_ee

            # Query VLM-material-conditioned 3x3 SPD stiffness K(x) at 100 Hz
            if k % 10 == 0:
                K_cur = self.field_net.predict_stiffness(
                    pt=ee_p, goal_xyz=active_goal, obstacles=infl_obs, is_target_heavy=is_heavy
                )
                k_trace_mean = float(np.trace(K_cur) / 3.0)
                if infl_obs:
                    sd, _, near_f = box3d_sdf_and_normal(ee_p[None, :], infl_obs)
                    if near_f[0] > 0.5 and sd[0] < 0.085:
                        k_frag_vals.append(k_trace_mean)
                    elif sd[0] > 0.12:
                        k_open_vals.append(k_trace_mean)
                else:
                    k_open_vals.append(k_trace_mean)

            # Compute 3D velocity target from Harmonic PDE flow direction (zero IK!)
            flow_dir = self.field_net.pde.flow_direction(active_u, ee_p)
            pos_corr = np.zeros(3, dtype=np.float64)

            if stage == 1 and not aligned_prepush:
                dist_pre = float(np.linalg.norm(pre_push_pos - ee_p))
                if dist_pre < 0.065:
                    # Smooth local convergence right onto centerline staging pose
                    v_des = np.clip(4.0 * (pre_push_pos - ee_p), -0.28, 0.28)
                else:
                    v_des = 0.34 * flow_dir
            elif stage == 1 and aligned_prepush:
                # Advance cleanly into block face along grounded push axis to trigger live <5ms contact
                lat_err = float(np.dot(plan.target_center - ee_p, lat_axis))
                z_err = push_z - float(ee_p[2])
                v_des = 0.28 * push_axis + (2.8 * lat_err) * lat_axis + np.array([0.0, 0.0, 2.8 * z_err])
            elif stage == 2:
                # Stage 2: Push through block onto grounded goal zone using 3D Harmonic PDE + live dmu comp
                rem_along = float(np.dot(push_end_pos[:2] - ee_p[:2], push_axis[:2]))
                ramp = float(np.clip(rem_along / 0.055, 0.25 if retract_to_home else 0.0, 1.0))
                lat_err = float(np.dot(plan.goal_center - ee_p, lat_axis))
                z_err = push_z - float(ee_p[2])
                # Blend PDE flow with centerline + tabletop push-height stabilization
                push_dir = 0.55 * flow_dir + 0.45 * push_axis
                pn = float(np.linalg.norm(push_dir[:2]))
                if pn > 1e-6:
                    push_dir = np.array([push_dir[0] / pn, push_dir[1] / pn, 0.0], dtype=np.float64)
                v_des = (0.30 * ramp) * push_dir + (3.2 * lat_err) * lat_axis + np.array([0.0, 0.0, 3.2 * z_err])
                if rem_along <= 0.020:
                    hold_at_goal_ticks += 1
                    if retract_to_home and hold_at_goal_ticks >= 60:
                        stage = 3
                        f_comp[:] = 0.0
            else:
                # Stage 3: Retract smoothly around/over fragile barrier back to Home!
                dist_home = float(np.linalg.norm(home_ee - ee_p))
                if dist_home < 0.060:
                    v_des = np.clip(4.0 * (home_ee - ee_p), -0.26, 0.26)
                else:
                    v_des = 0.36 * flow_dir

            # Layer 4: Zero-IK 7-DoF Riemannian Geodesic Torque Law
            tau = ctrl.compute_torque(
                q=q_meas,
                qdot=qd_filt,
                ee_rot=ee_r,
                Jp=Jp,
                Jr=Jr,
                M=M,
                h_bias=h,
                v_des=v_des,
                K_spd=K_cur,
                f_comp=(f_comp if stage == 2 else None),
                pos_correction=pos_corr,
            )
            info = env.step_torque(tau)
            if info["hit_obstacle"]:
                hit_obs = True
            if info.get(f"contact_{target_block_name}", False) and true_hit_k < 0:
                true_hit_k = k

            # Noisy 7-DoF joint encoders -> Layer 3: 7-DoF MIHC Weak-Form Radon Observer (ZERO q_ddot!)
            q_meas = env.q + rng.normal(0.0, encoder_noise_std, size=7)
            out = obs.update_from_env(
                q_meas=q_meas, tau_applied=tau, compute_arm_dynamics=env.compute_arm_dynamics
            )
            qd_filt = 0.85 * qd_filt + 0.15 * out.qdot_enc

            f_axis = float(np.dot(out.ee_force_sustained, push_axis)) if out.ready_smooth else 0.0
            imp_axis = float(np.dot(out.ee_impulse_metric, push_axis)) if out.ready_fast else 0.0
            weak_f_log[k] = f_axis
            weak_imp_log[k] = imp_axis

            # --- Compositional Stage 1 -> Stage 2 Triggered Strictly by Live dmu_contact! ---
            if stage == 1 and out.ready_fast and k >= 120:
                if aligned_prepush:
                    aligned_ticks += 1
                # Include the 20 ms Stage 1a->1b velocity-step settle inside free-space baseline
                if (not aligned_prepush) or aligned_ticks <= 20:
                    free_imp_samples.append(abs(imp_axis))
                else:
                    if len(free_imp_samples) >= 40:
                        p98 = float(np.percentile(free_imp_samples, 98))
                        thresh = max(1.50 * p98, 5.0 * float(np.std(free_imp_samples)), 0.22)
                    else:
                        thresh = 0.22
                    if abs(imp_axis) > thresh or (out.ready_smooth and f_axis < -2.2):
                        det_hit_k = k
                        stage = 2
            elif stage == 2 and out.ready_smooth:
                # Live weak-form resistance compensation: adapts zero-shot to 5x heavy + sticky blocks!
                resist = np.where(out.ee_force_sustained * v_des < 0.0, -out.ee_force_sustained, 0.0)
                f_comp = 0.90 * f_comp + 0.10 * np.clip(0.95 * resist, -42.0, 42.0)

            ee_log[k] = env.ee_pos
            blk_log[k] = env.block_pos(target_block_name)
            stage_log[k] = stage

        final_blk = blk_log[-1]
        dist_goal = float(np.linalg.norm(final_blk[:2] - np.array(goal_zone_xy)))
        reached = bool(dist_goal < 0.085)
        retract_dist = float(np.linalg.norm(ee_log[-1] - home_ee))
        retracted = bool(retract_to_home and stage == 3 and retract_dist < 0.075)
        impact_latency_ms = (
            float((det_hit_k - true_hit_k) * env.dt * 1000.0)
            if (det_hit_k >= 0 and true_hit_k >= 0)
            else float("inf")
        )

        return FullStackEpisodeResult(
            policy_name="VLM+VMFL+MIHC+RPFC",
            scenario_name=scenario_name,
            instruction=instruction,
            target_block_name=target_block_name,
            goal_zone_xy=np.array(goal_zone_xy, dtype=np.float64),
            times=times,
            ee_pos=ee_log,
            block_pos=blk_log,
            stage_hist=stage_log,
            weak_force_axis=weak_f_log,
            weak_impulse_axis=weak_imp_log,
            reached_goal=reached,
            final_block_goal_dist_m=dist_goal,
            collided_with_obstacle=hit_obs,
            ee_jerk_rms=compute_3d_jerk_rms(ee_log, env.dt, stride=25),
            impact_triggered=(det_hit_k >= 0),
            impact_latency_ms=impact_latency_ms,
            retracted_home=retracted,
            retract_dist_m=retract_dist,
            mean_k_near_fragile=(float(np.mean(k_frag_vals)) if k_frag_vals else 0.0),
            mean_k_open=(float(np.mean(k_open_vals)) if k_open_vals else 0.0),
            perception_error_mm=perc_err_mm,
            pde_solve_ms=pde_solve_ms,
            rgbd_overhead=rgbd_overhead,
            rgbd_front=rgbd_front,
            plan=plan,
        )


def run_full_stack_benchmark(
    *,
    planner: VLMSemanticPlanner | None = None,
    seed: int = 42,
) -> FullStackBenchmarkResult:
    """Train BOTH our 3D VMFL stack & 7-DoF BC on identical noisy demos, then stress-test."""
    vlm_planner = planner or RGBDColorDepthGrounder()

    # 1. Collect identical noisy, hesitant nominal 7-DoF Franka Panda demos
    demos = collect_7dof_noisy_demos(num_demos=4, duration=2.4, seed=seed)
    raw_demo_jerk = float(np.mean([d.raw_ee_jerk for d in demos]))

    # 2. Train Layer 2 (3D VMFL NeuralFieldPredictor3D via Implicit Adjoint 3D PDE)
    pde = DifferentiableHarmonicPDE3D()
    demo_goals = [d.goal_pos for d in demos[:2]] + [d.contact_ee_pos for d in demos[:1]]
    field_net, vmfl_losses = train_3d_field_predictor(
        pde=pde, demo_goals=demo_goals, epochs=40, seed=seed
    )

    # 3. Train fair 7-DoF Action-Chunking BC baseline on the EXACT SAME demos
    bc_policy = BC7DoFActionChunkPolicy(chunk_horizon=12, chunk_dt=0.04, hidden_dim=64, seed=seed)
    bc_losses = bc_policy.train(demos, epochs=180, batch_size=64, lr=3e-3, seed=seed)

    agent = UnifiedVMFLAgent(planner=vlm_planner, field_net=field_net)

    # --- Scenario 1: Nominal Language Command (Open Table, 0.55 kg, mu=0.22) ---
    nom_cfg = WorkcellConfig()
    nom_instr = "Push the red block to the green zone"
    nom_bc = eval_bc_7dof_episode(
        policy=bc_policy, config=nom_cfg, scenario_name="1. Nominal", instruction=nom_instr, goal_zone_xy=(0.48, 0.22), duration=3.0, seed=seed
    )
    nom_vmfl = agent.run_episode(
        config=nom_cfg,
        scenario_name="1. Nominal",
        instruction=nom_instr,
        target_block_name="red_block",
        goal_zone_xy=(0.48, 0.22),
        duration=2.8,
        seed=seed,
    )

    # --- Scenario 2: Unseen 5x Heavy + Sticky Block (2.75 kg, mu=0.50 -> 11.3x resistance!) ---
    heavy_cfg = WorkcellConfig(
        blocks=(
            BlockSpec(
                name="red_block",
                color_name="red",
                pos=(0.48, 0.00, 0.035),
                mass=2.75,
                friction=0.50,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
            BlockSpec(
                name="blue_block",
                color_name="blue",
                pos=(0.61, 0.00, 0.035),
                mass=0.55,
                friction=0.22,
                rgba=(0.12, 0.36, 0.92, 1.0),
            ),
        )
    )
    heavy_instr = "Push the heavy red block to the green zone"
    heavy_bc = eval_bc_7dof_episode(
        policy=bc_policy, config=heavy_cfg, scenario_name="2. 5x Heavy+Sticky", instruction=heavy_instr, goal_zone_xy=(0.48, 0.22), duration=3.0, seed=seed
    )
    heavy_vmfl = agent.run_episode(
        config=heavy_cfg,
        scenario_name="2. 5x Heavy+Sticky",
        instruction=heavy_instr,
        target_block_name="red_block",
        goal_zone_xy=(0.48, 0.22),
        duration=3.2,
        seed=seed,
    )

    # --- Scenario 3: Unseen Fragile Glass Barrier + Full 3-Stage Compositional Switching ---
    barrier_cfg = WorkcellConfig(
        blocks=(
            BlockSpec(
                name="red_block",
                color_name="red",
                pos=(0.48, 0.00, 0.035),
                mass=1.65,
                friction=0.35,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
            BlockSpec(
                name="blue_block",
                color_name="blue",
                pos=(0.61, 0.00, 0.035),
                mass=0.55,
                friction=0.22,
                rgba=(0.12, 0.36, 0.92, 1.0),
            ),
        ),
        obstacles=(
            ObstacleSpec3D(
                name="glass_barrier",
                center=(0.48, -0.175, 0.055),
                half_extents=(0.058, 0.013, 0.055),
                rgba=(0.08, 0.82, 0.88, 1.0),
                material_tag="fragile",
            ),
        ),
    )
    barrier_instr = "Push the red block to the green zone while avoiding the fragile glass barrier"
    barrier_bc = eval_bc_7dof_episode(
        policy=bc_policy, config=barrier_cfg, scenario_name="3. Fragile Barrier", instruction=barrier_instr, goal_zone_xy=(0.48, 0.22), duration=3.0, seed=seed
    )
    barrier_vmfl = agent.run_episode(
        config=barrier_cfg,
        scenario_name="3. Fragile Barrier",
        instruction=barrier_instr,
        target_block_name="red_block",
        goal_zone_xy=(0.48, 0.22),
        retract_to_home=True,
        duration=5.8,
        seed=seed,
        capture_front_view=True,
    )

    # --- Scenario 4: Zero-Retraining Language Switch (Blue Block -> Yellow Zone!) ---
    lang_instr = "Push the blue block to the yellow zone"
    lang_vmfl = agent.run_episode(
        config=nom_cfg,
        scenario_name="4. Language Switch (Blue->Yellow)",
        instruction=lang_instr,
        target_block_name="blue_block",
        goal_zone_xy=(0.61, 0.22),
        duration=3.2,
        seed=seed,
    )

    # --- Measure Low-Level 7-DoF Control + Observer CPU Loop Rate ---
    env_b = PandaWorkcellEnv(nom_cfg)
    ctrl_b = RPFC7DoFController(env_b.q_min, env_b.q_max, env_b.HOME_Q, env_b.torque_limit)
    obs_b = MIHC7DoFObserver(dt=env_b.dt)
    ee_p, ee_r, Jp, Jr, M, h = env_b.compute_arm_dynamics(env_b.q, env_b.qdot)
    obs_b.reset(q_init=env_b.q, M_init=M)
    _, _, u_b = field_net.predict_density_fields(goal_xyz=np.array([0.48, 0.21, 0.045]), obstacles=[])
    K_b = np.diag([80.0, 80.0, 90.0])
    n_ticks = 2_000
    t0 = time.perf_counter()
    for _ in range(n_ticks):
        fd = pde.flow_direction(u_b, ee_p)
        tau_b = ctrl_b.compute_torque(
            q=env_b.q, qdot=env_b.qdot, ee_rot=ee_r, Jp=Jp, Jr=Jr, M=M, h_bias=h, v_des=0.3 * fd, K_spd=K_b
        )
        _ = obs_b.update(q_meas=env_b.q, tau_applied=tau_b, Jp=Jp, M=M, h_bias=h)
    ctrl_hz = n_ticks / max(time.perf_counter() - t0, 1e-9)

    return FullStackBenchmarkResult(
        vmfl_params=field_net.num_parameters,
        vmfl_bytes_f32=field_net.memory_bytes_f32,
        vmfl_losses=vmfl_losses,
        bc_params=bc_policy.num_parameters,
        bc_bytes_f32=bc_policy.memory_bytes_f32,
        bc_losses=bc_losses,
        raw_demo_jerk_rms=raw_demo_jerk,
        nominal_bc=nom_bc,
        nominal_vmfl=nom_vmfl,
        heavy_bc=heavy_bc,
        heavy_vmfl=heavy_vmfl,
        barrier_bc=barrier_bc,
        barrier_vmfl=barrier_vmfl,
        language_switch_vmfl=lang_vmfl,
        ctrl_loop_hz=float(ctrl_hz),
        pde_solve_ms=float(barrier_vmfl.pde_solve_ms),
    )
