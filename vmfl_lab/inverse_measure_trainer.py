"""Inverse-Measure Self-Supervised Demo Denoising & VMFL Field Training.

Takes messy, hesitant MuJoCo demonstrations (lateral human jitter + mid-motion
pauses), runs MIHC's weak-form momentum observer over every trajectory to extract
true physical contact events dmu_contact without computing q_ddot, strips out
human hesitation into minimum-action directional + compliance supervision, and
trains NeuralFieldPredictor end-to-end through DifferentiableHarmonicPDE2D via
the Implicit Adjoint method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from mihc_lab.algo1_weak_momentum import WeakMomentumEstimator
from vmfl_lab.differentiable_field_net import (
    DifferentiableHarmonicPDE2D,
    NeuralFieldPredictor,
    ObstacleBox,
    box_sdf_and_normal,
)


def make_tabletop_push_xml(
    *,
    cube_mass: float = 1.0,
    cube_friction: float = 0.25,
    obstacles: Sequence[ObstacleBox] = (),
    table_end_x: float = 0.62,
) -> str:
    """Build a MuJoCo tabletop pushing scene with configurable mass, friction & obstacles."""
    obs_xml_lines: list[str] = []
    for idx, (cx, cy, hx, hy) in enumerate(obstacles):
        obs_xml_lines.append(
            f'    <geom name="obs_{idx}" type="box" pos="{cx:.4f} {cy:.4f} 0.05" '
            f'size="{hx:.4f} {hy:.4f} 0.05" friction="0.2 0.001 0.0001" rgba="0.85 0.25 0.25 1"/>'
        )
    obs_block = "\n".join(obs_xml_lines)

    table_start_x = -0.40
    table_cx = 0.5 * (table_start_x + table_end_x)
    table_hx = 0.5 * (table_end_x - table_start_x)

    return f"""
<mujoco model="vmfl_tabletop_push">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom condim="3" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="box" pos="{table_cx:.4f} 0.0 -0.025" size="{table_hx:.4f} 0.40 0.025"
          friction="{cube_friction} 0.001 0.0001" rgba="0.18 0.22 0.30 1"/>
{obs_block}
    <body name="pusher" pos="0.0 0.0 0.04">
      <joint name="push_x" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="push_y" type="slide" axis="0 1 0" damping="0.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <geom name="pusher_geom" type="box" size="0.022 0.032 0.032"
            friction="0.02 0.001 0.0001" rgba="0.2 0.7 0.95 1"/>
    </body>

    <body name="sliding_cube" pos="0.22 0.0 0.0405">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="{cube_mass}" diaginertia="0.003 0.003 0.003"/>
      <geom name="cube_geom" type="box" size="0.04 0.04 0.04"
            friction="{cube_friction} 0.001 0.0001" rgba="0.95 0.65 0.15 1"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_x" joint="push_x" gear="1" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="act_y" joint="push_y" gear="1" ctrllimited="true" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
"""


@dataclass
class DemoTrajectory:
    """One recorded (noisy, hesitant) MuJoCo teleoperation demonstration."""

    times: np.ndarray
    pusher_xy: np.ndarray      # (T, 2)
    pusher_vel: np.ndarray     # (T, 2)
    cube_xy: np.ndarray        # (T, 2)
    motor_force: np.ndarray    # (T, 2)
    goal_xy: np.ndarray        # (2,)
    dt: float


def compute_path_jerk_rms(xy: np.ndarray, dt: float, stride: int = 10) -> float:
    """Compute RMS 3rd-order spatial jerk along a trajectory (lower = smoother)."""
    sub = xy[::stride]
    h = dt * stride
    if len(sub) < 6:
        return 0.0
    v = np.diff(sub, axis=0) / h
    a = np.diff(v, axis=0) / h
    j = np.diff(a, axis=0) / h
    return float(np.sqrt(np.mean(np.sum(j**2, axis=1))))


def collect_noisy_human_demos(
    *,
    num_demos: int = 6,
    duration: float = 2.6,
    seed: int = 11,
) -> list[DemoTrajectory]:
    """Collect messy, hesitant nominal-physics demos (mass=1.0, mu=0.25, open table).

    Simulates realistic human teleoperator artifacts:
      - Lateral sinusoidal weaving/jitter during approach
      - Unpredictable mid-motion hesitations/pauses
      - Slight initial pose variability
    """
    rng = np.random.default_rng(seed)
    xml = make_tabletop_push_xml(cube_mass=1.0, cube_friction=0.25, obstacles=(), table_end_x=0.72)
    model = mujoco.MjModel.from_xml_string(xml)
    dt = float(model.opt.timestep)
    steps = int(round(duration / dt))
    goal_xy = np.array([0.62, 0.0], dtype=np.float64)

    demos: list[DemoTrajectory] = []
    for d_idx in range(num_demos):
        data = mujoco.MjData(model)
        start_x = -0.28 + rng.uniform(-0.025, 0.025)
        start_y = rng.uniform(-0.035, 0.035)
        cube_y = rng.uniform(-0.02, 0.02)

        data.qpos[0] = start_x
        data.qpos[1] = start_y
        data.qpos[2] = 0.22
        data.qpos[3] = cube_y
        data.qpos[4] = 0.0405
        mujoco.mj_forward(model, data)

        # Random human hesitation time & lateral weave phase
        hes_t = rng.uniform(0.45, 0.85)
        wobble_phase = rng.uniform(0.0, 2.0 * np.pi)
        wobble_amp = rng.uniform(0.022, 0.038)

        times = np.linspace(0.0, duration, steps, endpoint=False)
        pusher_xy = np.zeros((steps, 2), dtype=np.float64)
        pusher_vel = np.zeros((steps, 2), dtype=np.float64)
        cube_xy = np.zeros((steps, 2), dtype=np.float64)
        motor_force = np.zeros((steps, 2), dtype=np.float64)

        for k in range(steps):
            t = k * dt
            q = data.qpos[0:2].copy()
            v = data.qvel[0:2].copy()
            c_xy = data.qpos[2:4].copy()

            # Messy human reference: weaves laterally before contact and hesitates around hes_t
            hes_factor = 0.25 if abs(t - hes_t) < 0.16 else 1.0
            vx_ref = 0.42 * hes_factor
            # Lateral jitter during free approach, settling onto cube y during push
            dist_to_cube = max(c_xy[0] - q[0] - 0.06, 0.0)
            wobble_y = wobble_amp * np.sin(10.5 * t + wobble_phase) * min(dist_to_cube / 0.20, 1.0)
            y_target = c_xy[1] + wobble_y
            vy_ref = 3.2 * (y_target - q[1])

            if c_xy[0] >= 0.56:
                vx_ref = 0.0
                vy_ref = 0.0

            f_cmd = np.clip(
                np.array([32.0 * (vx_ref - v[0]), 28.0 * (vy_ref - v[1])], dtype=np.float64),
                -45.0,
                45.0,
            )
            data.ctrl[0:2] = f_cmd
            mujoco.mj_step(model, data)

            pusher_xy[k] = data.qpos[0:2]
            pusher_vel[k] = data.qvel[0:2]
            cube_xy[k] = data.qpos[2:4]
            motor_force[k] = f_cmd

        demos.append(
            DemoTrajectory(
                times=times,
                pusher_xy=pusher_xy,
                pusher_vel=pusher_vel,
                cube_xy=cube_xy,
                motor_force=motor_force,
                goal_xy=np.array([0.62, cube_y], dtype=np.float64),
                dt=dt,
            )
        )

    return demos


@dataclass
class InverseMeasureSupervision:
    """Denoised physical targets extracted by running MIHC weak-form over messy demos."""

    contact_positions: list[np.ndarray]
    goal_positions: list[np.ndarray]
    clean_waypoints: list[np.ndarray]
    raw_demo_jerk_rms: float
    clean_path_jerk_rms: float


def extract_inverse_measure_supervision(
    demos: Sequence[DemoTrajectory],
) -> InverseMeasureSupervision:
    """Run MIHC weak-form momentum observer over messy demos to strip human jitter.

    Distinguishes real physical contact impulses (dmu_contact != 0) from mid-air
    human pauses/hesitations (dmu_contact == 0), then fits clean minimum-action
    geodesic paths through the physical interaction landmarks.
    """
    contact_positions: list[np.ndarray] = []
    goal_positions: list[np.ndarray] = []
    clean_waypoints: list[np.ndarray] = []
    raw_jerks: list[float] = []
    clean_jerks: list[float] = []

    for demo in demos:
        raw_jerks.append(compute_path_jerk_rms(demo.pusher_xy, demo.dt, stride=25))

        obs = WeakMomentumEstimator(dof=2, window_sec=0.024, dt=demo.dt)
        contact_k = -1
        for k in range(len(demo.times)):
            p = 1.0 * demo.pusher_vel[k]  # pusher mass = 1.0 kg
            out = obs.update(p=p, rhs_known=demo.motor_force[k])
            if out.ready and k > 60:
                # Real physical contact onset has sustained force + antisymmetric impulse
                if abs(out.sustained_force[0]) > 1.2 or abs(out.antisymmetric_metric[0]) > 0.08:
                    contact_k = k
                    break

        if contact_k < 0:
            contact_k = len(demo.times) // 2

        p_start = demo.pusher_xy[0].copy()
        p_contact = demo.pusher_xy[contact_k].copy()
        p_end = demo.goal_xy.copy()

        contact_positions.append(p_contact)
        goal_positions.append(p_end)

        # Minimum-action smooth spline through (start -> physical contact -> goal),
        # stripping all mid-air human lateral weaving & hesitation pauses!
        s1 = np.linspace(0.0, 1.0, 60, endpoint=False)[:, None]
        s2 = np.linspace(0.0, 1.0, 60)[:, None]
        # Smooth cubic Hermite / minimum-jerk interpolation in free space & push
        seg1 = p_start[None, :] + (3 * s1**2 - 2 * s1**3) * (p_contact - p_start)[None, :]
        seg2 = p_contact[None, :] + (3 * s2**2 - 2 * s2**3) * (p_end - p_contact)[None, :]
        clean_path = np.vstack([seg1, seg2])
        clean_waypoints.append(clean_path)
        clean_jerks.append(compute_path_jerk_rms(clean_path, demo.dt * 20.0, stride=1))

    return InverseMeasureSupervision(
        contact_positions=contact_positions,
        goal_positions=goal_positions,
        clean_waypoints=clean_waypoints,
        raw_demo_jerk_rms=float(np.mean(raw_jerks)),
        clean_path_jerk_rms=float(np.mean(clean_jerks)),
    )


def _desired_stiffness_tensor(
    pt: np.ndarray,
    flow_dir: np.ndarray,
    obstacles: Sequence[ObstacleBox],
) -> np.ndarray:
    """Target SPD impedance tensor K*(x): stiff along task flow, soft normal to clutter."""
    sdf, norm = box_sdf_and_normal(pt[None, :], obstacles)
    d = float(sdf[0])
    n = norm[0]

    # Near obstacles/clutter: soft normal compliance (10 N*s/m), stiff tangential glide (42 N*s/m)
    if d < 0.14 and float(np.linalg.norm(n)) > 0.5:
        t_vec = np.array([-n[1], n[0]], dtype=np.float64)
        k_norm = 10.0 + 22.0 * max(d, 0.0) / 0.14
        k_tang = 42.0
        return k_norm * np.outer(n, n) + k_tang * np.outer(t_vec, t_vec)

    # Open workspace / pushing: stiff along flow direction (44), moderate lateral centering (28)
    f = flow_dir / max(float(np.linalg.norm(flow_dir)), 1e-9)
    f_perp = np.array([-f[1], f[0]], dtype=np.float64)
    return 44.0 * np.outer(f, f) + 28.0 * np.outer(f_perp, f_perp)


def train_vmfl_field_predictor(
    *,
    demos: Sequence[DemoTrajectory],
    pde: DifferentiableHarmonicPDE2D,
    epochs: int = 45,
    seed: int = 42,
) -> tuple[NeuralFieldPredictor, list[float], InverseMeasureSupervision]:
    """Train NeuralFieldPredictor via Inverse-Measure denoising + Implicit PDE Adjoint."""
    sup = extract_inverse_measure_supervision(demos)
    net = NeuralFieldPredictor(pde=pde, hidden_dim=32, k_min=8.0, seed=seed)
    rng = np.random.default_rng(seed)

    # Build clean inverse-measure directional targets from the denoised demonstrations
    clean_pts_all: list[np.ndarray] = []
    clean_dirs_all: list[np.ndarray] = []
    for path in sup.clean_waypoints:
        diffs = np.diff(path, axis=0)
        norms = np.linalg.norm(diffs, axis=1, keepdims=True)
        valid = (norms[:, 0] > 1e-4)
        clean_pts_all.append(path[:-1][valid])
        clean_dirs_all.append((diffs[valid] / norms[valid]))

    # Training scenarios:
    #   0: Exact open-table inverse-measure denoised demo task
    #   1: Generic single-block avoidance primitive (different location than test clutter!)
    #      so the network learns the SDF -> (obs_density, soft K_perp) physical mapping
    mean_goal = np.mean(np.array(sup.goal_positions), axis=0)
    demo_pts = np.vstack(clean_pts_all)
    demo_dirs = np.vstack(clean_dirs_all)

    # Symmetric off-axis obstacle training primitives (NEVER the test-time clutter layout!)
    # Teaches isotropic SDF -> (obs_density=high, soft K_perp) with zero +y/-y bias
    train_obs_sets: list[list[ObstacleBox]] = [
        [(0.02, 0.16, 0.05, 0.06)],
        [(0.02, -0.16, 0.05, 0.06)],
    ]
    obs_refs = []
    for obs_list in train_obs_sets:
        sdf_tr, _ = box_sdf_and_normal(pde.grid_pts, obs_list)
        dist_g_tr = np.linalg.norm(pde.grid_pts - mean_goal[None, :], axis=1)
        u_ref = pde.solve(
            obs_density=np.where(sdf_tr <= 0.015, 4.0, 0.0).reshape(pde.shape),
            goal_density=np.where(dist_g_tr <= 0.065, 4.0, 0.0).reshape(pde.shape),
        )
        obs_refs.append((obs_list, sdf_tr, dist_g_tr, u_ref))

    loss_history: list[float] = []
    for ep in range(epochs):
        lr = 2.0e-2 * (0.97**ep)

        # 1. Step on denoised real MuJoCo demo task
        idx_d = rng.choice(len(demo_pts), size=min(24, len(demo_pts)), replace=False)
        pts_d = demo_pts[idx_d]
        dirs_d = demo_dirs[idx_d]
        K_targ_d = np.array([_desired_stiffness_tensor(pts_d[i], dirs_d[i], ()) for i in range(len(pts_d))])
        loss_demo = net.action_residual_step(
            goal_xy=mean_goal,
            obstacles=(),
            sample_pts=pts_d,
            desired_dirs=dirs_d,
            lr=lr,
            stiffness_targets=(pts_d, K_targ_d),
        )

        # 2. Alternate symmetric SDF-obstacle compliance primitives
        obs_list, sdf_tr, dist_g_tr, u_ref_tr = obs_refs[ep % len(obs_refs)]
        free_idx = np.where((sdf_tr > 0.04) & (dist_g_tr > 0.09))[0]
        pick = rng.choice(free_idx, size=min(20, len(free_idx)), replace=False)
        pts_o = pde.grid_pts[pick]
        dirs_o = np.array([pde.flow_direction(u_ref_tr, pts_o[i]) for i in range(len(pts_o))])
        K_targ_o = np.array(
            [_desired_stiffness_tensor(pts_o[i], dirs_o[i], obs_list) for i in range(len(pts_o))]
        )
        loss_obs = net.action_residual_step(
            goal_xy=mean_goal,
            obstacles=obs_list,
            sample_pts=pts_o,
            desired_dirs=dirs_o,
            lr=lr,
            stiffness_targets=(pts_o, K_targ_o),
        )

        loss_history.append(0.5 * (loss_demo + loss_obs))

    return net, loss_history, sup
