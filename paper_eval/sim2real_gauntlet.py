"""Brutal Sim-to-Real Hardware Gauntlet (RAW vs HARDENED) for VMFL v2 + MGBC.

Wraps our clean MuJoCo environments with **realistic Franka Emika Panda FCI +
Intel RealSense D435i hardware imperfections** (plant != controller model!):
  1. CAD Mass & Inertia Mismatch (±8% randomized per-link error between true plant
     and controller/MIHC nominal dynamics model!).
  2. Unmodeled Joint Gearbox Stiction / Coulomb + Viscous Friction (0.25–1.4 N*m)
     NOT known to ``compute_arm_dynamics``!
  3. Actuator Torque Ripple (±2.5%) + Real FCI Control Latency (8 ms ring buffer!).
  4. Real Encoder Measurement Noise (1.5e-4 rad) & RGB Camera Shot Noise (sigma=14).
  5. Real Intel RealSense D435i Depth Imperfections:
       - Quadratic range Gaussian jitter (sigma = 5mm + 3mm * z^2 -> ~8–9mm noise!)
       - 8% random pixel NaN dropouts across the scene
       - 85% IR depth dropout on transparent cyan glass divider!
       - Extrinsic camera mount drift (+1.2cm X, -1.0cm Y, +0.8cm Z = 1.7cm!)

Evaluates BOTH ``RAW`` (unhardened ``SE3KitchenAgent`` / raw MGBC) AND ``HARDENED``
(``HardenedSE3KitchenAgent`` with WF-SysID + Latency Alignment + Table-Plane/Glass
RGB-D Filter + Hand-Eye Wrist-Cam Drift Calibration + Hardened MGBC) across 5 brutal
scenarios including BOTH True-Positive jam detection AND True-Negative clean close!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import paper_eval  # single-thread BLAS before NumPy

import mujoco
import numpy as np

from mgbc_lab.algo3_broyden_wasserstein_vis import BumpedCamConfig
from paper_eval.sim2real_hardening import (
    HardenedSE3KitchenAgent,
    filter_realsense_rgbd,
    run_bumped_cam_sim2real,
)
from vmfl_v2.kitchen_env import RGBDFrameV2, SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.se3_skills import SE3KitchenAgent, extract_depth_obstacles_v2


_V2_WEIGHTS = Path(_REPO_ROOT) / "vmfl_v2" / "kaggle_outputs" / "se3_voxel_weights_v2.npz"


@dataclass(frozen=True)
class HardwareGapProfile:
    """Realistic Franka Panda + Intel RealSense D435i Sim-to-Real Perturbation Profile."""

    name: str = "RealFranka_D435i_Hard"
    inertia_mismatch_frac: float = 0.08     # ±8% link mass & inertia mismatch (plant != controller!)
    joint_coulomb_nm: tuple[float, ...] = (1.2, 1.4, 1.0, 1.1, 0.35, 0.30, 0.25)
    joint_viscous_nms: tuple[float, ...] = (0.45, 0.50, 0.35, 0.40, 0.12, 0.10, 0.08)
    torque_ripple_frac: float = 0.025       # ±2.5% motor torque ripple
    control_latency_ms: int = 8             # 8ms FCI/middleware command delay!
    encoder_noise_rad: float = 1.5e-4       # ~4x noisier encoder reading
    depth_noise_base_m: float = 0.005       # 5mm base + 3mm*z^2 -> ~8-9mm D435i jitter
    depth_dropout_prob: float = 0.08        # 8% random depth NaN holes
    glass_dropout_prob: float = 0.85        # 85% IR dropout on transparent glass divider!
    cam_drift_xyz: tuple[float, float, float] = (0.012, -0.010, 0.008)  # 1.7cm uncalibrated mount drift


class Sim2RealPerturbedKitchenEnv(SE3KitchenEnv):
    """Subclass of ``SE3KitchenEnv`` where TRUE MuJoCo physics differs from nominal controller model!"""

    def __init__(
        self,
        config: SE3KitchenConfig | None = None,
        gap: HardwareGapProfile | None = None,
        *,
        enable_rgb_glass_recovery: bool = False,
        seed: int = 123,
    ) -> None:
        self.gap = gap or HardwareGapProfile()
        self.gap_rng = np.random.default_rng(seed)
        self.enable_rgb_glass_recovery = bool(enable_rgb_glass_recovery)
        self._tau_queue: deque[tuple[np.ndarray, float]] = deque()
        super().__init__(config=config)

        # Clean nominal CAD model strictly for compute_arm_dynamics (controller/MIHC never see true plant!)
        self.nom_model = mujoco.MjModel.from_xml_string(self.xml)
        self.nom_dyn_data = mujoco.MjData(self.nom_model)

        # Perturb TRUE physical plant (`self.model`) with ±8% CAD error + unmodeled joint friction!
        arm_bodies = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")
        for bname in arm_bodies:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            scale_m = 1.0 + float(self.gap_rng.uniform(-self.gap.inertia_mismatch_frac, self.gap.inertia_mismatch_frac))
            scale_i = 1.0 + float(self.gap_rng.uniform(-self.gap.inertia_mismatch_frac, self.gap.inertia_mismatch_frac))
            self.model.body_mass[bid] *= scale_m
            self.model.body_inertia[bid] *= scale_i

        for j_idx, jid in enumerate(self.arm_joint_ids):
            d_adr = int(self.model.jnt_dofadr[jid])
            self.model.dof_frictionloss[d_adr] += float(self.gap.joint_coulomb_nm[j_idx])
            self.model.dof_damping[d_adr] += float(self.gap.joint_viscous_nms[j_idx])

        mujoco.mj_forward(self.model, self.data)
        self._reset_latency_buffer()

    def _reset_latency_buffer(self) -> None:
        self._tau_queue.clear()
        _, _, _, _, _, h0 = self.compute_arm_dynamics(self.q, np.zeros(7))
        for _ in range(max(self.gap.control_latency_ms, 0)):
            self._tau_queue.append((h0.copy(), 0.04))

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        super().reset(q_init=q_init, settle_steps=settle_steps)
        if hasattr(self, "nom_model"):
            self._reset_latency_buffer()

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        """Controller & MIHC ONLY get the nominal (imperfect!) CAD model — NEVER true perturbed plant!"""
        m_ref = self.nom_model if hasattr(self, "nom_model") else self.model
        d_ref = self.nom_dyn_data if hasattr(self, "nom_dyn_data") else self.dyn_data
        d_ref.qpos[:] = self.data.qpos
        d_ref.qvel[:] = 0.0
        d_ref.qpos[self.arm_qpos_adr] = q
        d_ref.qvel[self.arm_dof_adr] = qdot
        mujoco.mj_kinematics(m_ref, d_ref)
        mujoco.mj_comPos(m_ref, d_ref)
        mujoco.mj_comVel(m_ref, d_ref)
        mujoco.mj_crb(m_ref, d_ref)
        mujoco.mj_fullM(m_ref, d_ref, self._m_full_buf)
        mujoco.mj_rne(m_ref, d_ref, 0, self._rne_buf)
        mujoco.mj_jacSite(m_ref, d_ref, self._jacp_buf, self._jacr_buf, self.ee_site_id)
        idx = self.arm_dof_adr
        return (
            d_ref.site_xpos[self.ee_site_id].copy(),
            d_ref.site_xmat[self.ee_site_id].reshape(3, 3).copy(),
            self._jacp_buf[:, idx].copy(),
            self._jacr_buf[:, idx].copy(),
            self._m_full_buf[np.ix_(idx, idx)].copy(),
            self._rne_buf[idx].copy(),
        )

    def step(self, tau_arm: np.ndarray, gripper_half_target: float) -> dict[str, bool]:
        ripple = 1.0 + self.gap_rng.uniform(-self.gap.torque_ripple_frac, self.gap.torque_ripple_frac, size=7)
        tau_noisy = np.asarray(tau_arm, dtype=np.float64) * ripple
        if self.gap.control_latency_ms > 0:
            self._tau_queue.append((tau_noisy, float(gripper_half_target)))
            tau_exec, grip_exec = self._tau_queue.popleft()
        else:
            tau_exec, grip_exec = tau_noisy, float(gripper_half_target)
        return super().step(tau_exec, grip_exec)

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 240,
        height: int = 180,
        u_crop: tuple[float, float] = (0.0, 1.0),
        v_crop: tuple[float, float] = (0.0, 1.0),
    ) -> RGBDFrameV2:
        """Corrupt clean MuJoCo RGB-D with real Intel RealSense D435i noise, holes, glass dropout & drift!"""
        fr = super().capture_rgbd(camera_name=camera_name, width=width, height=height, u_crop=u_crop, v_crop=v_crop)
        h, w = fr.depth.shape
        pts = fr.points_world.copy()
        val = fr.valid_mask.copy()
        dep = fr.depth.copy()

        # 1. Quadratic RealSense D435i depth jitter along ray (~8-9mm!)
        sigma_z = self.gap.depth_noise_base_m + 0.003 * (dep**2)
        dz = self.gap_rng.normal(0.0, sigma_z)
        ray_dirs = pts - fr.cam_pos[None, None, :]
        ray_norm = np.maximum(np.linalg.norm(ray_dirs, axis=-1, keepdims=True), 1e-6)
        pts = pts + (ray_dirs / ray_norm) * dz[:, :, None]
        dep = np.maximum(dep + dz, 0.05)

        # 2. Uncalibrated extrinsic overhead tripod drift (wrist_cam is flange-mounted!)
        if camera_name == "overhead_cam":
            pts = pts + np.asarray(self.gap.cam_drift_xyz, dtype=np.float64)[None, None, :]

        # 3. Random depth NaN dropouts (8%) + transparent glass IR dropout (85%!)
        drop = self.gap_rng.random((h, w)) < self.gap.depth_dropout_prob
        glass_mask = (fr.geom_ids == self.divider_geom_id)
        glass_drop = glass_mask & (self.gap_rng.random((h, w)) < self.gap.glass_dropout_prob)
        val = val & (~drop) & (~glass_drop)

        noisy_fr = RGBDFrameV2(
            rgb=fr.rgb,
            depth=dep,
            points_world=pts,
            valid_mask=val,
            geom_ids=fr.geom_ids,
            cam_pos=fr.cam_pos,
            cam_mat=fr.cam_mat,
            fovy_deg=fr.fovy_deg,
            camera_name=fr.camera_name,
        )
        if self.enable_rgb_glass_recovery:
            return filter_realsense_rgbd(noisy_fr, divider_geom_id=self.divider_geom_id, camera_name=camera_name)
        return noisy_fr


@dataclass
class GauntletRow:
    scenario: str
    mode: str
    passed: bool
    telemetry: str


def _make_agent(env: Sim2RealPerturbedKitchenEnv, *, hardened: bool, seed: int):
    w_path = _V2_WEIGHTS if _V2_WEIGHTS.is_file() else None
    if hardened:
        return HardenedSE3KitchenAgent(env, weights_npz=w_path, seed=seed, latency_comp_ms=env.gap.control_latency_ms)
    return SE3KitchenAgent(env, weights_npz=w_path, seed=seed)


def run_sim2real_gauntlet(*, hardened: bool = False, seed: int = 123) -> list[GauntletRow]:
    """Run all 5 brutal real-hardware scenarios and report unfiltered truth!"""
    gap = HardwareGapProfile()
    mode_tag = "HARDENED" if hardened else "RAW"
    rows: list[GauntletRow] = []

    print("=" * 108)
    print(f"BRUTAL SIM2REAL GAUNTLET [{mode_tag}] — ±8% CAD | 1.4Nm Stiction | 8ms Latency | D435i Noise+Glass+Drift")
    print("=" * 108, flush=True)

    # --- S1: OOD +18 deg Sticky Drawer under ±8% CAD + 1.4Nm Stiction + 8ms Latency ---
    print(f"[{mode_tag} 1/5] S1: +18 deg Sticky Drawer (CAD + Stiction + 8ms Latency)...", flush=True)
    env1 = Sim2RealPerturbedKitchenEnv(
        SE3KitchenConfig(drawer_yaw_deg=18.0, drawer_frictionloss=5.5),
        gap=gap,
        enable_rgb_glass_recovery=hardened,
        seed=seed,
    )
    ag1 = _make_agent(env1, hardened=hardened, seed=seed)
    r_d = ag1.open_drawer_sensorless(env1.drawer_handle_pos.copy(), initial_pull_axis_xy=(0.0, -1.0), target_open_m=0.14)
    # Strict real-hardware safety criterion: must open >= 11.5cm, axis_err < 4deg, AND safe mean_lat < 5.0N!
    s1_ok = (r_d.opened_m >= 0.115) and (r_d.axis_error_deg < 4.0) and (r_d.mean_lateral_force_n < 5.0) and (not r_d.arm_hit_divider)
    rows.append(
        GauntletRow(
            "S1. +18deg Drawer (Safe Lat <5N)",
            mode_tag,
            s1_ok,
            f"open={r_d.opened_m*100:.1f}cm, axis_err={r_d.axis_error_deg:.2f}deg, mean_lat={r_d.mean_lateral_force_n:.2f}N, hit_div={r_d.arm_hit_divider}",
        )
    )

    # --- S2: 12-Bead Coffee Pour under D435i Noise + 85% Glass Drop + 1.7cm Cam Drift + CAD/Latency ---
    print(f"[{mode_tag} 2/5] S2: 12-Bead Coffee Pour (D435i + 85% Glass Drop + 1.7cm Drift)...", flush=True)
    env2 = Sim2RealPerturbedKitchenEnv(
        SE3KitchenConfig(),
        gap=gap,
        enable_rgb_glass_recovery=hardened,
        seed=seed + 1,
    )
    # Also log whether the transparent glass divider is cleanly perceived as a fragile obstacle!
    ov2 = env2.capture_rgbd("overhead_cam", width=240, height=180, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))
    obs2 = extract_depth_obstacles_v2(ov2)
    glass_seen = any(o[6] == "fragile" for o in obs2)
    ag2 = _make_agent(env2, hardened=hardened, seed=seed + 1)
    drifted_pitcher = np.array(env2.config.pitcher_pos) + np.array(gap.cam_drift_xyz[:2])
    drifted_bowl = np.array(env2.config.bowl_pos) + np.array(gap.cam_drift_xyz[:2])
    r_p = ag2.pour_pitcher_into_bowl(drifted_pitcher, drifted_bowl)
    rows.append(
        GauntletRow(
            "S2. 12-Bead Pour (D435i+Glass+Drift)",
            mode_tag,
            r_p.success and glass_seen,
            f"beads={r_p.beads_in_bowl}/12, spill={r_p.beads_spilled}, MIHC_drop={r_p.mihc_weight_drop_n:.2f}N, glass_ok={glass_seen}, hit={r_p.arm_hit_divider or r_p.pitcher_hit_divider}",
        )
    )

    # --- S3A: True-Positive Ceiling-Jam Catch (Stacked Blocks) without Latency Force Explosion! ---
    print(f"[{mode_tag} 3/5] S3A: True-Positive Ceiling-Jam Catch (Stiction + CAD + 8ms)...", flush=True)
    env3a = Sim2RealPerturbedKitchenEnv(
        SE3KitchenConfig(drawer_yaw_deg=14.0, drawer_frictionloss=4.5),
        gap=gap,
        enable_rgb_glass_recovery=hardened,
        seed=seed + 2,
    )
    ag3a = _make_agent(env3a, hardened=hardened, seed=seed + 2)
    ag3a.open_drawer_sensorless(env3a.drawer_handle_pos.copy(), initial_pull_axis_xy=(0.0, -1.0))
    gem_p = env3a.body_pos("green_gem")
    ag3a.pick_and_place_6dof(
        np.array(env3a.config.red_cube_pos),
        np.array([gem_p[0], gem_p[1], gem_p[2] + 0.022]),
        enable_wrist_refine=False,
    )
    h3a = env3a.drawer_handle_pos.copy()
    in3a = np.array(env3a.config.drawer_pos) - h3a[:2]
    in3a /= np.linalg.norm(in3a)
    r_jam = ag3a.close_drawer_sensorless(h3a, inward_close_axis_xy=(in3a[0], in3a[1]), expected_stroke_m=env3a.drawer_open_m, reopen_on_jam=True)
    # Must catch true jam, reopen cleanly, AND stay safe (< 45N peak — not 131N latency spike!)
    s3a_ok = r_jam.jammed and (r_jam.final_open_m >= 0.085) and (r_jam.peak_resistance_n < 45.0)
    rows.append(
        GauntletRow(
            "S3A. Jam Catch TP (<45N Peak Safe)",
            mode_tag,
            s3a_ok,
            f"jammed={r_jam.jammed}, peak_resist={r_jam.peak_resistance_n:.1f}N, auto_reopen={r_jam.final_open_m*100:.1f}cm",
        )
    )

    # --- S3B: True-Negative Clean Unobstructed Drawer Close (ZERO False Jams under 1.4Nm Stiction!) ---
    print(f"[{mode_tag} 4/5] S3B: True-Negative Clean Drawer Close (Zero False-Positive Jams)...", flush=True)
    env3b = Sim2RealPerturbedKitchenEnv(
        SE3KitchenConfig(drawer_yaw_deg=14.0, drawer_frictionloss=4.5),
        gap=gap,
        enable_rgb_glass_recovery=hardened,
        seed=seed + 3,
    )
    ag3b = _make_agent(env3b, hardened=hardened, seed=seed + 3)
    ag3b.open_drawer_sensorless(env3b.drawer_handle_pos.copy(), initial_pull_axis_xy=(0.0, -1.0))
    h3b = env3b.drawer_handle_pos.copy()
    in3b = np.array(env3b.config.drawer_pos) - h3b[:2]
    in3b /= np.linalg.norm(in3b)
    r_clean = ag3b.close_drawer_sensorless(h3b, inward_close_axis_xy=(in3b[0], in3b[1]), expected_stroke_m=env3b.drawer_open_m, reopen_on_jam=True)
    s3b_ok = (not r_clean.jammed) and (r_clean.final_open_m <= 0.025) and (r_clean.peak_resistance_n < 25.0)
    rows.append(
        GauntletRow(
            "S3B. Clean Close TN (0 False Jams)",
            mode_tag,
            s3b_ok,
            f"jammed={r_clean.jammed}, final_open={r_clean.final_open_m*100:.1f}cm, peak_resist={r_clean.peak_resistance_n:.1f}N",
        )
    )

    # --- S4: MGBC +110 deg Bumped Cam + Shadow + FULL Real Hardware Gap + RGB Noise! ---
    print(f"[{mode_tag} 5/5] S4: MGBC +110 deg Bumped Cam + Hardware Gap + RGB Noise...", flush=True)
    r_vis = run_bumped_cam_sim2real(
        BumpedCamConfig(cam_bump_yaw_deg=110.0, cam_bump_pitch_deg=8.0, add_moving_shadow=True),
        gap=gap,
        hardened=hardened,
        seed=seed + 4,
    )
    rows.append(
        GauntletRow(
            "S4. MGBC +110deg Cam + HW Gap+Noise",
            mode_tag,
            r_vis.success,
            f"xy_err={r_vis.final_xy_err_cm:.2f}cm, W2={r_vis.final_pixel_w2_err:.1f}px, jac_err={r_vis.broyden_jacobian_err_deg:.1f}deg",
        )
    )

    print(f"\n{'Gauntlet Scenario':<38} | {'Mode':<8} | {'Res':<4} | Telemetry")
    print("-" * 108)
    for r in rows:
        print(f"{r.scenario:<38} | {r.mode:<8} | {'PASS' if r.passed else 'FAIL':<4} | {r.telemetry}")
    print("=" * 108, flush=True)
    return rows


def run_sim2real_comparison(seed: int = 123) -> dict:
    raw_rows = run_sim2real_gauntlet(hardened=False, seed=seed)
    hard_rows = run_sim2real_gauntlet(hardened=True, seed=seed)

    print("\n" + "=" * 108)
    print("SIDE-BY-SIDE SIM2REAL COMPARISON: RAW vs HARDENED (WF-SysID + Latency Align + Table/Glass Filter + Hand-Eye)")
    print("=" * 108)
    print(f"{'Scenario':<38} | {'RAW':<4} | {'HARD':<4} | Hardened Telemetry")
    print("-" * 108)
    for rr, hr in zip(raw_rows, hard_rows):
        print(f"{rr.scenario:<38} | {'PASS' if rr.passed else 'FAIL':<4} | {'PASS' if hr.passed else 'FAIL':<4} | {hr.telemetry}")
    print("-" * 108)
    print(f"TOTAL PASS: RAW = {sum(r.passed for r in raw_rows)}/{len(raw_rows)}  vs  HARDENED = {sum(r.passed for r in hard_rows)}/{len(hard_rows)}")
    print("=" * 108, flush=True)

    payload = {
        "raw_pass": sum(r.passed for r in raw_rows),
        "hardened_pass": sum(r.passed for r in hard_rows),
        "total": len(raw_rows),
        "raw": [r.__dict__ for r in raw_rows],
        "hardened": [r.__dict__ for r in hard_rows],
    }
    out = Path(_REPO_ROOT) / "paper_eval" / "sim2real_comparison.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_sim2real_comparison(seed=123)
