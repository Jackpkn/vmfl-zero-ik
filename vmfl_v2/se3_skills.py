"""6-DoF Contact-Rich Manipulation Skills + Closed-Loop Wrist-Cam & MIHC Reflexes.

Implements 3 flagship skills beyond top-down pick-and-place using our unified
``SE3RiemannianController + SE3HarmonicPDE3D + SE3WeakFormObserver`` stack:
  1. ``open_drawer_sensorless`` — Grasps an articulated drawer handle and opens it
     purely via ``OnlineConstraintManifoldEstimator`` (MIHC lateral-force admittance
     + geodesic slide-axis discovery) with ZERO prior knowledge of cabinet yaw or
     rail friction!
  2. ``pour_pitcher_into_bowl`` — Picks up the hollow physical 12-bead coffee pitcher,
     carries it upright over the fragile glass barrier (with live mid-flight visual
     remorphing if a human moves the bowl!), executes a smooth virtual-spout-pivot
     SO(3) geodesic pour while MIHC tracks the real-time liquid weight drop, then
     tilts upright and places the empty pitcher softly down.
  3. ``pick_and_place_6dof`` — Full 6-DoF pick & place (tabletop, stacking, or placing
     inside the open drawer!) with eye-in-hand ``wrist_cam`` pre-grasp visual servoing
     and mid-carry MIHC slip/drop auto-recovery!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2, SE3KitchenEnv
from vmfl_v2.se3_field_net import (
    ObstacleBox3D,
    OnlineConstraintManifoldEstimator,
    SE3HarmonicPDE3D,
    SE3RiemannianController,
    SE3VoxelFieldNet3D,
    SE3WeakFormObserver,
    box3d_sdf_and_normal,
    rot_axis_angle,
    rot_z,
)


# ---------------------------------------------------------------------------
# 1. Pure 3D Depth Perception Utilities (Overhead + Wrist-Cam, Zero Color Masks!)
# ---------------------------------------------------------------------------

def cluster_xy_points_v2(pts_xyz: np.ndarray, cell_m: float = 0.015, min_points: int = 6) -> list[np.ndarray]:
    if pts_xyz.shape[0] < min_points:
        return []
    ix = np.floor(pts_xyz[:, 0] / cell_m).astype(np.int32)
    iy = np.floor(pts_xyz[:, 1] / cell_m).astype(np.int32)
    cells: dict[tuple[int, int], list[int]] = {}
    for k in range(pts_xyz.shape[0]):
        cells.setdefault((int(ix[k]), int(iy[k])), []).append(k)

    visited: set[tuple[int, int]] = set()
    clusters: list[np.ndarray] = []
    nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for st in cells:
        if st in visited:
            continue
        q: deque[tuple[int, int]] = deque([st])
        visited.add(st)
        idxs: list[int] = []
        while q:
            cx, cy = q.popleft()
            idxs.extend(cells[(cx, cy)])
            for dx, dy in nbrs:
                nb = (cx + dx, cy + dy)
                if nb in cells and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(idxs) >= min_points:
            clusters.append(pts_xyz[np.array(idxs, dtype=np.int32)])
    return clusters


def extract_depth_obstacles_v2(
    rgbd: RGBDFrameV2,
    *,
    exclude_xy_radii: Sequence[tuple[float, float, float]] = (),
    carry_overhang_z: float = 0.0,
) -> list[ObstacleBox3D]:
    """Convert ALL elevated 3D tabletop points outside excluded regions into VMFL ObstacleBox3Ds."""
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x, y, z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    mask = val & (z > 0.016) & (z < 0.165) & (x >= 0.22) & (x <= 0.74) & (y >= -0.34) & (y <= 0.34)
    for ex, ey, rad in exclude_xy_radii:
        mask = mask & (np.hypot(x - ex, y - ey) > rad)

    obs: list[ObstacleBox3D] = []
    for cl in cluster_xy_points_v2(pts[mask], cell_m=0.018, min_points=8):
        lo = np.percentile(cl, 3, axis=0)
        hi = np.percentile(cl, 97, axis=0)
        zt = float(np.percentile(cl[:, 2], 95))
        cx = 0.5 * (float(lo[0]) + float(hi[0]))
        cy = 0.5 * (float(lo[1]) + float(hi[1]))
        hx = max(0.5 * (float(hi[0]) - float(lo[0])), 0.014)
        hy = max(0.5 * (float(hi[1]) - float(lo[1])), 0.012)
        hz = max(0.5 * zt, 0.025)
        is_frag = (min(hx, hy) < 0.024 and zt > 0.075)
        pad_xy = 0.048 if is_frag else 0.036
        pad_z = (0.042 if is_frag else 0.030) + 0.5 * carry_overhang_z
        obs.append((cx, cy, 0.5 * zt + 0.5 * carry_overhang_z, hx + pad_xy, hy + pad_xy, hz + pad_z, "fragile" if is_frag else "standard"))
    return obs


def refine_target_via_wrist_cam(
    env: SE3KitchenEnv,
    approx_xy: np.ndarray,
    *,
    search_radius_m: float = 0.075,
    z_min: float = 0.016,
    z_max: float = 0.130,
) -> tuple[np.ndarray, float, bool]:
    """Eye-in-hand live ``wrist_cam`` 3D depth servoing to re-center on nudged targets."""
    rgbd = env.capture_rgbd("wrist_cam", width=120, height=90)
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x, y, z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    d_xy = np.hypot(x - approx_xy[0], y - approx_xy[1])
    # Exclude robot's own fingers (higher than z_max or very close to camera)
    m = val & (rgbd.depth > 0.08) & (z > z_min) & (z < z_max) & (d_xy <= search_radius_m)
    if int(np.sum(m)) < 12:
        return np.asarray(approx_xy, dtype=np.float64).copy(), 0.055, False

    cl_list = [
        c for c in cluster_xy_points_v2(pts[m], cell_m=0.012, min_points=10)
        if max(float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1]))) < 0.088
    ]
    if not cl_list:
        return np.asarray(approx_xy, dtype=np.float64).copy(), 0.055, False
    best_cl = min(cl_list, key=lambda c: float(np.linalg.norm(np.median(c[:, :2], axis=0) - approx_xy[:2])))
    z_top = float(np.percentile(best_cl[:, 2], 95))
    slab = best_cl[best_cl[:, 2] >= z_top - 0.008]
    if slab.shape[0] < 6:
        slab = best_cl
    lo = np.percentile(slab, 5, axis=0)
    hi = np.percentile(slab, 95, axis=0)
    return 0.5 * (lo[:2] + hi[:2]), z_top, True


def locate_bowl_center_from_depth(rgbd: RGBDFrameV2, approx_xy: np.ndarray, search_radius_m: float = 0.16) -> np.ndarray | None:
    """Locate the hollow catching bowl's live XY center purely from its circular elevated rim."""
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x, y, z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    m = val & (z > 0.032) & (z < 0.062) & (np.hypot(x - approx_xy[0], y - approx_xy[1]) <= search_radius_m)
    if int(np.sum(m)) < 16:
        return None
    cl_list = cluster_xy_points_v2(pts[m], cell_m=0.020, min_points=14)
    if not cl_list:
        return None
    # Bowl rim has the largest diameter (~12-15 cm) among clusters in the search area!
    best = max(cl_list, key=lambda c: float(np.linalg.norm(np.percentile(c[:, :2], 96, axis=0) - np.percentile(c[:, :2], 4, axis=0))))
    lo = np.percentile(best[:, :2], 3, axis=0)
    hi = np.percentile(best[:, :2], 97, axis=0)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 2. Telemetry Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DrawerSkillResult:
    success: bool
    opened_m: float
    true_yaw_deg: float
    discovered_yaw_deg: float
    axis_error_deg: float
    mean_lateral_force_n: float
    max_lateral_force_n: float
    arm_hit_divider: bool
    sim_duration_s: float


@dataclass
class CloseDrawerSkillResult:
    success: bool
    jammed: bool
    final_open_m: float
    pushed_distance_m: float
    peak_resistance_n: float
    jam_reason: str
    arm_hit_divider: bool
    sim_duration_s: float


@dataclass
class PourSkillResult:
    success: bool
    beads_in_bowl: int
    beads_total: int
    beads_spilled: int
    mihc_full_weight_n: float
    mihc_post_pour_weight_n: float
    mihc_weight_drop_n: float
    human_disturbance_remorphed: bool
    arm_hit_divider: bool
    pitcher_hit_divider: bool
    final_pitcher_tilt_deg: float
    sim_duration_s: float


@dataclass
class PickPlaceSkillResult:
    success: bool
    target_err_m: float
    mihc_weight_n: float
    wrist_cam_refined: bool
    slip_detected_and_recovered: bool
    arm_hit_divider: bool
    sim_duration_s: float


# ---------------------------------------------------------------------------
# 3. Unified SE(3) Contact-Rich Manipulation Agent
# ---------------------------------------------------------------------------

class SE3KitchenAgent:
    """Unified SE(3)-VMFL-MIHC Agent executing Drawer Opening, Real Pouring & 6-DoF Pick/Place."""

    def __init__(
        self,
        env: SE3KitchenEnv,
        *,
        weights_npz: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.home_ee = env.ee_pos.copy()
        self.upright_R = np.diag([1.0, -1.0, -1.0])

        self.pde = SE3HarmonicPDE3D()
        self.field_net = SE3VoxelFieldNet3D(self.pde, weights_npz=weights_npz)
        self.obs = SE3WeakFormObserver(dt=env.dt)
        self.obs.reset(env.q)
        self.ctrl = SE3RiemannianController(env.q_min, env.q_max, env.HOME_Q, env.torque_limit)

        self._q_meas = env.q.copy()
        self._qd_filt = np.zeros(7, dtype=np.float64)
        self._grip_cmd = 0.04
        self._total_k = 0
        self._phase = "READY"
        self._arm_hit = False
        self._pitcher_hit = False
        self._step_cb: Callable[[SE3KitchenEnv, int, str, float], None] | None = None

    def set_step_callback(self, cb: Callable[[SE3KitchenEnv, int, str, float], None] | None) -> None:
        self._step_cb = cb

    def _reset_hit_flags(self) -> None:
        self._arm_hit = False
        self._pitcher_hit = False

    def _step_ctrl(
        self,
        v_des: np.ndarray,
        K_spd: np.ndarray,
        *,
        R_des: np.ndarray | None = None,
        omega_ff: np.ndarray | None = None,
        grip_cmd: float | None = None,
        f_comp: np.ndarray | None = None,
        pos_corr: np.ndarray | None = None,
        kp_ori_override: float | None = None,
    ):
        if grip_cmd is not None:
            self._grip_cmd = float(grip_cmd)
        R_tgt = self.upright_R if R_des is None else R_des
        ee_p, ee_r, Jp, Jr, M, h = self.env.compute_arm_dynamics(self._q_meas, self._qd_filt)
        tau = self.ctrl.compute_torque(
            q=self._q_meas,
            qdot=self._qd_filt,
            ee_rot=ee_r,
            Jp=Jp,
            Jr=Jr,
            M=M,
            h_bias=h,
            v_des=v_des,
            K_spd=K_spd,
            R_des=R_tgt,
            omega_ff=omega_ff,
            f_comp=f_comp,
            pos_corr=pos_corr,
            kp_ori_override=kp_ori_override,
        )
        info = self.env.step(tau, self._grip_cmd)
        self._total_k += 1
        if info["arm_hit_divider"]:
            self._arm_hit = True
        if info["pitcher_hit_divider"]:
            self._pitcher_hit = True

        q_next = self.env.q + self.rng.normal(0.0, 4e-5, size=7)
        self._q_meas = q_next
        out = self.obs.update(q_next, tau, self.env.compute_arm_dynamics)
        self._qd_filt = 0.84 * self._qd_filt + 0.16 * out.qdot_enc
        if self._step_cb is not None:
            fz_live = float(out.ee_force_sustained[2]) if out.ready else 0.0
            self._step_cb(self.env, self._total_k, self._phase, fz_live)
        return ee_p, out, info

    def _move_precise(
        self,
        goal_xyz: np.ndarray,
        *,
        R_des: np.ndarray | None = None,
        max_ms: int = 2000,
        tol_m: float = 0.005,
        max_v: float = 0.18,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
        kp_ori_override: float | None = None,
    ) -> bool:
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        K_fine = np.diag([95.0, 95.0, 105.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        err_int = np.zeros(3, dtype=np.float64)
        for _ in range(max_ms):
            ee_p = self.env.ee_pos
            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True
            if dist < 0.045:
                err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(5.2 * err, -max_v, max_v)
            pos_corr = np.clip(760.0 * err + 1800.0 * err_int, -40.0, 40.0)
            self._step_ctrl(
                v_des,
                K_fine,
                R_des=R_des,
                grip_cmd=grip_cmd,
                f_comp=f_c,
                pos_corr=pos_corr,
                kp_ori_override=kp_ori_override,
            )
        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.5

    def _hold(
        self,
        hold_xyz: np.ndarray,
        grip_cmd: float,
        *,
        R_des: np.ndarray | None = None,
        duration_ms: int = 280,
        carry_payload_n: float = 0.0,
    ) -> float:
        hold_xyz = np.asarray(hold_xyz, dtype=np.float64)
        K_hold = np.diag([95.0, 95.0, 105.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        fz_s: list[float] = []
        err_int = np.zeros(3, dtype=np.float64)
        for i in range(duration_ms):
            ee_p = self.env.ee_pos
            err = hold_xyz - ee_p
            err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(4.5 * err, -0.14, 0.14)
            pos_corr = np.clip(760.0 * err + 1800.0 * err_int, -40.0, 40.0)
            _, out, _ = self._step_ctrl(v_des, K_hold, R_des=R_des, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
            if i >= duration_ms // 2 and out.ready:
                fz_s.append(float(out.ee_force_sustained[2]))
        return float(np.median(fz_s)) if fz_s else 0.0

    def _move_harmonic(
        self,
        goal_xyz: np.ndarray,
        infl_obs: list[ObstacleBox3D],
        *,
        R_des: np.ndarray | None = None,
        max_ms: int = 2600,
        tol_m: float = 0.015,
        speed: float = 0.25,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
        min_z_transit: float | None = None,
        free_fz_bias: float = 0.0,
        monitor_slip: bool = False,
        on_step_hook: Callable[[int, np.ndarray], np.ndarray | None] | None = None,
    ) -> tuple[bool, bool, bool]:
        """Navigate via 3D Harmonic PDE with optional live goal remorphing & MIHC slip detection.

        Returns ``(reached, slip_detected, goal_remorphed)``.
        """
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64).copy()
        _, K_grid, _, u_grid = self.field_net.predict_fields(goal_xyz, infl_obs, is_heavy=(carry_payload_n > 3.0))
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        K_cur = np.diag([95.0, 95.0, 105.0])
        remorphed = False
        low_weight_ticks = 0

        for step_i in range(max_ms):
            ee_p = self.env.ee_pos
            if on_step_hook is not None:
                new_goal = on_step_hook(step_i, goal_xyz)
                if new_goal is not None and float(np.linalg.norm(new_goal - goal_xyz)) > 0.015:
                    goal_xyz = np.asarray(new_goal, dtype=np.float64).copy()
                    _, K_grid, _, u_grid = self.field_net.predict_fields(
                        goal_xyz, infl_obs, is_heavy=(carry_payload_n > 3.0)
                    )
                    remorphed = True

            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True, False, remorphed

            if step_i % 15 == 0:
                K_pred = self.field_net.stiffness_at(ee_p, K_grid, infl_obs)
                K_cur = 0.55 * K_pred + 0.45 * np.diag([95.0, 95.0, 110.0])

            if dist < 0.058:
                v_des = np.clip(5.0 * err, -0.22, 0.22)
            else:
                v_des = speed * self.pde.flow_direction(u_grid, ee_p)
                if infl_obs:
                    sd, nrm, _ = box3d_sdf_and_normal(ee_p[None, :], infl_obs)
                    if sd[0] < 0.055:
                        alpha = (0.055 - float(sd[0])) / 0.055
                        v_des = v_des + (0.30 * alpha) * np.array(
                            [0.2 * nrm[0, 0], 0.2 * nrm[0, 1], max(0.88, float(nrm[0, 2]))]
                        )
            if min_z_transit is not None and float(np.linalg.norm(err[:2])) > 0.045:
                if ee_p[2] < min_z_transit:
                    v_des[2] = max(v_des[2], 3.8 * (min_z_transit - ee_p[2]))
            pos_corr = np.clip(420.0 * err, -30.0, 30.0) if dist < 0.050 else None
            # Allow on_step_hook to override gripper (e.g. adversarial slip injection) when grip_cmd is None
            _, out, _ = self._step_ctrl(
                v_des, K_cur, R_des=R_des, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr
            )

            # Live sensorless MIHC mid-carry slip / drop detector!
            if monitor_slip and step_i > 120 and out.ready and carry_payload_n > 1.2:
                live_w = max(-(float(out.ee_force_sustained[2]) - free_fz_bias), 0.0)
                if live_w < 0.32 * carry_payload_n or self.env.finger_width_m < 0.012:
                    low_weight_ticks += 1
                    if low_weight_ticks >= 90:
                        return False, True, remorphed
                else:
                    low_weight_ticks = 0

        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.0, False, remorphed

    def retract_home(self) -> None:
        if float(np.linalg.norm(self.env.ee_pos - self.home_ee)) > 0.045:
            lift_z = max(float(self.env.ee_pos[2]), 0.30)
            self._move_precise(np.array([self.env.ee_pos[0], self.env.ee_pos[1], lift_z]), grip_cmd=0.04, max_v=0.22)
            self._move_precise(self.home_ee, max_ms=1800, tol_m=0.025, max_v=0.28, grip_cmd=0.04)

    def capture_overhead(self) -> RGBDFrameV2:
        self.retract_home()
        return self.env.capture_rgbd("overhead_cam", width=240, height=180, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))

    # -----------------------------------------------------------------------
    # SKILL 1: Sensorless Articulated Drawer Opening (Unknown Slide Axis!)
    # -----------------------------------------------------------------------
    def open_drawer_sensorless(
        self,
        handle_xyz: np.ndarray,
        *,
        initial_pull_axis_xy: tuple[float, float] = (0.0, -1.0),
        target_open_m: float = 0.135,
        use_compliant_discovery: bool = True,
    ) -> DrawerSkillResult:
        """Grasp drawer handle and pull open while discovering the UNKNOWN slide axis via MIHC."""
        self._reset_hit_flags()
        k0 = self._total_k
        hx, hy, hz = float(handle_xyz[0]), float(handle_xyz[1]), float(handle_xyz[2])

        # Align gripper yaw so fingers straddle the narrow handle bar cleanly
        d0 = np.array([initial_pull_axis_xy[0], initial_pull_axis_xy[1]], dtype=np.float64)
        d0 /= max(float(np.linalg.norm(d0)), 1e-8)
        # In upright_R, finger axis is world -Y (0, -1), which already straddles a bar perpendicular to (0, -1)!
        # Rotate by angle from (0, -1) to d0:
        yaw0 = math.atan2(d0[1], d0[0]) - math.atan2(-1.0, 0.0)
        R_handle = rot_z(yaw0) @ self.upright_R

        rgbd = self.capture_overhead()
        nav_obs = extract_depth_obstacles_v2(rgbd, exclude_xy_radii=[(hx, hy, 0.12)])

        # 1. Hover directly above handle with 34mm jaw pre-opening (clears wooden drawer front cleanly!)
        pre_grip = 0.017
        self._phase = "DRAWER: APPROACH HANDLE"
        hover = np.array([hx, hy, max(hz + 0.14, 0.22)], dtype=np.float64)
        self._move_harmonic(hover, nav_obs, R_des=R_handle, grip_cmd=pre_grip, min_z_transit=0.25)
        self._move_precise(hover, R_des=R_handle, max_ms=1400, tol_m=0.008, max_v=0.22, grip_cmd=pre_grip)

        # Descend onto handle bar cleanly with pre_grip (inner jaw sits cleanly inside 22mm handle gap!)
        self._phase = "DRAWER: GRASP HANDLE"
        grasp_pt = np.array([hx, hy, hz - 0.002], dtype=np.float64)
        self._move_precise(grasp_pt, R_des=R_handle, max_ms=1800, tol_m=0.004, max_v=0.12, grip_cmd=pre_grip)
        self._hold(grasp_pt, grip_cmd=0.0, R_des=R_handle, duration_ms=340)

        # 2. Sensorless MIHC Articulated Pull + Online Constraint-Axis Discovery!
        self._phase = "DRAWER: MIHC AXIS DISCOVERY & PULL"
        start_ee = self.env.ee_pos.copy()
        estimator = OnlineConstraintManifoldEstimator(d0, start_ee)
        lat_forces: list[float] = []
        max_lat = 0.0

        # Track progress along discovered axis up to target_open_m
        for step_i in range(3600):
            ee_p = self.env.ee_pos
            travel = float(np.linalg.norm(ee_p[:2] - start_ee[:2]))
            if travel >= target_open_m:
                break

            if step_i == 0:
                _, out, _ = self._step_ctrl(np.zeros(3), np.diag([100.0, 100.0, 110.0]), R_des=R_handle, grip_cmd=0.0)
                continue

            f_mihc = out.ee_force_sustained if out.ready else np.zeros(3)
            if use_compliant_discovery:
                v_des, lat_n = estimator.update(ee_p, f_mihc, dt=self.env.dt, pull_speed=0.080, admittance_gain=0.022)
                lat_forces.append(lat_n)
                max_lat = max(max_lat, lat_n)

                # Anisotropic manifold stiffness: crisp along discovered slide axis d_hat, SOFT orthogonal!
                d_hat = estimator.d_hat
                P_par = np.outer(d_hat, d_hat)
                P_perp = np.eye(3) - P_par
                P_perp[2, 2] = 0.0
                P_z = np.diag([0.0, 0.0, 1.0])
                K_pull = 155.0 * P_par + 24.0 * P_perp + 130.0 * P_z

                # Gently align wrist yaw with discovered slide axis so fingers don't twist handle!
                disc_yaw = math.atan2(d_hat[1], d_hat[0]) - math.atan2(-1.0, 0.0)
                R_cur_tgt = rot_z(disc_yaw) @ self.upright_R
                # Moderate feedforward pull bias overcomes sticky rails without exceeding finger grip friction
                f_ff = 9.0 * d_hat
                pos_c = np.array([0.0, 0.0, 500.0 * (start_ee[2] - ee_p[2])], dtype=np.float64)
                _, out, _ = self._step_ctrl(
                    v_des, K_pull, R_des=R_cur_tgt, grip_cmd=0.0, f_comp=f_ff, pos_corr=pos_c, kp_ori_override=34.0
                )
            else:
                # Stiff naive non-compliant pull baseline (for OOD benchmark comparison!)
                d_fixed = np.array([d0[0], d0[1], 0.0], dtype=np.float64)
                f_xy = np.array([f_mihc[0], f_mihc[1], 0.0])
                lat_n = float(np.linalg.norm(f_xy - float(np.dot(f_xy, d_fixed)) * d_fixed))
                lat_forces.append(lat_n)
                max_lat = max(max_lat, lat_n)
                tgt_pt = start_ee + min(0.085 * step_i * self.env.dt, target_open_m) * d_fixed
                err = tgt_pt - ee_p
                v_des = 0.085 * d_fixed + np.clip(4.0 * err, -0.15, 0.15)
                pos_c = np.clip(850.0 * err, -45.0, 45.0)
                _, out, _ = self._step_ctrl(
                    v_des, np.diag([160.0, 160.0, 160.0]), R_des=R_handle, grip_cmd=0.0, pos_corr=pos_c
                )

        # Release handle cleanly and retract
        self._phase = "DRAWER: RELEASE & RETRACT"
        cur_p = self.env.ee_pos.copy()
        self._hold(cur_p, grip_cmd=pre_grip, R_des=R_handle, duration_ms=220)
        self._move_precise(np.array([cur_p[0], cur_p[1], 0.25]), R_des=R_handle, max_ms=1400, tol_m=0.015, max_v=0.20, grip_cmd=0.04)
        self.retract_home()

        opened = self.env.drawer_open_m
        true_yaw = float(self.env.config.drawer_yaw_deg)
        disc_yaw_deg = math.degrees(math.atan2(estimator.d_hat[1], estimator.d_hat[0]) - math.atan2(-1.0, 0.0))
        axis_err = abs(((disc_yaw_deg - true_yaw + 180.0) % 360.0) - 180.0)
        return DrawerSkillResult(
            success=(opened >= 0.115 and not self._arm_hit),
            opened_m=opened,
            true_yaw_deg=true_yaw,
            discovered_yaw_deg=disc_yaw_deg,
            axis_error_deg=axis_err,
            mean_lateral_force_n=float(np.mean(lat_forces)) if lat_forces else 0.0,
            max_lateral_force_n=max_lat,
            arm_hit_divider=self._arm_hit,
            sim_duration_s=(self._total_k - k0) * self.env.dt,
        )

    # -----------------------------------------------------------------------
    # SKILL 1B: Sensorless Articulated Drawer Closing + MIHC Jam Detection!
    # -----------------------------------------------------------------------
    def close_drawer_sensorless(
        self,
        handle_xyz: np.ndarray,
        *,
        inward_close_axis_xy: tuple[float, float] = (0.0, 1.0),
        expected_stroke_m: float = 0.125,
        reopen_on_jam: bool = True,
    ) -> CloseDrawerSkillResult:
        """Close an open articulated drawer compliantly while monitoring MIHC for physical ceiling jams!

        If an object inside the drawer is stacked too tall and hits the cabinet roof
        before full closure, sensorless MIHC detects the premature stall + resistance
        spike (ZERO F/T sensor, ZERO ground-truth joint state!), immediately aborts
        closing, pulls the drawer back open so the camera can inspect the jam, and
        reports ``jammed=True`` back to the VLM planner!
        """
        self._reset_hit_flags()
        k0 = self._total_k
        hx, hy, hz = float(handle_xyz[0]), float(handle_xyz[1]), float(handle_xyz[2])

        d_in = np.array([inward_close_axis_xy[0], inward_close_axis_xy[1]], dtype=np.float64)
        d_in /= max(float(np.linalg.norm(d_in)), 1e-8)
        # Align gripper yaw to straddle the handle bar cleanly
        yaw0 = math.atan2(-d_in[1], -d_in[0]) - math.atan2(-1.0, 0.0)
        R_handle = rot_z(yaw0) @ self.upright_R

        rgbd = self.capture_overhead()
        nav_obs = extract_depth_obstacles_v2(rgbd, exclude_xy_radii=[(hx, hy, 0.14)])

        pre_grip = 0.017
        self._phase = "CLOSE_DRAWER: APPROACH HANDLE"
        hover = np.array([hx, hy, max(hz + 0.14, 0.22)], dtype=np.float64)
        self._move_harmonic(hover, nav_obs, R_des=R_handle, grip_cmd=pre_grip, min_z_transit=0.25)
        self._move_precise(hover, R_des=R_handle, max_ms=1400, tol_m=0.008, max_v=0.22, grip_cmd=pre_grip)

        self._phase = "CLOSE_DRAWER: GRASP HANDLE"
        grasp_pt = np.array([hx, hy, hz - 0.002], dtype=np.float64)
        self._move_precise(grasp_pt, R_des=R_handle, max_ms=1800, tol_m=0.004, max_v=0.12, grip_cmd=pre_grip)
        self._hold(grasp_pt, grip_cmd=0.0, R_des=R_handle, duration_ms=340)

        self._phase = "CLOSE_DRAWER: COMPLIANT PUSH + MIHC JAM WATCH"
        start_ee = self.env.ee_pos.copy()
        estimator = OnlineConstraintManifoldEstimator(d_in, start_ee)
        peak_resist = 0.0
        jammed = False
        jam_reason = ""
        pushed = 0.0

        # Track progress window for sensorless stall/jam detection (every 320ms)
        prog_hist: deque[float] = deque(maxlen=340)
        resist_hist: deque[float] = deque(maxlen=160)
        R_cur_tgt = R_handle

        for step_i in range(3400):
            ee_p = self.env.ee_pos
            d_hat = estimator.d_hat
            pushed = float(np.dot(ee_p[:2] - start_ee[:2], d_hat[:2]))
            prog_hist.append(pushed)

            if pushed >= expected_stroke_m - 0.008:
                break

            if step_i == 0:
                _, out, _ = self._step_ctrl(np.zeros(3), np.diag([100.0, 100.0, 110.0]), R_des=R_handle, grip_cmd=0.0)
                continue

            f_mihc = out.ee_force_sustained if out.ready else np.zeros(3)
            # Positive f_resist when environment/obstruction pushes BACK opposite to closing direction d_hat
            f_resist = float(-np.dot(f_mihc[:2], d_hat[:2]))
            peak_resist = max(peak_resist, f_resist)
            resist_hist.append(f_resist)

            # Sensorless stall / ceiling-obstruction check after initial acceleration (step_i >= 320)
            if step_i >= 320 and len(prog_hist) == prog_hist.maxlen:
                delta_prog = prog_hist[-1] - prog_hist[0]
                med_resist = float(np.median(resist_hist)) if resist_hist else 0.0
                hit_high_resist = (med_resist > 13.5) or (f_resist > 18.0)
                stalled_against_stop = (delta_prog < 0.004 and med_resist > 7.0)
                if hit_high_resist or stalled_against_stop:
                    if pushed < max(expected_stroke_m - 0.018, 0.085):
                        jammed = True
                        jam_reason = (
                            f"Physical ceiling/obstruction jam detected via sensorless MIHC after "
                            f"{pushed*100:.1f} cm of closing (resistance={max(med_resist, f_resist):.1f} N)! "
                            "An object inside the drawer is likely stacked too tall or obstructing the cabinet roof."
                        )
                    # Else: reached physical closed mechanical back-stop cleanly!
                    break

            v_des, _ = estimator.update(ee_p, f_mihc, dt=self.env.dt, pull_speed=0.080, admittance_gain=0.022)
            P_par = np.outer(d_hat, d_hat)
            P_perp = np.eye(3) - P_par
            P_perp[2, 2] = 0.0
            P_z = np.diag([0.0, 0.0, 1.0])
            K_push = 155.0 * P_par + 24.0 * P_perp + 130.0 * P_z
            disc_yaw = math.atan2(-d_hat[1], -d_hat[0]) - math.atan2(-1.0, 0.0)
            R_cur_tgt = rot_z(disc_yaw) @ self.upright_R
            f_ff = 9.0 * d_hat
            pos_c = np.array([0.0, 0.0, 500.0 * (start_ee[2] - ee_p[2])], dtype=np.float64)
            _, out, _ = self._step_ctrl(
                v_des, K_push, R_des=R_cur_tgt, grip_cmd=0.0, f_comp=f_ff, pos_corr=pos_c, kp_ori_override=34.0
            )

        # If jammed, automatically pull drawer back open so the overhead camera can inspect the obstruction!
        if jammed and reopen_on_jam:
            self._phase = "CLOSE_DRAWER: JAM DETECTED -> PULLING BACK OPEN FOR INSPECTION"
            d_back = -estimator.d_hat
            jam_ee = self.env.ee_pos.copy()
            for _ in range(1400):
                ee_p = self.env.ee_pos
                if float(np.dot(ee_p[:2] - jam_ee[:2], d_back[:2])) >= max(pushed + 0.02, 0.07):
                    break
                v_b = 0.085 * d_back
                v_b[2] = 4.0 * (start_ee[2] - ee_p[2])
                pos_c = np.array([0.0, 0.0, 500.0 * (start_ee[2] - ee_p[2])], dtype=np.float64)
                self._step_ctrl(
                    v_b,
                    np.diag([140.0, 140.0, 130.0]),
                    R_des=R_cur_tgt,
                    grip_cmd=0.0,
                    f_comp=9.0 * d_back,
                    pos_corr=pos_c,
                    kp_ori_override=34.0,
                )

        self._phase = "CLOSE_DRAWER: RELEASE & RETRACT"
        cur_p = self.env.ee_pos.copy()
        self._hold(cur_p, grip_cmd=pre_grip, R_des=R_cur_tgt, duration_ms=220)
        self._move_precise(np.array([cur_p[0], cur_p[1], 0.25]), R_des=R_cur_tgt, max_ms=1400, tol_m=0.015, max_v=0.20, grip_cmd=0.04)
        self.retract_home()

        final_open = self.env.drawer_open_m
        ok = (not jammed) and (final_open <= 0.025) and (not self._arm_hit)
        return CloseDrawerSkillResult(
            success=ok,
            jammed=jammed,
            final_open_m=final_open,
            pushed_distance_m=pushed,
            peak_resistance_n=peak_resist,
            jam_reason=jam_reason,
            arm_hit_divider=self._arm_hit,
            sim_duration_s=(self._total_k - k0) * self.env.dt,
        )

    # -----------------------------------------------------------------------
    # SKILL 2: Real 12-Bead Physical Liquid Pouring + Live MIHC Weight Tracking
    # -----------------------------------------------------------------------
    def pour_pitcher_into_bowl(
        self,
        pitcher_xy: np.ndarray,
        bowl_xy: np.ndarray,
        *,
        return_xy: np.ndarray | None = None,
        human_disturbance_xy: tuple[float, float] | None = None,
        enable_live_remorph: bool = True,
    ) -> PourSkillResult:
        """Grasp hollow liquid pitcher, carry over glass wall, pour in SO(3) while tracking MIHC mass drop."""
        self._reset_hit_flags()
        k0 = self._total_k
        px, py = float(pitcher_xy[0]), float(pitcher_xy[1])
        bx, by = float(bowl_xy[0]), float(bowl_xy[1])
        ret_xy = np.array([px, py], dtype=np.float64) if return_xy is None else np.asarray(return_xy, dtype=np.float64)

        rgbd = self.capture_overhead()
        free_fz_bias = self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)

        # 1. Navigate to pitcher + live wrist_cam fine visual servoing!
        nav_obs = extract_depth_obstacles_v2(rgbd, exclude_xy_radii=[(px, py, 0.065)])
        hover_z = 0.23
        self._phase = "POUR: APPROACH PITCHER"
        self._move_harmonic(np.array([px, py, hover_z]), nav_obs, grip_cmd=0.04, min_z_transit=0.25)
        self._move_precise(np.array([px, py, hover_z]), max_ms=1200, tol_m=0.008, max_v=0.22, grip_cmd=0.04)

        # Eye-in-hand wrist_cam refinement right above the pitcher rim!
        # Only shift if wrist_cam detects a genuine displacement (> 1.4cm, e.g. human nudge),
        # preserving overhead_cam's symmetric sub-mm hollow-rim centroid when stationary!
        ref_xy, _, wr_ok = refine_target_via_wrist_cam(self.env, np.array([px, py]), search_radius_m=0.065)
        if wr_ok and float(np.linalg.norm(ref_xy - np.array([px, py]))) > 0.015:
            px, py = float(ref_xy[0]), float(ref_xy[1])
            self._move_precise(np.array([px, py, hover_z]), max_ms=800, tol_m=0.005, max_v=0.18, grip_cmd=0.04)

        # 2. Grasp hollow pitcher at mid-wall (z=0.040), lift upright, measure FULL liquid weight via MIHC!
        self._phase = "POUR: GRASP & MIHC FULL WEIGHT ID"
        grasp_pt = np.array([px, py, 0.040], dtype=np.float64)
        lift_pt = np.array([px, py, 0.285], dtype=np.float64)
        self._move_precise(grasp_pt, grip_cmd=0.04, max_v=0.13)
        self._hold(grasp_pt, grip_cmd=0.0, duration_ms=340)
        self._move_precise(lift_pt, grip_cmd=0.0, max_v=0.14)
        lift_fz = self._hold(lift_pt, grip_cmd=0.0, duration_ms=300)
        w_full = max(-(lift_fz - free_fz_bias), 0.0)

        # 3. Carry upright over fragile glass divider toward target bowl (with live human disturbance hook!)
        carry_obs = extract_depth_obstacles_v2(
            rgbd, exclude_xy_radii=[(px, py, 0.065), (bx, by, 0.095)], carry_overhang_z=0.095
        )
        # Pouring spout offset at alpha=0 (tilting around world +Y toward +X):
        def _pre_pour_ee(b_xy: np.ndarray) -> np.ndarray:
            return np.array([b_xy[0] - 0.060, b_xy[1], 0.160], dtype=np.float64)

        bowl_live_xy = np.array([bx, by], dtype=np.float64)
        disturbance_injected = {"done": False}
        remorphed_flag = {"flag": False}

        def _carry_hook(step_i: int, cur_goal: np.ndarray) -> np.ndarray | None:
            if human_disturbance_xy is not None and (not disturbance_injected["done"]) and step_i == 420:
                self.env.move_bowl_human_disturbance(human_disturbance_xy)
                disturbance_injected["done"] = True
            if enable_live_remorph and disturbance_injected["done"] and step_i in (520, 900):
                live_frame = self.env.capture_rgbd("overhead_cam", width=160, height=120, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))
                new_b = locate_bowl_center_from_depth(live_frame, bowl_live_xy, search_radius_m=0.18)
                if new_b is not None and float(np.linalg.norm(new_b - bowl_live_xy)) > 0.015:
                    bowl_live_xy[:] = new_b
                    remorphed_flag["flag"] = True
                    return np.array([new_b[0] - 0.060, new_b[1], 0.275], dtype=np.float64)
            return None

        self._phase = f"POUR: CARRY UPRIGHT (MIHC FULL={w_full:.2f}N)"
        above_pour = np.array([bowl_live_xy[0] - 0.060, bowl_live_xy[1], 0.275], dtype=np.float64)
        _, _, did_remorph = self._move_harmonic(
            above_pour,
            carry_obs,
            max_ms=2800,
            tol_m=0.015,
            speed=0.23,
            grip_cmd=0.0,
            carry_payload_n=w_full,
            min_z_transit=0.265,
            on_step_hook=_carry_hook,
        )
        remorphed = did_remorph or remorphed_flag["flag"]
        # Lock precisely above live bowl pour entry
        pre_pour = _pre_pour_ee(bowl_live_xy)
        self._move_precise(
            np.array([pre_pour[0], pre_pour[1], 0.245]),
            max_ms=1200,
            tol_m=0.008,
            max_v=0.18,
            grip_cmd=0.0,
            carry_payload_n=w_full,
        )
        self._move_precise(pre_pour, max_ms=1600, tol_m=0.006, max_v=0.14, grip_cmd=0.0, carry_payload_n=w_full)

        # 4. Continuous SO(3) Virtual-Spout-Pivot Pouring + Live MIHC Mass-Drop Tracking!
        self._phase = "POUR: SO(3) TILT + MIHC LIVE MASS-DROP"
        spout_target = np.array([bowl_live_xy[0] - 0.012, bowl_live_xy[1], 0.132], dtype=np.float64)
        pour_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # +Y rotates +Z rim straight toward +X into bowl!
        max_alpha = math.radians(122.0)
        ramp_ms = 1400
        hold_pour_ms = 1600
        return_ms = 1100

        w_live = w_full
        K_pour = np.diag([105.0, 105.0, 115.0])
        err_int = np.zeros(3, dtype=np.float64)

        def _spout_ee_for_alpha(alpha: float) -> tuple[np.ndarray, np.ndarray]:
            R_a = rot_axis_angle(pour_axis, alpha) @ self.upright_R
            z_p = np.array([math.sin(alpha), 0.0, math.cos(alpha)], dtype=np.float64)
            x_p = np.array([math.cos(alpha), 0.0, -math.sin(alpha)], dtype=np.float64)
            rim_off = 0.036 * z_p + 0.025 * x_p
            return spout_target - rim_off, R_a

        # Ramp 0 -> 122 deg
        for i in range(ramp_ms):
            s = i / float(ramp_ms)
            # Smooth cosine ease-in-out
            alpha = 0.5 * (1.0 - math.cos(math.pi * s)) * max_alpha
            ee_tgt, R_a = _spout_ee_for_alpha(alpha)
            ee_p = self.env.ee_pos
            err = ee_tgt - ee_p
            err_int = np.clip(err_int + err * self.env.dt, -0.012, 0.012)
            v_des = np.clip(5.0 * err, -0.16, 0.16)
            pos_corr = np.clip(720.0 * err + 1400.0 * err_int, -36.0, 36.0)
            _, out, _ = self._step_ctrl(
                v_des,
                K_pour,
                R_des=R_a,
                grip_cmd=0.0,
                f_comp=np.array([0.0, 0.0, w_live]),
                pos_corr=pos_corr,
                kp_ori_override=54.0,
            )
            if out.ready and i % 10 == 0:
                meas_w = max(-(float(out.ee_force_sustained[2]) - free_fz_bias), 0.0)
                w_live = 0.90 * w_live + 0.10 * min(meas_w, w_full + 0.5)

        # Hold at full pour tilt while physical beads tumble out & MIHC tracks mass drop!
        ee_hold_pour, R_hold_pour = _spout_ee_for_alpha(max_alpha)
        for i in range(hold_pour_ms):
            # Subtle 5-deg gentle shake near end helps last beads clear the rim cleanly
            shake = math.radians(5.0) * math.sin(2.0 * math.pi * i / 450.0) if i > 500 else 0.0
            ee_tgt, R_a = _spout_ee_for_alpha(max_alpha + shake)
            ee_p = self.env.ee_pos
            err = ee_tgt - ee_p
            v_des = np.clip(4.5 * err, -0.14, 0.14)
            pos_corr = np.clip(720.0 * err, -36.0, 36.0)
            _, out, _ = self._step_ctrl(
                v_des,
                K_pour,
                R_des=R_a,
                grip_cmd=0.0,
                f_comp=np.array([0.0, 0.0, w_live]),
                pos_corr=pos_corr,
                kp_ori_override=54.0,
            )
            if out.ready and i % 10 == 0:
                meas_w = max(-(float(out.ee_force_sustained[2]) - free_fz_bias), 0.0)
                w_live = 0.88 * w_live + 0.12 * min(meas_w, w_full + 0.5)

        # Smoothly rotate back upright 122 deg -> 0 deg
        self._phase = "POUR: RETURN UPRIGHT & MEASURE EMPTY MASS"
        for i in range(return_ms):
            s = i / float(return_ms)
            alpha = 0.5 * (1.0 + math.cos(math.pi * s)) * max_alpha
            ee_tgt, R_a = _spout_ee_for_alpha(alpha)
            ee_p = self.env.ee_pos
            err = ee_tgt - ee_p
            v_des = np.clip(5.0 * err, -0.16, 0.16)
            pos_corr = np.clip(720.0 * err, -36.0, 36.0)
            self._step_ctrl(
                v_des,
                K_pour,
                R_des=R_a,
                grip_cmd=0.0,
                f_comp=np.array([0.0, 0.0, w_live]),
                pos_corr=pos_corr,
                kp_ori_override=52.0,
            )

        # Measure post-pour empty weight cleanly via MIHC!
        post_lift = np.array([bowl_live_xy[0] - 0.060, bowl_live_xy[1], 0.275], dtype=np.float64)
        self._move_precise(post_lift, max_ms=1400, tol_m=0.010, max_v=0.18, grip_cmd=0.0, carry_payload_n=w_live)
        post_fz = self._hold(post_lift, grip_cmd=0.0, duration_ms=300, carry_payload_n=0.0)
        w_empty = max(-(post_fz - free_fz_bias), 0.0)
        w_drop = max(w_full - w_empty, 0.0)

        # 5. Carry empty pitcher back over glass wall & soft touch-down via MIHC!
        self._phase = f"POUR: PLACE EMPTY PITCHER (DROP={w_drop:.2f}N)"
        above_ret = np.array([ret_xy[0], ret_xy[1], 0.275], dtype=np.float64)
        self._move_harmonic(
            above_ret, carry_obs, max_ms=2600, tol_m=0.015, speed=0.25, grip_cmd=0.0, carry_payload_n=w_empty, min_z_transit=0.265
        )
        self._move_precise(above_ret, max_ms=1000, tol_m=0.008, max_v=0.18, grip_cmd=0.0, carry_payload_n=w_empty)
        self._move_precise(
            np.array([ret_xy[0], ret_xy[1], 0.068]), max_ms=1600, tol_m=0.007, max_v=0.14, grip_cmd=0.0, carry_payload_n=w_empty
        )
        air_fz = self._hold(np.array([ret_xy[0], ret_xy[1], 0.068]), grip_cmd=0.0, duration_ms=160, carry_payload_n=w_empty)
        K_pl = np.diag([95.0, 95.0, 42.0])
        for p_i in range(1200):
            ee_p = self.env.ee_pos
            err_xy = np.array([ret_xy[0] - ee_p[0], ret_xy[1] - ee_p[1], 0.0])
            _, out, _ = self._step_ctrl(
                np.array([4.0 * err_xy[0], 4.0 * err_xy[1], -0.026]),
                K_pl,
                grip_cmd=0.0,
                f_comp=np.array([0.0, 0.0, w_empty]),
                pos_corr=np.clip(360.0 * err_xy, -24.0, 24.0),
            )
            if p_i >= 40 and out.ready and (float(out.ee_force_sustained[2]) - air_fz > max(0.35 * w_empty, 0.6) or ee_p[2] <= 0.038):
                break
        self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=240, carry_payload_n=0.0)
        self._move_precise(np.array([ret_xy[0], ret_xy[1], 0.25]), max_ms=1400, tol_m=0.015, max_v=0.20, grip_cmd=0.04)
        self.retract_home()

        liq = self.env.count_liquid_states()
        p_tilt = self.env.body_tilt_deg("blue_pitcher")
        ok = (
            liq["in_bowl"] >= int(0.75 * liq["total"])
            and (w_drop >= 1.2)
            and (not self._arm_hit)
            and (not self._pitcher_hit)
            and (p_tilt < 12.0)
        )
        return PourSkillResult(
            success=ok,
            beads_in_bowl=liq["in_bowl"],
            beads_total=liq["total"],
            beads_spilled=liq["spilled"],
            mihc_full_weight_n=w_full,
            mihc_post_pour_weight_n=w_empty,
            mihc_weight_drop_n=w_drop,
            human_disturbance_remorphed=remorphed,
            arm_hit_divider=self._arm_hit,
            pitcher_hit_divider=self._pitcher_hit,
            final_pitcher_tilt_deg=p_tilt,
            sim_duration_s=(self._total_k - k0) * self.env.dt,
        )

    # -----------------------------------------------------------------------
    # SKILL 3: 6-DoF Pick & Place + Wrist-Cam Servoing + MIHC Slip Recovery!
    # -----------------------------------------------------------------------
    def pick_and_place_6dof(
        self,
        pick_xy: np.ndarray,
        dest_xyz: np.ndarray,
        *,
        pick_z_height: float = 0.048,
        pick_bottom_z: float = 0.0,
        grasp_yaw_rad: float = 0.0,
        body_name_for_eval: str | None = None,
        enable_wrist_refine: bool = True,
        inject_mid_carry_slip: bool = False,
        enable_slip_recovery: bool = True,
    ) -> PickPlaceSkillResult:
        """Pick object with wrist-cam visual servoing, carry via VMFL, and auto-recover mid-carry slips!"""
        self._reset_hit_flags()
        k0 = self._total_k
        px, py = float(pick_xy[0]), float(pick_xy[1])
        gx, gy, gz_surf = float(dest_xyz[0]), float(dest_xyz[1]), float(dest_xyz[2])
        R_grasp = rot_z(grasp_yaw_rad) @ self.upright_R
        wrist_refined = False
        slip_recovered = False
        # Slightly tighter approach jaw opening clears tight drawer walls cleanly while giving >10mm cube clearance
        approach_grip = 0.034 if (pick_z_height - pick_bottom_z) <= 0.056 else 0.040

        for attempt in range(2):
            rgbd = self.capture_overhead()
            free_fz_bias = self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)
            nav_obs = extract_depth_obstacles_v2(rgbd, exclude_xy_radii=[(px, py, 0.065)])

            hover_z = max(pick_z_height + 0.16, 0.22)
            self._phase = "PICK6D: APPROACH" + (" (SLIP RECOVERY)" if attempt > 0 else "")
            self._move_harmonic(np.array([px, py, hover_z]), nav_obs, R_des=R_grasp, grip_cmd=approach_grip, min_z_transit=0.25)
            self._move_precise(np.array([px, py, hover_z]), R_des=R_grasp, max_ms=1200, tol_m=0.008, max_v=0.22, grip_cmd=approach_grip)

            if enable_wrist_refine:
                ref_xy, ref_top_z, ok_wr = refine_target_via_wrist_cam(self.env, np.array([px, py]), search_radius_m=0.058)
                if ok_wr and float(np.linalg.norm(ref_xy - np.array([px, py]))) < 0.055:
                    px, py = float(ref_xy[0]), float(ref_xy[1])
                    pick_z_height = max(ref_top_z, pick_bottom_z + 0.040)
                    wrist_refined = True
                    self._move_precise(np.array([px, py, hover_z]), R_des=R_grasp, max_ms=800, tol_m=0.005, max_v=0.18, grip_cmd=approach_grip)

            obj_h = max(pick_z_height - pick_bottom_z, 0.040)
            grasp_off = min(0.50 * obj_h, 0.036)
            grasp_pt = np.array([px, py, pick_bottom_z + grasp_off], dtype=np.float64)
            lift_pt = np.array([px, py, 0.280], dtype=np.float64)
            self._phase = "PICK6D: GRASP & MIHC WEIGHT ID"
            self._move_precise(grasp_pt, R_des=R_grasp, grip_cmd=approach_grip, max_v=0.13)
            self._hold(grasp_pt, grip_cmd=0.0, R_des=R_grasp, duration_ms=340)
            self._move_precise(lift_pt, R_des=R_grasp, grip_cmd=0.0, max_v=0.15)
            lift_fz = self._hold(lift_pt, grip_cmd=0.0, R_des=R_grasp, duration_ms=280)
            est_w = max(-(lift_fz - free_fz_bias), 0.0)

            # Carry with optional adversarial slip injection on attempt 0
            carry_obs = extract_depth_obstacles_v2(
                rgbd, exclude_xy_radii=[(px, py, 0.060), (gx, gy, 0.075)], carry_overhang_z=0.070
            )
            above_dest = np.array([gx, gy, max(0.275, gz_surf + pick_z_height + 0.145)], dtype=np.float64)
            self._phase = f"PICK6D: CARRY (MIHC={est_w:.2f}N)"

            slip_triggered_inject = {"done": False}
            self._grip_cmd = 0.0

            def _slip_hook(step_i: int, cur_g: np.ndarray) -> np.ndarray | None:
                if inject_mid_carry_slip and attempt == 0 and 260 <= step_i <= 460:
                    slip_triggered_inject["done"] = True
                    self._grip_cmd = 0.04
                elif slip_triggered_inject["done"] and step_i > 460:
                    self._grip_cmd = 0.0
                return None

            _, slipped, _ = self._move_harmonic(
                above_dest,
                carry_obs,
                R_des=R_grasp,
                max_ms=2600,
                tol_m=0.015,
                speed=0.24,
                grip_cmd=None,
                carry_payload_n=est_w,
                min_z_transit=0.265,
                free_fz_bias=free_fz_bias,
                monitor_slip=enable_slip_recovery,
                on_step_hook=_slip_hook,
            )

            if slipped and enable_slip_recovery and attempt == 0:
                self._phase = "PICK6D: MIHC SLIP DETECTED -> RE-LOCALIZING!"
                slip_recovered = True
                drop_ee_xy = self.env.ee_pos[:2].copy()
                self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=260)
                # Re-localize dropped object purely from fresh overhead depth!
                rgbd_rec = self.capture_overhead()
                pts = rgbd_rec.points_world
                val = rgbd_rec.valid_mask
                m_drop = val & (pts[:, :, 2] > 0.018) & (pts[:, :, 2] < 0.085) & (np.hypot(pts[:, :, 0] - drop_ee_xy[0], pts[:, :, 1] - drop_ee_xy[1]) < 0.22)
                cl_rec = [
                    c for c in cluster_xy_points_v2(pts[m_drop], cell_m=0.014, min_points=10)
                    if max(float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1]))) < 0.095
                ]
                if cl_rec:
                    best_c = min(cl_rec, key=lambda c: float(np.linalg.norm(np.median(c[:, :2], axis=0) - drop_ee_xy)))
                    zt = float(np.percentile(best_c[:, 2], 95))
                    slab = best_c[best_c[:, 2] >= zt - 0.006]
                    lo, hi = np.percentile(slab, 5, axis=0), np.percentile(slab, 95, axis=0)
                    px, py = float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))
                    pick_z_height = zt
                continue

            # Gentle MIHC touch-down
            self._phase = "PICK6D: MIHC SOFT PLACE"
            self._move_precise(above_dest, R_des=R_grasp, max_ms=1000, tol_m=0.008, max_v=0.18, grip_cmd=0.0, carry_payload_n=est_w)
            rel_z = gz_surf + grasp_off
            pre_z = rel_z + 0.032
            self._move_precise(np.array([gx, gy, pre_z]), R_des=R_grasp, max_ms=1800, tol_m=0.007, max_v=0.14, grip_cmd=0.0, carry_payload_n=est_w)
            air_fz = self._hold(np.array([gx, gy, pre_z]), grip_cmd=0.0, R_des=R_grasp, duration_ms=150, carry_payload_n=est_w)
            K_pl = np.diag([95.0, 95.0, 42.0])
            for p_i in range(1400):
                ee_p = self.env.ee_pos
                err_xy = np.array([gx - ee_p[0], gy - ee_p[1], 0.0])
                _, out, _ = self._step_ctrl(
                    np.array([4.0 * err_xy[0], 4.0 * err_xy[1], -0.026]),
                    K_pl,
                    R_des=R_grasp,
                    grip_cmd=0.0,
                    f_comp=np.array([0.0, 0.0, est_w]),
                    pos_corr=np.clip(360.0 * err_xy, -24.0, 24.0),
                )
                if p_i >= 40 and out.ready and (float(out.ee_force_sustained[2]) - air_fz > max(0.35 * est_w, 0.60) or ee_p[2] <= max(rel_z - 0.004, 0.020)):
                    break
            self._hold(self.env.ee_pos, grip_cmd=0.04, R_des=R_grasp, duration_ms=240, carry_payload_n=0.0)
            self._move_precise(np.array([gx, gy, max(rel_z + 0.16, 0.26)]), R_des=R_grasp, max_ms=1400, tol_m=0.015, max_v=0.20, grip_cmd=0.04)
            self.retract_home()
            break

        err_m = 0.0
        if body_name_for_eval is not None:
            err_m = float(np.linalg.norm(self.env.body_pos(body_name_for_eval)[:2] - np.array([gx, gy])))
        return PickPlaceSkillResult(
            success=(err_m < 0.038 and not self._arm_hit),
            target_err_m=err_m,
            mihc_weight_n=est_w,
            wrist_cam_refined=wrist_refined,
            slip_detected_and_recovered=slip_recovered,
            arm_hit_divider=self._arm_hit,
            sim_duration_s=(self._total_k - k0) * self.env.dt,
        )
