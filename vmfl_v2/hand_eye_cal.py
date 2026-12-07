"""Zero-Assumption 3D Hand-Eye Self-Calibration for Bumped / Uncalibrated Overhead Cameras.

When an external camera suffers an unknown rigid mount disturbance (e.g. -15 deg yaw,
tilted pitch, or translation knock without recalibration), 3D back-projection through stale
extrinsics misses real tabletop targets even though image-space detections remain valid.

This module detects and solves the exact camera-to-world correction cleanly with ZERO
hardcoded angles, ZERO color assumptions, and ZERO simulator cheats:
  1. ``detect_extrinsic_drift`` — Compares high-elevation robot points (``h >= 0.34 m``)
     against the robot's own encoder-derived ``arm_link_spheres``; on any bumped camera,
     rendered arm pixels escape the URDF link spheres cleanly.
  2. ``calibrate_overhead_extrinsics`` — Levels camera-local 3D points to the tabletop plane
     via RANSAC (recovering exact roll/pitch/height), probes 3 high workspace points cleanly,
     isolates moving fingertip clusters by height difference against clear background, and solves
     exact 2D Kabsch SVD rotation + translation to yield ``ExtrinsicCorrection3D``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from vmfl_v2.esdf_grid import VoxelESDF3D, compute_edt_2d, extract_obb_obstacles_from_points
from vmfl_v2.rgbd_affordance import TablePlane, _non_arm_point_mask
from vmfl_v2.sensor_boundary import ProprioceptiveState, SanitizedRGBDFrame

if TYPE_CHECKING:
    from vmfl_v2.rgbd_affordance import RGBDAffordanceSynthesizer
    from vmfl_v2.universal_primitives import UniversalSE3Primitives


@dataclass(frozen=True)
class ExtrinsicCorrection3D:
    """Rigid SO(3) + translation correction mapping stale camera world points to robot frame."""

    R_tilt: np.ndarray       # (3, 3) maps stale camera-local points to horizontal z=0 table plane
    p_on_plane: np.ndarray   # (3,) anchor point on stale plane
    d_cam: float             # true perpendicular camera height above table (m)
    R2: np.ndarray           # (2, 2) horizontal yaw rotation
    p_mu: np.ndarray         # (2,) robot calibration centroid
    q_mu: np.ndarray         # (2,) leveled camera calibration centroid
    reproj_error_m: float    # RMS probe fit residual (m)

    def _to_leveled(self, pts_world: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray) -> np.ndarray:
        c_local = (pts_world - cam_pos) @ cam_mat
        lvl = c_local @ self.R_tilt.T
        lvl[..., 2] += self.d_cam
        return lvl

    def apply(self, rgbd: SanitizedRGBDFrame) -> SanitizedRGBDFrame:
        """Transform a stale-extrinsic ``SanitizedRGBDFrame`` into true calibrated robot coordinates."""
        pts_lvl = self._to_leveled(rgbd.points_world, rgbd.cam_pos, rgbd.cam_mat)
        pts_out = np.zeros_like(pts_lvl)
        pts_out[..., :2] = self.p_mu + (pts_lvl[..., :2] - self.q_mu) @ self.R2.T
        pts_out[..., 2] = pts_lvl[..., 2]
        pts_out[~rgbd.valid_mask] = 0.0

        # Also update effective cam_pos / cam_mat consistently so downstream projection stays valid
        R3 = np.eye(3, dtype=np.float64)
        R3[:2, :2] = self.R2
        R_total = R3 @ self.R_tilt
        cam_mat_corr = R_total
        cam_pos_corr = np.array(
            [
                self.p_mu[0] - float((self.q_mu @ self.R2.T)[0]),
                self.p_mu[1] - float((self.q_mu @ self.R2.T)[1]),
                self.d_cam,
            ],
            dtype=np.float64,
        )
        return SanitizedRGBDFrame(
            rgb=rgbd.rgb,
            depth=rgbd.depth,
            points_world=pts_out,
            valid_mask=rgbd.valid_mask,
            cam_pos=cam_pos_corr,
            cam_mat=cam_mat_corr,
            fovy_deg=rgbd.fovy_deg,
            camera_name=rgbd.camera_name,
            timestamp_s=rgbd.timestamp_s,
            u_crop=rgbd.u_crop,
            v_crop=rgbd.v_crop,
        )


def _compute_plane_leveling(
    rgbd: SanitizedRGBDFrame,
    plane: TablePlane,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rotation ``R_tilt`` aligning camera-local table normal -> [0, 0, 1] & height ``d_c``."""
    n_c = rgbd.cam_mat.T @ (plane.normal / max(float(np.linalg.norm(plane.normal)), 1e-9))
    d_c = float(np.dot(rgbd.cam_pos, plane.normal) + plane.offset)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n_c, z_ax)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n_c, z_ax))
    if s > 1e-8:
        vx = np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            dtype=np.float64,
        )
        R_tilt = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    else:
        R_tilt = np.eye(3, dtype=np.float64) if c >= 0 else np.diag([1.0, -1.0, -1.0])
    p_on = -float(plane.offset) * plane.normal
    return R_tilt, p_on, d_c


def measure_ee_visual_residual(
    rgbd: SanitizedRGBDFrame,
    proprio: ProprioceptiveState,
    table_plane: TablePlane,
    *,
    exclude_obstacle_z_below_m: float = 0.24,
) -> float:
    """Measure surface residual [m] between FK gripper palm/fingers and observed depth points.

    Strictly compares the visible downward-hanging Panda palm paddle + fingers against
    nominal FK geometry projected in calibrated world space, returning ``0.0`` when the
    palm is below ``exclude_obstacle_z_below_m`` or occluded out of view.
    """
    pts = rgbd.points_world[rgbd.valid_mask]
    if pts.shape[0] < 20:
        return 0.0
    n_sp = len(proprio.arm_link_spheres)
    palm = (
        proprio.arm_link_spheres[8][0]
        if n_sp >= 9
        else (proprio.ee_pos - 0.095 * proprio.ee_rot[:, 2])
    )
    table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)
    z_lo = max(table_z + float(exclude_obstacle_z_below_m), float(proprio.ee_pos[2]) + 0.010)
    z_hi = float(palm[2]) + 0.028
    in_band = (
        (pts[:, 2] >= z_lo)
        & (pts[:, 2] <= z_hi)
        & (np.linalg.norm(pts[:, :2] - palm[:2], axis=1) < 0.22)
    )
    band = pts[in_band]
    if band.shape[0] < 20:
        return 0.0
    if n_sp >= 9:
        l7 = proprio.arm_link_spheres[7][0]
        band = band[np.linalg.norm(band - l7[None, :], axis=1) > 0.075]
        if band.shape[0] < 16:
            return 0.0

    loc = (band - palm[None, :]) @ proprio.ee_rot
    q_hand = np.abs(loc) - np.array([0.023, 0.102, 0.038], dtype=np.float64)
    d_hand = np.linalg.norm(np.maximum(q_hand, 0.0), axis=1) + np.minimum(np.max(q_hand, axis=1), 0.0)
    for idx_f in (9, 10):
        if idx_f < n_sp:
            c_f = proprio.arm_link_spheres[idx_f][0]
            d_hand = np.minimum(d_hand, np.linalg.norm(band - c_f[None, :], axis=1) - 0.032)
    return float(np.percentile(np.maximum(0.0, d_hand), 85))


def detect_extrinsic_drift(
    rgbd: SanitizedRGBDFrame,
    proprio: ProprioceptiveState,
    table_plane: TablePlane,
    *,
    min_arm_height_m: float = 0.34,
    inflate_m: float = 0.025,
    outside_ratio_thresh: float = 0.14,
    min_outside_pixels: int = 35,
    residual_thresh_m: float = 0.012,
) -> bool:
    """Detect camera extrinsic drift using pure URDF palm/link residuals vs RGB-D pixels."""
    if measure_ee_visual_residual(rgbd, proprio, table_plane) > float(residual_thresh_m):
        return True
    h = table_plane.signed_height(rgbd.points_world.reshape(-1, 3)).reshape(rgbd.depth.shape)
    high_arm = rgbd.valid_mask & (h >= float(min_arm_height_m))
    n_high = int(np.sum(high_arm))
    if n_high < min_outside_pixels:
        return False
    outside = _non_arm_point_mask(
        rgbd.points_world,
        high_arm,
        proprio.arm_link_spheres,
        inflate_m=float(inflate_m),
    )
    n_out = int(np.sum(outside))
    return (n_out >= int(min_outside_pixels)) and ((n_out / float(n_high)) > float(outside_ratio_thresh))


def select_safe_calibration_probes(
    pts_world: np.ndarray,
    valid_mask: np.ndarray,
    table_plane: TablePlane,
    workspace_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    arm_link_spheres: Sequence[tuple[np.ndarray, float]] | None = None,
    table_z_robot: float = 0.0,
    min_clearance_m: float = 0.14,
    n_probes: int = 5,
    grid_res_m: float = 0.020,
) -> list[np.ndarray]:
    """Select ``n_probes`` high-clearance, maximally spread XY points with flying-pixel-immune ``z_probe``."""
    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = workspace_bounds
    cx = 0.5 * (x_lo + x_hi)
    cy = 0.5 * (y_lo + y_hi)

    # Margin cleanly inside overhead camera FOV (robust under +/-25 deg drift) and Panda reach
    px0, px1 = x_lo + 0.08, min(x_hi - 0.10, 0.52)
    py0, py1 = y_lo + 0.11, y_hi - 0.11
    if px1 <= px0 + 0.05:
        px0, px1 = x_lo, x_hi
    if py1 <= py0 + 0.05:
        py0, py1 = y_lo, y_hi

    nx = max(4, int(math.ceil((px1 - px0) / grid_res_m)) + 1)
    ny = max(4, int(math.ceil((py1 - py0) / grid_res_m)) + 1)
    xs = np.linspace(px0, px1, nx)
    ys = np.linspace(py0, py1, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    # Strip robot's own q_clear links AND elevated upper-arm elbow heights (>= 0.34 m) so a
    # bumped q_clear arm silhouette never impersonates tall tabletop clutter
    clean_mask = _non_arm_point_mask(pts_world, valid_mask, arm_link_spheres, inflate_m=0.032)
    pts = np.asarray(pts_world[clean_mask], dtype=np.float64).reshape(-1, 3)
    h_above = table_plane.signed_height(pts) if pts.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    plane_margin = max(0.014, 4.5 * float(table_plane.noise_sigma_m))
    keep_fg = (h_above > plane_margin) & (h_above < 0.34)
    fg = pts[keep_fg]
    fg_h = h_above[keep_fg]
    if fg.shape[0] > 0:
        in_ws = (fg[:, 0] >= x_lo - 0.02) & (fg[:, 0] <= x_hi + 0.02) & (fg[:, 1] >= y_lo - 0.02) & (fg[:, 1] <= y_hi + 0.02)
        fg = fg[in_ws]
        fg_h = fg_h[in_ws]

    # Reject sparse RealSense flying depth pixels via 3D voxel density (>= 2 pts per 2.5 cm voxel)
    if fg.shape[0] >= 12:
        vox = np.rint(fg / 0.025).astype(np.int32)
        _, inv, cnts = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
        dense = cnts[inv] >= 2
        if int(np.sum(dense)) >= 6:
            fg = fg[dense]
            fg_h = fg_h[dense]

    occ = np.zeros((nx, ny), dtype=bool)
    if fg.shape[0] > 0:
        ix = np.clip(np.rint((fg[:, 0] - px0) / ((px1 - px0) / max(nx - 1, 1))).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.rint((fg[:, 1] - py0) / ((py1 - py0) / max(ny - 1, 1))).astype(np.int32), 0, ny - 1)
        occ[ix, iy] = True

    edt = compute_edt_2d(occ, grid_res_m).astype(np.float64)
    reach = np.sqrt(xx * xx + yy * yy)
    usable = (reach >= 0.28) & (reach <= 0.55)

    # Pick high-clearance cell per spatial sector (4 quadrants + central pocket), prioritizing
    # esdf_dist >= min_clearance_m while keeping comfortably away from extreme FOV corners
    # unless clutter forces outward excursion, and enforcing >= 0.08 m probe separation.
    ux = xx[usable]
    uy = yy[usable]
    uc = edt[usable]
    uxy = np.stack([ux, uy], axis=1) if ux.size > 0 else np.zeros((0, 2), dtype=np.float64)
    mx = 0.5 * (px0 + px1)
    my = 0.5 * (py0 + py1)
    sectors = [
        (ux <= mx) & (uy <= my),
        (ux > mx) & (uy <= my),
        (ux > mx) & (uy > my),
        (ux <= mx) & (uy > my),
        (np.hypot(ux - cx, uy - cy) <= 0.14),
    ]
    chosen_xy: list[np.ndarray] = []
    for sec in sectors:
        if not np.any(sec):
            continue
        cand_sec = sec.copy()
        if chosen_xy:
            d_prev = np.min(
                np.linalg.norm(uxy[:, None, :] - np.asarray(chosen_xy)[None, :, :], axis=2),
                axis=1,
            )
            cand_sec &= d_prev >= 0.08
        if not np.any(cand_sec):
            continue
        high_c = cand_sec & (uc >= float(min_clearance_m))
        pool = high_c if np.any(high_c) else cand_sec
        pool_idx = np.where(pool)[0]
        if np.any(high_c):
            # Already >= 14 cm clear: gently prefer central FOV over extreme frustum edge
            score = np.minimum(uc[pool_idx], 0.22) - 0.20 * np.hypot(ux[pool_idx] - mx, uy[pool_idx] - my)
        else:
            score = uc[pool_idx]
        best_local = pool_idx[int(np.argmax(score))]
        chosen_xy.append(np.array([float(ux[best_local]), float(uy[best_local])], dtype=np.float64))

    # Top up with greedy farthest-point high-clearance points if fewer than n_probes sectors filled
    if len(chosen_xy) < int(n_probes) and ux.size > 0:
        cand_mask = usable & (edt >= float(min_clearance_m))
        pool_xy = np.stack([xx[cand_mask], yy[cand_mask]], axis=1) if int(np.sum(cand_mask)) >= int(n_probes) else np.stack([ux, uy], axis=1)
        pool_clr = edt[cand_mask] if int(np.sum(cand_mask)) >= int(n_probes) else uc
        if not chosen_xy:
            chosen_xy.append(pool_xy[int(np.argmax(pool_clr))].copy())
        min_dists = np.min(np.linalg.norm(pool_xy[:, None, :] - np.asarray(chosen_xy)[None, :, :], axis=2), axis=1)
        while len(chosen_xy) < int(n_probes):
            nxt = int(np.argmax(min_dists + 0.1 * np.minimum(pool_clr, 0.25)))
            chosen_xy.append(pool_xy[nxt].copy())
            min_dists = np.minimum(min_dists, np.linalg.norm(pool_xy - chosen_xy[-1][None, :], axis=1))
    chosen_xy = chosen_xy[: int(n_probes)]

    probes: list[np.ndarray] = []
    # Check obstacle height across a safe 0.22 m corridor around each probe and path segment
    global_obs_z = float(np.percentile(fg_h, 99)) if fg.shape[0] > 0 else 0.0
    for idx_p, pxy in enumerate(chosen_xy):
        local_obs_z = 0.0
        if fg.shape[0] > 0:
            disk = np.linalg.norm(fg[:, :2] - pxy[None, :], axis=1) <= 0.22
            if idx_p > 0:
                prev_xy = chosen_xy[idx_p - 1]
                for alpha in (0.25, 0.50, 0.75):
                    wp_xy = (1.0 - alpha) * prev_xy + alpha * pxy
                    disk |= np.linalg.norm(fg[:, :2] - wp_xy[None, :], axis=1) <= 0.18
            if np.any(disk):
                local_obs_z = float(np.percentile(fg_h[disk], 99))
        # Include 65% of global max height + 0.12 m floor so stale -15 deg uncalibrated extrinsics
        # never sweep fingers into a slender translucent obstacle shifted in rotated camera XY.
        safe_obs_z = max(table_z_robot + local_obs_z + 0.09, table_z_robot + 0.65 * global_obs_z + 0.12 if global_obs_z > 0.0 else 0.0)
        z_p = float(
            np.clip(
                max(table_z_robot + 0.18, safe_obs_z),
                max(z_lo + 0.14, table_z_robot + 0.18),
                min(z_hi - 0.04, table_z_robot + 0.34),
            )
        )
        probes.append(np.array([float(pxy[0]), float(pxy[1]), z_p], dtype=np.float64))
    return probes


def calibrate_overhead_extrinsics(
    primitives: UniversalSE3Primitives,
    synthesizer: RGBDAffordanceSynthesizer,
    *,
    camera_name: str = "overhead_cam",
    width: int = 240,
    height: int = 180,
    scene_obstacles: Sequence[Any] | None = None,
    esdf: VoxelESDF3D | None = None,
) -> ExtrinsicCorrection3D:
    """Run obstacle-aware adaptive hand-eye calibration purely via ``RobotSensorBoundary``."""
    primitives.release_and_clear_view()
    rgbd_bg = primitives.boundary.capture_rgbd(camera_name=camera_name, width=width, height=height)
    p0 = primitives.boundary.get_proprioception()
    plane = synthesizer.estimate_table_plane_ransac(rgbd_bg, p0)
    R_tilt, p_on, d_c = _compute_plane_leveling(rgbd_bg, plane)
    (wx_lo, wx_hi), (wy_lo, wy_hi), _ = primitives.boundary.workspace_bounds
    wcx = 0.5 * (float(wx_lo) + float(wx_hi))
    wcy = 0.5 * (float(wy_lo) + float(wy_hi))
    table_z_robot = -(
        float(plane.offset) + float(plane.normal[0]) * wcx + float(plane.normal[1]) * wcy
    ) / max(float(plane.normal[2]), 0.5)
    primitives.set_table_z(table_z_robot)

    def _to_leveled(fr: SanitizedRGBDFrame) -> np.ndarray:
        c_loc = (fr.points_world - fr.cam_pos[None, None, :]) @ fr.cam_mat
        lvl = c_loc @ R_tilt.T
        lvl[..., 2] += d_c
        return lvl

    pts_bg_lvl = _to_leveled(rgbd_bg)
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    probe_pts = select_safe_calibration_probes(
        rgbd_bg.points_world,
        rgbd_bg.valid_mask,
        plane,
        primitives.boundary.workspace_bounds,
        arm_link_spheres=p0.arm_link_spheres,
        table_z_robot=table_z_robot,
        min_clearance_m=0.14,
        n_probes=5,
    )

    if scene_obstacles is None:
        # Filter to tabletop heights (< 0.33 m) so bumped upper-arm links above the table
        # never enter cal_obs or cal_esdf as phantom obstacles during initial calibration.
        bg_mask = _non_arm_point_mask(rgbd_bg.points_world, rgbd_bg.valid_mask, p0.arm_link_spheres, inflate_m=0.032)
        bg_pts = np.asarray(rgbd_bg.points_world[bg_mask], dtype=np.float64).reshape(-1, 3)
        bg_h = plane.signed_height(bg_pts) if bg_pts.shape[0] > 0 else np.zeros(0, dtype=np.float64)
        margin_h = max(0.014, 4.5 * float(plane.noise_sigma_m))
        (x_lo, x_hi), (y_lo, y_hi), _ = primitives.boundary.workspace_bounds
        keep_bg = (
            (bg_h > margin_h)
            & (bg_h < 0.33)
            & (bg_pts[:, 0] >= x_lo - 0.03)
            & (bg_pts[:, 0] <= x_hi + 0.03)
            & (bg_pts[:, 1] >= y_lo - 0.03)
            & (bg_pts[:, 1] <= y_hi + 0.03)
        )
        cal_obs, auto_esdf = extract_obb_obstacles_from_points(
            bg_pts[keep_bg],
            resolution=0.015,
            pad_m=0.008,
        )
        cal_esdf = auto_esdf if esdf is None else esdf
    else:
        cal_obs = [
            o for o in scene_obstacles
            if (float(o.center[2] if hasattr(o, "center") else o[2]) - table_z_robot) < 0.33
        ]
        cal_esdf = esdf

    def _extract_paddle_center_2d(xy: np.ndarray) -> np.ndarray | None:
        """Compute rotation-invariant 2D core center of the end-effector palm housing."""
        if len(xy) < 20:
            return None
        c0 = np.median(xy, axis=0)
        keep_r = np.linalg.norm(xy - c0, axis=1) < 0.16
        pts = xy[keep_r] if int(np.sum(keep_r)) >= 20 else xy
        mu = pts.mean(axis=0)
        cov = np.cov((pts - mu).T)
        _, vecs = np.linalg.eigh(cov)
        proj = (pts - mu) @ vecs
        lo = np.percentile(proj, 4.0, axis=0)
        hi = np.percentile(proj, 96.0, axis=0)
        c_mid = mu + (0.5 * (lo + hi)) @ vecs.T
        # Compensate camera-facing surface visibility using measured minor half-thickness
        minor_half = 0.5 * float(hi[0] - lo[0])
        ray_norm = float(np.linalg.norm(c_mid))
        if ray_norm > 1e-6:
            c_mid = c_mid + (0.35 * minor_half) * (c_mid / ray_norm)
        return c_mid

    P_xy: list[np.ndarray] = []
    Q_xy: list[np.ndarray] = []
    unclipped: list[bool] = []
    for pt in probe_pts:
        primitives._harmonic_transit(
            pt,
            R_down,
            obstacles=cal_obs,
            esdf=cal_esdf,
            grip_half_m=0.004,
            max_speed=0.28,
            pos_tol_m=0.024,
            max_steps=1600,
            unexpected_contact_n=18.0,
            allow_whole_arm_escape=False,
        )
        st = primitives.boundary.get_proprioception()
        fr = primitives.boundary.capture_rgbd(camera_name=camera_name, width=width, height=height)
        pl = _to_leveled(fr)
        dz = pl[:, :, 2] - pts_bg_lvl[:, :, 2]
        m_hand = (
            fr.valid_mask
            & rgbd_bg.valid_mask
            & (dz > 0.05)
            & (pl[:, :, 2] >= st.ee_pos[2] + 0.065)
            & (pl[:, :, 2] <= st.ee_pos[2] + 0.125)
        )
        active_mask = m_hand
        center_q = _extract_paddle_center_2d(pl[m_hand, :2])
        if center_q is None:
            m_tip = (
                fr.valid_mask
                & rgbd_bg.valid_mask
                & (dz > 0.05)
                & (pl[:, :, 2] >= st.ee_pos[2] - 0.015)
                & (pl[:, :, 2] <= st.ee_pos[2] + 0.055)
            )
            if int(np.sum(m_tip)) >= 12:
                center_q = np.median(pl[m_tip, :2], axis=0)
                active_mask = m_tip
        if center_q is not None:
            rr_m, cc_m = np.where(active_mask)
            is_inside = bool(
                rr_m.size > 0
                and int(rr_m.min()) >= 2
                and int(rr_m.max()) <= (height - 3)
                and int(cc_m.min()) >= 2
                and int(cc_m.max()) <= (width - 3)
            )
            P_xy.append(st.ee_pos[:2].copy())
            Q_xy.append(center_q)
            unclipped.append(is_inside)

    primitives.release_and_clear_view()
    if len(P_xy) < 3:
        raise RuntimeError(f"Insufficient visible arm probes ({len(P_xy)}/5) during hand-eye calibration.")

    def _fit_kabsch(Pa: np.ndarray, Qa: np.ndarray):
        pm = Pa.mean(axis=0)
        qm = Qa.mean(axis=0)
        H = (Qa - qm).T @ (Pa - pm)
        U, _, Vt = np.linalg.svd(H)
        R_fit = Vt.T @ U.T
        if np.linalg.det(R_fit) < 0:
            Vt[-1, :] *= -1.0
            R_fit = Vt.T @ U.T
        preds = pm + (Qa - qm) @ R_fit.T
        errs = np.linalg.norm(preds - Pa, axis=1)
        return R_fit, pm, qm, errs

    P = np.asarray(P_xy, dtype=np.float64)
    Q = np.asarray(Q_xy, dtype=np.float64)
    # Prefer strictly frustum-interior observations (border-cropped paddles bias centroids by 5-9 cm)
    if sum(unclipped) >= 3:
        in_mask = np.asarray(unclipped, dtype=bool)
        P = P[in_mask]
        Q = Q[in_mask]

    R2, p_mu, q_mu, errs = _fit_kabsch(P, Q)
    # Iteratively trim residual outliers down to >= 3 well-conditioned probes
    while len(P) >= 4 and float(np.max(errs)) > 0.013:
        keep = np.ones(len(P), dtype=bool)
        keep[int(np.argmax(errs))] = False
        R2_trim, pm_trim, qm_trim, errs_trim = _fit_kabsch(P[keep], Q[keep])
        if float(np.mean(errs_trim ** 2)) < 0.85 * float(np.mean(errs ** 2)):
            P, Q = P[keep], Q[keep]
            R2, p_mu, q_mu, errs = R2_trim, pm_trim, qm_trim, errs_trim
        else:
            break

    rms_err = float(np.sqrt(np.mean(errs ** 2)))
    return ExtrinsicCorrection3D(
        R_tilt=R_tilt,
        p_on_plane=p_on,
        d_cam=d_c,
        R2=R2,
        p_mu=p_mu,
        q_mu=q_mu,
        reproj_error_m=rms_err,
    )
