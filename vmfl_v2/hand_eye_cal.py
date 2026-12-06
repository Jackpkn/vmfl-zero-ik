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
from typing import TYPE_CHECKING

import numpy as np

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


def detect_extrinsic_drift(
    rgbd: SanitizedRGBDFrame,
    proprio: ProprioceptiveState,
    table_plane: TablePlane,
    *,
    min_arm_height_m: float = 0.34,
    inflate_m: float = 0.025,
    outside_ratio_thresh: float = 0.14,
    min_outside_pixels: int = 35,
) -> bool:
    """Detect camera extrinsic drift using pure URDF link spheres vs elevated RGB-D pixels."""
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


def calibrate_overhead_extrinsics(
    primitives: UniversalSE3Primitives,
    synthesizer: RGBDAffordanceSynthesizer,
    *,
    camera_name: str = "overhead_cam",
    width: int = 240,
    height: int = 180,
) -> ExtrinsicCorrection3D:
    """Run 3-point high-clearance hand-eye calibration purely via ``RobotSensorBoundary``."""
    primitives.release_and_clear_view()
    rgbd_bg = primitives.boundary.capture_rgbd(camera_name=camera_name, width=width, height=height)
    p0 = primitives.boundary.get_proprioception()
    plane = synthesizer.estimate_table_plane_ransac(rgbd_bg, p0)
    R_tilt, p_on, d_c = _compute_plane_leveling(rgbd_bg, plane)

    def _to_leveled(fr: SanitizedRGBDFrame) -> np.ndarray:
        c_loc = (fr.points_world - fr.cam_pos[None, None, :]) @ fr.cam_mat
        lvl = c_loc @ R_tilt.T
        lvl[..., 2] += d_c
        return lvl

    pts_bg_lvl = _to_leveled(rgbd_bg)
    R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = primitives.boundary.workspace_bounds
    cx = 0.5 * (x_lo + x_hi)
    cy = 0.5 * (y_lo + y_hi)
    z_probe = float(np.clip(max(z_lo + 0.15, 0.18), 0.17, min(z_hi - 0.12, 0.22)))
    dx = min(0.075, 0.28 * (x_hi - x_lo))
    dy = min(0.105, 0.30 * (y_hi - y_lo))

    probe_pts = [
        np.array([cx - dx, cy - dy, z_probe], dtype=np.float64),
        np.array([cx + dx, cy - dy, z_probe], dtype=np.float64),
        np.array([cx + dx, cy + dy, z_probe], dtype=np.float64),
        np.array([cx - dx, cy + dy, z_probe], dtype=np.float64),
        np.array([cx, cy, z_probe], dtype=np.float64),
    ]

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
    for pt in probe_pts:
        primitives._harmonic_transit(
            pt,
            R_down,
            obstacles=(),
            grip_half_m=0.004,
            max_speed=0.26,
            pos_tol_m=0.016,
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
        if center_q is not None:
            P_xy.append(st.ee_pos[:2].copy())
            Q_xy.append(center_q)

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
    R2, p_mu, q_mu, errs = _fit_kabsch(P, Q)
    # Trim single noisy outlier if >= 4 valid probes and residual exceeds 14 mm
    if len(P) >= 4 and float(np.max(errs)) > 0.014:
        keep = np.ones(len(P), dtype=bool)
        keep[int(np.argmax(errs))] = False
        R2_trim, pm_trim, qm_trim, errs_trim = _fit_kabsch(P[keep], Q[keep])
        if float(np.mean(errs_trim ** 2)) < float(np.mean(errs ** 2)):
            R2, p_mu, q_mu, errs = R2_trim, pm_trim, qm_trim, errs_trim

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
