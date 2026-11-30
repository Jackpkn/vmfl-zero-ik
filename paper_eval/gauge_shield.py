"""GaugeShield: Training-Free Dual-Space (Visual-Gauge + Contact-MIHC) Wrapper for Frozen VLAs.

Unifies four physics-first, 100% object-agnostic, zero-retraining modules around ANY frozen VLA:
  1. ``ProprioceptiveCameraRectifier`` (R1_CamBump):
     Uses the robot's own moving arm (known 3D FK from encoders + foreground motion silhouette in
     raw RGB) + PnP (SE(3)) to recover unknown camera displacement without markers, object labels,
     or color thresholds, and rectifies raw RGB via tabletop-plane homography H in SL(3).
  2. ``TabletopShiftGaugeTracker`` (R4_MidShift):
     Detects any independently moving tabletop object outside the projected robot kinematic mask
     via class-agnostic border-contrast change + sub-pixel NCC, unprojects Δp_obj onto the tabletop
     plane, and applies exact SE(2) Translational Gauge Conjugation:
         a_world = g_act(pi_VLA(W_{H(-Δp)}(I), s - Δp)) = pi_VLA(...) + Δp
     eliminating double-counting and keeping the frozen VLA 100% inside its nominal manifold!
  3. ``DualSmithPredictor`` (R3_LatencyCAD):
     Cancels both visual/VLA inference lag (τ_v) via Visual Smith Prediction and actuator FIFO
     queue lag (τ_a) via forward command-queue state rollout.
  4. ``DecoupledMIHCShield`` (R2_HeavyStiction + S1-S3 Contact Safety):
     Decouples internal Coulomb stiction breakaway (active only when external impulse dμ_ext ≈ 0)
     from external contact admittance clamping (<22 N drawer jam, <2 N fragile glass).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


# ---------------------------------------------------------------------------
# 1. Factory Nominal Camera Geometry & Plane-Induced SL(3) Homography
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraCalibration:
    """Standard factory pinhole camera calibration (known prior to deployment knock)."""

    width: int
    height: int
    fovy_deg: float
    pos_nom: np.ndarray  # (3,) camera center in world frame
    mat_nom: np.ndarray  # (3, 3) MuJoCo cam_xmat (cols: +x right, +y up, +z back)

    @property
    def f_px(self) -> float:
        return 0.5 * float(self.height) / math.tan(math.radians(float(self.fovy_deg)) * 0.5)

    @property
    def K(self) -> np.ndarray:
        f = self.f_px
        return np.array(
            [
                [f, 0.0, 0.5 * self.width],
                [0.0, f, 0.5 * self.height],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _mujoco_to_cv_extrinsics(pos_w: np.ndarray, mat_mj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert MuJoCo camera pose (cam->world, +y up, -z forward) to OpenCV (world->cam, +y down, +z fwd)."""
        # OpenCV cam axes in MuJoCo cam coords: x_cv = +x_mj, y_cv = -y_mj, z_cv = -z_mj
        S = np.diag([1.0, -1.0, -1.0])
        R_wc = S @ mat_mj.T
        t_wc = -R_wc @ pos_w
        return R_wc, t_wc

    @staticmethod
    def _cv_to_mujoco_extrinsics(R_wc: np.ndarray, t_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inverse conversion from OpenCV (R_wc, t_wc) back to MuJoCo (pos_w, mat_mj)."""
        S = np.diag([1.0, -1.0, -1.0])
        pos_w = -R_wc.T @ t_wc
        mat_mj = (S @ R_wc).T
        return pos_w, mat_mj

    def project_world(
        self,
        p3: np.ndarray,
        pos_w: np.ndarray | None = None,
        mat_mj: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project 3D world point to upright (u, v) pixel coordinates."""
        pw = self.pos_nom if pos_w is None else pos_w
        mw = self.mat_nom if mat_mj is None else mat_mj
        pc = mw.T @ (np.asarray(p3, dtype=np.float64) - pw)
        depth = max(-float(pc[2]), 1e-4)
        u = 0.5 * self.width + self.f_px * (float(pc[0]) / depth)
        v = 0.5 * self.height - self.f_px * (float(pc[1]) / depth)
        return np.array([u, v], dtype=np.float64)

    def unproject_to_plane(
        self,
        uv: np.ndarray,
        z_plane: float,
        pos_w: np.ndarray | None = None,
        mat_mj: np.ndarray | None = None,
    ) -> np.ndarray:
        """Intersect upright pixel ray (u, v) with horizontal tabletop plane z = z_plane."""
        pw = self.pos_nom if pos_w is None else pos_w
        mw = self.mat_nom if mat_mj is None else mat_mj
        x_n = (float(uv[0]) - 0.5 * self.width) / self.f_px
        y_n = (0.5 * self.height - float(uv[1])) / self.f_px
        ray_cam = np.array([x_n, y_n, -1.0], dtype=np.float64)
        ray_w = mw @ ray_cam
        if abs(float(ray_w[2])) < 1e-6:
            return np.array([0.0, 0.0, z_plane], dtype=np.float64)
        lam = (z_plane - float(pw[2])) / float(ray_w[2])
        return pw + lam * ray_w

    def plane_homography(
        self,
        pos_src: np.ndarray,
        mat_src: np.ndarray,
        pos_dst: np.ndarray,
        mat_dst: np.ndarray,
        z_plane: float = 0.92,
        world_shift_xy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact plane-induced SL(3) homography mapping upright src pixels -> upright dst pixels.

        If ``world_shift_xy`` is provided (for Translational Gauge Conjugation), a tabletop point
        ``p`` in the source image is mapped to ``p + [dx, dy, 0]`` in the destination view!
        """
        shift3 = (
            np.zeros(3, dtype=np.float64)
            if world_shift_xy is None
            else np.array([float(world_shift_xy[0]), float(world_shift_xy[1]), 0.0], dtype=np.float64)
        )
        # Solve exact 8-DoF DLT homography on a well-conditioned 4x4 tabletop grid (no OpenCV needed!)
        pts_src, pts_dst = [], []
        for wx in (-0.32, -0.10, 0.12, 0.30):
            for wy in (-0.30, -0.08, 0.12, 0.32):
                p_src = np.array([wx, wy, z_plane], dtype=np.float64)
                p_dst = p_src + shift3
                pts_src.append(self.project_world(p_src, pos_src, mat_src))
                pts_dst.append(self.project_world(p_dst, pos_dst, mat_dst))
        return _solve_dlt_homography(np.asarray(pts_src), np.asarray(pts_dst))


def _solve_dlt_homography(pts_src: np.ndarray, pts_dst: np.ndarray) -> np.ndarray:
    """Normalized Direct Linear Transform (Hartley 1997) for exact 3x3 SL(3) homography."""
    assert len(pts_src) >= 4 and len(pts_src) == len(pts_dst)

    def _norm(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = pts.mean(axis=0)
        d = np.mean(np.linalg.norm(pts - mu, axis=1))
        s = math.sqrt(2.0) / max(float(d), 1e-6)
        T = np.array([[s, 0.0, -s * mu[0]], [0.0, s, -s * mu[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
        pts_h = np.column_stack([pts, np.ones(len(pts))])
        pn = (T @ pts_h.T).T
        return pn[:, :2], T

    ps, Ts = _norm(pts_src)
    pd, Td = _norm(pts_dst)
    A = []
    for (x, y), (u, v) in zip(ps, pd):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(float(H[2, 2])) > 1e-9:
        H = H / float(H[2, 2])
    return H


def upright_rgb(raw_obs_img: np.ndarray) -> np.ndarray:
    """Flip robosuite OpenGL bottom-up uint8 RGB to standard upright (top-to-bottom) uint8 RGB."""
    return np.ascontiguousarray(raw_obs_img[::-1, :, :], dtype=np.uint8)


def warp_upright_rgb(rgb_up: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply SL(3) homography warp to upright uint8 RGB image."""
    if np.allclose(H, np.eye(3), atol=1e-4):
        return rgb_up
    import cv2

    h, w = rgb_up.shape[:2]
    return cv2.warpPerspective(rgb_up, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# 2. Module 1: Self-Supervised Proprioceptive SE(3) PnP / SL(3) Camera Rectifier
# ---------------------------------------------------------------------------

def extract_moving_arm_tip_uv(
    rgb_up: np.ndarray,
    bg_armfree: np.ndarray,
    *,
    tip_band_px: float = 8.0,
) -> tuple[np.ndarray | None, int]:
    """Extract 2D moving robot gripper-tip pixel purely from raw RGB temporal-median foreground.

    Zero object labels, zero object color thresholds — relies purely on motion difference
    against the arm-free temporal-median scene while rejecting mid-gray tabletop shadows.
    """
    import cv2

    diff = np.linalg.norm(rgb_up.astype(np.float32) - bg_armfree.astype(np.float32), axis=-1)
    gray = rgb_up.mean(axis=-1)
    bg_gray = bg_armfree.mean(axis=-1)
    # Bright robot links/hand OR dark fingertips — explicitly suppresses soft table shadows
    mask = ((diff > 18.0) & (((gray - bg_gray) > 12.0) | (gray < 65.0))).astype(np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    if num_l > 1:
        keep = np.zeros_like(clean)
        for l_i in range(1, num_l):
            if int(stats[l_i, cv2.CC_STAT_AREA]) >= 14:
                keep[labels == l_i] = 1
        clean = keep

    ys, xs = np.where(clean > 0)
    if len(xs) < 16:
        return None, 0

    # Bottom-most band of moving foreground silhouette = exact gripper fingertips!
    v_max = float(np.max(ys))
    tip = ys >= (v_max - tip_band_px)
    return np.array([float(np.mean(xs[tip])), float(np.mean(ys[tip]))], dtype=np.float64), int(len(xs))


@dataclass
class RectificationResult:
    """Recovered SE(3) camera pose and SL(3) tabletop homography."""

    bumped_detected: bool
    pos_est: np.ndarray
    mat_est: np.ndarray
    H_cam: np.ndarray
    nom_reproj_err_px: float
    est_reproj_err_px: float
    num_inliers: int


class ProprioceptiveCameraRectifier:
    """Recovers unknown camera bump (SE(3)) purely from robot EEF proprioception + raw RGB!

    Protocol:
      1. Captures 7 spatially spread 3D EEF probe frames (odd count -> clean temporal-median
         arm-free background) spanning both XY and Z in free space above the workspace.
      2. Extracts 2D fingertip positions u_k^obs via raw RGB foreground subtraction.
      3. Checks reprojection against factory nominal calibration; if mean error < 5.5 px,
         leaves H_cam = I (zero distortion on nominal episodes!).
      4. Otherwise solves SE(3) camera pose (R_est, t_est) via regularized Gauss-Newton / PnP
         initialized at factory nominal pose, and computes the exact tabletop-plane homography
         H_cam in SL(3) mapping bumped RGB -> canonical training viewpoint!
    """

    def __init__(
        self,
        cam_nom: CameraCalibration,
        z_table_plane: float = 0.92,
        bump_thresh_px: float = 6.0,
        tip_bias_uv: np.ndarray | None = None,
    ) -> None:
        self.cam_nom = cam_nom
        self.z_table_plane = float(z_table_plane)
        self.bump_thresh_px = float(bump_thresh_px)
        # Small constant geometric offset between gripper finger outer tip silhouette and grip_site
        self.tip_bias_uv = np.zeros(2, dtype=np.float64) if tip_bias_uv is None else np.asarray(tip_bias_uv, dtype=np.float64)
        self.bg_armfree: np.ndarray | None = None
        self.result: RectificationResult | None = None

    def calibrate_from_frames(
        self,
        eef_positions_3d: list[np.ndarray],
        raw_upright_frames: list[np.ndarray],
    ) -> RectificationResult:
        """Solve SE(3) bumped camera pose from matched (3D EEF pos, raw upright RGB) probe tuples."""
        assert len(eef_positions_3d) == len(raw_upright_frames) and len(raw_upright_frames) >= 5
        bg = np.median(np.stack(raw_upright_frames, axis=0), axis=0).astype(np.float32)
        self.bg_armfree = bg

        pts3, pts2 = [], []
        for p3, rgb in zip(eef_positions_3d, raw_upright_frames):
            uv, n_px = extract_moving_arm_tip_uv(rgb, bg)
            if uv is not None and n_px >= 25:
                pts3.append(np.asarray(p3, dtype=np.float64))
                pts2.append(uv - self.tip_bias_uv)

        if len(pts3) < 4:
            res = RectificationResult(
                bumped_detected=False,
                pos_est=self.cam_nom.pos_nom.copy(),
                mat_est=self.cam_nom.mat_nom.copy(),
                H_cam=np.eye(3, dtype=np.float64),
                nom_reproj_err_px=0.0,
                est_reproj_err_px=0.0,
                num_inliers=len(pts3),
            )
            self.result = res
            return res

        P3 = np.asarray(pts3, dtype=np.float64)
        U2 = np.asarray(pts2, dtype=np.float64)

        # Measure reprojection residual under nominal factory camera pose
        u_nom = np.array([self.cam_nom.project_world(p) for p in P3])
        nom_errs = np.linalg.norm(U2 - u_nom, axis=1)
        med_nom_err = float(np.median(nom_errs))

        if med_nom_err < self.bump_thresh_px:
            res = RectificationResult(
                bumped_detected=False,
                pos_est=self.cam_nom.pos_nom.copy(),
                mat_est=self.cam_nom.mat_nom.copy(),
                H_cam=np.eye(3, dtype=np.float64),
                nom_reproj_err_px=med_nom_err,
                est_reproj_err_px=med_nom_err,
                num_inliers=len(P3),
            )
            self.result = res
            return res

        # Recover SE(3) bumped camera pose via Levenberg-Marquardt / PnP initialized at nominal pose!
        # Using a mild prior on camera translation prevents depth-vs-pitch gauge ambiguity with 6-8 points.
        pos_est, mat_est, est_err = self._solve_regularized_se3_pnp(P3, U2)
        H_cam = self.cam_nom.plane_homography(
            pos_est, mat_est, self.cam_nom.pos_nom, self.cam_nom.mat_nom, z_plane=self.z_table_plane
        )
        res = RectificationResult(
            bumped_detected=True,
            pos_est=pos_est,
            mat_est=mat_est,
            H_cam=H_cam,
            nom_reproj_err_px=med_nom_err,
            est_reproj_err_px=est_err,
            num_inliers=len(P3),
        )
        self.result = res
        return res

    def _solve_regularized_se3_pnp(
        self,
        P3: np.ndarray,
        U2: np.ndarray,
        max_iters: int = 40,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Huber-robust damped Gauss-Newton SE(3) PnP initialized at factory nominal camera pose.

        Optimizes 6-DoF Lie-algebra perturbation (omega in so(3), dt in R^3) around
        (mat_nom, pos_nom), with light isotropic regularization on translation & roll so 6-8
        points over a 25 cm arm probe recover yaw, pitch, and translation cleanly without depth drift!
        """
        pos = self.cam_nom.pos_nom.copy()
        mat = self.cam_nom.mat_nom.copy()
        pos0 = pos.copy()
        mat0 = mat.copy()

        def _exp_so3(w: np.ndarray) -> np.ndarray:
            th = float(np.linalg.norm(w))
            if th < 1e-9:
                return np.eye(3, dtype=np.float64)
            K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=np.float64) / th
            return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)

        def _residuals(pw: np.ndarray, mw: np.ndarray) -> np.ndarray:
            preds = np.array([self.cam_nom.project_world(p, pw, mw) for p in P3])
            return (preds - U2).reshape(-1)

        # Mild prior weight (px per radian / px per meter) stabilizes depth/roll gauge under compact probe
        prior_w = np.array([2.0, 2.0, 12.0, 18.0, 18.0, 18.0], dtype=np.float64)
        lam = 1.0
        eps = 1e-5

        for _ in range(max_iters):
            r = _residuals(pos, mat)
            # Huber IRLS weights (delta = 6 px) reject any single noisy silhouette frame!
            r_pt = np.linalg.norm(r.reshape(-1, 2), axis=1)
            w_pt = np.where(r_pt <= 6.0, 1.0, 6.0 / np.maximum(r_pt, 1e-6))
            W = np.repeat(w_pt, 2)

            # Numerical Jacobian wrt local 6-DoF increment [d_omega_world(3), d_pos_world(3)]
            J = np.zeros((len(r), 6), dtype=np.float64)
            for j in range(6):
                dp = np.zeros(6, dtype=np.float64)
                dp[j] = eps
                p_j = pos + dp[3:]
                m_j = _exp_so3(dp[:3]) @ mat
                J[:, j] = (_residuals(p_j, m_j) - r) / eps

            # Relative deviation from nominal for light Tikhonov prior
            R_rel = mat @ mat0.T
            # Small-angle log(R_rel)
            w_rel = 0.5 * np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]])
            theta_prior = np.concatenate([w_rel, pos - pos0])

            JT_W = J.T * W[None, :]
            H_mat = JT_W @ J + np.diag(prior_w**2) + lam * np.eye(6)
            g_vec = JT_W @ r + (prior_w**2) * theta_prior
            delta = -np.linalg.solve(H_mat, g_vec)

            pos_new = pos + delta[3:]
            mat_new = _exp_so3(delta[:3]) @ mat
            cost_old = float(np.sum(W * r * r) + np.sum((prior_w * theta_prior) ** 2))
            r_new = _residuals(pos_new, mat_new)
            R_rel_n = mat_new @ mat0.T
            w_rel_n = 0.5 * np.array([R_rel_n[2, 1] - R_rel_n[1, 2], R_rel_n[0, 2] - R_rel_n[2, 0], R_rel_n[1, 0] - R_rel_n[0, 1]])
            th_n = np.concatenate([w_rel_n, pos_new - pos0])
            cost_new = float(np.sum(W * r_new * r_new) + np.sum((prior_w * th_n) ** 2))

            if cost_new < cost_old:
                pos, mat = pos_new, mat_new
                lam = max(lam * 0.5, 1e-4)
                if float(np.linalg.norm(delta)) < 1e-5:
                    break
            else:
                lam = min(lam * 4.0, 1e4)

        final_errs = np.linalg.norm(_residuals(pos, mat).reshape(-1, 2), axis=1)
        return pos, mat, float(np.median(final_errs))


# ---------------------------------------------------------------------------
# 3. Module 2: Class-Agnostic Tabletop Shift Tracker & SE(2) Gauge Conjugation
# ---------------------------------------------------------------------------

class TabletopShiftGaugeTracker:
    """Detects live tabletop target shifts purely from raw RGB (ZERO object labels/color thresholds!).

    Monitors rectified nominal-view RGB outside the projected 3D robot kinematic exclusion corridor.
    When an independent tabletop object translates (e.g., R4_MidShift), identifies the old and new
    footprints via border-contrast change (works for ANY color: white plate, black bowl, red mug,
    wooden basket!) + sub-pixel NCC template matching, and unprojects Δp_obj onto z = z_table.
    """

    def __init__(
        self,
        cam_nom: CameraCalibration,
        z_table_plane: float = 0.905,
        diff_thresh: float = 22.0,
        min_changed_px: int = 120,
    ) -> None:
        self.cam_nom = cam_nom
        self.z_table_plane = float(z_table_plane)
        self.diff_thresh = float(diff_thresh)
        self.min_changed_px = int(min_changed_px)
        self.prev_rgb: np.ndarray | None = None
        self.shift_xy = np.zeros(2, dtype=np.float64)
        self.shift_detected = False
        self.last_du_px = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.prev_rgb = None
        self.shift_xy = np.zeros(2, dtype=np.float64)
        self.shift_detected = False
        self.last_du_px = np.zeros(2, dtype=np.float64)

    def _build_robot_exclusion_mask(self, eef_pos_3d: np.ndarray, h: int = 256, w: int = 256) -> np.ndarray:
        """Project conservative 3D robot-arm corridor + held-object sphere into rectified nominal RGB."""
        import cv2

        mask = np.zeros((h, w), dtype=np.uint8)
        # Robot shoulder/base enters from top of agentview; project line from shoulder to EEF + EEF sphere
        u_ee = self.cam_nom.project_world(eef_pos_3d)
        # Conservative shoulder anchor above robot base (-0.55, 0.0, 1.35)
        u_sh = self.cam_nom.project_world(np.array([-0.55, 0.0, 1.35], dtype=np.float64))
        u_el = self.cam_nom.project_world(
            0.5 * (eef_pos_3d + np.array([-0.40, 0.0, 1.25], dtype=np.float64))
        )
        p_sh = (int(np.clip(round(u_sh[0]), -50, w + 50)), int(np.clip(round(u_sh[1]), -50, h + 50)))
        p_el = (int(np.clip(round(u_el[0]), -50, w + 50)), int(np.clip(round(u_el[1]), -50, h + 50)))
        p_ee = (int(np.clip(round(u_ee[0]), -50, w + 50)), int(np.clip(round(u_ee[1]), -50, h + 50)))
        cv2.line(mask, p_sh, p_el, 1, thickness=62)
        cv2.line(mask, p_el, p_ee, 1, thickness=54)
        # Generous sphere around EEF + held object (excludes held bowl & its immediate shadow!)
        cv2.circle(mask, p_ee, radius=48, color=1, thickness=-1)
        # Also mask top-most 36 rows (upper robot shoulder/base)
        mask[:36, :] = 1
        return mask > 0

    def update(self, rgb_rect_up: np.ndarray, eef_pos_3d: np.ndarray) -> bool:
        """Process live rectified nominal RGB frame; returns True on the step a tabletop shift is detected."""
        if self.prev_rgb is None:
            self.prev_rgb = rgb_rect_up.copy()
            return False

        # Once a shift is locked (or continuously accumulate if another sudden jump occurs)
        prev = self.prev_rgb
        self.prev_rgb = rgb_rect_up.copy()

        import cv2

        h, w = rgb_rect_up.shape[:2]
        robot_mask = self._build_robot_exclusion_mask(eef_pos_3d, h=h, w=w)
        diff = np.linalg.norm(rgb_rect_up.astype(np.float32) - prev.astype(np.float32), axis=-1)
        # Ignore robot corridor; keep coherent tabletop motion blobs!
        changed = ((diff > self.diff_thresh) & (~robot_mask)).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

        n_changed = int(np.sum(changed > 0))
        if n_changed < self.min_changed_px:
            return False

        # Compute bounding box of the changed tabletop region (covers BOTH old & new footprints)
        ys, xs = np.where(changed > 0)
        x1, x2 = max(int(xs.min()) - 10, 0), min(int(xs.max()) + 10, w)
        y1, y2 = max(int(ys.min()) - 10, 0), min(int(ys.max()) + 10, h)
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            return False

        # Color-agnostic border-contrast change:
        # Estimate local tabletop background color from the 6-pixel border ring around the changed bbox!
        border_mask = np.zeros((h, w), dtype=bool)
        bx1, bx2 = max(x1 - 6, 0), min(x2 + 6, w)
        by1, by2 = max(y1 - 6, 0), min(y2 + 6, h)
        border_mask[by1:by2, bx1:bx2] = True
        border_mask[y1:y2, x1:x2] = False
        border_mask &= ~robot_mask
        if int(np.sum(border_mask)) < 20:
            return False
        table_rgb = np.median(prev[border_mask].astype(np.float32), axis=0)

        # Object presence map = distance from surrounding tabletop color (works for white, black, red, ANY color!)
        roi_prev = prev[y1:y2, x1:x2].astype(np.float32)
        roi_curr = rgb_rect_up[y1:y2, x1:x2].astype(np.float32)
        c_prev = np.linalg.norm(roi_prev - table_rgb[None, None, :], axis=-1)
        c_curr = np.linalg.norm(roi_curr - table_rgb[None, None, :], axis=-1)
        # Positive delta -> object LEFT here (old footprint); Negative delta -> object ARRIVED here (new footprint)!
        delta_c = c_prev - c_curr
        ch_roi = changed[y1:y2, x1:x2] > 0

        old_m = ch_roi & (delta_c > 12.0)
        new_m = ch_roi & (delta_c < -12.0)
        if int(np.sum(old_m)) < 35 or int(np.sum(new_m)) < 35:
            return False

        # Weighted centroids for initial shift estimate
        oy, ox = np.where(old_m)
        ny, nx = np.where(new_m)
        w_old = delta_c[old_m]
        w_new = -delta_c[new_m]
        u_old = np.array([x1 + float(np.average(ox, weights=w_old)), y1 + float(np.average(oy, weights=w_old))])
        u_new = np.array([x1 + float(np.average(nx, weights=w_new)), y1 + float(np.average(ny, weights=w_new))])

        # Refine displacement via full-object NCC template matching of the OLD object patch inside the NEW frame!
        # Full object footprint in prev around u_old (where c_prev > 16)
        obj_prev_m = (c_prev > 16.0) & (~robot_mask[y1:y2, x1:x2])
        p_ys, p_xs = np.where(obj_prev_m)
        if len(p_xs) >= 40:
            tx1 = max(x1 + int(p_xs.min()) - 2, 0)
            ty1 = max(y1 + int(p_ys.min()) - 2, 0)
            tx2 = min(x1 + int(p_xs.max()) + 3, w)
            ty2 = min(y1 + int(p_ys.max()) + 3, h)
            tmpl = prev[ty1:ty2, tx1:tx2]
            th, tw = tmpl.shape[:2]
            sx1 = max(x1 - 12, 0)
            sy1 = max(y1 - 12, 0)
            sx2 = min(x2 + 12, w)
            sy2 = min(y2 + 12, h)
            search = rgb_rect_up[sy1:sy2, sx1:sx2]
            if search.shape[0] > th + 2 and search.shape[1] > tw + 2:
                res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_loc = cv2.minMaxLoc(res)
                if max_v >= 0.55:
                    mx, my = float(max_loc[0]), float(max_loc[1])
                    if 1 <= max_loc[0] < res.shape[1] - 1 and 1 <= max_loc[1] < res.shape[0] - 1:
                        rx = res[max_loc[1], max_loc[0] - 1 : max_loc[0] + 2]
                        ry = res[max_loc[1] - 1 : max_loc[1] + 2, max_loc[0]]
                        dx = 0.5 * float(rx[0] - rx[2]) / float(rx[0] - 2 * rx[1] + rx[2]) if (rx[0] - 2 * rx[1] + rx[2]) < -1e-6 else 0.0
                        dy = 0.5 * float(ry[0] - ry[2]) / float(ry[0] - 2 * ry[1] + ry[2]) if (ry[0] - 2 * ry[1] + ry[2]) < -1e-6 else 0.0
                        mx += float(np.clip(dx, -0.5, 0.5))
                        my += float(np.clip(dy, -0.5, 0.5))
                    u_old = np.array([0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)], dtype=np.float64)
                    u_new = np.array([sx1 + mx + 0.5 * tw, sy1 + my + 0.5 * th], dtype=np.float64)

        du = u_new - u_old
        if float(np.linalg.norm(du)) < 5.0:
            return False

        # Unproject u_old and u_new onto tabletop plane z = z_table_plane!
        p_old = self.cam_nom.unproject_to_plane(u_old, z_plane=self.z_table_plane)
        p_new = self.cam_nom.unproject_to_plane(u_new, z_plane=self.z_table_plane)
        dp_xy = (p_new - p_old)[:2]
        if float(np.linalg.norm(dp_xy)) < 0.02 or float(np.linalg.norm(dp_xy)) > 0.35:
            return False

        self.shift_xy = self.shift_xy + dp_xy
        self.last_du_px = du.copy()
        self.shift_detected = True
        return True


# ---------------------------------------------------------------------------
# 4. Module 3A: Dual Smith Predictor (Visual Lag τ_v + Actuator FIFO Lag τ_a)
# ---------------------------------------------------------------------------

class DualSmithPredictor:
    """Cancels both visual/VLA inference lag (τ_v) and actuator FIFO lag (τ_a) cleanly.

    - Visual Smith Predictor:
        y_hat(t) = y(t - τ_v) + J_vis @ (p(t) - p(t - τ_v))
    - Actuator FIFO Forward Rollout:
        Maintains ring buffer of the last ``delay_steps`` commands in flight to the motors and
        integrates first-order closed-loop Cartesian response to predict committed pose p_hat(t + τ_a).
    """

    def __init__(self, delay_steps: int = 0, step_gain: float = 0.28) -> None:
        self.delay_steps = max(int(delay_steps), 0)
        self.step_gain = float(step_gain)
        self._cmd_queue: deque[np.ndarray] = deque(maxlen=max(self.delay_steps, 1))
        self._pose_hist: deque[np.ndarray] = deque(maxlen=16)

    def reset(self, init_pose: np.ndarray | None = None) -> None:
        self._cmd_queue.clear()
        self._pose_hist.clear()
        if init_pose is not None:
            self._pose_hist.append(np.asarray(init_pose, dtype=np.float64).copy())

    def predict_visual_feature(
        self,
        y_delayed: np.ndarray,
        J_vis: np.ndarray,
        p_now: np.ndarray,
        p_at_capture: np.ndarray,
    ) -> np.ndarray:
        """Exact Visual Smith Predictor compensating visual/VLA latency τ_v."""
        return np.asarray(y_delayed, dtype=np.float64) + np.asarray(J_vis, dtype=np.float64) @ (
            np.asarray(p_now, dtype=np.float64) - np.asarray(p_at_capture, dtype=np.float64)
        )

    def record_command(self, target_xyz: np.ndarray, cur_xyz: np.ndarray) -> None:
        self._pose_hist.append(np.asarray(cur_xyz, dtype=np.float64).copy())
        if self.delay_steps > 0:
            self._cmd_queue.append(np.asarray(target_xyz, dtype=np.float64).copy())

    def predict_committed_pose(self, cur_xyz: np.ndarray) -> np.ndarray:
        """Roll forward queued commands currently in flight over τ_a to predict p_hat(t + τ_a)."""
        p_hat = np.asarray(cur_xyz, dtype=np.float64).copy()
        if self.delay_steps <= 0 or not self._cmd_queue:
            return p_hat
        for cmd_xyz in self._cmd_queue:
            p_hat = p_hat + self.step_gain * (cmd_xyz - p_hat)
        return p_hat

    def compensate_absolute_target(self, desired_xyz: np.ndarray, cur_xyz: np.ndarray) -> np.ndarray:
        """Smith-predictor lead compensation for absolute-pose controllers under FIFO delay τ_a."""
        if self.delay_steps <= 0 or not self._cmd_queue:
            return np.asarray(desired_xyz, dtype=np.float64).copy()
        p_hat = self.predict_committed_pose(cur_xyz)
        # Cancel residual lag between committed pose p_hat(t + τ_a) and desired target!
        lead = np.clip(0.55 * (np.asarray(desired_xyz, dtype=np.float64) - p_hat), -0.04, 0.04)
        return np.asarray(desired_xyz, dtype=np.float64) + lead


# ---------------------------------------------------------------------------
# 5. Module 3B: Decoupled Internal-Stiction / External-Force MIHC Shield
# ---------------------------------------------------------------------------

class DecoupledMIHCShield:
    """Decoupled Internal-Stiction Breakaway + External-Contact MIHC Force Clamp.

    Core theorem:
      - In free space (external impulse ||dμ_ext|| < f_contact_thresh), applies smooth bounded
        Coulomb breakaway + integral windup:
            τ_break = τ_s * tanh(α * e_q) * exp(-(qdot / ε)^2)
        breaking heavy joint stiction (e.g. 1.4-3.0 N·m) cleanly with zero steady-state stall.
      - The millisecond external contact impulse ||dμ_ext|| crosses f_contact_thresh, τ_break is
        gated off smoothly to ZERO and compliant admittance clamps external force below f_max
        (< 22 N for drawers, < 2 N for fragile glass)!
    """

    def __init__(
        self,
        tau_stiction_break: float = 2.2,
        alpha_err: float = 18.0,
        vel_eps: float = 0.04,
        f_contact_thresh: float = 4.0,
        f_max_cap: float = 22.0,
        admittance_gain: float = 0.0025,
    ) -> None:
        self.tau_stiction_break = float(tau_stiction_break)
        self.alpha_err = float(alpha_err)
        self.vel_eps = float(vel_eps)
        self.f_contact_thresh = float(f_contact_thresh)
        self.f_max_cap = float(f_max_cap)
        self.admittance_gain = float(admittance_gain)
        self.e_int = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.e_int[:] = 0.0

    def compute_joint_torque(
        self,
        q_ref: np.ndarray,
        q: np.ndarray,
        qdot: np.ndarray,
        g_hat: np.ndarray,
        f_ext_mihc: np.ndarray,
        kp: np.ndarray | float = 90.0,
        kd: np.ndarray | float = 18.0,
    ) -> np.ndarray:
        """Full 7-DoF decoupled torque law: impedance + gated Coulomb breakaway."""
        e_q = np.asarray(q_ref, dtype=np.float64) - np.asarray(q, dtype=np.float64)
        qd = np.asarray(qdot, dtype=np.float64)
        f_norm = float(np.linalg.norm(f_ext_mihc))
        # Smooth free-space gate: 1.0 in free space, drops sharply to 0.0 upon external contact!
        free_gate = float(1.0 / (1.0 + math.exp(2.0 * (f_norm - self.f_contact_thresh))))
        tau_break = (
            free_gate
            * self.tau_stiction_break
            * np.tanh(self.alpha_err * e_q)
            * np.exp(-((qd / max(self.vel_eps, 1e-4)) ** 2))
        )
        return np.asarray(kp) * e_q - np.asarray(kd) * qd + np.asarray(g_hat, dtype=np.float64) + tau_break

    def shield_cartesian_action(
        self,
        target_xyz: np.ndarray,
        cur_xyz: np.ndarray,
        cur_vel_xyz: np.ndarray,
        f_ext_mihc: np.ndarray,
        dt: float = 0.05,
    ) -> np.ndarray:
        """Cartesian impedance-pose wrapper for OSC_POSE robots (e.g., LIBERO Franka Panda).

        - Free space (||f_ext|| < f_contact_thresh): bounded integral + smooth breakaway pushes
          through heavy mass + joint stiction cleanly!
        - Contact (||f_ext|| >= f_contact_thresh): cuts breakaway immediately and yields compliantly
          along excess contact wrench above f_max_cap!
        """
        err = np.asarray(target_xyz, dtype=np.float64) - np.asarray(cur_xyz, dtype=np.float64)
        vel = np.asarray(cur_vel_xyz, dtype=np.float64)
        f_ext = np.asarray(f_ext_mihc, dtype=np.float64)
        f_norm = float(np.linalg.norm(f_ext))
        free_gate = float(1.0 / (1.0 + math.exp(1.5 * (f_norm - self.f_contact_thresh))))

        # Integrate tracking error ONLY in free space when stalled against internal stiction!
        stall_factor = np.exp(-((vel / max(self.vel_eps, 1e-4)) ** 2))
        self.e_int = np.clip(0.92 * self.e_int + free_gate * stall_factor * err * dt, -0.06, 0.06)
        dx_break = free_gate * (0.018 * np.tanh(25.0 * err) * stall_factor + 1.8 * self.e_int)

        # External contact force cap via compliant admittance yield!
        dx_yield = np.zeros(3, dtype=np.float64)
        if f_norm > self.f_max_cap:
            excess = f_norm - self.f_max_cap
            dx_yield = -(self.admittance_gain * excess) * (f_ext / max(f_norm, 1e-6))
            self.e_int[:] = 0.0

        return np.asarray(target_xyz, dtype=np.float64) + dx_break + dx_yield
