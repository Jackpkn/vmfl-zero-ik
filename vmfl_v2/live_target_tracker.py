"""Closed-Loop Raw RGB-D Target Tracker for Moving Targets Between VLM Turns.

Fixes mid-execution target disturbance failures (e.g., ``R4_MidShift`` where a human
slides a bowl, plate, or coaster after Turn planning while the robot is carrying an
object):

- Initialized purely from the VLM's Turn-N ``box_yxyx`` + ``GraspPose6D`` + RANSAC plane
  (ZERO simulator ``body_pos`` or ``geom_ids``).
- Extracts an illumination-tolerant chromaticity/lightness appearance prototype and local
  support-plane height signature inside the box.
- Runs periodically (~12.5 Hz in 1 kHz sim time) on fast ``160x120`` sanitized RGB-D
  frames, masks out the robot's own links + currently held payload sphere, rejects partial
  occlusions, and outputs the live updated 3D goal XYZ via dense appearance+height
  mode-seeking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from vmfl_v2.rgbd_affordance import GraspPose6D, TablePlane, _non_arm_point_mask
from vmfl_v2.sensor_boundary import ProprioceptiveState, RobotSensorBoundary, SanitizedRGBDFrame


def _rgb_to_albedo_and_luma(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shadow-tolerant 3-channel L1-normalized RGB albedo ``(H, W, 3)`` + luma ``(H, W)``."""
    f = rgb_u8.astype(np.float64) / 255.0
    luma = f.mean(axis=-1)
    denom = np.maximum(f.sum(axis=-1, keepdims=True), 0.09)
    albedo = f / denom
    return albedo, luma


@dataclass
class TargetVisualSignature:
    """Appearance + height prototype for tracking a target purely from RGB-D."""

    camera_name: str
    last_world_pos: np.ndarray
    target_height_m: float
    radius_m: float
    seed_chrom: np.ndarray
    seed_luma: float
    chrom_tol: float
    luma_tol: float
    height_tol_m: float
    table_plane: TablePlane
    is_flat_surface: bool
    search_radius_m: float = 0.25
    held_payload_exclude_r: float = 0.085
    min_match_pixels: int = 12
    bg_chrom: np.ndarray | None = None
    bg_luma: float | None = None
    trackable: bool = True
    distractor_xys: tuple[tuple[float, float], ...] = ()


class LiveRGBDTargetTracker:
    """Real-time raw-RGB-D target tracker updating 3D goal coordinates during execution."""

    def __init__(
        self,
        boundary: RobotSensorBoundary,
        signature: TargetVisualSignature,
        *,
        img_width: int = 96,
        img_height: int = 72,
        frame_transform_fn: Callable[[SanitizedRGBDFrame], SanitizedRGBDFrame] | None = None,
    ) -> None:
        self.boundary = boundary
        self.sig = signature
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.frame_transform_fn = frame_transform_fn
        self.updates_applied: int = 0
        self.last_match_count: int = 0

    @classmethod
    def from_vlm_box(
        cls,
        boundary: RobotSensorBoundary,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        pose_6d: GraspPose6D,
        table_plane: TablePlane,
        proprio: ProprioceptiveState | None = None,
        *,
        coord_scale: float = 1000.0,
        img_width: int = 96,
        img_height: int = 72,
        frame_transform_fn: Callable[[SanitizedRGBDFrame], SanitizedRGBDFrame] | None = None,
    ) -> "LiveRGBDTargetTracker":
        """Build tracker state purely from the initial camera observation + VLM 2D box."""
        h_img, w_img = rgbd.depth.shape
        ymin, xmin, ymax, xmax = [float(v) for v in box_yxyx]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin

        r0 = int(np.clip(np.floor(ymin / coord_scale * h_img), 0, h_img - 1))
        r1 = int(np.clip(np.ceil(ymax / coord_scale * h_img), r0 + 1, h_img))
        c0 = int(np.clip(np.floor(xmin / coord_scale * w_img), 0, w_img - 1))
        c1 = int(np.clip(np.ceil(xmax / coord_scale * w_img), c0 + 1, w_img))

        spheres = proprio.arm_link_spheres if proprio is not None else None
        non_arm = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
        crop_val = non_arm[r0:r1, c0:c1]
        crop_pts = rgbd.points_world[r0:r1, c0:c1]
        crop_rgb = rgbd.rgb[r0:r1, c0:c1]

        chrom, luma = _rgb_to_albedo_and_luma(crop_rgb)
        is_flat = str(pose_6d.affordance_type) == "flat_surface"
        h_all_crop = table_plane.signed_height(crop_pts.reshape(-1, 3)).reshape(crop_pts.shape[:2])
        target_h = float(table_plane.signed_height(pose_6d.position[None, :])[0])
        # Compute surrounding tabletop background prototype cleanly outside the object box
        full_val = non_arm
        in_box_mask = np.zeros_like(full_val)
        in_box_mask[r0:r1, c0:c1] = True
        h_full = table_plane.signed_height(rgbd.points_world.reshape(-1, 3)).reshape(rgbd.points_world.shape[:2])
        bg_mask = full_val & (~in_box_mask) & (np.abs(h_full) <= max(0.008, 3.0 * table_plane.noise_sigma_m))
        if int(np.sum(bg_mask)) >= 20:
            full_chrom, full_luma = _rgb_to_albedo_and_luma(rgbd.rgb)
            bg_chrom = np.median(full_chrom[bg_mask], axis=0)
            bg_luma = float(np.median(full_luma[bg_mask]))
        else:
            bg_chrom = np.full(3, 1.0 / 3.0, dtype=np.float64)
            bg_luma = 0.8

        h_crop = h_all_crop
        if is_flat:
            # Focus tight central 40% core of flat placement box to avoid edge coaster/object bleed
            ch, cw = crop_val.shape
            mr, mc = max(0, int(0.30 * ch)), max(0, int(0.30 * cw))
            inner = np.zeros_like(crop_val)
            inner[mr : ch - mr or ch, mc : cw - mc or cw] = True
            core_mask = crop_val & inner & (np.abs(h_crop - target_h) <= 0.025)
        else:
            d_pos = np.linalg.norm(crop_pts[:, :, :2] - pose_6d.position[None, None, :2], axis=-1)
            rad_lim = min(0.045, max(0.026, 0.55 * float(np.max(pose_6d.object_extent_xyz[:2]))))
            core_mask = crop_val & (d_pos <= rad_lim) & (h_crop > max(0.006, 2.5 * table_plane.noise_sigma_m))

        if int(np.sum(core_mask)) < 4:
            core_mask = crop_val

        if int(np.sum(core_mask)) >= 3:
            c_pts = chrom[core_mask]
            l_pts = luma[core_mask]
            seed_chrom = np.median(c_pts, axis=0)
            seed_luma = float(np.median(l_pts))
            c_spread = float(np.percentile(np.linalg.norm(c_pts - seed_chrom[None, :], axis=-1), 85))
            l_spread = float(np.percentile(np.abs(l_pts - seed_luma), 85))
        else:
            seed_chrom = np.full(3, 1.0 / 3.0, dtype=np.float64)
            seed_luma = 0.5
            c_spread = 0.05
            l_spread = 0.10

        seed_vs_bg = float(np.linalg.norm(seed_chrom - bg_chrom)) + abs(seed_luma - float(bg_luma))
        is_trackable = (target_h > 0.011) or (seed_vs_bg > 0.18)
        ext = np.asarray(pose_6d.object_extent_xyz, dtype=np.float64)
        obj_rad = float(np.clip(0.5 * max(ext[0], ext[1]), 0.025, 0.11))
        chrom_tol = float(np.clip(max(0.065, 2.1 * c_spread), 0.065, 0.16))
        luma_tol = float(np.clip(max(0.14, 2.2 * l_spread), 0.14, 0.28))
        height_tol = 0.024 if is_flat else max(0.026, 0.65 * float(ext[2]))

        # Record any static twin/distractor objects outside the initial target box matching
        # the same visual+height signature so arm occlusion never causes an identity jump!
        distractors: list[tuple[float, float]] = []
        if is_trackable:
            full_chrom_d, full_luma_d = _rgb_to_albedo_and_luma(rgbd.rgb)
            d_xy_init = np.hypot(
                rgbd.points_world[:, :, 0] - pose_6d.position[0],
                rgbd.points_world[:, :, 1] - pose_6d.position[1],
            )
            out_mask = full_val & (~in_box_mask) & (d_xy_init > max(obj_rad + 0.045, 0.075)) & (d_xy_init <= 0.30)
            if np.any(out_mask):
                o_pts = rgbd.points_world[out_mask]
                o_h = h_full[out_mask]
                o_c = full_chrom_d[out_mask]
                o_l = full_luma_d[out_mask]
                o_match = (
                    (np.linalg.norm(o_c - seed_chrom[None, :], axis=-1) <= 1.25 * chrom_tol)
                    & (np.abs(o_l - seed_luma) <= 1.35 * luma_tol)
                    & (np.abs(o_h - target_h) <= 1.35 * height_tol)
                )
                if target_h > 0.011:
                    o_match &= o_h >= max(0.005, 0.38 * target_h)
                if int(np.sum(o_match)) >= 12:
                    tw_xy = o_pts[o_match, :2]
                    # Greedy 6 cm cluster centers of static twin objects
                    rem = tw_xy
                    while rem.shape[0] >= 10 and len(distractors) < 8:
                        c_pt = rem[0]
                        near = np.hypot(rem[:, 0] - c_pt[0], rem[:, 1] - c_pt[1]) <= 0.065
                        if int(np.sum(near)) >= 10:
                            med = np.median(rem[near], axis=0)
                            distractors.append((float(med[0]), float(med[1])))
                        rem = rem[~near]

        sig = TargetVisualSignature(
            camera_name=str(rgbd.camera_name),
            last_world_pos=pose_6d.position.copy(),
            target_height_m=target_h,
            radius_m=obj_rad,
            seed_chrom=seed_chrom,
            seed_luma=seed_luma,
            chrom_tol=chrom_tol,
            luma_tol=luma_tol,
            height_tol_m=height_tol,
            table_plane=table_plane,
            is_flat_surface=is_flat,
            bg_chrom=bg_chrom,
            bg_luma=bg_luma,
            trackable=is_trackable,
            distractor_xys=tuple(distractors),
        )
        return cls(
            boundary,
            sig,
            img_width=img_width,
            img_height=img_height,
            frame_transform_fn=frame_transform_fn,
        )

    def update(self, proprio: ProprioceptiveState | None = None) -> np.ndarray | None:
        """Capture fresh RGB-D frame and return updated 3D goal XYZ (or ``None`` if occluded)."""
        if not self.sig.trackable:
            return None
        p_st = (
            proprio
            if (proprio is not None and proprio.arm_link_spheres)
            else self.boundary.get_proprioception()
        )
        rgbd = self.boundary.capture_rgbd(
            camera_name=self.sig.camera_name,
            width=self.img_width,
            height=self.img_height,
        )
        if self.frame_transform_fn is not None:
            rgbd = self.frame_transform_fn(rgbd)
        valid = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, p_st.arm_link_spheres, inflate_m=0.022)

        # Also mask out held object around end-effector when carrying something
        if 0.004 < p_st.finger_width_m < 0.0785:
            d2_ee = np.sum((rgbd.points_world - p_st.ee_pos[None, None, :]) ** 2, axis=-1)
            valid &= d2_ee > (self.sig.held_payload_exclude_r ** 2)

        pts = rgbd.points_world
        # Local spatial window around previous target position (excluding static Frame-0 twin distractors)
        d2_xy = (pts[:, :, 0] - self.sig.last_world_pos[0]) ** 2 + (pts[:, :, 1] - self.sig.last_world_pos[1]) ** 2
        roi = valid & (d2_xy <= self.sig.search_radius_m ** 2)
        for dx_tw, dy_tw in self.sig.distractor_xys:
            d2_tw = (pts[:, :, 0] - dx_tw) ** 2 + (pts[:, :, 1] - dy_tw) ** 2
            roi &= d2_tw > (max(0.060, self.sig.radius_m + 0.025) ** 2)
        if int(np.sum(roi)) < self.sig.min_match_pixels:
            return None

        pts_roi = pts[roi]
        rgb_roi = rgbd.rgb[roi]
        h_roi = self.sig.table_plane.signed_height(pts_roi)
        chrom, luma = _rgb_to_albedo_and_luma(rgb_roi)

        d_chrom = np.linalg.norm(chrom - self.sig.seed_chrom[None, :], axis=-1) / self.sig.chrom_tol
        d_luma = np.abs(luma - self.sig.seed_luma) / self.sig.luma_tol
        d_h = np.abs(h_roi - self.sig.target_height_m) / self.sig.height_tol_m

        # Appearance + height match mask (+ raised-target table rejection & background contrast)
        score_err = 0.55 * (d_chrom ** 2) + 0.30 * (d_luma ** 2) + 0.35 * (d_h ** 2)
        match = (d_chrom <= 1.15) & (d_luma <= 1.25) & (d_h <= 1.25)
        if self.sig.target_height_m > 0.011:
            match &= h_roi >= max(0.005, 0.38 * self.sig.target_height_m)
        if self.sig.bg_chrom is not None and self.sig.bg_luma is not None:
            seed_vs_bg = float(np.linalg.norm(self.sig.seed_chrom - self.sig.bg_chrom)) + abs(
                self.sig.seed_luma - float(self.sig.bg_luma)
            )
            if seed_vs_bg > 0.14:
                d_to_seed = np.linalg.norm(chrom - self.sig.seed_chrom[None, :], axis=-1) + 0.8 * np.abs(
                    luma - self.sig.seed_luma
                )
                d_to_bg = np.linalg.norm(chrom - self.sig.bg_chrom[None, :], axis=-1) + 0.8 * np.abs(
                    luma - float(self.sig.bg_luma)
                )
                match &= d_to_seed < 0.90 * d_to_bg
        n_match = int(np.sum(match))
        self.last_match_count = n_match
        if n_match < self.sig.min_match_pixels:
            return None

        m_pts = pts_roi[match]
        m_weights = np.exp(-0.5 * score_err[match])

        # Mode-seek highest appearance+density cluster (robust if a neighbor sits inside 25 cm!)
        # Score each point by sum of neighboring matched weights within target radius
        r_cluster = max(0.045, min(0.095, 1.35 * self.sig.radius_m))
        if m_pts.shape[0] > 280:
            sub_idx = np.linspace(0, m_pts.shape[0] - 1, 280, dtype=int)
            m_sub = m_pts[sub_idx]
            w_sub = m_weights[sub_idx]
        else:
            m_sub = m_pts
            w_sub = m_weights

        d2_pair = np.sum((m_sub[:, None, :2] - m_sub[None, :, :2]) ** 2, axis=-1)
        density = np.sum((d2_pair <= r_cluster ** 2) * w_sub[None, :], axis=1)
        peak_xy = m_sub[int(np.argmax(density)), :2]

        in_mode = np.sum((m_pts[:, :2] - peak_xy[None, :]) ** 2, axis=1) <= (1.25 * r_cluster) ** 2
        if int(np.sum(in_mode)) < max(8, self.sig.min_match_pixels // 2):
            return None

        mode_pts = m_pts[in_mode]
        if int(mode_pts.shape[0]) < max(14, self.sig.min_match_pixels):
            return None
        new_xy = np.median(mode_pts[:, :2], axis=0)
        # Reconstruct Z smoothly on the RANSAC table plane at target elevation
        pl = self.sig.table_plane
        z_plane = -(pl.offset + pl.normal[0] * new_xy[0] + pl.normal[1] * new_xy[1]) / max(
            float(pl.normal[2]), 0.5
        )
        new_pos = np.array([new_xy[0], new_xy[1], z_plane + self.sig.target_height_m], dtype=np.float64)

        shift = float(np.linalg.norm(new_pos[:2] - self.sig.last_world_pos[:2]))
        if shift > 0.24:
            return None

        # Hand/forearm-occlusion hysteresis:
        # 1. If the robot arm or held payload currently shadows >= 15% of the old target disk,
        #    hold lock instead of drifting onto the remaining unoccluded rim/edge!
        old_disk = rgbd.valid_mask & (d2_xy <= (max(0.048, self.sig.radius_m) ** 2))
        n_old_disk = int(np.sum(old_disk))
        if n_old_disk >= 8:
            arm_occl_frac = float(np.sum(old_disk & (~valid))) / float(n_old_disk)
            if arm_occl_frac >= 0.15 and shift < 0.085:
                return None

        # 2. When the gripper sits within 10.5 cm XY directly over the target, ignore small
        #    (< 3.8 cm) centroid drifts caused by partial finger shadow, and block large jumps
        #    (> 8 cm) when the old target location is currently occluded by the arm!
        ee_dist_xy = float(np.linalg.norm(p_st.ee_pos[:2] - self.sig.last_world_pos[:2]))
        min_shift = 0.038 if ee_dist_xy < 0.105 else 0.020
        if shift < min_shift:
            return None
        if shift > 0.080 and ee_dist_xy < 0.125:
            # Verify old location is visibly empty (not merely hidden underneath our approaching hand)
            old_vis = valid & (d2_xy <= (max(0.030, 0.75 * self.sig.radius_m) ** 2))
            if int(np.sum(old_vis)) < 12:
                return None

        self.sig.last_world_pos = new_pos.copy()
        self.updates_applied += 1
        return new_pos
