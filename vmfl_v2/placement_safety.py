"""3D RGB-D Placement Occupancy, Support-Stability, and Free-Slot Projection.

Prevents the robot from blindly placing a held object onto an already-occupied spot,
clipping a neighboring object's rim, or releasing on an unstable ledge where the held
object would slip or tip over. Operates strictly on sanitized RGB-D point clouds and
proprioceptive state (zero simulator ground truth, zero object-class hardcoding).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from vmfl_v2.esdf_grid import FreePlacementSlot, find_free_placement_slot
from vmfl_v2.rgbd_affordance import TablePlane, _non_arm_point_mask
from vmfl_v2.sensor_boundary import ProprioceptiveState, SanitizedRGBDFrame, project_world_points_to_image


@dataclass(frozen=True)
class PlacementSafetyReport:
    """Result of auditing a candidate 3D placement location against live RGB-D geometry."""

    is_safe: bool
    reason_code: str  # "ok" | "occupied_by_object" | "edge_clip_collision" | "unstable_support_surface"
    reason: str
    occupied_max_height_m: float
    surface_height_span_m: float
    min_clearance_m: float
    suggested_slot_xyz: np.ndarray | None = None
    suggested_box_yxyx: tuple[float, float, float, float] | None = None


def filter_non_held_foreground_points(
    fg_pts: np.ndarray,
    *,
    ee_pos: np.ndarray | None = None,
    held_obj_points: np.ndarray | None = None,
    held_radius_m: float = 0.045,
) -> np.ndarray:
    """Exclude currently held payload points so the held object never pollutes occupancy maps."""
    pts = np.asarray(fg_pts, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts

    keep = np.ones(pts.shape[0], dtype=bool)
    if held_obj_points is not None:
        hpts = np.asarray(held_obj_points, dtype=np.float64).reshape(-1, 3)
        if hpts.shape[0] > 0:
            hvox = np.unique(np.round(hpts / 0.010).astype(np.int32), axis=0) * 0.010
            r2 = 0.020 ** 2
            for start in range(0, pts.shape[0], 2048):
                sub = pts[start : start + 2048]
                d2 = np.sum((sub[:, None, :] - hvox[None, :, :]) ** 2, axis=-1)
                keep[start : start + 2048] &= np.min(d2, axis=1) > r2

    if ee_pos is not None:
        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        # Exclude points hanging directly inside the gripper / held object volume
        rad_xy = max(0.045, float(held_radius_m) + 0.018)
        d_xy = np.hypot(pts[:, 0] - ee[0], pts[:, 1] - ee[1])
        near_ee_z = (pts[:, 2] >= ee[2] - 0.13) & (pts[:, 2] <= ee[2] + 0.05)
        # Only mask around EE when EE is elevated above tabletop (or tightly around fingers)
        if ee[2] > 0.095:
            keep &= ~((d_xy <= rad_xy) & near_ee_z)
        else:
            keep &= ~(np.linalg.norm(pts - ee[None, :], axis=1) <= 0.038)

    return pts[keep]


def project_world_disk_to_box_yxyx(
    rgbd: SanitizedRGBDFrame,
    center_xyz: Sequence[float] | np.ndarray,
    radius_m: float = 0.040,
    *,
    coord_scale: float = 1000.0,
) -> tuple[float, float, float, float] | None:
    """Project a 3D horizontal disk onto Image 1 normalized ``[ymin, xmin, ymax, xmax]``."""
    h_img, w_img = rgbd.depth.shape
    if h_img <= 1 or w_img <= 1 or float(rgbd.fovy_deg) <= 1.0:
        return None

    c = np.asarray(center_xyz, dtype=np.float64).reshape(3)
    r = max(0.018, float(radius_m))
    # Sample center + 8 perimeter points of the horizontal landing footprint disk
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ring = np.column_stack(
        [
            c[0] + r * np.cos(angles),
            c[1] + r * np.sin(angles),
            np.full_like(angles, c[2]),
        ]
    )
    pts_w = np.vstack([c[None, :], ring])

    v_norm, u_norm, in_front = project_world_points_to_image(rgbd, pts_w, min_depth_m=0.05)
    if not np.all(in_front):
        return None

    ymin = float(np.clip(np.min(v_norm) * coord_scale, 0.0, coord_scale))
    ymax = float(np.clip(np.max(v_norm) * coord_scale, 0.0, coord_scale))
    xmin = float(np.clip(np.min(u_norm) * coord_scale, 0.0, coord_scale))
    xmax = float(np.clip(np.max(u_norm) * coord_scale, 0.0, coord_scale))
    if (ymax - ymin) < 8.0 or (xmax - xmin) < 8.0:
        return None
    if ymax <= 2.0 or ymin >= coord_scale - 2.0 or xmax <= 2.0 or xmin >= coord_scale - 2.0:
        return None
    return (round(ymin, 1), round(xmin, 1), round(ymax, 1), round(xmax, 1))


def audit_placement_footprint(
    rgbd: SanitizedRGBDFrame,
    target_pos: np.ndarray,
    table_plane: TablePlane,
    *,
    held_radius_m: float,
    other_fg_pts: np.ndarray,
    proprio: ProprioceptiveState | None = None,
    workspace_xy_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.24, 0.74), (-0.34, 0.34)),
    allow_stacking: bool = False,
    targeted_object_id: int | None = None,
    clearance_margin_m: float = 0.010,
    extra_surface_pts: np.ndarray | None = None,
) -> PlacementSafetyReport:
    """Verify a candidate placement surface is unoccupied, clear of neighbor rims, and flat/stable.

    Checks performed strictly from live RGB-D geometry:
      1. Tabletop occupancy & edge-clip collision: verifies no foreign object (> 2.2 cm tall)
         intrudes inside the held object's horizontal footprint ``r <= held_radius + margin``.
         Hollow containers wider than ``held_radius`` (e.g. wide bowls, open drawer trays) pass
         automatically because their interior cavity floor has no tall walls inside ``r``.
      2. Unintended elevated placement: when placing on an open tabletop (``allow_stacking=False``
         and ``targeted_object_id is None``), rejects spots sitting atop another object unless the
         surface is a wide flat shelf/countertop.
      3. Support-surface flatness & tip-over stability: rejects surfaces with > 2.2 cm vertical
         cliffs or unsupported overhangs inside the held base disk (such as a cup rim or ledge).
    """
    t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    h_target = float(table_plane.signed_height(t_pos[None, :])[0])
    est_table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)

    r_obj = max(0.024, float(held_radius_m))
    r_check = r_obj + float(clearance_margin_m)
    fg = np.asarray(other_fg_pts, dtype=np.float64).reshape(-1, 3)

    # Distance to closest foreign foreground point (> 1.8 cm above tabletop; ignores thin coasters)
    min_clearance = 1.0
    occ_max_h = 0.0
    enclosing_sectors = 0
    if fg.shape[0] > 0:
        fg_h = table_plane.signed_height(fg)
        tall_fg = fg[fg_h > max(0.018, 4.0 * table_plane.noise_sigma_m)]
        if tall_fg.shape[0] > 0:
            d_xy = np.hypot(tall_fg[:, 0] - t_pos[0], tall_fg[:, 1] - t_pos[1])
            min_clearance = float(np.min(d_xy))
            in_disk = d_xy <= r_check
            if np.any(in_disk):
                in_h = table_plane.signed_height(tall_fg[in_disk])
                occ_max_h = float(np.percentile(in_h, 95))
            # Measure angular wall enclosure around t_pos to distinguish a hollow container interior
            # (walls enclosing >= 270 deg around an empty flat floor) from a one-sided neighbor clip.
            in_ring = (d_xy >= 0.72 * r_obj) & (d_xy <= 0.14)
            if np.any(in_ring):
                ring_pts = tall_fg[in_ring]
                ang = np.arctan2(ring_pts[:, 1] - t_pos[1], ring_pts[:, 0] - t_pos[0])
                sec = np.floor((ang + math.pi) / (math.pi / 4.0)).astype(np.int32) % 8
                enclosing_sectors = int(np.unique(sec).size)

    # Sample ALL non-arm surface points inside the landing base disk to measure flatness / cliff risk
    spheres = proprio.arm_link_spheres if proprio is not None else None
    non_arm = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres, inflate_m=0.022)
    surf_pts = rgbd.points_world[non_arm]
    if extra_surface_pts is not None:
        ex_s = np.asarray(extra_surface_pts, dtype=np.float64).reshape(-1, 3)
        if ex_s.shape[0] > 0:
            surf_pts = np.vstack([surf_pts, ex_s]) if surf_pts.shape[0] > 0 else ex_s
    surf_span = 0.0
    surf_p10 = h_target
    surf_p90 = h_target
    if surf_pts.shape[0] > 0:
        # Also ignore points near the elevated held payload around EE
        if proprio is not None and float(proprio.ee_pos[2]) > 0.095:
            d_ee_xy = np.hypot(surf_pts[:, 0] - proprio.ee_pos[0], surf_pts[:, 1] - proprio.ee_pos[1])
            near_ee = (d_ee_xy <= max(0.045, r_obj + 0.018)) & (surf_pts[:, 2] >= proprio.ee_pos[2] - 0.13)
            surf_pts = surf_pts[~near_ee]
        d_disk = np.hypot(surf_pts[:, 0] - t_pos[0], surf_pts[:, 1] - t_pos[1])
        disk_pts = surf_pts[d_disk <= r_obj]
        if disk_pts.shape[0] >= 8:
            disk_h = table_plane.signed_height(disk_pts)
            surf_p10 = float(np.percentile(disk_h, 10))
            surf_p90 = float(np.percentile(disk_h, 90))
            surf_span = surf_p90 - surf_p10

    def _suggest_clear_slot() -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
        (x_lo, x_hi), (y_lo, y_hi) = workspace_xy_bounds
        slot: FreePlacementSlot = find_free_placement_slot(
            fg,
            est_table_z,
            r_obj,
            margin_m=0.025,
            workspace_xy_lo=(max(0.26, x_lo + 0.04), y_lo + 0.04),
            workspace_xy_hi=(min(0.66, x_hi - 0.06), y_hi - 0.04),
            avoid_xy=(float(t_pos[0]), float(t_pos[1])),
            avoid_radius_m=r_check + 0.02,
        )
        if not slot.is_valid:
            return None, None
        sbox = project_world_disk_to_box_yxyx(rgbd, slot.world_xyz, radius_m=max(0.032, r_obj))
        return slot.world_xyz.copy(), sbox

    # Check 1: Tabletop / cavity-floor placement (`h_target <= 0.025 m`)
    if h_target <= 0.025:
        if occ_max_h > max(0.024, h_target + 0.020):
            # Allow centered placement strictly INSIDE an enclosing hollow container (bowl/tub/tray)
            # whose flat interior floor physically fits the held footprint without clipping a wall.
            hollow_fits = (
                enclosing_sectors >= 6
                and min_clearance >= (r_obj + 0.002)
                and surf_span <= 0.018
            )
            snug_hollow_fits = (
                allow_stacking
                and enclosing_sectors >= 5
                and min_clearance >= max(0.024, r_obj - 0.002)
                and surf_span <= 0.020
            )
            if hollow_fits or snug_hollow_fits:
                return PlacementSafetyReport(
                    is_safe=True,
                    reason_code="ok",
                    reason=(
                        "Hollow container interior verified clear for held footprint "
                        f"(inner clearance {min_clearance*100:.1f} cm >= held radius {r_obj*100:.1f} cm)."
                    ),
                    occupied_max_height_m=occ_max_h,
                    surface_height_span_m=surf_span,
                    min_clearance_m=min_clearance,
                )

            s_xyz, s_box = _suggest_clear_slot()
            code = "occupied_by_object" if min_clearance < 0.55 * r_obj else "edge_clip_collision"
            box_hint = f" Suggested verified clear box_yxyx={list(s_box)}." if s_box is not None else ""
            if allow_stacking:
                msg = (
                    f"Placement spot {t_pos.round(3).tolist()} is NOT clear even with allow_stacking=true: "
                    f"existing object/wall (height {occ_max_h*100:.1f} cm) intrudes within {min_clearance*100:.1f} cm "
                    f"(held radius {r_obj*100:.1f} cm, base height span {surf_span*100:.1f} cm). Still holding "
                    f"object safely — center a tight box strictly on a single wider container interior or "
                    f"choose an unobstructed flat surface.{box_hint}"
                )
            else:
                msg = (
                    f"Placement spot {t_pos.round(3).tolist()} is NOT clear: existing object "
                    f"(height {occ_max_h*100:.1f} cm) intrudes within {min_clearance*100:.1f} cm "
                    f"(held footprint requires {r_check*100:.1f} cm clearance). Still holding object safely — "
                    f"choose an empty flat tabletop area or move the blocking object first.{box_hint}"
                )
            return PlacementSafetyReport(
                is_safe=False,
                reason_code=code,
                reason=msg,
                occupied_max_height_m=occ_max_h,
                surface_height_span_m=surf_span,
                min_clearance_m=min_clearance,
                suggested_slot_xyz=s_xyz,
                suggested_box_yxyx=s_box,
            )
        return PlacementSafetyReport(
            is_safe=True,
            reason_code="ok",
            reason="Clear flat placement surface verified.",
            occupied_max_height_m=occ_max_h,
            surface_height_span_m=surf_span,
            min_clearance_m=min_clearance,
        )

    # Check 2: Elevated placement (`h_target > 0.025 m`)
    # Measure whether the elevated region is a wide flat shelf (>= 14 cm flat support) or an occupied object
    is_wide_flat_shelf = False
    if surf_pts.shape[0] >= 20:
        sh = table_plane.signed_height(surf_pts)
        same_lvl = surf_pts[(np.abs(sh - h_target) <= 0.012) & (np.hypot(surf_pts[:, 0] - t_pos[0], surf_pts[:, 1] - t_pos[1]) <= 0.14)]
        if same_lvl.shape[0] >= 25:
            span_x = float(np.ptp(same_lvl[:, 0]))
            span_y = float(np.ptp(same_lvl[:, 1]))
            if min(span_x, span_y) >= 0.12 and surf_span <= 0.014:
                is_wide_flat_shelf = True

    if (not allow_stacking) and (targeted_object_id is None) and (not is_wide_flat_shelf):
        s_xyz, s_box = _suggest_clear_slot()
        box_hint = f" Suggested verified clear box_yxyx={list(s_box)}." if s_box is not None else ""
        return PlacementSafetyReport(
            is_safe=False,
            reason_code="occupied_by_object",
            reason=(
                f"Placement spot {t_pos.round(3).tolist()} sits atop an existing object "
                f"(elevation {h_target*100:.1f} cm above table) rather than empty tabletop. "
                f"Still holding object safely — pick a clear empty surface or pass params.allow_stacking=true "
                f"only if stacking is explicitly requested.{box_hint}"
            ),
            occupied_max_height_m=max(occ_max_h, h_target),
            surface_height_span_m=surf_span,
            min_clearance_m=min_clearance,
            suggested_slot_xyz=s_xyz,
            suggested_box_yxyx=s_box,
        )

    # Check 3: Support stability (even if stacking or placing on a targeted object, reject narrow rims / cliffs!)
    if surf_span > 0.022 or (h_target - surf_p10) > 0.022:
        s_xyz, s_box = _suggest_clear_slot()
        box_hint = f" Suggested verified clear box_yxyx={list(s_box)}." if s_box is not None else ""
        return PlacementSafetyReport(
            is_safe=False,
            reason_code="unstable_support_surface",
            reason=(
                f"Target surface at {t_pos.round(3).tolist()} is unstable for the held object "
                f"(vertical cliff/drop-off {max(surf_span, h_target - surf_p10)*100:.1f} cm across "
                f"{r_obj*100:.1f} cm base radius — object would slip or topple). "
                f"Still holding object safely — choose a level flat surface.{box_hint}"
            ),
            occupied_max_height_m=max(occ_max_h, h_target),
            surface_height_span_m=surf_span,
            min_clearance_m=min_clearance,
            suggested_slot_xyz=s_xyz,
            suggested_box_yxyx=s_box,
        )

    return PlacementSafetyReport(
        is_safe=True,
        reason_code="ok",
        reason="Flat elevated support surface verified.",
        occupied_max_height_m=max(occ_max_h, h_target),
        surface_height_span_m=surf_span,
        min_clearance_m=min_clearance,
    )
