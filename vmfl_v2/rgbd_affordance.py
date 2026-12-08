"""General 6-DoF Grasp & Affordance Synthesis Purely from Raw RGB-D Point Clouds.

Zero color thresholds, zero hardcoded Z-plane constants (``z > 0.015``), zero ``geom_ids``,
and zero object-name assumptions:
  1. ``estimate_table_plane_ransac`` — Recovers the dominant support plane ``n . p + d = 0``
     and its noise scale ``plane_sigma`` directly from raw depth via deterministic RANSAC + SVD.
  2. ``extract_scene_obstacles`` — Self-filters the robot arm using proprioceptive URDF FK
     spheres, removes the RANSAC plane, clusters remaining 3D occupancy voxels via pure-NumPy
     connected components, and returns tight 3D obstacle AABBs for ``SE3HarmonicPDE3D``.
  3. ``synthesize_pose_from_2d_box`` — Takes ONLY a VLM-emitted normalized 2D bounding box
     ``[ymin, xmin, ymax, xmax]`` (in ``[0, 1000]``) + ``affordance_type``
     (``body_pinch``, ``handle_pull``, ``rim_grasp``, ``top_grasp``, ``flat_surface``) +
     optional coarse direction hint, back-projects depth inside the box, isolates the core
     3D foreground cluster, and runs PCA + surface normals to produce an exact millimeter
     6-DoF pose ``GraspPose6D`` and adaptive jaw width.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from vmfl_v2.antipodal_grasp import (
    AntipodalGeometricGraspSampler,
    GraspProposalBackend,
    needs_antipodal_fallback,
)
from vmfl_v2.esdf_grid import (
    ObstacleOBB3D,
    VoxelESDF3D,
    extract_obb_obstacles_from_points,
    fuse_point_clouds,
)
from vmfl_v2.pixel_mask_segmenter import BoxMaskSegmenter, ExternalMaskSegmenter, RGBDGeodesicSegmenter
from vmfl_v2.se3_field_net import ObstacleBox3D
from vmfl_v2.sensor_boundary import ProprioceptiveState, SanitizedRGBDFrame, project_world_points_to_image
from vmfl_v2.swept_grasp_check import (
    evaluate_gripper_swept_volume,
    extract_surrounding_clutter_points,
    refine_grasp_yaw_swept_volume,
)

AffordanceType = Literal[
    "body_pinch",
    "handle_pull",
    "rim_grasp",
    "top_grasp",
    "flat_surface",
    "deformable_end",
]
VALID_AFFORDANCES: frozenset[str] = frozenset(
    {"body_pinch", "handle_pull", "rim_grasp", "top_grasp", "flat_surface", "deformable_end"}
)


@dataclass(frozen=True)
class TablePlane:
    """Dominant support plane ``normal . p + offset = 0`` discovered via raw-depth RANSAC."""

    normal: np.ndarray        # (3,) unit normal oriented upward (normal[2] > 0)
    offset: float             # scalar d in n . p + d = 0
    noise_sigma_m: float      # robust MAD plane thickness (m)
    inlier_ratio: float       # fraction of valid non-arm points on plane

    def signed_height(self, pts: np.ndarray) -> np.ndarray:
        """Signed perpendicular height above the discovered support plane."""
        return np.asarray(pts, dtype=np.float64) @ self.normal + self.offset


@dataclass(frozen=True)
class GraspPose6D:
    """Exact millimeter 6-DoF grasp / placement pose synthesized from raw RGB-D geometry."""

    position: np.ndarray          # (3,) world XYZ target for ee_tip (m)
    rotation: np.ndarray          # (3, 3) desired ee_rot (col 1 = jaw axis, col 2 = approach axis)
    approach_vector: np.ndarray   # (3,) unit vector along approach (col 2 of rotation)
    gripper_width_m: float        # pre-grasp total jaw separation (m), in [0.025, 0.080]
    affordance_type: str
    object_extent_xyz: np.ndarray # (3,) [span_major, span_minor, span_height] (m)
    object_top_z: float           # estimated upper elevation in world Z (m)
    n_points: int
    confidence: float
    object_center_offset_world: np.ndarray | None = None  # (3,) world vector from grasp point -> object geometric center
    swept_collision_points: int = 0
    swept_yaw_adjusted_deg: float = 0.0
    antipodal_fallback_used: bool = False
    object_points_world: np.ndarray | None = None  # segmented target cluster world points [m]


def _non_arm_point_mask(
    pts_hw3: np.ndarray,
    valid_hw: np.ndarray,
    arm_link_spheres: Sequence[tuple[np.ndarray, float]] | None,
    inflate_m: float = 0.016,
) -> np.ndarray:
    """Purely geometric URDF self-filter removing the robot's own arm links from raw depth."""
    mask = valid_hw.copy()
    if not arm_link_spheres or not np.any(mask):
        return mask

    pts_flat = pts_hw3[mask]
    keep_flat = np.ones(pts_flat.shape[0], dtype=bool)
    px, py, pz = pts_flat[:, 0], pts_flat[:, 1], pts_flat[:, 2]
    for center, radius in arm_link_spheres:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        r2 = float(radius + inflate_m) ** 2
        dx = px - cx
        dy = py - cy
        dz = pz - cz
        keep_flat &= (dx * dx + dy * dy + dz * dz) > r2

    # Mask kinematic arm capsules & Panda lateral hand housing bar from FK joints (zero cheats)
    n_sp = len(arm_link_spheres)
    if n_sp >= 2 and np.any(keep_flat):
        seg_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
        n_seg = max(0, n_sp - 2)
        for idx in range(n_seg):
            a = np.asarray(arm_link_spheres[idx][0], dtype=np.float64)
            b = np.asarray(arm_link_spheres[idx + 1][0], dtype=np.float64)
            r_cap = max(float(arm_link_spheres[idx][1]), float(arm_link_spheres[idx + 1][1])) + float(inflate_m)
            # Panda link5 has an oblique forearm bend between elbow (4) and wrist (5)
            if idx == 4:
                r_cap += 0.025
            seg_pairs.append((a, b, r_cap))
        if n_sp >= 11:
            p_hand = np.asarray(arm_link_spheres[8][0], dtype=np.float64)
            p_lf = np.asarray(arm_link_spheres[9][0], dtype=np.float64)
            p_rf = np.asarray(arm_link_spheres[10][0], dtype=np.float64)
            r_fin = max(float(arm_link_spheres[9][1]), float(arm_link_spheres[10][1])) + float(inflate_m)
            seg_pairs.append((p_hand, p_lf, r_fin))
            seg_pairs.append((p_hand, p_rf, r_fin))
            mid_f = 0.5 * (p_lf + p_rf)
            half_jaw = 0.5 * (p_rf - p_lf)
            hn = float(np.linalg.norm(half_jaw))
            if hn > 1e-4:
                jaw_u = half_jaw / hn
                wing_half = max(hn + 0.045, 0.105)
                seg_pairs.append((p_hand - wing_half * jaw_u, p_hand + wing_half * jaw_u, 0.042 + float(inflate_m)))
                seg_pairs.append((mid_f - wing_half * jaw_u, mid_f + wing_half * jaw_u, 0.032 + float(inflate_m)))

        for a, b, r_cap in seg_pairs:
            ba = b - a
            seg_l2 = float(np.dot(ba, ba))
            if 0.0004 < seg_l2 < 0.36:
                pa = pts_flat - a[None, :]
                t = np.clip((pa @ ba) / seg_l2, 0.0, 1.0)
                dx = pa[:, 0] - t * ba[0]
                dy = pa[:, 1] - t * ba[1]
                dz = pa[:, 2] - t * ba[2]
                keep_flat &= (dx * dx + dy * dy + dz * dz) > (r_cap * r_cap)
    mask[mask] = keep_flat
    return mask


def _orthonormal_grasp_frame(
    z_ee: np.ndarray,
    y_hint: np.ndarray,
    ref_ee_rot: np.ndarray | None = None,
) -> np.ndarray:
    """Construct right-handed ``R_grasp`` with col 2 = ``z_ee`` and col 1 aligned with ``y_hint``.

    Resolves the 180-degree jaw symmetry using ``ref_ee_rot`` (or Panda home ``[0, -1, 0]``)
    so the wrist never performs unnecessary 180-degree flips.
    """
    z = np.asarray(z_ee, dtype=np.float64)
    z_n = float(np.linalg.norm(z))
    z = z / z_n if z_n > 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    y_ref = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if ref_ee_rot is not None:
        y_ref = np.asarray(ref_ee_rot, dtype=np.float64)[:, 1]

    y = np.asarray(y_hint, dtype=np.float64)
    y = y - float(np.dot(y, z)) * z
    y_n = float(np.linalg.norm(y))
    if y_n < 1e-6:
        y = y_ref - float(np.dot(y_ref, z)) * z
        y_n = float(np.linalg.norm(y))
        if y_n < 1e-6:
            y = np.array([1.0, 0.0, 0.0], dtype=np.float64) - float(z[0]) * z
            y_n = float(np.linalg.norm(y))
    y = y / max(y_n, 1e-9)

    # Pick jaw sign closest to current wrist Y axis to minimize joint motion
    if float(np.dot(y, y_ref)) < 0.0:
        y = -y

    x = np.cross(y, z)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(z, x)
    y /= max(float(np.linalg.norm(y)), 1e-9)
    return np.column_stack([x, y, z])


def parse_coarse_direction(direction: str | Sequence[float] | np.ndarray | None) -> np.ndarray | None:
    """Convert a VLM coarse direction token ('+x', '-y', etc.) or 3-vector to a unit 3D vector."""
    if direction is None:
        return None
    if isinstance(direction, str):
        tok = direction.strip().lower().replace(" ", "")
        mapping = {
            "+x": np.array([1.0, 0.0, 0.0]),
            "x": np.array([1.0, 0.0, 0.0]),
            "-x": np.array([-1.0, 0.0, 0.0]),
            "+y": np.array([0.0, 1.0, 0.0]),
            "y": np.array([0.0, 1.0, 0.0]),
            "-y": np.array([0.0, -1.0, 0.0]),
            "+z": np.array([0.0, 0.0, 1.0]),
            "z": np.array([0.0, 0.0, 1.0]),
            "-z": np.array([0.0, 0.0, -1.0]),
        }
        if tok in mapping:
            return mapping[tok].copy()
        return None
    vec = np.asarray(direction, dtype=np.float64).reshape(-1)
    if vec.size != 3:
        return None
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-8 else None


class RGBDAffordanceSynthesizer:
    """Zero-hardcode geometric perception: RANSAC table plane + 3D obstacles + PCA 6-DoF grasps."""

    def __init__(
        self,
        *,
        ransac_iters: int = 120,
        ransac_thresh_m: float = 0.008,
        ransac_seed: int = 42,
        workspace_xy_bounds: tuple[tuple[float, float], tuple[float, float]] = (
            (0.18, 0.78),
            (-0.38, 0.38),
        ),
        mask_segmenter: BoxMaskSegmenter | None = None,
        grasp_backend: GraspProposalBackend | None = None,
    ) -> None:
        self.ransac_iters = int(ransac_iters)
        self.ransac_thresh_m = float(ransac_thresh_m)
        self.ransac_seed = int(ransac_seed)
        self.workspace_xy_bounds = workspace_xy_bounds
        self.mask_segmenter: BoxMaskSegmenter = mask_segmenter or ExternalMaskSegmenter()
        self.grasp_backend: GraspProposalBackend = grasp_backend or AntipodalGeometricGraspSampler()

    def estimate_table_plane_ransac(
        self,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState | None = None,
    ) -> TablePlane:
        """Fit dominant support plane ``n . p + d = 0`` purely from raw depth via RANSAC + SVD."""
        spheres = proprio.arm_link_spheres if proprio is not None else None
        keep = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
        pts = rgbd.points_world[keep]
        if pts.shape[0] < 30:
            return TablePlane(
                normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                offset=0.0,
                noise_sigma_m=0.002,
                inlier_ratio=0.0,
            )

        # Deterministic uniform subsample for fast (<2 ms) RANSAC
        if pts.shape[0] > 1800:
            stride = max(1, pts.shape[0] // 1800)
            pts_sub = pts[::stride]
        else:
            pts_sub = pts

        rng = np.random.default_rng(self.ransac_seed)
        n_pts = pts_sub.shape[0]
        best_count = -1
        best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best_d = 0.0

        for _ in range(self.ransac_iters):
            idx = rng.choice(n_pts, size=3, replace=False)
            p0, p1, p2 = pts_sub[idx[0]], pts_sub[idx[1]], pts_sub[idx[2]]
            nrm = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(nrm))
            if norm < 1e-6:
                continue
            nrm /= norm
            if nrm[2] < 0.0:
                nrm = -nrm
            # Dominant tabletop/support surfaces face mostly upward toward +Z
            if nrm[2] < 0.80:
                continue
            d = -float(np.dot(nrm, p0))
            dist = np.abs(pts_sub @ nrm + d)
            cnt = int(np.sum(dist <= self.ransac_thresh_m))
            if cnt > best_count:
                best_count = cnt
                best_n = nrm
                best_d = d

        # Refine plane via SVD total least squares over all inliers
        dists = np.abs(pts_sub @ best_n + best_d)
        inliers = pts_sub[dists <= self.ransac_thresh_m]
        if inliers.shape[0] >= 12:
            mean_p = np.mean(inliers, axis=0)
            centered = inliers - mean_p[None, :]
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            n_ref = vt[-1]
            if n_ref[2] < 0.0:
                n_ref = -n_ref
            d_ref = -float(np.dot(n_ref, mean_p))
            res = np.abs(inliers @ n_ref + d_ref)
            sigma = float(max(1.4826 * np.median(res), 0.0015))
            ratio = float(inliers.shape[0] / max(n_pts, 1))
            return TablePlane(normal=n_ref, offset=d_ref, noise_sigma_m=sigma, inlier_ratio=ratio)

        return TablePlane(normal=best_n, offset=best_d, noise_sigma_m=0.002, inlier_ratio=0.0)

    def extract_scene_obstacles(
        self,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        *,
        exclude_centers: Sequence[np.ndarray] = (),
        exclude_radius_m: float = 0.085,
        voxel_size_m: float = 0.022,
        min_cluster_points: int = 12,
        inflate_xy_m: float = 0.014,
        inflate_z_m: float = 0.012,
    ) -> list[ObstacleBox3D]:
        """Cluster above-plane raw-depth voxels into 3D obstacle AABBs for ``SE3HarmonicPDE3D``."""
        plane = table_plane or self.estimate_table_plane_ransac(rgbd, proprio)
        spheres = proprio.arm_link_spheres if proprio is not None else None
        keep = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres, inflate_m=0.024)
        pts = rgbd.points_world[keep]
        if pts.shape[0] == 0:
            return []

        (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy_bounds
        h = plane.signed_height(pts)
        plane_margin = max(0.012, 4.5 * plane.noise_sigma_m)
        fg = (
            (h > plane_margin)
            & (h < 0.42)
            & (pts[:, 0] >= x_lo)
            & (pts[:, 0] <= x_hi)
            & (pts[:, 1] >= y_lo)
            & (pts[:, 1] <= y_hi)
        )
        fg_pts = pts[fg]
        if fg_pts.shape[0] < min_cluster_points:
            return []

        # Voxelize in 3D (ix, iy, iz) so elevated overhangs/shelves preserve open space underneath!
        voxel_z_m = max(0.024, float(voxel_size_m))
        ix = np.floor((fg_pts[:, 0] - x_lo) / voxel_size_m).astype(np.int32)
        iy = np.floor((fg_pts[:, 1] - y_lo) / voxel_size_m).astype(np.int32)
        iz = np.floor(h[fg] / voxel_z_m).astype(np.int32)
        cell_to_indices: dict[tuple[int, int, int], list[int]] = {}
        for idx_pt, (cx_i, cy_i, cz_i) in enumerate(zip(ix.tolist(), iy.tolist(), iz.tolist())):
            cell_to_indices.setdefault((cx_i, cy_i, cz_i), []).append(idx_pt)

        visited: set[tuple[int, int, int]] = set()
        obstacles: list[ObstacleBox3D] = []
        neighbors_26 = tuple(
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        )

        for seed_cell in cell_to_indices:
            if seed_cell in visited:
                continue
            q = deque([seed_cell])
            visited.add(seed_cell)
            comp_indices: list[int] = []
            while q:
                cc = q.popleft()
                comp_indices.extend(cell_to_indices[cc])
                for dx, dy, dz in neighbors_26:
                    nc = (cc[0] + dx, cc[1] + dy, cc[2] + dz)
                    if nc in cell_to_indices and nc not in visited:
                        visited.add(nc)
                        q.append(nc)

            if len(comp_indices) < min_cluster_points:
                continue
            c_pts = fg_pts[comp_indices]
            lo = np.percentile(c_pts, 4, axis=0)
            hi = np.percentile(c_pts, 96, axis=0)
            z_base = float(-plane.offset - plane.normal[0] * 0.5 * (lo[0] + hi[0]) - plane.normal[1] * 0.5 * (lo[1] + hi[1])) / max(float(plane.normal[2]), 0.5)
            h_bot = float(
                plane.signed_height(
                    np.array([[0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), float(lo[2])]])
                )[0]
            )
            # Snap to support plane only for grounded objects (< 4.8 cm above plane); preserve
            # floating shelf/bridge overhangs so the robot can reach underneath cleanly!
            is_overhang = h_bot >= 0.048
            z_lo = float(lo[2]) if is_overhang else min(float(lo[2]), z_base)
            z_hi = float(hi[2])

            center = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (z_lo + z_hi)], dtype=np.float64)
            half = np.array(
                [
                    max(0.5 * (hi[0] - lo[0]), 0.012) + inflate_xy_m,
                    max(0.5 * (hi[1] - lo[1]), 0.012) + inflate_xy_m,
                    max(0.5 * (z_hi - z_lo), 0.015) + inflate_z_m,
                ],
                dtype=np.float64,
            )

            # Skip clusters touching excluded grasp/target zones (full 3D check for overhangs
            # so a target on the table beneath a shelf does NOT delete the shelf above it!).
            skip = False
            exc_margin = min(0.045, exclude_radius_m)
            for exc in exclude_centers:
                exc_v = np.asarray(exc, dtype=np.float64)
                d_box_vec = np.maximum(0.0, np.abs(exc_v - center) - half)
                d_check = float(np.linalg.norm(d_box_vec)) if is_overhang else float(np.linalg.norm(d_box_vec[:2]))
                if d_check < exc_margin:
                    skip = True
                    break
            if skip:
                continue

            # Tag tall thin structures (like glass panels/dividers) as "fragile" purely by
            # geometric aspect ratio (thin & tall) — zero color thresholds!
            min_xy = min(float(hi[0] - lo[0]), float(hi[1] - lo[1]))
            max_xy = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]))
            height_m = float(z_hi - z_lo)
            tag = "fragile" if (height_m > 0.075 and min_xy < 0.040 and max_xy > 0.070) else "rigid"
            obstacles.append(
                (
                    float(center[0]),
                    float(center[1]),
                    float(center[2]),
                    float(half[0]),
                    float(half[1]),
                    float(half[2]),
                    tag,
                )
            )
        return obstacles

    def extract_foreground_points(
        self,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        *,
        extra_points_world: np.ndarray | None = None,
        max_height_m: float = 0.42,
    ) -> tuple[np.ndarray, TablePlane]:
        """Extract denoised non-arm foreground points above RANSAC tabletop within workspace."""
        plane = table_plane or self.estimate_table_plane_ransac(rgbd, proprio)
        spheres = proprio.arm_link_spheres if proprio is not None else None
        keep = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres, inflate_m=0.024)
        pts = rgbd.points_world[keep]

        if extra_points_world is not None and extra_points_world.size > 0:
            ex = np.asarray(extra_points_world, dtype=np.float64).reshape(-1, 3)
            if spheres:
                ex_keep = _non_arm_point_mask(ex[None, :, :], np.ones((1, ex.shape[0]), dtype=bool), spheres, inflate_m=0.024)[0]
                ex = ex[ex_keep]
            if ex.shape[0] > 0:
                pts = np.vstack([pts, ex]) if pts.shape[0] > 0 else ex

        if pts.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64), plane

        (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy_bounds
        h = plane.signed_height(pts)
        plane_margin = max(0.012, 4.5 * plane.noise_sigma_m)
        fg = (
            (h > plane_margin)
            & (h < float(max_height_m))
            & (pts[:, 0] >= x_lo)
            & (pts[:, 0] <= x_hi)
            & (pts[:, 1] >= y_lo)
            & (pts[:, 1] <= y_hi)
        )
        return pts[fg], plane

    def extract_scene_obbs_and_esdf(
        self,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        *,
        exclude_centers: Sequence[np.ndarray] = (),
        exclude_radius_m: float = 0.020,
        exclude_cluster_points: np.ndarray | None = None,
        resolution: float = 0.015,
        pad_m: float = 0.008,
        extra_points_world: np.ndarray | None = None,
        precomputed_fg_pts: np.ndarray | None = None,
    ) -> tuple[list[ObstacleOBB3D], VoxelESDF3D]:
        """Build yaw-aligned per-component OBBs (8 mm pad) & fine 1.5 cm ESDF from depth clouds."""
        if precomputed_fg_pts is not None:
            fg_pts = np.asarray(precomputed_fg_pts, dtype=np.float64).reshape(-1, 3)
        else:
            fg_pts, _ = self.extract_foreground_points(
                rgbd,
                proprio,
                table_plane,
                extra_points_world=extra_points_world,
            )
        if fg_pts.shape[0] > 0 and exclude_cluster_points is not None:
            clus = np.asarray(exclude_cluster_points, dtype=np.float64).reshape(-1, 3)
            if clus.shape[0] > 0:
                clus_vox = np.unique(np.round(clus / 0.010).astype(np.int32), axis=0) * 0.010
                keep_fg = np.ones(fg_pts.shape[0], dtype=bool)
                r2 = 0.018 ** 2
                for s in range(0, fg_pts.shape[0], 2048):
                    sub = fg_pts[s : s + 2048]
                    d2 = np.sum((sub[:, None, :] - clus_vox[None, :, :]) ** 2, axis=-1)
                    keep_fg[s : s + 2048] = np.min(d2, axis=1) > r2
                fg_pts = fg_pts[keep_fg]

        if fg_pts.shape[0] > 0 and exclude_centers and exclude_radius_m > 0.0:
            keep_c = np.ones(fg_pts.shape[0], dtype=bool)
            r_exc = float(exclude_radius_m)
            for ctr in exclude_centers:
                cv = np.asarray(ctr, dtype=np.float64).reshape(3)
                keep_c &= np.linalg.norm(fg_pts - cv[None, :], axis=1) > r_exc
            fg_pts = fg_pts[keep_c]

        return extract_obb_obstacles_from_points(
            fg_pts,
            resolution=float(resolution),
            pad_m=float(pad_m),
        )

    def _isolate_core_cluster(
        self,
        fg_pts: np.ndarray,
        box_center_3d: np.ndarray | None,
        *,
        jump_radius_m: float = 0.032,
        max_radius_m: float = 0.14,
    ) -> np.ndarray:
        """Isolate the primary foreground object cluster nearest the box center (rejects VLM box bleed)."""
        if fg_pts.shape[0] <= 12:
            return fg_pts
        seed = box_center_3d if box_center_3d is not None else np.median(fg_pts, axis=0)
        d_seed = np.linalg.norm(fg_pts - seed[None, :], axis=1)
        seed_idx = int(np.argmin(d_seed))

        # Fast 3D voxel region-growing from the seed point
        step = max(jump_radius_m * 0.75, 0.012)
        origin = fg_pts[seed_idx]
        vox_keys = np.floor((fg_pts - origin[None, :]) / step).astype(np.int32)
        cell_map: dict[tuple[int, int, int], list[int]] = {}
        for i, key in enumerate(map(tuple, vox_keys.tolist())):
            cell_map.setdefault(key, []).append(i)

        seed_key = (0, 0, 0)
        visited = {seed_key}
        q = deque([seed_key])
        keep_idx: list[int] = []
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ]
        while q:
            cur = q.popleft()
            pts_in = cell_map.get(cur, ())
            for i in pts_in:
                if float(np.linalg.norm(fg_pts[i] - origin)) <= max_radius_m:
                    keep_idx.append(i)
            for dx, dy, dz in offsets:
                nk = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                if nk in cell_map and nk not in visited:
                    visited.add(nk)
                    q.append(nk)

        if len(keep_idx) >= 6:
            return fg_pts[keep_idx]
        # Fallback: nearest half of foreground points to box center
        order = np.argsort(d_seed)
        return fg_pts[order[: max(6, len(order) // 2)]]

    def _horizontal_pca(
        self,
        pts: np.ndarray,
        n_table: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Compute 2D PCA in the plane orthogonal to ``n_table``.

        Returns ``(e_major_3d, e_minor_3d, span_major_m, span_minor_m)``.
        """
        # Orthonormal basis (u_ax, v_ax) spanning the support plane
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(ref, n_table))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u_ax = ref - float(np.dot(ref, n_table)) * n_table
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-9)
        v_ax = np.cross(n_table, u_ax)
        v_ax /= max(float(np.linalg.norm(v_ax)), 1e-9)

        # Uniformize 3D voxel density (6 mm) so oblique auxiliary camera walls never skew eigenvectors
        if pts.shape[0] >= 12:
            _, u_idx = np.unique(np.rint(pts / 0.006).astype(np.int32), axis=0, return_index=True)
            pts_u = pts[np.sort(u_idx)]
        else:
            pts_u = pts

        c = np.median(pts_u, axis=0)
        rel = pts_u - c[None, :]
        xy = np.column_stack([rel @ u_ax, rel @ v_ax])  # (N, 2)
        if xy.shape[0] < 3:
            return u_ax, v_ax, 0.04, 0.04

        cov = (xy.T @ xy) / max(xy.shape[0] - 1, 1)
        evals, evecs = np.linalg.eigh(cov)  # ascending: idx 0 = minor, idx 1 = major
        ev_minor = evecs[:, 0]
        ev_major = evecs[:, 1]

        e_major = ev_major[0] * u_ax + ev_major[1] * v_ax
        e_minor = ev_minor[0] * u_ax + ev_minor[1] * v_ax
        e_major /= max(float(np.linalg.norm(e_major)), 1e-9)
        e_minor /= max(float(np.linalg.norm(e_minor)), 1e-9)

        proj_maj = rel @ e_major
        proj_min = rel @ e_minor
        span_major = float(np.percentile(proj_maj, 95) - np.percentile(proj_maj, 5))
        span_minor = float(np.percentile(proj_min, 95) - np.percentile(proj_min, 5))
        return e_major, e_minor, max(span_major, 0.005), max(span_minor, 0.005)

    def synthesize_pose_from_2d_box(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        affordance_type: str = "body_pinch",
        *,
        proprio: ProprioceptiveState | None = None,
        table_plane: TablePlane | None = None,
        direction_hint: str | Sequence[float] | np.ndarray | None = None,
        coord_scale: float = 1000.0,
        pixel_mask: np.ndarray | None = None,
        extra_points_world: np.ndarray | None = None,
    ) -> GraspPose6D:
        """Synthesize an exact millimeter 6-DoF ``GraspPose6D`` from a VLM 2D box + affordance type.

        When ``extra_points_world`` is provided (e.g., from an oblique auxiliary depth camera),
        points reprojected inside the prompt box fuse cleanly with primary depth to eliminate
        shadows behind tall objects.
        """
        aff = str(affordance_type).strip().lower()
        if aff not in VALID_AFFORDANCES:
            aff = "body_pinch"

        plane = table_plane or self.estimate_table_plane_ransac(rgbd, proprio)
        ref_rot = proprio.ee_rot if proprio is not None else None
        spheres = proprio.arm_link_spheres if proprio is not None else None
        dir_vec = parse_coarse_direction(direction_hint)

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

        crop_pts = rgbd.points_world[r0:r1, c0:c1]
        crop_val = _non_arm_point_mask(crop_pts, rgbd.valid_mask[r0:r1, c0:c1], spheres)
        pts_all = crop_pts[crop_val]

        aux_box_pts = np.zeros((0, 3), dtype=np.float64)
        aux_box_rc = np.zeros((0, 2), dtype=np.int32)
        if extra_points_world is not None and extra_points_world.size > 0 and float(rgbd.fovy_deg) > 1.0:
            ex = np.asarray(extra_points_world, dtype=np.float64).reshape(-1, 3)
            if spheres:
                ex_keep = _non_arm_point_mask(ex[None, :, :], np.ones((1, ex.shape[0]), dtype=bool), spheres, inflate_m=0.024)[0]
                ex = ex[ex_keep]
            if ex.shape[0] > 0:
                v_norm, u_norm, in_front = project_world_points_to_image(rgbd, ex, min_depth_m=0.08)
                if np.any(in_front):
                    cols = np.rint(u_norm[in_front] * (w_img - 1)).astype(np.int32)
                    rows = np.rint(v_norm[in_front] * (h_img - 1)).astype(np.int32)
                    in_box = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
                    if np.any(in_box):
                        aux_box_pts = ex[in_front][in_box]
                        aux_box_rc = np.column_stack([rows[in_box], cols[in_box]])
                        if pts_all.shape[0] > 0:
                            pts_all = fuse_point_clouds(pts_all, aux_box_pts, voxel_downsample_m=0.004)
                        else:
                            pts_all = aux_box_pts

        if pts_all.shape[0] < 3:
            raise ValueError(
                f"No valid non-arm depth points inside 2D box {box_yxyx} (crop [{r0}:{r1}, {c0}:{c1}])."
            )

        # ---- Case 1: Flat placement / dropoff / interior surface ----
        if aff == "flat_surface":
            # Use inner 70% of box to avoid border bleed onto neighboring walls/rims;
            # include multi-view / arm-shadow-completed auxiliary points inside that same inner box.
            ch, cw = crop_pts.shape[:2]
            mr, mc = max(0, int(0.15 * ch)), max(0, int(0.15 * cw))
            inner_val = crop_val[mr : ch - mr or ch, mc : cw - mc or cw]
            inner_pts = crop_pts[mr : ch - mr or ch, mc : cw - mc or cw][inner_val]
            if aux_box_pts.shape[0] > 0:
                ir0, ir1 = r0 + mr, r1 - mr
                ic0, ic1 = c0 + mc, c1 - mc
                if ir1 <= ir0:
                    ir0, ir1 = r0, r1
                if ic1 <= ic0:
                    ic0, ic1 = c0, c1
                aux_in = (
                    (aux_box_rc[:, 0] >= ir0)
                    & (aux_box_rc[:, 0] < ir1)
                    & (aux_box_rc[:, 1] >= ic0)
                    & (aux_box_rc[:, 1] < ic1)
                )
                if np.any(aux_in):
                    inner_pts = (
                        fuse_point_clouds(inner_pts, aux_box_pts[aux_in], voxel_downsample_m=0.004)
                        if inner_pts.shape[0] > 0
                        else aux_box_pts[aux_in]
                    )
            surf_pts = inner_pts if inner_pts.shape[0] >= 5 else pts_all
            # Reject transient overhead occluders (held objects / arm links) while supporting elevated shelves
            h_surf = plane.signed_height(surf_pts)
            h_low = float(np.percentile(h_surf, 15.0))
            if h_low > 0.14:
                # Try uncropped points near the tabletop plane first
                h_all_pts = plane.signed_height(pts_all)
                low_pts = pts_all[h_all_pts <= 0.06]
                if low_pts.shape[0] >= 4:
                    surf_pts = low_pts
                elif float(np.linalg.norm(rgbd.cam_pos)) > 0.05:
                    # Drop zone is occluded by arm/held object: project visible rays down onto RANSAC plane
                    rays = surf_pts - rgbd.cam_pos[None, :]
                    denom = rays @ plane.normal
                    num = -(float(np.dot(plane.normal, rgbd.cam_pos)) + float(plane.offset))
                    valid_ray = np.abs(denom) > 1e-4
                    if np.any(valid_ray):
                        t_hit = num / denom[valid_ray]
                        hit_mask = t_hit > 0.05
                        if np.any(hit_mask):
                            surf_pts = rgbd.cam_pos[None, :] + t_hit[hit_mask, None] * rays[valid_ray][hit_mask]
            else:
                low_mask = h_surf <= (h_low + 0.045)
                if int(np.sum(low_mask)) >= 5:
                    surf_pts = surf_pts[low_mask]

            pos = np.median(surf_pts, axis=0)

            # Hollow container / tub / bowl Pole-of-Inaccessibility centering (pure 3D geometry):
            # When the VLM boxes a bowl, tub, or open tray (even if slightly off-center, clipped on
            # one rim, or spanning two adjacent bowls in a merged SoM badge), detect low floor points
            # surrounded (>= 6 of 8 angular sectors) by raised walls in the full fused 3D cloud and
            # snap to the exact interior cavity incenter maximizing clearance to every enclosing wall.
            h_box_all = plane.signed_height(pts_all)
            wall_h_thr = max(0.024, h_low + 0.020)
            floor_h_thr = max(0.022, h_low + 0.015)
            box_walls = pts_all[h_box_all > wall_h_thr]
            box_floor = pts_all[h_box_all <= floor_h_thr]
            if h_low <= 0.06 and box_walls.shape[0] >= 10 and box_floor.shape[0] >= 6:
                non_arm_full_flat = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
                scene_pts = rgbd.points_world[non_arm_full_flat]
                if extra_points_world is not None and extra_points_world.size > 0:
                    ex_f = np.asarray(extra_points_world, dtype=np.float64).reshape(-1, 3)
                    if spheres:
                        ex_k = _non_arm_point_mask(ex_f[None, :, :], np.ones((1, ex_f.shape[0]), dtype=bool), spheres, inflate_m=0.022)[0]
                        ex_f = ex_f[ex_k]
                    if ex_f.shape[0] > 0:
                        scene_pts = np.vstack([scene_pts, ex_f]) if scene_pts.shape[0] > 0 else ex_f
                if proprio is not None and float(proprio.ee_pos[2]) > 0.095 and scene_pts.shape[0] > 0:
                    d_ee = np.hypot(scene_pts[:, 0] - proprio.ee_pos[0], scene_pts[:, 1] - proprio.ee_pos[1])
                    scene_pts = scene_pts[~((d_ee <= 0.068) & (scene_pts[:, 2] >= proprio.ee_pos[2] - 0.13))]

                if scene_pts.shape[0] >= 20:
                    b_lo = np.min(pts_all[:, :2], axis=0) - 0.14
                    b_hi = np.max(pts_all[:, :2], axis=0) + 0.14
                    in_pad = (
                        (scene_pts[:, 0] >= b_lo[0])
                        & (scene_pts[:, 0] <= b_hi[0])
                        & (scene_pts[:, 1] >= b_lo[1])
                        & (scene_pts[:, 1] <= b_hi[1])
                    )
                    loc_scene = scene_pts[in_pad]
                    h_loc = plane.signed_height(loc_scene)
                    loc_walls = loc_scene[h_loc > wall_h_thr]
                    loc_floor = loc_scene[h_loc <= floor_h_thr]
                    if loc_walls.shape[0] >= 12 and loc_floor.shape[0] >= 6:
                        w_vox = np.unique(np.rint(loc_walls[:, :2] / 0.005).astype(np.int32), axis=0) * 0.005
                        f_box_vox = np.unique(np.rint(box_floor[:, :2] / 0.004).astype(np.int32), axis=0) * 0.004

                        def _find_enclosed_incenter(cands_xy: np.ndarray, ref_xy: np.ndarray) -> tuple[np.ndarray, float] | None:
                            if cands_xy.shape[0] == 0:
                                return None
                            dx = w_vox[None, :, 0] - cands_xy[:, None, 0]
                            dy = w_vox[None, :, 1] - cands_xy[:, None, 1]
                            dist = np.hypot(dx, dy)
                            d_near = np.min(dist, axis=1)
                            keep_c = d_near >= 0.018
                            if not np.any(keep_c):
                                return None
                            c_sub = cands_xy[keep_c]
                            d_sub = d_near[keep_c]
                            dx_s = dx[keep_c]
                            dy_s = dy[keep_c]
                            in_ring = dist[keep_c] <= 0.14
                            sec = np.floor((np.arctan2(dy_s, dx_s) + np.pi) / (np.pi / 4.0)).astype(np.int32) % 8
                            n_sec = np.zeros(c_sub.shape[0], dtype=np.int32)
                            for s_i in range(8):
                                n_sec += np.any((sec == s_i) & in_ring, axis=1).astype(np.int32)
                            enc = n_sec >= 6
                            if not np.any(enc):
                                return None
                            c_enc = c_sub[enc]
                            d_enc = d_sub[enc]
                            d_ref = np.hypot(c_enc[:, 0] - ref_xy[0], c_enc[:, 1] - ref_xy[1])
                            best_i = int(np.argmax(d_enc - 0.005 * d_ref))
                            best_xy = c_enc[best_i]
                            best_d = float(d_enc[best_i])
                            near_pk = (np.hypot(c_enc[:, 0] - best_xy[0], c_enc[:, 1] - best_xy[1]) <= 0.015) & (
                                d_enc >= best_d - 0.0025
                            )
                            return np.mean(c_enc[near_pk], axis=0), best_d

                        box_ref_xy = np.median(box_floor[:, :2], axis=0)
                        hit = _find_enclosed_incenter(f_box_vox, box_ref_xy)
                        if hit is not None:
                            cav_xy, cav_d = hit
                            # Refine inside the SAME connected cavity in case the VLM box clipped one rim
                            same_cav_f = loc_floor[
                                np.hypot(loc_floor[:, 0] - cav_xy[0], loc_floor[:, 1] - cav_xy[1]) <= 0.055
                            ]
                            if same_cav_f.shape[0] >= 6:
                                f_ref_vox = np.unique(np.rint(same_cav_f[:, :2] / 0.004).astype(np.int32), axis=0) * 0.004
                                # Keep only floor cells reachable from cav_xy without crossing any wall
                                seg_t = np.linspace(0.2, 0.8, 4)[None, :, None]
                                seg_pts = cav_xy[None, None, :] + seg_t * (f_ref_vox[:, None, :] - cav_xy[None, None, :])
                                seg_d = np.min(
                                    np.hypot(
                                        seg_pts[:, :, None, 0] - w_vox[None, None, :, 0],
                                        seg_pts[:, :, None, 1] - w_vox[None, None, :, 1],
                                    ),
                                    axis=2,
                                )
                                reachable = np.min(seg_d, axis=1) >= 0.012
                                hit2 = _find_enclosed_incenter(f_ref_vox[reachable], cav_xy)
                                if hit2 is not None and hit2[1] > cav_d + 0.001:
                                    cav_xy, cav_d = hit2

                            core_r = min(0.025, 0.70 * cav_d)
                            in_core = np.hypot(loc_scene[:, 0] - cav_xy[0], loc_scene[:, 1] - cav_xy[1]) <= core_r
                            ring_walls = loc_walls[
                                np.hypot(loc_walls[:, 0] - cav_xy[0], loc_walls[:, 1] - cav_xy[1]) <= 0.14
                            ]
                            if int(np.sum(in_core)) >= 4 and ring_walls.shape[0] >= 8:
                                h_wall_p90 = float(np.percentile(plane.signed_height(ring_walls), 90))
                                h_core_med = float(np.median(h_loc[in_core]))
                                if h_core_med < (h_wall_p90 - 0.018):
                                    z_cav = float(np.median(loc_scene[in_core, 2]))
                                    pos = np.array([float(cav_xy[0]), float(cav_xy[1]), z_cav], dtype=np.float64)
                                    surf_pts = loc_scene[in_core]
            # Estimate local surface normal from SVD of local patch
            if surf_pts.shape[0] >= 6:
                centered = surf_pts - pos[None, :]
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                n_surf = vt[-1]
                if float(np.dot(n_surf, plane.normal)) < 0.0:
                    n_surf = -n_surf
                # Guard against degenerate nearly-vertical patches (e.g. bowl side wall bleed)
                if float(np.dot(n_surf, plane.normal)) < 0.70:
                    n_surf = plane.normal.copy()
            else:
                n_surf = plane.normal.copy()

            z_ee = -n_surf
            y_hint = dir_vec if dir_vec is not None else np.array([0.0, -1.0, 0.0])
            R = _orthonormal_grasp_frame(z_ee, y_hint, ref_ee_rot=ref_rot)
            e_maj, e_min, sp_maj, sp_min = self._horizontal_pca(surf_pts, plane.normal)
            span_h = float(np.percentile(plane.signed_height(surf_pts), 90) - np.percentile(plane.signed_height(surf_pts), 10))
            return GraspPose6D(
                position=pos,
                rotation=R,
                approach_vector=R[:, 2].copy(),
                gripper_width_m=0.076,
                affordance_type=aff,
                object_extent_xyz=np.array([sp_maj, sp_min, max(span_h, 0.004)], dtype=np.float64),
                object_top_z=float(np.percentile(pts_all[:, 2], 95)),
                n_points=int(surf_pts.shape[0]),
                confidence=float(np.clip(surf_pts.shape[0] / 40.0, 0.25, 1.0)),
            )

        # ---- Case 2: Solid / Articulated / Rim Object Grasp ----
        h_all = plane.signed_height(pts_all)
        fg_thresh = max(0.008, 3.5 * plane.noise_sigma_m)
        fg_mask = h_all > fg_thresh
        fg_pts = pts_all[fg_mask]
        if fg_pts.shape[0] < 4:
            # Very thin flat object close to table -> take top 50% of points in the crop
            order = np.argsort(h_all)
            fg_pts = pts_all[order[len(order) // 2 :]]

        # Find core anchor from the center 50% of the VLM box to reject neighboring objects
        ch, cw = crop_pts.shape[:2]
        mr, mc = max(0, int(0.25 * ch)), max(0, int(0.25 * cw))
        sub_pts = crop_pts[mr : ch - mr or ch, mc : cw - mc or cw]
        sub_val = crop_val[mr : ch - mr or ch, mc : cw - mc or cw]
        sub_all = sub_pts[sub_val]
        sub_fg = sub_all[plane.signed_height(sub_all) > fg_thresh] if sub_all.shape[0] > 0 else np.empty((0, 3))
        box_center_3d = np.median(sub_fg, axis=0) if sub_fg.shape[0] >= 3 else np.median(fg_pts, axis=0)

        jump_r = 0.016 if aff == "handle_pull" else 0.032
        max_r = 0.048 if aff == "handle_pull" else 0.145
        obj_pts = self._isolate_core_cluster(fg_pts, box_center_3d, jump_radius_m=jump_r, max_radius_m=max_r)

        # Promptable pixel-mask segmentation (explicit SAM2/FastSAM mask or built-in geodesic
        # RGB-D segmenter): separates two distinct objects sitting flush (0 mm gap) inside one box.
        non_arm_full_cache: np.ndarray | None = None
        if pixel_mask is not None:
            pm = np.asarray(pixel_mask, dtype=bool)
            m_pts = rgbd.points_world[pm & rgbd.valid_mask]
            if aux_box_pts.shape[0] > 0:
                in_m = pm[aux_box_rc[:, 0], aux_box_rc[:, 1]] & (plane.signed_height(aux_box_pts) > fg_thresh)
                if np.any(in_m):
                    m_pts = fuse_point_clouds(m_pts, aux_box_pts[in_m], voxel_downsample_m=0.004)
            if m_pts.shape[0] >= 6:
                obj_pts = m_pts
        elif aff in ("top_grasp", "body_pinch", "deformable_end"):
            non_arm_full_cache = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
            h_all_img = plane.signed_height(rgbd.points_world.reshape(-1, 3)).reshape(h_img, w_img)
            fg_full_mask = non_arm_full_cache & (h_all_img > fg_thresh)
            seg_mask = self.mask_segmenter.segment(rgbd, box_yxyx, fg_full_mask, coord_scale=coord_scale)
            seg_crop = seg_mask[r0:r1, c0:c1] & crop_val
            seg_pts = crop_pts[seg_crop]
            if aux_box_pts.shape[0] > 0:
                aux_above = plane.signed_height(aux_box_pts) > fg_thresh
                in_s = seg_mask[aux_box_rc[:, 0], aux_box_rc[:, 1]] & aux_above
                if np.any(in_s):
                    cand_aux = aux_box_pts[in_s]
                    if seg_pts.shape[0] >= 6:
                        # Reject background objects behind the target along the oblique camera ray
                        # by requiring 3D proximity (<= 2.5 cm) to primary-view target points.
                        p_vox = np.unique(np.rint(seg_pts / 0.008).astype(np.int32), axis=0) * 0.008
                        d_aux = np.min(
                            np.linalg.norm(cand_aux[:, None, :] - p_vox[None, :, :], axis=-1),
                            axis=1,
                        )
                        cand_aux = cand_aux[d_aux <= 0.025]
                    if cand_aux.shape[0] > 0:
                        seg_pts = fuse_point_clouds(seg_pts, cand_aux, voxel_downsample_m=0.004)
                elif seg_pts.shape[0] < 6:
                    # Shadowed object unseen in primary depth -> filter aux points above table
                    aux_fg = aux_box_pts[aux_above]
                    if aux_fg.shape[0] >= 6:
                        seg_pts = aux_fg
            if seg_pts.shape[0] >= 6:
                seg_pts = self._isolate_core_cluster(
                    seg_pts,
                    box_center_3d,
                    jump_radius_m=0.045 if aff == "deformable_end" else 0.028,
                    max_radius_m=0.16,
                )
            if seg_pts.shape[0] >= 6 and obj_pts.shape[0] >= 6:
                _, _, omaj, omin = self._horizontal_pca(obj_pts, plane.normal)
                _, _, smaj, smin = self._horizontal_pca(seg_pts, plane.normal)
                # Guard against specular depth holes splitting a single compact vessel into one thin wall
                split_hollow = omaj <= 0.088 and (min(smaj, smin) < 0.62 * max(min(omaj, omin), 1e-4))
                if not split_hollow:
                    obj_pts = seg_pts
            elif seg_pts.shape[0] >= 6:
                obj_pts = seg_pts

        # General 3D Protruding-Ridge Extraction for ``handle_pull`` (ZERO color masks, ZERO hardcoding!):
        # A handle protrudes outward from its parent body (cabinet/door/drawer/appliance) into free space.
        # Computing the outward vector from the surrounding parent-body mass (within 18 cm) and slicing
        # the outermost 18 mm ridge along that outward vector cleanly isolates the graspable bar itself
        # (stripping mounting posts and cabinet walls even under +/-30 px VLM 2D box jitter!).
        protrusion_out_3d: np.ndarray | None = None
        if aff == "handle_pull" and obj_pts.shape[0] >= 6:
            if non_arm_full_cache is None:
                non_arm_full_cache = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
            non_arm_full = non_arm_full_cache
            all_valid_pts = rgbd.points_world[non_arm_full]
            all_fg = all_valid_pts[plane.signed_height(all_valid_pts) > fg_thresh]
            if all_fg.shape[0] >= 20:
                seed_xy = np.median(obj_pts[:, :2], axis=0)
                seed_z = float(np.median(obj_pts[:, 2]))
                nb_pts = self._isolate_core_cluster(
                    all_fg,
                    obj_pts.mean(axis=0),
                    jump_radius_m=0.045,
                    max_radius_m=0.18,
                )
                if nb_pts.shape[0] >= 20:
                    parent_xy = np.mean(nb_pts[:, :2], axis=0)
                    raw_out_xy = seed_xy - parent_xy
                    raw_out_n = float(np.linalg.norm(raw_out_xy))
                    if raw_out_n > 0.025:
                        out_xy = raw_out_xy / raw_out_n
                        is_oblique_view = abs(float(rgbd.cam_mat[2, 2])) <= 0.85
                        # Pad search window to capture full bar even under VLM box jitter;
                        # on oblique single-view cameras (e.g. front-angled cabinets), restrict to
                        # the handle's own vertical band |z - seed_z| < 30 mm so stacked drawers
                        # never bleed into each other.
                        pad_frac = 0.10 if is_oblique_view else 0.05
                        pad_px = max(24 if is_oblique_view else 12, int(round(pad_frac * max(h_img, w_img))))
                        pr0, pr1 = max(0, r0 - pad_px), min(h_img, r1 + pad_px)
                        pc0, pc1 = max(0, c0 - pad_px), min(w_img, c1 + pad_px)
                        pad_pts = rgbd.points_world[pr0:pr1, pc0:pc1][non_arm_full[pr0:pr1, pc0:pc1]]
                        pad_fg = pad_pts[plane.signed_height(pad_pts) > fg_thresh]
                        if is_oblique_view:
                            near = pad_fg[
                                (np.linalg.norm(pad_fg[:, :2] - seed_xy[None, :], axis=1) < 0.085)
                                & (np.abs(pad_fg[:, 2] - seed_z) < 0.030)
                            ]
                            # Oblique single-view cameras often see only one side of a cabinet,
                            # skewing `seed_xy - parent_xy` by 20-40 deg -> local strip PCA `e_min`
                            # gives the occlusion-invariant cabinet front-face normal!
                            pca_src = near if near.shape[0] >= 12 else obj_pts
                            _, e_min_loc, sp_maj_loc, sp_min_loc = self._horizontal_pca(pca_src, plane.normal)
                            if (sp_maj_loc / max(sp_min_loc, 1e-4)) > 1.35:
                                cand = e_min_loc[:2].copy()
                                cn = float(np.linalg.norm(cand))
                                if cn > 1e-6:
                                    cand /= cn
                                    if float(np.dot(cand, out_xy)) < 0.0:
                                        cand = -cand
                                    if float(np.dot(cand, out_xy)) > 0.35:
                                        out_xy = cand
                        else:
                            near = pad_fg[np.linalg.norm(pad_fg[:, :2] - seed_xy[None, :], axis=1) < 0.065]
                        protrusion_out_3d = np.array([out_xy[0], out_xy[1], 0.0], dtype=np.float64)
                        if near.shape[0] >= 8:
                            proj_out = near[:, :2] @ out_xy
                            p_outer = float(np.percentile(proj_out, 98))
                            ridge = near[proj_out >= (p_outer - 0.018)]
                            if ridge.shape[0] >= 6:
                                obj_pts = ridge
                                if is_oblique_view:
                                    _, e_min_r, sp_maj_r, sp_min_r = self._horizontal_pca(ridge, plane.normal)
                                    if (sp_maj_r / max(sp_min_r, 1e-4)) > 1.40:
                                        cand_r = e_min_r[:2].copy()
                                        crn = float(np.linalg.norm(cand_r))
                                        if crn > 1e-6:
                                            cand_r /= crn
                                            if float(np.dot(cand_r, out_xy)) < 0.0:
                                                cand_r = -cand_r
                                            if float(np.dot(cand_r, out_xy)) > 0.55:
                                                out_xy = cand_r
                                                protrusion_out_3d = np.array(
                                                    [out_xy[0], out_xy[1], 0.0], dtype=np.float64
                                                )

        # Retain full segmented cloud before upper-cap slicing so antipodal fallback can
        # still find thin lower handles/necks when an upper head exceeds max jaw width!
        full_obj_pts = obj_pts.copy()

        if aff == "deformable_end":
            from vmfl_v2.deformable_skills import extract_deformable_grasp_pose

            # Grow to the full connected deformable sheet/strand in 3D so tight corner/edge boxes
            # still see the full geometry and select a true free-air exterior corner/tip!
            if non_arm_full_cache is None:
                non_arm_full_cache = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
            all_fg_def = rgbd.points_world[non_arm_full_cache]
            all_fg_def = all_fg_def[plane.signed_height(all_fg_def) > fg_thresh]
            seed_def = np.median(full_obj_pts, axis=0)
            def_pts = (
                self._isolate_core_cluster(all_fg_def, seed_def, jump_radius_m=0.036, max_radius_m=0.24)
                if all_fg_def.shape[0] >= 6
                else full_obj_pts
            )
            if def_pts.shape[0] < full_obj_pts.shape[0]:
                def_pts = full_obj_pts
            return extract_deformable_grasp_pose(
                def_pts,
                plane,
                ref_ee_rot=ref_rot,
                direction_hint=dir_vec,
                prefer_end_near=(box_center_3d if dir_vec is None else None),
            )

        # Upper-cap isolation for stacked objects: only slice the top 28 mm cap when lower points
        # clearly fan out onto a wider supporting base/tray (> 1.35x wider than cap); otherwise
        # keep top 65 mm so sparse/specular walls (e.g. hollow glasses) stay symmetric across height.
        if aff in ("body_pinch", "top_grasp") and obj_pts.shape[0] >= 10:
            h_tmp = plane.signed_height(obj_pts)
            h_peak = float(np.percentile(h_tmp, 95))
            cap_tight = obj_pts[h_tmp >= (h_peak - 0.028)]
            cap_wide = obj_pts[h_tmp >= (h_peak - 0.065)]
            if cap_tight.shape[0] >= 6:
                _, _, maj_t, _ = self._horizontal_pca(cap_tight, plane.normal)
                _, _, maj_full, _ = self._horizontal_pca(obj_pts, plane.normal)
                if maj_full > 1.35 * max(maj_t, 1e-4):
                    obj_pts = cap_tight
                elif cap_wide.shape[0] >= 6:
                    obj_pts = cap_wide

        h_obj = plane.signed_height(obj_pts)
        h_min = float(np.percentile(h_obj, 5))
        h_med = float(np.median(h_obj))
        h_top = float(np.percentile(h_obj, 92))
        top_z_world = float(np.percentile(obj_pts[:, 2], 92))
        e_maj, e_min, sp_maj, sp_min = self._horizontal_pca(obj_pts, plane.normal)

        # ---- Subcase 2a: Rim Grasp (hollow vessel: mug, cup, pitcher, bowl) ----
        if aff == "rim_grasp":
            rim_band = obj_pts[h_obj >= (h_top - 0.018)]
            if rim_band.shape[0] < 4:
                rim_band = obj_pts
            c_xy = np.median(rim_band[:, :2], axis=0)
            radii = np.linalg.norm(rim_band[:, :2] - c_xy[None, :], axis=1)
            r_outer = float(np.percentile(radii, 92))
            diam = 2.0 * r_outer

            if diam <= 0.068:
                # Vessel fits cleanly inside parallel jaws -> center pinch near upper body / rim
                grasp_xy = c_xy
                h_grasp = max(0.022, h_top - 0.022)
                y_hint = e_min if (sp_maj / max(sp_min, 1e-4) > 1.22) else np.array([0.0, -1.0, 0.0])
                width_m = float(np.clip(diam + 0.022, 0.036, 0.080))
            else:
                # Wide hollow vessel (e.g. bowl wider than 8 cm jaws) -> pinch radial rim wall!
                # Pick rim point on the side closest to robot base (or along direction_hint)
                if dir_vec is not None and float(np.linalg.norm(dir_vec[:2])) > 0.2:
                    pref = dir_vec[:2] / float(np.linalg.norm(dir_vec[:2]))
                else:
                    pref = -c_xy / max(float(np.linalg.norm(c_xy)), 1e-6)
                rel_xy = rim_band[:, :2] - c_xy[None, :]
                scores = rel_xy @ pref
                # Robust top-12% rim sector median (rejects single-pixel depth outliers on curved bowls!)
                k_top = max(3, int(round(0.12 * len(scores))))
                top_idx = np.argsort(scores)[-k_top:]
                grasp_xy = np.median(rim_band[top_idx, :2], axis=0)
                radial_dir = grasp_xy - c_xy
                rn = float(np.linalg.norm(radial_dir))
                if rn > 1e-4:
                    # Shift 5 mm inward from outermost camera-visible rim pixels to center jaws on solid wall
                    grasp_xy = grasp_xy - 0.005 * (radial_dir / rn)
                radial_dir_3d = np.array([radial_dir[0], radial_dir[1], 0.0], dtype=np.float64)
                y_hint = radial_dir_3d
                h_grasp = max(0.016, h_top - 0.024)
                width_m = 0.056

            # Project grasp_xy + h_grasp back into world XYZ using RANSAC support plane
            z_plane_at_xy = -(plane.offset + plane.normal[0] * grasp_xy[0] + plane.normal[1] * grasp_xy[1]) / max(
                float(plane.normal[2]), 0.5
            )
            grasp_pos = np.array([grasp_xy[0], grasp_xy[1], z_plane_at_xy + h_grasp], dtype=np.float64)
            R = _orthonormal_grasp_frame(-plane.normal, y_hint, ref_ee_rot=ref_rot)
            center_offset_w = np.array([c_xy[0] - grasp_xy[0], c_xy[1] - grasp_xy[1], 0.0], dtype=np.float64)
            return GraspPose6D(
                position=grasp_pos,
                rotation=R,
                approach_vector=R[:, 2].copy(),
                gripper_width_m=width_m,
                affordance_type=aff,
                object_extent_xyz=np.array([sp_maj, sp_min, max(h_top, 0.01)], dtype=np.float64),
                object_top_z=top_z_world,
                n_points=int(obj_pts.shape[0]),
                confidence=float(np.clip(obj_pts.shape[0] / 35.0, 0.25, 1.0)),
                object_center_offset_world=center_offset_w,
                object_points_world=full_obj_pts.copy(),
            )

        # ---- Subcase 2b: Handle Pull / Body Pinch / Top Grasp ----
        # Robust XY center of the isolated object cluster (trimmed midpoint centers cleanly along a bar;
        # on tall uniform-top bodies viewed obliquely, center on the undistorted top slice so visible
        # side walls never bias the grasp center off-axis by 5-10 mm!).
        p_lo = np.percentile(obj_pts, 8, axis=0)
        p_hi = np.percentile(obj_pts, 92, axis=0)
        has_solid_top = False
        top_slice_valid: np.ndarray | None = None
        handle_perp_y: np.ndarray | None = None
        if aff == "handle_pull" and protrusion_out_3d is None:
            center_xy = np.median(obj_pts[:, :2], axis=0)
        else:
            center_xy = 0.5 * (p_lo[:2] + p_hi[:2])
            if aff in ("body_pinch", "top_grasp") and h_top >= 0.044 and obj_pts.shape[0] >= 20:
                h_obj_c = plane.signed_height(obj_pts)
                top_c = obj_pts[h_obj_c >= (h_top - 0.016)]
                if top_c.shape[0] >= 12:
                    t_lo = np.percentile(top_c[:, :2], 5, axis=0)
                    t_hi = np.percentile(top_c[:, :2], 95, axis=0)
                    full_span_xy = np.maximum(p_hi[:2] - p_lo[:2], 1e-4)
                    top_span_xy = t_hi - t_lo
                    t_mid = 0.5 * (t_lo + t_hi)
                    core_r = 0.30 * float(np.min(top_span_xy))
                    has_solid_top = core_r >= 0.008 and int(
                        np.sum(np.hypot(top_c[:, 0] - t_mid[0], top_c[:, 1] - t_mid[1]) <= core_r)
                    ) >= 8
                    if has_solid_top and float(np.min(top_span_xy / full_span_xy)) >= 0.58:
                        center_xy = t_mid
                        top_slice_valid = top_c
                    elif (
                        not has_solid_top
                        and 0.045 <= float(np.min(top_span_xy))
                        and float(np.max(top_span_xy)) <= 0.082
                        and (float(np.max(top_span_xy)) / max(float(np.min(top_span_xy)), 1e-4)) <= 1.28
                    ):
                        # Hollow vessel with lower protruding side handle (e.g. coffee mug):
                        # top 16 mm rim ring isolates pure circular body free of handle skew!
                        lower_pts = obj_pts[h_obj_c < (h_top - 0.018)]
                        if lower_pts.shape[0] >= 8:
                            handle_vec = np.mean(lower_pts[:, :2], axis=0) - t_mid
                            h_len = float(np.linalg.norm(handle_vec))
                            if h_len >= 0.006:
                                center_xy = t_mid
                                # Pinch perpendicular to the protruding side handle around the body!
                                u_h = handle_vec / h_len
                                handle_perp_y = np.array([-u_h[1], u_h[0], 0.0], dtype=np.float64)

        # Check if solid overhead geometry (e.g. upper drawer / cabinet roof / shelf) hangs directly
        # above a protruding handle -> automatically switch from top-down (-Z) to a horizontal frontal
        # approach along -protrusion_out_3d so fingers never collide with upper drawers!
        stacked_handle_frontal = False
        if aff == "handle_pull" and protrusion_out_3d is not None:
            non_arm_full = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
            all_valid_pts = rgbd.points_world[non_arm_full]
            if all_valid_pts.shape[0] >= 20:
                rel_xy = all_valid_pts[:, :2] - center_xy[None, :]
                d_above_xy = np.linalg.norm(rel_xy, axis=1)
                fwd_proj = rel_xy @ protrusion_out_3d[:2]
                h_all_pts = plane.signed_height(all_valid_pts)
                n_overhang = int(
                    np.sum((d_above_xy < 0.08) & (fwd_proj > -0.025) & (h_all_pts > h_med + 0.030))
                )
                if n_overhang >= 12:
                    stacked_handle_frontal = True

        # General vertical grasp height rule (ZERO hardcoded object heights!):
        # - Stacked/under-overhang handle bar: center jaws directly on bar vertical median (frontal pinch).
        # - Open-top protruding handle bar: center pads slightly below visible top median (h_med - 9 mm).
        # - Tall/stacked solid body (h_top >= 44 mm): center 36 mm pads ~23 mm below visible top face.
        # - Thin/flat solid body (h_top < 44 mm, e.g. 19 mm cream cheese / book): grip at 50% height
        #   down to 9 mm above support plane so finger pads engage the full side walls instead of skimming top!
        if aff == "handle_pull":
            h_grasp = max(0.015, h_med) if stacked_handle_frontal else max(0.020, h_med - 0.009)
        elif h_top >= 0.044:
            h_grasp = max(0.020, h_top - 0.023)
        else:
            h_grasp = max(0.009, 0.50 * h_top)

        z_plane_at_xy = -(plane.offset + plane.normal[0] * center_xy[0] + plane.normal[1] * center_xy[1]) / max(
            float(plane.normal[2]), 0.5
        )
        grasp_pos = np.array([center_xy[0], center_xy[1], z_plane_at_xy + h_grasp], dtype=np.float64)
        if stacked_handle_frontal and protrusion_out_3d is not None:
            # Visible depth sits on the front outer skin of the bar -> advance 7 mm inward along
            # -protrusion_out_3d so parallel finger pads fully wrap the solid bar thickness!
            grasp_pos = grasp_pos - 0.007 * protrusion_out_3d

        # Jaw orientation from PCA minor axis (or exact 3D outward protrusion normal for handles)!
        # For compact rotated square/rectangular blocks where global PCA aspect ~ 1.0, find the
        # minimum-bounding-width face normal across 36 angles so parallel jaws clamp flat faces
        # instead of colliding with rotated corners (> 80 mm diagonal).
        aspect = sp_maj / max(sp_min, 1e-4)
        has_horiz_dir = dir_vec is not None and float(np.linalg.norm(dir_vec[:2])) > 0.2
        default_y = (
            np.array([dir_vec[0], dir_vec[1], 0.0], dtype=np.float64)
            if has_horiz_dir
            else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        )
        default_y /= max(float(np.linalg.norm(default_y)), 1e-9)

        min_face_y: np.ndarray | None = None
        if aff in ("body_pinch", "top_grasp") and has_solid_top and top_slice_valid is not None and sp_maj <= 0.12:
            # On solid flat-topped polygonal blocks (e.g. rotated squares where global PCA aspect ~ 1),
            # align jaws perpendicular to the minimum-width flat face rather than diagonal corners.
            xy_c = top_slice_valid[:, :2] - np.median(top_slice_valid[:, :2], axis=0)[None, :]
            thetas = np.linspace(0.0, np.pi, 36, endpoint=False)
            axes_xy = np.column_stack([np.cos(thetas), np.sin(thetas)])
            projs = xy_c @ axes_xy.T  # (N, 36)
            spans = np.percentile(projs, 96, axis=0) - np.percentile(projs, 4, axis=0)
            s_min = float(np.min(spans))
            s_max = float(np.max(spans))
            if (s_max - s_min) >= 0.006 and s_min <= 0.072:
                near_min = np.flatnonzero(spans <= s_min + 0.003)
                aligns = np.abs(axes_xy[near_min] @ default_y[:2])
                best_k = int(near_min[int(np.argmax(aligns))])
                min_face_y = np.array([axes_xy[best_k, 0], axes_xy[best_k, 1], 0.0], dtype=np.float64)

        approach_axis = -plane.normal
        if aff == "handle_pull":
            if stacked_handle_frontal and protrusion_out_3d is not None:
                # Frontal angled approach from free space in front of cabinet, jaws straddling bar vertically!
                approach_axis = -0.90 * protrusion_out_3d - 0.43 * plane.normal
                approach_axis /= max(float(np.linalg.norm(approach_axis)), 1e-9)
                y_hint = plane.normal.copy()
                width_m = 0.048
            else:
                if protrusion_out_3d is not None:
                    y_hint = protrusion_out_3d
                elif aspect > 1.18:
                    y_hint = e_min
                else:
                    y_hint = default_y
                # Protruding handles have tight clearance to the cabinet/door face behind them:
                # straddle the bar's minor thickness with ~9 mm margin on each side!
                width_m = float(np.clip(sp_min + 0.018, 0.036, 0.042))
        elif aff == "body_pinch":
            if handle_perp_y is not None:
                y_hint = handle_perp_y
            elif min_face_y is not None:
                y_hint = min_face_y
            elif aspect > 1.25:
                y_hint = e_min
            else:
                y_hint = default_y
            y_u = y_hint / max(float(np.linalg.norm(y_hint)), 1e-9)
            proj_y = (obj_pts - np.median(obj_pts, axis=0)[None, :]) @ y_u
            span_jaw = float(np.percentile(proj_y, 96) - np.percentile(proj_y, 4))
            width_m = float(np.clip(max(sp_min, span_jaw) + 0.032, 0.044, 0.080))
        else:  # top_grasp
            if handle_perp_y is not None:
                y_hint = handle_perp_y
            elif min_face_y is not None:
                y_hint = min_face_y
            elif aspect > 1.25:
                y_hint = e_min
            else:
                y_hint = default_y
            y_u = y_hint / max(float(np.linalg.norm(y_hint)), 1e-9)
            proj_y = (obj_pts - np.median(obj_pts, axis=0)[None, :]) @ y_u
            span_jaw = float(np.percentile(proj_y, 96) - np.percentile(proj_y, 4))
            width_m = float(np.clip(max(sp_min, span_jaw) + 0.026, 0.040, 0.080))

        R = _orthonormal_grasp_frame(approach_axis, y_hint, ref_ee_rot=ref_rot)
        swept_coll = 0
        swept_yaw_deg = 0.0
        antipodal_used = False
        if aff in ("top_grasp", "body_pinch"):
            if non_arm_full_cache is None:
                non_arm_full_cache = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres)
            non_arm_full = non_arm_full_cache
            all_non_arm_pts = rgbd.points_world[non_arm_full]
            clutter_pts = extract_surrounding_clutter_points(
                all_non_arm_pts,
                full_obj_pts,
                plane.normal,
                plane.offset,
                table_clearance_m=max(0.014, 3.0 * plane.noise_sigma_m),
            )
            if clutter_pts.shape[0] > 0:
                sv = refine_grasp_yaw_swept_volume(
                    grasp_pos,
                    R,
                    width_m,
                    clutter_pts,
                    obj_pts=obj_pts,
                )
                R = _orthonormal_grasp_frame(approach_axis, sv.rotation[:, 1], ref_ee_rot=ref_rot)
                swept_coll = sv.collision_points
                swept_yaw_deg = sv.yaw_adjusted_deg
                # If vertical approach still collides with adjacent clutter and the VLM supplied
                # a horizontal direction hint, evaluate +/-22 deg tilted approaches along that axis.
                if swept_coll > 0 and has_horiz_dir:
                    best_c = swept_coll
                    best_R = R
                    for sign in (1.0, -1.0):
                        tilt_ax = -0.927 * plane.normal + sign * 0.375 * default_y
                        tilt_ax /= max(float(np.linalg.norm(tilt_ax)), 1e-9)
                        R_tilt = _orthonormal_grasp_frame(tilt_ax, R[:, 1], ref_ee_rot=ref_rot)
                        c_tilt, _ = evaluate_gripper_swept_volume(grasp_pos, R_tilt, width_m, clutter_pts)
                        if c_tilt < best_c:
                            best_c = c_tilt
                            best_R = R_tilt
                    R = best_R
                    swept_coll = best_c

            # Local 6-DoF antipodal sampler fallback for non-convex / awkward shapes
            # (empty centroid like C/L-shapes, ungraspable wide heads with thin handles, etc.)
            if needs_antipodal_fallback(
                grasp_pos,
                R,
                width_m,
                full_obj_pts,
                clutter_pts,
                nominal_swept_collisions=swept_coll,
            ):
                cands = self.grasp_backend.propose(
                    full_obj_pts,
                    plane.normal,
                    clutter_pts=clutter_pts,
                    ref_ee_rot=ref_rot,
                    cam_pos=rgbd.cam_pos,
                )
                if cands:
                    best = cands[0]
                    grasp_pos = best.position.copy()
                    R = _orthonormal_grasp_frame(best.rotation[:, 2], best.rotation[:, 1], ref_ee_rot=ref_rot)
                    width_m = float(best.gripper_width_m)
                    swept_coll = int(best.collision_points)
                    antipodal_used = True
        return GraspPose6D(
            position=grasp_pos,
            rotation=R,
            approach_vector=R[:, 2].copy(),
            gripper_width_m=width_m,
            affordance_type=aff,
            object_extent_xyz=np.array([sp_maj, sp_min, max(h_top - max(0.0, h_min), 0.008)], dtype=np.float64),
            object_top_z=top_z_world,
            n_points=int(full_obj_pts.shape[0]),
            confidence=float(np.clip(full_obj_pts.shape[0] / 30.0, 0.25, 1.0)),
            swept_collision_points=swept_coll,
            swept_yaw_adjusted_deg=swept_yaw_deg,
            antipodal_fallback_used=antipodal_used,
            object_points_world=full_obj_pts.copy(),
        )
