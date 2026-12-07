"""Fine Multi-Resolution 3D Voxel ESDF, Yaw-Aligned OBBs, Multi-View Fusion, & Free-Slot Planner.

Provides hardware-faithful pure-NumPy geometry primitives built strictly from denoised RGB-D
point clouds (zero simulator ground-truth leaks):
  1. ``ObstacleOBB3D`` — Yaw-aligned Oriented Bounding Box per 3D connected component with
     tight 8 mm padding, eliminating diagonal curved-object AABB inflation walls.
  2. ``VoxelESDF3D`` — Exact pure-NumPy 3-pass 1.5 cm Euclidean Signed Distance Field (EDT)
     with smooth trilinear distance + spatial gradient queries and cylindrical upward-escape
     gradient sampling for obstacle-aware lifts and Harmonic PDE / whole-arm repulsion.
  3. ``fuse_point_clouds`` / ``fuse_rgbd_frames`` — Multi-view depth cloud fusion merging
     primary (``overhead_cam``) and auxiliary (``front_cam`` / wrist) point clouds.
  4. ``find_free_placement_slot`` — Deterministic 2D tabletop distance-transform solver
     locating clean placement pockets (``r >= held_payload_radius + margin_m``) closest to
     the workspace perimeter for automated clutter parking (``move_blocker``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


_INF_SQ = np.float32(1e6)


@dataclass(frozen=True)
class ObstacleOBB3D:
    """Yaw-aligned 3D Oriented Bounding Box extracted from segmented foreground points."""

    center: np.ndarray        # (3,) world xyz center [m]
    half_extents: np.ndarray  # (3,) local (hx, hy, hz) half-lengths [m]
    yaw_rad: float            # yaw rotation around world +Z [rad]
    tag: str = "obstacle"
    is_fragile: bool = False
    clearance_margin: float = 0.012
    # Cached broadphase AABB & XY rotation scalars computed automatically if omitted
    min_xyz: np.ndarray | None = None
    max_xyz: np.ndarray | None = None
    cos_yaw: float = 1.0
    sin_yaw: float = 0.0

    def __post_init__(self) -> None:
        c = np.asarray(self.center, dtype=np.float64).reshape(3)
        h = np.maximum(np.asarray(self.half_extents, dtype=np.float64).reshape(3), 1e-4)
        cy = math.cos(float(self.yaw_rad))
        sy = math.sin(float(self.yaw_rad))
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "half_extents", h)
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))
        object.__setattr__(self, "cos_yaw", cy)
        object.__setattr__(self, "sin_yaw", sy)
        # Tight world AABB enclosing the yaw-rotated box (used for fast compatibility fallback)
        ax_x = abs(cy) * h[0] + abs(sy) * h[1]
        ax_y = abs(sy) * h[0] + abs(cy) * h[1]
        extent_world = np.array([ax_x, ax_y, h[2]], dtype=np.float64)
        object.__setattr__(self, "min_xyz", c - extent_world)
        object.__setattr__(self, "max_xyz", c + extent_world)


def _any_box_sdf_and_normal(
    pts: np.ndarray,
    obs: Any,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute signed distance, outward normal, & fragile flag for ``ObstacleBox3D`` or ``ObstacleOBB3D``."""
    p = np.asarray(pts, dtype=np.float64)
    if isinstance(obs, ObstacleOBB3D) or (hasattr(obs, "half_extents") and hasattr(obs, "cos_yaw")):
        d = p - obs.center[None, :]
        cy = float(obs.cos_yaw)
        sy = float(obs.sin_yaw)
        # World -> OBB local frame: R_z(-yaw)
        lx = cy * d[:, 0] + sy * d[:, 1]
        ly = -sy * d[:, 0] + cy * d[:, 1]
        lz = d[:, 2]
        local = np.stack([lx, ly, lz], axis=-1)
        h = obs.half_extents[None, :]
        q = np.abs(local) - h
        outside = np.maximum(q, 0.0)
        out_norm = np.linalg.norm(outside, axis=-1)
        inside_dist = np.minimum(np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2]), 0.0)
        sd = out_norm + inside_dist

        n_loc = np.zeros_like(local)
        mask_out = out_norm > 1e-8
        if np.any(mask_out):
            n_loc[mask_out] = outside[mask_out] / out_norm[mask_out, None] * np.sign(local[mask_out])
        mask_in = ~mask_out
        if np.any(mask_in):
            idx = np.argmax(q[mask_in], axis=-1)
            for k in range(3):
                sel = idx == k
                if np.any(sel):
                    rows = np.where(mask_in)[0][sel]
                    n_loc[rows, k] = np.where(local[rows, k] >= 0.0, 1.0, -1.0)
        # Local -> World normal: R_z(+yaw)
        nx = cy * n_loc[:, 0] - sy * n_loc[:, 1]
        ny = sy * n_loc[:, 0] + cy * n_loc[:, 1]
        nz = n_loc[:, 2]
        nrm = np.stack([nx, ny, nz], axis=-1)
        is_frag = bool(getattr(obs, "is_fragile", False) or getattr(obs, "tag", "") == "fragile")
        return sd, nrm, is_frag

    # Legacy axis-aligned ObstacleBox3D = (cx, cy, cz, hx, hy, hz, tag) or min_xyz/max_xyz obj
    if isinstance(obs, (tuple, list)):
        c = np.array([obs[0], obs[1], obs[2]], dtype=np.float64)
        h = np.maximum(np.array([obs[3], obs[4], obs[5]], dtype=np.float64), 1e-4)
        is_frag = len(obs) >= 7 and (str(obs[6]) == "fragile")
    else:
        c = 0.5 * (obs.min_xyz + obs.max_xyz)
        h = np.maximum(0.5 * (obs.max_xyz - obs.min_xyz), 1e-4)
        is_frag = bool(getattr(obs, "is_fragile", False))

    d = p - c[None, :]
    q = np.abs(d) - h[None, :]
    outside = np.maximum(q, 0.0)
    out_norm = np.linalg.norm(outside, axis=-1)
    inside_dist = np.minimum(np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2]), 0.0)
    sd = out_norm + inside_dist
    nrm = np.zeros_like(d)
    mask_out = out_norm > 1e-8
    if np.any(mask_out):
        nrm[mask_out] = outside[mask_out] / out_norm[mask_out, None] * np.sign(d[mask_out])
    mask_in = ~mask_out
    if np.any(mask_in):
        idx = np.argmax(q[mask_in], axis=-1)
        for k in range(3):
            sel = idx == k
            if np.any(sel):
                rows = np.where(mask_in)[0][sel]
                nrm[rows, k] = np.where(d[rows, k] >= 0.0, 1.0, -1.0)
    return sd, nrm, is_frag


def box_or_obb_sdf_and_normal(
    pts: np.ndarray,
    obstacles: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified vectorized SDF + outward normal over mixed ``ObstacleBox3D`` / ``ObstacleOBB3D`` lists."""
    p = np.asarray(pts, dtype=np.float64)
    n = p.shape[0]
    if not obstacles:
        nrm = np.zeros((n, 3), dtype=np.float64)
        nrm[:, 2] = 1.0
        return np.full(n, 10.0, dtype=np.float64), nrm, np.zeros(n, dtype=bool)

    min_sd = np.full(n, 1e9, dtype=np.float64)
    best_nrm = np.zeros((n, 3), dtype=np.float64)
    best_nrm[:, 2] = 1.0
    best_frag = np.zeros(n, dtype=bool)
    for obs in obstacles:
        sd, nrm, frag = _any_box_sdf_and_normal(p, obs)
        better = sd < min_sd
        if np.any(better):
            min_sd[better] = sd[better]
            best_nrm[better] = nrm[better]
            best_frag[better] = frag
    return min_sd, best_nrm, best_frag


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Separable 1D->3D Squared Euclidean Distance Transform
# ---------------------------------------------------------------------------

def _edt1d_pair(f2d: np.ndarray, res: float, chunk: int = 256) -> np.ndarray:
    """Exact 1D squared EDT along axis 0 of ``(L, M)`` via cache-sized pairwise blocks."""
    L, M = f2d.shape
    idx = np.arange(L, dtype=np.float32)
    d2 = ((idx[:, None] - idx[None, :]) * np.float32(res)) ** 2
    out = np.empty_like(f2d)
    for s in range(0, M, chunk):
        out[:, s : s + chunk] = np.min(f2d[None, :, s : s + chunk] + d2[:, :, None], axis=1)
    return out


def compute_edt_3d(occ: np.ndarray, resolution: float) -> np.ndarray:
    """Exact Euclidean distance (meters) from every voxel to the nearest ``True`` cell in ``occ``."""
    occ_b = np.asarray(occ, dtype=bool)
    if not np.any(occ_b):
        return np.full(occ_b.shape, 10.0, dtype=np.float32)
    nx, ny, nz = occ_b.shape
    f = np.where(occ_b, np.float32(0.0), _INF_SQ)
    a = _edt1d_pair(f.reshape(nx, ny * nz), resolution).reshape(nx, ny, nz)
    b = _edt1d_pair(a.transpose(1, 0, 2).reshape(ny, nx * nz), resolution).reshape(ny, nx, nz)
    c = _edt1d_pair(b.transpose(2, 1, 0).reshape(nz, nx * ny), resolution).reshape(nz, nx, ny).transpose(1, 2, 0)
    return np.sqrt(np.maximum(c, np.float32(0.0)))


def compute_edt_2d(occ: np.ndarray, resolution: float) -> np.ndarray:
    """Exact 2D Euclidean distance (meters) from every cell to the nearest ``True`` cell in ``occ``."""
    occ_b = np.asarray(occ, dtype=bool)
    if not np.any(occ_b):
        return np.full(occ_b.shape, 10.0, dtype=np.float32)
    nx, ny = occ_b.shape
    f = np.where(occ_b, np.float32(0.0), _INF_SQ)
    a = _edt1d_pair(f, resolution)
    b = _edt1d_pair(a.T, resolution).T
    return np.sqrt(np.maximum(b, np.float32(0.0)))


class VoxelESDF3D:
    """Fine (1.5-2.0 cm) 3D occupancy & Euclidean Signed Distance Field from foreground points."""

    def __init__(
        self,
        occ: np.ndarray,
        sdf: np.ndarray,
        origin: np.ndarray,
        resolution: float,
        foreground_points: np.ndarray,
    ) -> None:
        self.occ = np.asarray(occ, dtype=bool)
        self.sdf = np.asarray(sdf, dtype=np.float32)
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.resolution = float(resolution)
        self.foreground_points = np.asarray(foreground_points, dtype=np.float64).reshape(-1, 3)
        self.shape = self.sdf.shape
        self.max_corner = self.origin + (np.array(self.shape, dtype=np.float64) - 1.0) * self.resolution

    @classmethod
    def from_points(
        cls,
        foreground_points: np.ndarray,
        *,
        resolution: float = 0.015,
        bounds_lo: tuple[float, float, float] = (0.14, -0.44, -0.02),
        bounds_hi: tuple[float, float, float] = (0.82, 0.44, 0.56),
        exclude_near_center: np.ndarray | None = None,
        exclude_near_radius_m: float = 0.0,
        exclude_cluster_points: np.ndarray | None = None,
        exclude_cluster_match_m: float = 0.018,
    ) -> "VoxelESDF3D":
        """Build exact 1.5-2.0 cm voxel ESDF directly from foreground (non-arm, non-table) depth points."""
        res = float(np.clip(resolution, 0.010, 0.040))
        lo = np.asarray(bounds_lo, dtype=np.float64)
        hi = np.asarray(bounds_hi, dtype=np.float64)
        nx = int(math.ceil((hi[0] - lo[0]) / res)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / res)) + 1
        nz = int(math.ceil((hi[2] - lo[2]) / res)) + 1

        pts = np.asarray(foreground_points, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] > 0:
            in_bounds = (
                (pts[:, 0] >= lo[0] - 0.5 * res)
                & (pts[:, 0] <= hi[0] + 0.5 * res)
                & (pts[:, 1] >= lo[1] - 0.5 * res)
                & (pts[:, 1] <= hi[1] + 0.5 * res)
                & (pts[:, 2] >= lo[2] - 0.5 * res)
                & (pts[:, 2] <= hi[2] + 0.5 * res)
            )
            pts = pts[in_bounds]

        # Optional tight exclusion for target object during grasp lift / transit
        if pts.shape[0] > 0 and exclude_near_center is not None and exclude_near_radius_m > 0.0:
            ctr = np.asarray(exclude_near_center, dtype=np.float64).reshape(3)
            keep = np.linalg.norm(pts - ctr[None, :], axis=1) > float(exclude_near_radius_m)
            pts = pts[keep]

        if pts.shape[0] > 0 and exclude_cluster_points is not None:
            clus = np.asarray(exclude_cluster_points, dtype=np.float64).reshape(-1, 3)
            if clus.shape[0] > 0:
                # Subsample dense cluster for fast exact spatial voxel exclusion
                clus_vox = np.unique(np.round(clus / max(res * 0.65, 0.006)).astype(np.int32), axis=0) * max(res * 0.65, 0.006)
                keep = np.ones(pts.shape[0], dtype=bool)
                r2 = float(exclude_cluster_match_m) ** 2
                # Chunked distance check keeps memory bounded even on 50k points
                for s in range(0, pts.shape[0], 2048):
                    sub = pts[s : s + 2048]
                    d2 = np.sum((sub[:, None, :] - clus_vox[None, :, :]) ** 2, axis=-1)
                    keep[s : s + 2048] = np.min(d2, axis=1) > r2
                pts = pts[keep]

        occ = np.zeros((nx, ny, nz), dtype=bool)
        if pts.shape[0] > 0:
            ijk = np.rint((pts - lo[None, :]) / res).astype(np.int32)
            ijk[:, 0] = np.clip(ijk[:, 0], 0, nx - 1)
            ijk[:, 1] = np.clip(ijk[:, 1], 0, ny - 1)
            ijk[:, 2] = np.clip(ijk[:, 2], 0, nz - 1)
            occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        if not np.any(occ):
            sdf = np.full((nx, ny, nz), 1.0, dtype=np.float32)
            return cls(occ=occ, sdf=sdf, origin=lo, resolution=res, foreground_points=pts)

        dist_out = compute_edt_3d(occ, res)
        # Interior EDT only matters where occ is True -> restrict strictly to padded occ bbox
        ii, jj, kk = np.where(occ)
        i0, i1 = max(0, int(np.min(ii)) - 1), min(nx, int(np.max(ii)) + 2)
        j0, j1 = max(0, int(np.min(jj)) - 1), min(ny, int(np.max(jj)) + 2)
        k0, k1 = max(0, int(np.min(kk)) - 1), min(nz, int(np.max(kk)) + 2)
        dist_in_sub = compute_edt_3d(~occ[i0:i1, j0:j1, k0:k1], res)
        dist_in = np.zeros_like(dist_out)
        dist_in[i0:i1, j0:j1, k0:k1] = dist_in_sub
        # Half-voxel surface offset so occupied surface voxels hold -0.5*res inside
        sdf = dist_out - np.where(occ, np.maximum(dist_in - np.float32(0.5 * res), np.float32(0.5 * res)), np.float32(0.0))
        return cls(occ=occ, sdf=sdf.astype(np.float32), origin=lo, resolution=res, foreground_points=pts)

    def without_target(
        self,
        *,
        near_center: np.ndarray | None = None,
        near_radius_m: float = 0.02,
        cluster_points: np.ndarray | None = None,
        cluster_match_m: float = 0.018,
    ) -> "VoxelESDF3D":
        """Rebuild ESDF omitting only the grasped target neighborhood/cluster (~2 ms)."""
        bounds_hi = self.origin + (np.array(self.shape, dtype=np.float64) - 1.0) * self.resolution
        return VoxelESDF3D.from_points(
            self.foreground_points,
            resolution=self.resolution,
            bounds_lo=(float(self.origin[0]), float(self.origin[1]), float(self.origin[2])),
            bounds_hi=(float(bounds_hi[0]), float(bounds_hi[1]), float(bounds_hi[2])),
            exclude_near_center=near_center,
            exclude_near_radius_m=near_radius_m,
            exclude_cluster_points=cluster_points,
            exclude_cluster_match_m=cluster_match_m,
        )

    def _trilinear_values(self, pts: np.ndarray) -> np.ndarray:
        """Trilinear sample of ``self.sdf`` with smooth Euclidean distance outside grid bounds."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        p_clip = np.clip(p, self.origin[None, :], self.max_corner[None, :])
        out_vec = p - p_clip
        out_dist = np.linalg.norm(out_vec, axis=-1)

        coords = (p_clip - self.origin[None, :]) / self.resolution
        nx, ny, nz = self.shape
        i0 = np.clip(np.floor(coords[:, 0]).astype(np.int32), 0, nx - 2)
        j0 = np.clip(np.floor(coords[:, 1]).astype(np.int32), 0, ny - 2)
        k0 = np.clip(np.floor(coords[:, 2]).astype(np.int32), 0, nz - 2)
        tx = np.clip(coords[:, 0] - i0, 0.0, 1.0)
        ty = np.clip(coords[:, 1] - j0, 0.0, 1.0)
        tz = np.clip(coords[:, 2] - k0, 0.0, 1.0)

        s = self.sdf
        c00 = s[i0, j0, k0] * (1.0 - tx) + s[i0 + 1, j0, k0] * tx
        c01 = s[i0, j0, k0 + 1] * (1.0 - tx) + s[i0 + 1, j0, k0 + 1] * tx
        c10 = s[i0, j0 + 1, k0] * (1.0 - tx) + s[i0 + 1, j0 + 1, k0] * tx
        c11 = s[i0, j0 + 1, k0 + 1] * (1.0 - tx) + s[i0 + 1, j0 + 1, k0 + 1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        val = (c0 * (1.0 - tz) + c1 * tz).astype(np.float64)
        # Preserve distance growth strictly outside ESDF box
        outside = out_dist > 1e-6
        if np.any(outside):
            val[outside] = np.where(val[outside] >= 0.0, val[outside] + out_dist[outside], out_dist[outside] + val[outside])
        return val

    def query(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return signed distances ``(N,)`` [m] and unit outward gradients ``(N, 3)``."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        p_clip = np.minimum(np.maximum(p, self.origin[None, :]), self.max_corner[None, :])
        out_vec = p - p_clip
        out_dist = np.sqrt(np.sum(out_vec * out_vec, axis=-1))

        inv_res = 1.0 / self.resolution
        coords = (p_clip - self.origin[None, :]) * inv_res
        nx, ny, nz = self.shape
        i0 = np.minimum(np.maximum(np.floor(coords[:, 0]).astype(np.int32), 0), nx - 2)
        j0 = np.minimum(np.maximum(np.floor(coords[:, 1]).astype(np.int32), 0), ny - 2)
        k0 = np.minimum(np.maximum(np.floor(coords[:, 2]).astype(np.int32), 0), nz - 2)
        tx = np.minimum(np.maximum(coords[:, 0] - i0, 0.0), 1.0)
        ty = np.minimum(np.maximum(coords[:, 1] - j0, 0.0), 1.0)
        tz = np.minimum(np.maximum(coords[:, 2] - k0, 0.0), 1.0)
        omx = 1.0 - tx
        omy = 1.0 - ty
        omz = 1.0 - tz

        s = self.sdf
        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1
        s000 = s[i0, j0, k0]
        s100 = s[i1, j0, k0]
        s010 = s[i0, j1, k0]
        s110 = s[i1, j1, k0]
        s001 = s[i0, j0, k1]
        s101 = s[i1, j0, k1]
        s011 = s[i0, j1, k1]
        s111 = s[i1, j1, k1]

        c00 = s000 * omx + s100 * tx
        c10 = s010 * omx + s110 * tx
        c01 = s001 * omx + s101 * tx
        c11 = s011 * omx + s111 * tx
        c0 = c00 * omy + c10 * ty
        c1 = c01 * omy + c11 * ty
        sd = (c0 * omz + c1 * tz).astype(np.float64)

        gx = (((s100 - s000) * omy + (s110 - s010) * ty) * omz + ((s101 - s001) * omy + (s111 - s011) * ty) * tz) * inv_res
        gy = ((c10 - c00) * omz + (c11 - c01) * tz) * inv_res
        gz = (c1 - c0) * inv_res
        grad = np.stack([gx, gy, gz], axis=-1).astype(np.float64)

        outside = out_dist > 1e-6
        if np.any(outside):
            sd[outside] = sd[outside] + out_dist[outside]
            ov = out_vec[outside]
            od = out_dist[outside, None]
            grad[outside] = np.where(np.abs(ov) > 1e-6, ov / od, grad[outside])

        nrm = np.sqrt(np.sum(grad * grad, axis=-1))
        nz_mask = nrm > 1e-6
        grad[nz_mask] /= nrm[nz_mask, None]
        if not np.all(nz_mask):
            grad[~nz_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return sd, grad

    def sample_cylinder_escape_gradient(
        self,
        grasp_pos: np.ndarray,
        *,
        radius_m: float = 0.12,
        height_m: float = 0.12,
        influence_dist_m: float = 0.085,
        max_xy_ratio: float = 0.65,
    ) -> np.ndarray:
        """Sample the 1.5 cm ESDF gradient in a 12 cm cylinder above grasp for horizontal escape [vx, vy].

        Returns normalized horizontal escape direction ``(2,)`` scaled in ``[0, max_xy_ratio]``
        (zero when upper cylinder has ample clearance above ``influence_dist_m``).
        """
        if not np.any(self.occ):
            return np.zeros(2, dtype=np.float64)

        g = np.asarray(grasp_pos, dtype=np.float64).reshape(3)
        r_steps = np.linspace(-radius_m, radius_m, 7, dtype=np.float64)
        z_steps = np.linspace(0.015, height_m, 4, dtype=np.float64)
        gx, gy, gz = np.meshgrid(r_steps, r_steps, z_steps, indexing="ij")
        r2 = gx * gx + gy * gy
        inside = r2 <= (radius_m * radius_m + 1e-9)
        samples = np.stack([g[0] + gx[inside], g[1] + gy[inside], g[2] + gz[inside]], axis=-1)
        if samples.shape[0] == 0:
            return np.zeros(2, dtype=np.float64)

        sd, grad = self.query(samples)
        near = sd < float(influence_dist_m)
        if not np.any(near):
            return np.zeros(2, dtype=np.float64)

        # Weight voxels closer to / inside leaning obstacles much more strongly; favor central cylinder samples
        radial_d = np.sqrt(r2[inside])[near]
        prox_w = np.clip((float(influence_dist_m) - sd[near]) / max(influence_dist_m, 1e-4), 0.0, 1.8) ** 2
        radial_w = np.exp(-0.5 * (radial_d / max(0.5 * radius_m, 0.02)) ** 2)
        w = prox_w * radial_w
        w_sum = float(np.sum(w))
        if w_sum < 1e-8:
            return np.zeros(2, dtype=np.float64)

        escape_xy = np.sum(w[:, None] * grad[near, :2], axis=0) / w_sum
        # Magnitude smoothly scales up as minimum cylinder clearance drops below influence_dist_m
        min_sd = float(np.min(sd[near]))
        urgency = float(np.clip((influence_dist_m - min_sd) / max(influence_dist_m, 1e-4), 0.0, 1.0))
        norm_xy = float(np.linalg.norm(escape_xy))
        if norm_xy < 1e-6 or urgency < 1e-3:
            return np.zeros(2, dtype=np.float64)
        return (escape_xy / norm_xy) * (max_xy_ratio * urgency)

    def max_obstacle_z_in_disk(self, center_xy: np.ndarray, radius_m: float = 0.12) -> float:
        """Maximum occupied voxel height [m] within XY disk of radius ``radius_m``."""
        if not np.any(self.occ):
            return 0.0
        c = np.asarray(center_xy, dtype=np.float64).reshape(2)
        ii, jj, kk = np.where(self.occ)
        xs = self.origin[0] + ii * self.resolution
        ys = self.origin[1] + jj * self.resolution
        in_disk = ((xs - c[0]) ** 2 + (ys - c[1]) ** 2) <= float(radius_m) ** 2
        if not np.any(in_disk):
            return 0.0
        zs = self.origin[2] + kk[in_disk] * self.resolution
        return float(np.max(zs))


# ---------------------------------------------------------------------------
# Yaw-Aligned Oriented Bounding Box Extractor (per Connected Component, 8 mm pad)
# ---------------------------------------------------------------------------

def extract_obb_obstacles_from_points(
    foreground_points: np.ndarray,
    *,
    resolution: float = 0.015,
    pad_m: float = 0.008,
    min_component_points: int = 8,
    clearance_margin: float = 0.012,
    is_fragile: bool = False,
    build_esdf: bool = True,
) -> tuple[list[ObstacleOBB3D], VoxelESDF3D | None]:
    """Cluster foreground points at ``resolution`` into tight yaw-aligned OBBs (no AABB merging!) + optional ESDF."""
    pts = np.asarray(foreground_points, dtype=np.float64).reshape(-1, 3)
    esdf = VoxelESDF3D.from_points(pts, resolution=resolution) if build_esdf else None
    if pts.shape[0] < min_component_points:
        return [], esdf

    # Quantize raw points directly into resolution-sized occupied voxels (NO morphological closing!)
    vox_keys = np.rint(pts / resolution).astype(np.int32)
    unique_vox, inv = np.unique(vox_keys, axis=0, return_inverse=True)
    n_vox = unique_vox.shape[0]
    if n_vox == 0:
        return [], esdf

    vox_lookup: dict[tuple[int, int, int], int] = {
        (int(v[0]), int(v[1]), int(v[2])): idx for idx, v in enumerate(unique_vox)
    }
    visited = np.zeros(n_vox, dtype=bool)
    nbr_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    # Map voxel index -> point indices cleanly
    order = np.argsort(inv)
    sorted_inv = inv[order]
    split_pts = np.split(order, np.where(np.diff(sorted_inv) != 0)[0] + 1)
    vox_to_pt_idx = {int(inv[int(g[0])]): g for g in split_pts}

    obbs: list[ObstacleOBB3D] = []
    comp_id = 0
    for start in range(n_vox):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp_vox: list[int] = []
        while stack:
            cur = stack.pop()
            comp_vox.append(cur)
            vx, vy, vz = unique_vox[cur]
            vx_i, vy_i, vz_i = int(vx), int(vy), int(vz)
            for dx, dy, dz in nbr_offsets:
                nid = vox_lookup.get((vx_i + dx, vy_i + dy, vz_i + dz))
                if nid is not None and not visited[nid]:
                    visited[nid] = True
                    stack.append(nid)

        pt_indices = np.concatenate([vox_to_pt_idx[vid] for vid in comp_vox if vid in vox_to_pt_idx])
        if pt_indices.shape[0] < min_component_points:
            continue
        c_pts = pts[pt_indices]

        # 2D (x, y) PCA gives optimal yaw rotation preserving diagonal corridors
        xy = c_pts[:, :2]
        mu_xy = np.mean(xy, axis=0)
        dxy = xy - mu_xy[None, :]
        cov = (dxy.T @ dxy) / max(float(xy.shape[0]), 1.0)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, 1]
        yaw = float(math.atan2(float(principal[1]), float(principal[0])))

        cy, sy = math.cos(yaw), math.sin(yaw)
        lx = cy * dxy[:, 0] + sy * dxy[:, 1]
        ly = -sy * dxy[:, 0] + cy * dxy[:, 1]
        u_min, u_max = float(np.min(lx)), float(np.max(lx))
        v_min, v_max = float(np.min(ly)), float(np.max(ly))
        z_min, z_max = float(np.min(c_pts[:, 2])), float(np.max(c_pts[:, 2]))

        uc = 0.5 * (u_min + u_max)
        vc = 0.5 * (v_min + v_max)
        cx_w = float(mu_xy[0] + cy * uc - sy * vc)
        cy_w = float(mu_xy[1] + sy * uc + cy * vc)
        cz_w = 0.5 * (z_min + z_max)

        hx = max(0.5 * (u_max - u_min) + float(pad_m), float(pad_m) + 0.004)
        hy = max(0.5 * (v_max - v_min) + float(pad_m), float(pad_m) + 0.004)
        hz = max(0.5 * (z_max - z_min) + float(pad_m), float(pad_m) + 0.004)
        comp_id += 1
        obbs.append(
            ObstacleOBB3D(
                center=np.array([cx_w, cy_w, cz_w], dtype=np.float64),
                half_extents=np.array([hx, hy, hz], dtype=np.float64),
                yaw_rad=yaw,
                tag=f"depth_obb_{comp_id}",
                is_fragile=is_fragile,
                clearance_margin=float(clearance_margin),
            )
        )

    return obbs, esdf


# ---------------------------------------------------------------------------
# Multi-View RGB-D Point Cloud Fusion
# ---------------------------------------------------------------------------

def fuse_point_clouds(
    primary_pts: np.ndarray,
    aux_pts: np.ndarray | None,
    *,
    voxel_downsample_m: float = 0.005,
    workspace_lo: tuple[float, float, float] = (-0.10, -0.65, -0.05),
    workspace_hi: tuple[float, float, float] = (0.95, 0.65, 0.70),
) -> np.ndarray:
    """Merge primary and auxiliary camera 3D clouds cleanly within tabletop workspace envelope."""
    p1 = np.asarray(primary_pts, dtype=np.float64).reshape(-1, 3)
    lo = np.asarray(workspace_lo, dtype=np.float64)
    hi = np.asarray(workspace_hi, dtype=np.float64)
    if aux_pts is not None:
        p2 = np.asarray(aux_pts, dtype=np.float64).reshape(-1, 3)
        merged = np.vstack([p1, p2]) if (p1.size > 0 and p2.size > 0) else (p1 if p1.size > 0 else p2)
    else:
        merged = p1
    if merged.shape[0] == 0:
        return merged

    valid = (
        np.all(np.isfinite(merged), axis=1)
        & np.all(merged >= lo[None, :], axis=1)
        & np.all(merged <= hi[None, :], axis=1)
    )
    merged = merged[valid]
    if merged.shape[0] == 0 or voxel_downsample_m <= 0.0:
        return merged

    vox = np.rint(merged / float(voxel_downsample_m)).astype(np.int32)
    _, keep_idx = np.unique(vox, axis=0, return_index=True)
    return merged[np.sort(keep_idx)]


# ---------------------------------------------------------------------------
# Deterministic 2D Distance-Transform Free Placement Slot Planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FreePlacementSlot:
    """Result of ``find_free_placement_slot``."""

    world_xyz: np.ndarray      # (3,) placement point on tabletop [m]
    clearance_m: float         # exact radial distance to closest clutter or wall [m]
    dist_to_edge_m: float      # distance to workspace boundary perimeter [m]
    is_valid: bool             # True iff clearance_m >= required radius + margin_m


def find_free_placement_slot(
    foreground_points: np.ndarray,
    table_z: float,
    held_payload_radius: float,
    *,
    margin_m: float = 0.03,
    workspace_xy_lo: tuple[float, float] = (0.28, -0.32),
    workspace_xy_hi: tuple[float, float] = (0.64, 0.32),
    resolution: float = 0.01,
    min_reach_m: float = 0.24,
    max_reach_m: float = 0.68,
    avoid_xy: tuple[float, float] | None = None,
    avoid_radius_m: float = 0.0,
) -> FreePlacementSlot:
    """Find largest empty circular pocket ``r >= held_payload_radius + margin_m`` closest to edge."""
    res = float(np.clip(resolution, 0.005, 0.025))
    x0, y0 = float(workspace_xy_lo[0]), float(workspace_xy_lo[1])
    x1, y1 = float(workspace_xy_hi[0]), float(workspace_xy_hi[1])
    nx = int(math.ceil((x1 - x0) / res)) + 1
    ny = int(math.ceil((y1 - y0) / res)) + 1

    occ = np.zeros((nx, ny), dtype=bool)
    pts = np.asarray(foreground_points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] > 0:
        in_xy = (pts[:, 0] >= x0 - 0.02) & (pts[:, 0] <= x1 + 0.02) & (pts[:, 1] >= y0 - 0.02) & (pts[:, 1] <= y1 + 0.02)
        cpts = pts[in_xy]
        if cpts.shape[0] > 0:
            ix = np.clip(np.rint((cpts[:, 0] - x0) / res).astype(np.int32), 0, nx - 1)
            iy = np.clip(np.rint((cpts[:, 1] - y0) / res).astype(np.int32), 0, ny - 1)
            occ[ix, iy] = True

    xs = x0 + np.arange(nx, dtype=np.float64) * res
    ys = y0 + np.arange(ny, dtype=np.float64) * res
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    if avoid_xy is not None and avoid_radius_m > 0.0:
        ax, ay = float(avoid_xy[0]), float(avoid_xy[1])
        occ |= ((xx - ax) ** 2 + (yy - ay) ** 2) <= float(avoid_radius_m) ** 2

    # Distance to nearest clutter point (2D EDT) and distance to reachable table perimeter
    obs_dist = compute_edt_2d(occ, res).astype(np.float64)
    edge_dx = np.minimum(xx - x0, x1 - xx)
    edge_dy = np.minimum(yy - y0, y1 - yy)
    dist_to_edge = np.maximum(np.minimum(edge_dx, edge_dy), 0.0)
    reach = np.sqrt(xx * xx + yy * yy)

    # Usable footprint must keep payload center inside table perimeter by at least 2 cm
    usable = (reach >= float(min_reach_m)) & (reach <= float(max_reach_m)) & (dist_to_edge >= 0.025)
    req_radius = max(0.02, float(held_payload_radius)) + float(margin_m)
    valid = usable & (obs_dist >= req_radius)

    if np.any(valid):
        # Among verified empty pockets >= req_radius, pick closest to workspace perimeter,
        # breaking near-ties cleanly toward wider clearance pockets.
        score = dist_to_edge - 0.12 * np.minimum(obs_dist, req_radius + 0.08)
        score[~valid] = 1e9
        best_i, best_j = np.unravel_index(int(np.argmin(score)), score.shape)
        return FreePlacementSlot(
            world_xyz=np.array([float(xx[best_i, best_j]), float(yy[best_i, best_j]), float(table_z)], dtype=np.float64),
            clearance_m=float(obs_dist[best_i, best_j]),
            dist_to_edge_m=float(dist_to_edge[best_i, best_j]),
            is_valid=True,
        )

    # Best-effort fallback: pick highest-clearance reachable point if scene is extremely jammed
    masked_dist = np.where(usable, obs_dist, -1.0)
    best_i, best_j = np.unravel_index(int(np.argmax(masked_dist)), masked_dist.shape)
    return FreePlacementSlot(
        world_xyz=np.array([float(xx[best_i, best_j]), float(yy[best_i, best_j]), float(table_z)], dtype=np.float64),
        clearance_m=max(0.0, float(obs_dist[best_i, best_j])),
        dist_to_edge_m=float(dist_to_edge[best_i, best_j]),
        is_valid=False,
    )
