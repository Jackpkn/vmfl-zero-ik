"""3D RGB-D Point-Cloud Voxelizer & Pure-NumPy Inference Loader for GPU-Trained VMFL.

Converts real single-view MuJoCo ``RGBDFrame`` point clouds + VLM 2D bounding
boxes (from open-source Qwen2.5-VL / PaliGemma 2) into a 6-channel 3D voxel
tensor ``(6, Nx, Ny, Nz)``:
  ch 0: Raw 3D depth-point occupancy (single-view point cloud from camera)
  ch 1: VLM target-object 3D mask (back-projected from VLM target_box)
  ch 2: VLM goal-zone 3D mask (back-projected from VLM goal_box)
  ch 3: VLM obstacle 3D mask (back-projected from VLM obstacle boxes)
  ch 4: VLM obstacle fragility map (1.0 on obstacles tagged "fragile")
  ch 5: VLM target heaviness broadcast flag (1.0 if target tagged "heavy")

Also provides a zero-dependency NumPy inference runner that loads the
``.npz`` weights exported by the Kaggle PyTorch GPU trainer so the trained
3D ConvNet runs directly inside our local 1 kHz CPU MuJoCo stack!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D
from vmfl_stack.workcell_env import RGBDFrame


@dataclass(frozen=True)
class VLMBoxDetections2D:
    """Raw 2D pixel bounding boxes (0..1000) + semantic tags from any VLM."""

    target_box: tuple[float, float, float, float]
    goal_box: tuple[float, float, float, float]
    obstacle_boxes: tuple[tuple[float, float, float, float, str], ...]  # (y0,x0,y1,x1,material)
    target_material: str = "standard"


def _voxelize_points(
    pts: np.ndarray,
    pde: DifferentiableHarmonicPDE3D,
) -> np.ndarray:
    """Splat (N, 3) world points into binary occupancy grid of shape pde.shape."""
    grid = np.zeros(pde.shape, dtype=np.float32)
    if pts.size == 0:
        return grid
    bx, by, bz = pde.bounds
    in_b = (
        (pts[:, 0] >= bx[0])
        & (pts[:, 0] <= bx[1])
        & (pts[:, 1] >= by[0])
        & (pts[:, 1] <= by[1])
        & (pts[:, 2] >= bz[0] - 0.04)
        & (pts[:, 2] <= bz[1])
    )
    p = pts[in_b]
    if p.size == 0:
        return grid
    ix = np.clip(np.rint((p[:, 0] - pde.xs[0]) / pde.hx).astype(int), 0, pde.nx - 1)
    iy = np.clip(np.rint((p[:, 1] - pde.ys[0]) / pde.hy).astype(int), 0, pde.ny - 1)
    iz = np.clip(np.rint((p[:, 2] - pde.zs[0]) / pde.hz).astype(int), 0, pde.nz - 1)
    grid[ix, iy, iz] = 1.0
    return grid


def _box_crop_points(
    rgbd: RGBDFrame,
    box_1000: Sequence[float],
    elevated: bool,
) -> np.ndarray:
    """Back-project pixels inside a normalized [y0, x0, y1, x1] VLM box to 3D points."""
    h, w, _ = rgbd.rgb.shape
    y0 = int(np.clip(round(box_1000[0] / 1000.0 * h), 0, h - 1))
    x0 = int(np.clip(round(box_1000[1] / 1000.0 * w), 0, w - 1))
    y1 = int(np.clip(round(box_1000[2] / 1000.0 * h), y0 + 1, h))
    x1 = int(np.clip(round(box_1000[3] / 1000.0 * w), x0 + 1, w))
    pts = rgbd.points_world[y0:y1, x0:x1]
    valid = rgbd.valid_mask[y0:y1, x0:x1]
    if elevated:
        mask = valid & (pts[:, :, 2] > 0.015) & (pts[:, :, 2] < 0.20)
    else:
        mask = valid & (pts[:, :, 2] <= 0.015)
    return pts[mask]


def rgbd_and_vlm_to_voxel_tensor(
    rgbd: RGBDFrame,
    detections: VLMBoxDetections2D,
    pde: DifferentiableHarmonicPDE3D,
    active_goal_xyz: np.ndarray | None = None,
) -> np.ndarray:
    """Build 6-channel 3D RGB-D + VLM semantic voxel grid of shape (6, Nx, Ny, Nz).

    Works purely from real camera depth points + VLM 2D pixel boxes — zero
    simulator ground-truth poses.
    """
    vox = np.zeros((6, *pde.shape), dtype=np.float32)

    # Ch 0: Full tabletop 3D point-cloud occupancy above table (z > 1.5 cm, < 20 cm)
    pts_all = rgbd.points_world
    occ_mask = rgbd.valid_mask & (pts_all[:, :, 2] > 0.015) & (pts_all[:, :, 2] < 0.20)
    vox[0] = _voxelize_points(pts_all[occ_mask], pde)

    # Ch 1: VLM target object 3D occupancy
    t_pts = _box_crop_points(rgbd, detections.target_box, elevated=True)
    vox[1] = _voxelize_points(t_pts, pde)

    # Ch 2: Active goal 3D mask (either explicit compositional subgoal or VLM goal_box)
    if active_goal_xyz is not None:
        g = np.asarray(active_goal_xyz, dtype=np.float64).reshape(1, 3)
        dist = np.linalg.norm(pde.grid_coords - g, axis=1).reshape(pde.shape)
        vox[2] = np.exp(-0.5 * (dist / 0.055) ** 2).astype(np.float32)
    else:
        g_pts = _box_crop_points(rgbd, detections.goal_box, elevated=False)
        if g_pts.size > 0:
            g_center = np.array([np.median(g_pts[:, 0]), np.median(g_pts[:, 1]), 0.045])
            dist = np.linalg.norm(pde.grid_coords - g_center[None, :], axis=1).reshape(pde.shape)
            vox[2] = np.exp(-0.5 * (dist / 0.055) ** 2).astype(np.float32)

    # Ch 3 & Ch 4: VLM grounded obstacle 3D mask + fragility channel
    obs_grid = np.zeros(pde.shape, dtype=np.float32)
    frag_grid = np.zeros(pde.shape, dtype=np.float32)
    for y0, x0, y1, x1, mat_tag in detections.obstacle_boxes:
        o_pts = _box_crop_points(rgbd, (y0, x0, y1, x1), elevated=True)
        o_vox = _voxelize_points(o_pts, pde)
        # Complete vertical column from observed top down to tabletop (handles top-down occlusion!)
        col_occ = np.cumsum(o_vox[:, :, ::-1], axis=2)[:, :, ::-1] > 0.5
        o_col = col_occ.astype(np.float32)
        obs_grid = np.maximum(obs_grid, o_col)
        if mat_tag == "fragile":
            frag_grid = np.maximum(frag_grid, o_col)
    vox[3] = obs_grid
    vox[4] = frag_grid

    # Ch 5: VLM target heaviness context broadcast
    if detections.target_material == "heavy":
        vox[5].fill(1.0)

    return vox


def _conv3d_same_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy 3D convolution (kernel 3x3x3 or 1x1x1, stride=1, same padding).

    Args:
        x:      (C_in, Nx, Ny, Nz)
        weight: (C_out, C_in, Kx, Ky, Kz)
        bias:   (C_out,)
    """
    c_out, c_in, kx, ky, kz = weight.shape
    nx, ny, nz = x.shape[1:]
    if kx == 1 and ky == 1 and kz == 1:
        w2 = weight[:, :, 0, 0, 0]  # (C_out, C_in)
        return np.tensordot(w2, x, axes=([1], [0])) + bias[:, None, None, None]

    px, py, pz = kx // 2, ky // 2, kz // 2
    x_pad = np.pad(x, ((0, 0), (px, px), (py, py), (pz, pz)), mode="constant")
    out = np.broadcast_to(bias[:, None, None, None], (c_out, nx, ny, nz)).copy()
    for dx in range(kx):
        for dy in range(ky):
            for dz in range(kz):
                sl = x_pad[:, dx : dx + nx, dy : dy + ny, dz : dz + nz]
                out += np.tensordot(weight[:, :, dx, dy, dz], sl, axes=([1], [0]))
    return out


class VoxelVMFLNumpyInference:
    """Pure-NumPy runtime loading GPU-trained ``RGBDVoxelVMFLNet3D`` weights from ``.npz``.

    Enables 100% PyTorch-free CPU deployment of Kaggle GPU-trained 3D ConvNet
    weights inside the 7-DoF Franka Panda real-time control loop.
    """

    def __init__(self, weights_path: Path | str, pde: DifferentiableHarmonicPDE3D) -> None:
        self.pde = pde
        data = np.load(str(weights_path))
        self.w1, self.b1 = data["conv1.weight"], data["conv1.bias"]
        self.w2, self.b2 = data["conv2.weight"], data["conv2.bias"]
        self.w3, self.b3 = data["conv3.weight"], data["conv3.bias"]
        self.w4, self.b4 = data["head.weight"], data["head.bias"]
        self.alpha_obs = float(data["alpha_obs"])
        self.alpha_goal = float(data["alpha_goal"])
        self.k_min = float(data["k_min"])

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    @staticmethod
    def _softplus(z: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)

    def predict_fields(
        self,
        voxel_6ch: np.ndarray,
        u_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 3D ConvNet forward pass + (optionally warm-started) 3D Stencil PCG PDE solve.

        Returns:
            (rho_obs (Nx,Ny,Nz), rho_goal (Nx,Ny,Nz), u_grid (Nx,Ny,Nz), K_grid (Nx,Ny,Nz,3,3))
        """
        h1 = self._silu(_conv3d_same_np(voxel_6ch.astype(np.float64), self.w1, self.b1))
        h2 = self._silu(_conv3d_same_np(h1, self.w2, self.b2))
        h3 = self._silu(_conv3d_same_np(h2, self.w3, self.b3)) + h1  # Residual skip
        out = _conv3d_same_np(h3, self.w4, self.b4)  # (8, Nx, Ny, Nz)

        rho_obs = self.alpha_obs * (np.maximum(out[0], 0.0) ** 2)
        # Enforce disjoint Dirichlet boundary support (partial Omega_obs cap partial Omega_goal = empty)
        rho_goal = (
            self.alpha_goal
            * (np.maximum(out[1], 0.0) ** 2)
            * np.exp(-np.clip(rho_obs / 50.0, 0.0, 60.0))
        )
        if float(np.max(rho_goal)) < 50.0 and float(np.max(voxel_6ch[2])) > 0.1:
            free_goal_score = np.where(rho_obs < 50.0, voxel_6ch[2], -1.0)
            if float(np.max(free_goal_score)) > 0.0:
                pk = np.unravel_index(int(np.argmax(free_goal_score)), self.pde.shape)
                rho_goal[pk] = max(float(rho_goal[pk]), 800.0)
        u_grid = self.pde.solve(rho_obs, rho_goal, u_init=u_init)

        # Decode 3x3 Cholesky SPD stiffness field K(x, y, z)
        l00 = self._softplus(out[2]) + 1.0
        l11 = self._softplus(out[3]) + 1.0
        l22 = self._softplus(out[4]) + 1.0
        l10, l20, l21 = out[5], out[6], out[7]

        L = np.zeros((*self.pde.shape, 3, 3), dtype=np.float64)
        L[..., 0, 0] = l00
        L[..., 1, 1] = l11
        L[..., 2, 2] = l22
        L[..., 1, 0] = l10
        L[..., 2, 0] = l20
        L[..., 2, 1] = l21

        K_grid = np.einsum("...ij,...kj->...ik", L, L)
        K_grid[..., 0, 0] += self.k_min
        K_grid[..., 1, 1] += self.k_min
        K_grid[..., 2, 2] += self.k_min
        return rho_obs, rho_goal, u_grid, K_grid
