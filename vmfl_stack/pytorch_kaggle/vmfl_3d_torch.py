"""PyTorch GPU Differentiable 3D Harmonic PDE (Implicit Adjoint) & Neural Field Net.

Drop-in GPU implementation of Layer 2 (3D VMFL) for PyTorch + Kaggle T4/P100/A100:
  - ``HarmonicPDE3DAdjointFunction``: Custom ``torch.autograd.Function`` solving
    the batched 3D 7-point stencil Soft-Dirichlet PDE via matrix-free Jacobi-PCG
    on GPU, and computing exact Implicit Adjoint gradients ``(dL/drho_obs, dL/drho_goal)``
    in backward without unrolling PCG iterations through autograd (O(1) memory!).
  - ``RGBDFieldNet3DTorch``: Compact-support C^1 ReLU^2 3D neural field predictor
    + VLM-material-conditioned 3x3 Cholesky SPD stiffness head K(x) = L L^T + eps I.

Supports exporting trained weights straight back into ``vmfl_stack.vmfl_3d_field_net``
for 1 kHz real-time CPU deployment with MIHC + Zero-IK RPFC.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _stencil_matvec_3d(
    v: torch.Tensor,
    diag: torch.Tensor,
    wx: float,
    wy: float,
    wz: float,
) -> torch.Tensor:
    """Batched matrix-free 3D 7-point anisotropic Laplacian + diagonal matvec.

    Args:
        v:    (B, Nx, Ny, Nz)
        diag: (B, Nx, Ny, Nz)
    """
    out = diag * v
    out[:, :-1, :, :] = out[:, :-1, :, :] - wx * v[:, 1:, :, :]
    out[:, 1:, :, :] = out[:, 1:, :, :] - wx * v[:, :-1, :, :]
    out[:, :, :-1, :] = out[:, :, :-1, :] - wy * v[:, :, 1:, :]
    out[:, :, 1:, :] = out[:, :, 1:, :] - wy * v[:, :, :-1, :]
    out[:, :, :, :-1] = out[:, :, :, :-1] - wz * v[:, :, :, 1:]
    out[:, :, :, 1:] = out[:, :, :, 1:] - wz * v[:, :, :, :-1]
    return out


@torch.no_grad()
def _solve_pcg_3d_batched(
    rhs: torch.Tensor,
    lap_diag: torch.Tensor,
    rho_obs: torch.Tensor,
    rho_goal: torch.Tensor,
    wx: float,
    wy: float,
    wz: float,
    tol: float = 1e-5,
    max_iter: int = 200,
) -> torch.Tensor:
    """Batched Jacobi-PCG on GPU/CPU for A(rho) x = rhs, shape (B, Nx, Ny, Nz)."""
    diag = lap_diag + rho_obs + rho_goal + 1e-9
    inv_diag = 1.0 / diag
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = inv_diag * r
    p = z.clone()
    rz = torch.sum(r * z, dim=(1, 2, 3), keepdim=True)
    rhs_scale = torch.clamp(torch.amax(torch.abs(rhs), dim=(1, 2, 3), keepdim=True), min=1.0)
    tol_abs = tol * rhs_scale

    for _ in range(max_iter):
        if bool(torch.all(torch.amax(torch.abs(r), dim=(1, 2, 3), keepdim=True) <= tol_abs)):
            break
        ap = _stencil_matvec_3d(p, diag, wx, wy, wz)
        p_ap = torch.sum(p * ap, dim=(1, 2, 3), keepdim=True).clamp(min=1e-24)
        alpha = rz / p_ap
        x = x + alpha * p
        r = r - alpha * ap
        z = inv_diag * r
        rz_new = torch.sum(r * z, dim=(1, 2, 3), keepdim=True)
        beta = rz_new / rz.clamp(min=1e-24)
        p = z + beta * p
        rz = rz_new
    return x


class HarmonicPDE3DAdjointFunction(torch.autograd.Function):
    """Exact Implicit Adjoint autograd layer for the 3D Soft-Dirichlet Harmonic PDE."""

    @staticmethod
    def forward(
        ctx,
        rho_obs: torch.Tensor,
        rho_goal: torch.Tensor,
        lap_diag: torch.Tensor,
        wx: float,
        wy: float,
        wz: float,
        tol: float,
        max_iter: int,
    ) -> torch.Tensor:
        ro = torch.clamp(rho_obs, min=0.0)
        rg = torch.clamp(rho_goal, min=0.0)
        u = _solve_pcg_3d_batched(rg, lap_diag, ro, rg, wx, wy, wz, tol=tol, max_iter=max_iter)
        ctx.save_for_backward(u, ro, rg, lap_diag)
        ctx.pde_params = (wx, wy, wz, tol, max_iter)
        return u

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        u, ro, rg, lap_diag = ctx.saved_tensors
        wx, wy, wz, tol, max_iter = ctx.pde_params
        # Exact Implicit Adjoint: A(rho) lambda = dL/du
        lam = _solve_pcg_3d_batched(grad_u, lap_diag, ro, rg, wx, wy, wz, tol=tol, max_iter=max_iter)
        grad_rho_obs = -lam * u
        grad_rho_goal = lam * (1.0 - u)
        return grad_rho_obs, grad_rho_goal, None, None, None, None, None, None


class DifferentiableHarmonicPDE3DTorch(nn.Module):
    """PyTorch nn.Module wrapper for the 3D Differentiable Harmonic PDE."""

    def __init__(
        self,
        bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            (0.24, 0.74),
            (-0.34, 0.34),
            (0.04, 0.34),
        ),
        shape: tuple[int, int, int] = (13, 15, 8),
        sigma_diag: tuple[float, float, float] = (1.0, 1.0, 1.4),
        workspace_shell_rho: float = 35.0,
        pcg_tol: float = 1e-5,
        pcg_max_iter: int = 200,
    ) -> None:
        super().__init__()
        self.bounds = bounds
        self.shape = shape
        nx, ny, nz = shape
        hx = (bounds[0][1] - bounds[0][0]) / (nx - 1)
        hy = (bounds[1][1] - bounds[1][0]) / (ny - 1)
        hz = (bounds[2][1] - bounds[2][0]) / (nz - 1)
        self.wx = float(sigma_diag[0]) / (hx * hx)
        self.wy = float(sigma_diag[1]) / (hy * hy)
        self.wz = float(sigma_diag[2]) / (hz * hz)
        self.pcg_tol = float(pcg_tol)
        self.pcg_max_iter = int(pcg_max_iter)

        lap_diag = torch.zeros(shape, dtype=torch.float32)
        lap_diag[:-1, :, :] += self.wx
        lap_diag[1:, :, :] += self.wx
        lap_diag[:, :-1, :] += self.wy
        lap_diag[:, 1:, :] += self.wy
        lap_diag[:, :, :-1] += self.wz
        lap_diag[:, :, 1:] += self.wz
        if workspace_shell_rho > 0.0:
            s = float(workspace_shell_rho)
            lap_diag[0, :, :] += s
            lap_diag[-1, :, :] += s
            lap_diag[:, 0, :] += s
            lap_diag[:, -1, :] += s
            lap_diag[:, :, -1] += s

        xs = torch.linspace(bounds[0][0], bounds[0][1], nx)
        ys = torch.linspace(bounds[1][0], bounds[1][1], ny)
        zs = torch.linspace(bounds[2][0], bounds[2][1], nz)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        grid_coords = torch.stack([gx, gy, gz], dim=-1)  # (Nx, Ny, Nz, 3)

        self.register_buffer("lap_diag", lap_diag.unsqueeze(0))
        self.register_buffer("grid_coords", grid_coords)

    def forward(self, rho_obs: torch.Tensor, rho_goal: torch.Tensor) -> torch.Tensor:
        return HarmonicPDE3DAdjointFunction.apply(
            rho_obs, rho_goal, self.lap_diag, self.wx, self.wy, self.wz, self.pcg_tol, self.pcg_max_iter
        )


class RGBDFieldNet3DTorch(nn.Module):
    """GPU 3D Neural Field Predictor with C^1 ReLU^2 compact support & Cholesky SPD K(x).

    Can be conditioned on either geometric-semantic features (10-D) or fused with
    projected PaliGemma / SigLIP visual-language token embeddings (`vlm_embed_dim`).
    """

    def __init__(
        self,
        in_dim: int = 10,
        vlm_embed_dim: int = 0,
        hidden_dim: int = 64,
        alpha_obs: float = 3000.0,
        alpha_goal: float = 3000.0,
        k_min: float = 18.0,
    ) -> None:
        super().__init__()
        self.alpha_obs = float(alpha_obs)
        self.alpha_goal = float(alpha_goal)
        self.k_min = float(k_min)
        self.vlm_proj = nn.Linear(vlm_embed_dim, 16) if vlm_embed_dim > 0 else None
        total_in = in_dim + (16 if vlm_embed_dim > 0 else 0)

        self.net = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 8),
        )
        # Initialize compact-support densities negative (exact 0 in free space) & moderate SPD stiffness
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([-0.6, -0.6, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0]))

    def forward(
        self,
        geom_feats: torch.Tensor,
        vlm_embed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (rho_obs, rho_goal, K_spd) for shape (..., in_dim)."""
        x = geom_feats
        if self.vlm_proj is not None and vlm_embed is not None:
            v = self.vlm_proj(vlm_embed)
            while v.ndim < x.ndim:
                v = v.unsqueeze(-2)
            v = v.expand(*x.shape[:-1], -1)
            x = torch.cat([x, v], dim=-1)

        out = self.net(x)
        # Compact-support C^1 ReLU^2 strictly preserves the 3D Elliptic Maximum Principle
        rho_obs = self.alpha_obs * (F.relu(out[..., 0]) ** 2)
        rho_goal = self.alpha_goal * (F.relu(out[..., 1]) ** 2)

        # Cholesky-parameterized 3x3 SPD stiffness tensor K = L L^T + k_min I
        l00 = F.softplus(out[..., 2]) + 1.0
        l11 = F.softplus(out[..., 3]) + 1.0
        l22 = F.softplus(out[..., 4]) + 1.0
        l10, l20, l21 = out[..., 5], out[..., 6], out[..., 7]

        L = torch.zeros((*out.shape[:-1], 3, 3), dtype=out.dtype, device=out.device)
        L[..., 0, 0] = l00
        L[..., 1, 1] = l11
        L[..., 2, 2] = l22
        L[..., 1, 0] = l10
        L[..., 2, 0] = l20
        L[..., 2, 1] = l21

        eye = torch.eye(3, dtype=out.dtype, device=out.device)
        K = L @ L.transpose(-1, -2) + self.k_min * eye
        return rho_obs, rho_goal, K


class RGBDVoxelVMFLNet3D(nn.Module):
    """Residual 3D ConvNet mapping 6-ch RGB-D + VLM Voxel Grids -> 3D VMFL Fields.

    Directly learns from single-view noisy MuJoCo depth point clouds + open-source
    VLM masks to predict:
      - Compact-support C^1 ReLU^2 obstacle density rho_obs(x, y, z) (completes
        occluded backside & learns fingertip safety margins directly from data!)
      - Compact-support C^1 ReLU^2 goal density rho_goal(x, y, z)
      - VLM-material-conditioned 3x3 Cholesky SPD stiffness field K(x, y, z)

    Exports exact weights to ``.npz`` for zero-PyTorch 1 kHz CPU deployment via
    ``vmfl_stack.voxel_vmfl_bridge.VoxelVMFLNumpyInference``.
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_channels: int = 32,
        alpha_obs: float = 3000.0,
        alpha_goal: float = 3000.0,
        k_min: float = 18.0,
    ) -> None:
        super().__init__()
        self.alpha_obs = float(alpha_obs)
        self.alpha_goal = float(alpha_goal)
        self.k_min = float(k_min)

        self.conv1 = nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.head = nn.Conv3d(hidden_channels, 8, kernel_size=1)

        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-0.6, -0.6, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0]))

    def forward(
        self, voxel_6ch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on (B, 6, Nx, Ny, Nz).

        Returns:
            (rho_obs, rho_goal, K_spd, raw_obs, raw_goal)
        """
        h1 = F.silu(self.conv1(voxel_6ch))
        h2 = F.silu(self.conv2(h1))
        h3 = F.silu(self.conv3(h2)) + h1  # Residual 3D skip connection
        out = self.head(h3)  # (B, 8, Nx, Ny, Nz)

        raw_obs = out[:, 0]
        raw_goal = out[:, 1]
        # C^1 ReLU^2 compact support -> exact 0 in free space -> strict 3D Maximum Principle
        # Smooth disjointness gate ensures obstacle & goal Dirichlet boundaries never overlap
        rho_obs = self.alpha_obs * (F.relu(raw_obs) ** 2)
        rho_goal = self.alpha_goal * (F.relu(raw_goal) ** 2) * torch.exp(
            -torch.clamp(rho_obs / 50.0, max=60.0)
        )

        l00 = F.softplus(out[:, 2]) + 1.0
        l11 = F.softplus(out[:, 3]) + 1.0
        l22 = F.softplus(out[:, 4]) + 1.0
        l10, l20, l21 = out[:, 5], out[:, 6], out[:, 7]

        b, nx, ny, nz = raw_obs.shape
        L = torch.zeros((b, nx, ny, nz, 3, 3), dtype=out.dtype, device=out.device)
        L[..., 0, 0] = l00
        L[..., 1, 1] = l11
        L[..., 2, 2] = l22
        L[..., 1, 0] = l10
        L[..., 2, 0] = l20
        L[..., 2, 1] = l21

        eye = torch.eye(3, dtype=out.dtype, device=out.device)
        K = L @ L.transpose(-1, -2) + self.k_min * eye
        return rho_obs, rho_goal, K, raw_obs, raw_goal

    def export_numpy_weights(self, out_npz_path: str) -> None:
        """Export trained PyTorch Conv3D weights to standalone NumPy ``.npz``."""
        import numpy as np

        payload = {
            "conv1.weight": self.conv1.weight.detach().cpu().numpy().astype(np.float64),
            "conv1.bias": self.conv1.bias.detach().cpu().numpy().astype(np.float64),
            "conv2.weight": self.conv2.weight.detach().cpu().numpy().astype(np.float64),
            "conv2.bias": self.conv2.bias.detach().cpu().numpy().astype(np.float64),
            "conv3.weight": self.conv3.weight.detach().cpu().numpy().astype(np.float64),
            "conv3.bias": self.conv3.bias.detach().cpu().numpy().astype(np.float64),
            "head.weight": self.head.weight.detach().cpu().numpy().astype(np.float64),
            "head.bias": self.head.bias.detach().cpu().numpy().astype(np.float64),
            "alpha_obs": np.array(self.alpha_obs, dtype=np.float64),
            "alpha_goal": np.array(self.alpha_goal, dtype=np.float64),
            "k_min": np.array(self.k_min, dtype=np.float64),
        }
        np.savez(out_npz_path, **payload)

