"""Layer 2 (20-50 Hz): 3D Differentiable Soft-Dirichlet Harmonic PDE & Neural Field Net.

Implements:
  1. ``DifferentiableHarmonicPDE3D``:
     Matrix-free 3D 7-point stencil Preconditioned Conjugate Gradient (PCG) solver
     for the 3D anisotropic elliptic committor PDE:
         -div(Sigma grad u) + rho_obs * u + rho_goal * (u - 1) = 0
     with exact Implicit Adjoint differentiation:
         A(rho) lambda = dL/du,
         dL/drho_obs  = -lambda * u,
         dL/drho_goal =  lambda * (1 - u).
     Memory is O(N) instead of O(N^2), enabling real-time 3D planning on CPU and
     direct 1-to-1 porting to PyTorch GPU tensors.

  2. ``NeuralFieldPredictor3D``:
     Compact-support C^1 ReLU^2 MLP predicting 3D obstacle density rho_obs(x),
     3D goal density rho_goal(x), and a VLM-material-conditioned 3x3 Cholesky-
     parameterized SPD stiffness/impedance tensor K(x) = L(x) L(x)^T + eps I.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


ObstacleBox3D = tuple[float, float, float, float, float, float, str]
# (cx, cy, cz, hx, hy, hz, material_tag)


def box3d_sdf_and_normal(
    pts: np.ndarray,
    obstacles: Sequence[ObstacleBox3D],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D signed distance, outward unit normal, and nearest fragile flag.

    Args:
        pts: (N, 3) world coordinates.
        obstacles: Sequence of (cx, cy, cz, hx, hy, hz, material_tag).

    Returns:
        (sdf (N,), normals (N, 3), nearest_fragile (N,))
    """
    n = pts.shape[0]
    if not obstacles:
        return (
            np.full(n, 1.0, dtype=np.float64),
            np.zeros((n, 3), dtype=np.float64),
            np.zeros(n, dtype=np.float64),
        )

    best_sdf = np.full(n, np.inf, dtype=np.float64)
    best_norm = np.zeros((n, 3), dtype=np.float64)
    best_frag = np.zeros(n, dtype=np.float64)

    for cx, cy, cz, hx, hy, hz, mat_tag in obstacles:
        d = pts - np.array([cx, cy, cz], dtype=np.float64)[None, :]
        q = np.abs(d) - np.array([hx, hy, hz], dtype=np.float64)[None, :]
        out = np.maximum(q, 0.0)
        out_dist = np.linalg.norm(out, axis=1)
        in_dist = np.minimum(np.max(q, axis=1), 0.0)
        sdf = out_dist + in_dist

        normals = np.zeros((n, 3), dtype=np.float64)
        outside = out_dist > 1e-9
        if np.any(outside):
            normals[outside] = np.sign(d[outside]) * (out[outside] / out_dist[outside, None])
        inside = ~outside
        if np.any(inside):
            idx_max = np.argmax(q[inside], axis=1)
            in_rows = np.where(inside)[0]
            normals[in_rows, idx_max] = np.where(d[in_rows, idx_max] >= 0.0, 1.0, -1.0)

        better = sdf < best_sdf
        best_sdf[better] = sdf[better]
        best_norm[better] = normals[better]
        best_frag[better] = 1.0 if mat_tag == "fragile" else 0.0

    return best_sdf, best_norm, best_frag


class DifferentiableHarmonicPDE3D:
    """Matrix-free 3D Soft-Dirichlet Harmonic PDE with exact Implicit Adjoint gradients."""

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
        pcg_tol: float = 3e-5,
        pcg_max_iter: int = 220,
    ) -> None:
        self.bounds = bounds
        self.shape = shape
        self.nx, self.ny, self.nz = shape
        self.n_nodes = self.nx * self.ny * self.nz
        self.sigma_diag = tuple(float(s) for s in sigma_diag)
        self.workspace_shell_rho = float(workspace_shell_rho)
        self.pcg_tol = float(pcg_tol)
        self.pcg_max_iter = int(pcg_max_iter)

        self.xs = np.linspace(bounds[0][0], bounds[0][1], self.nx, dtype=np.float64)
        self.ys = np.linspace(bounds[1][0], bounds[1][1], self.ny, dtype=np.float64)
        self.zs = np.linspace(bounds[2][0], bounds[2][1], self.nz, dtype=np.float64)
        self.hx = float(self.xs[1] - self.xs[0])
        self.hy = float(self.ys[1] - self.ys[0])
        self.hz = float(self.zs[1] - self.zs[0])

        self.wx = self.sigma_diag[0] / (self.hx * self.hx)
        self.wy = self.sigma_diag[1] / (self.hy * self.hy)
        self.wz = self.sigma_diag[2] / (self.hz * self.hz)

        # Precompute static Neumann-boundary Laplacian diagonal + gentle outer workspace envelope
        self._lap_diag = np.zeros(shape, dtype=np.float64)
        self._lap_diag[:-1, :, :] += self.wx
        self._lap_diag[1:, :, :] += self.wx
        self._lap_diag[:, :-1, :] += self.wy
        self._lap_diag[:, 1:, :] += self.wy
        self._lap_diag[:, :, :-1] += self.wz
        self._lap_diag[:, :, 1:] += self.wz

        self._shell_rho = np.zeros(shape, dtype=np.float64)
        if self.workspace_shell_rho > 0.0:
            s = self.workspace_shell_rho
            self._shell_rho[0, :, :] += s
            self._shell_rho[-1, :, :] += s
            self._shell_rho[:, 0, :] += s
            self._shell_rho[:, -1, :] += s
            self._shell_rho[:, :, -1] += s

        gx, gy, gz = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        self.grid_coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        # Preallocated PCG scratch buffers to avoid per-iteration heap allocations
        self._ap_buf = np.zeros(shape, dtype=np.float64)
        self._z_buf = np.zeros(shape, dtype=np.float64)
        self._p_buf = np.zeros(shape, dtype=np.float64)
        self._r_buf = np.zeros(shape, dtype=np.float64)
        self._x_buf = np.zeros(shape, dtype=np.float64)

    def _matvec(self, v: np.ndarray, diag: np.ndarray, out: np.ndarray) -> None:
        np.multiply(diag, v, out=out)
        out[:-1, :, :] -= self.wx * v[1:, :, :]
        out[1:, :, :] -= self.wx * v[:-1, :, :]
        out[:, :-1, :] -= self.wy * v[:, 1:, :]
        out[:, 1:, :] -= self.wy * v[:, :-1, :]
        out[:, :, :-1] -= self.wz * v[:, :, 1:]
        out[:, :, 1:] -= self.wz * v[:, :, :-1]

    def _solve_pcg(
        self,
        rhs: np.ndarray,
        rho_obs: np.ndarray,
        rho_goal: np.ndarray,
        u_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve A(rho) x = rhs via Jacobi-preconditioned Conjugate Gradient."""
        diag = self._lap_diag + self._shell_rho + rho_obs + rho_goal + 1e-9
        inv_diag = 1.0 / diag

        x = self._x_buf
        if u_init is not None:
            np.copyto(x, u_init)
        else:
            x.fill(0.0)

        r = self._r_buf
        ap = self._ap_buf
        z = self._z_buf
        p = self._p_buf

        if u_init is not None:
            self._matvec(x, diag, ap)
            np.subtract(rhs, ap, out=r)
        else:
            np.copyto(r, rhs)

        rhs_scale = max(float(np.max(np.abs(rhs))), 1.0)
        tol_abs = self.pcg_tol * rhs_scale

        np.multiply(inv_diag, r, out=z)
        np.copyto(p, z)
        rz = float(np.sum(r * z))

        for _ in range(self.pcg_max_iter):
            if float(np.max(np.abs(r))) <= tol_abs:
                break
            self._matvec(p, diag, ap)
            p_ap = float(np.sum(p * ap))
            if p_ap <= 1e-24:
                break
            alpha = rz / p_ap
            x += alpha * p
            r -= alpha * ap
            np.multiply(inv_diag, r, out=z)
            rz_new = float(np.sum(r * z))
            beta = rz_new / max(rz, 1e-24)
            p *= beta
            p += z
            rz = rz_new

        return x.copy()

    def solve(
        self,
        rho_obs: np.ndarray,
        rho_goal: np.ndarray,
        u_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forward 3D Soft-Dirichlet Harmonic PDE solve returning u in [0, 1]."""
        ro = np.maximum(np.asarray(rho_obs, dtype=np.float64).reshape(self.shape), 0.0)
        rg = np.maximum(np.asarray(rho_goal, dtype=np.float64).reshape(self.shape), 0.0)
        return self._solve_pcg(rhs=rg, rho_obs=ro, rho_goal=rg, u_init=u_init)

    def adjoint_backward(
        self,
        u_grid: np.ndarray,
        rho_obs: np.ndarray,
        rho_goal: np.ndarray,
        dL_du: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Implicit Adjoint gradients (dL/drho_obs, dL/drho_goal)."""
        ro = np.maximum(np.asarray(rho_obs, dtype=np.float64).reshape(self.shape), 0.0)
        rg = np.maximum(np.asarray(rho_goal, dtype=np.float64).reshape(self.shape), 0.0)
        u = np.asarray(u_grid, dtype=np.float64).reshape(self.shape)
        g_u = np.asarray(dL_du, dtype=np.float64).reshape(self.shape)

        lam = self._solve_pcg(rhs=g_u, rho_obs=ro, rho_goal=rg)
        dL_drho_obs = -lam * u
        dL_drho_goal = lam * (1.0 - u)
        return dL_drho_obs, dL_drho_goal

    def _trilinear_weights(
        self, pt: np.ndarray
    ) -> tuple[int, int, int, float, float, float]:
        fx = float(np.clip((pt[0] - self.xs[0]) / self.hx, 0.0, self.nx - 1.0 - 1e-9))
        fy = float(np.clip((pt[1] - self.ys[0]) / self.hy, 0.0, self.ny - 1.0 - 1e-9))
        fz = float(np.clip((pt[2] - self.zs[0]) / self.hz, 0.0, self.nz - 1.0 - 1e-9))
        ix, iy, iz = int(fx), int(fy), int(fz)
        return ix, iy, iz, fx - ix, fy - iy, fz - iz

    def sample_u(self, u_grid: np.ndarray, pt: np.ndarray) -> float:
        """Trilinear interpolation of committor potential u(x, y, z)."""
        ix, iy, iz, tx, ty, tz = self._trilinear_weights(pt)
        c = u_grid[ix : ix + 2, iy : iy + 2, iz : iz + 2]
        c0 = c[0] * (1.0 - tx) + c[1] * tx
        c00 = c0[0] * (1.0 - ty) + c0[1] * ty
        return float(c00[0] * (1.0 - tz) + c00[1] * tz)

    def gradient_at(self, u_grid: np.ndarray, pt: np.ndarray) -> np.ndarray:
        """Exact analytical gradient of trilinear interpolant u(x, y, z)."""
        ix, iy, iz, tx, ty, tz = self._trilinear_weights(pt)
        c = u_grid[ix : ix + 2, iy : iy + 2, iz : iz + 2]

        # du/dx
        dcx = (c[1] - c[0]) / self.hx
        du_dx = (dcx[0, 0] * (1.0 - ty) + dcx[1, 0] * ty) * (1.0 - tz) + (
            dcx[0, 1] * (1.0 - ty) + dcx[1, 1] * ty
        ) * tz
        # du/dy
        dcy = (c[:, 1, :] - c[:, 0, :]) / self.hy
        du_dy = (dcy[0, 0] * (1.0 - tx) + dcy[1, 0] * tx) * (1.0 - tz) + (
            dcy[0, 1] * (1.0 - tx) + dcy[1, 1] * tx
        ) * tz
        # du/dz
        dcz = (c[:, :, 1] - c[:, :, 0]) / self.hz
        du_dz = (dcz[0, 0] * (1.0 - tx) + dcz[1, 0] * tx) * (1.0 - ty) + (
            dcz[0, 1] * (1.0 - tx) + dcz[1, 1] * tx
        ) * ty
        return np.array([du_dx, du_dy, du_dz], dtype=np.float64)

    def flow_direction(self, u_grid: np.ndarray, pt: np.ndarray) -> np.ndarray:
        """Normalized 3D ascent direction grad u / ||grad u||."""
        g = self.gradient_at(u_grid, pt)
        norm = float(np.linalg.norm(g))
        if norm < 1e-12:
            return np.zeros(3, dtype=np.float64)
        return g / norm


@dataclass
class _MLP3DCache:
    x: np.ndarray
    z1: np.ndarray
    h1: np.ndarray
    z2: np.ndarray
    h2: np.ndarray
    out: np.ndarray


class NeuralFieldPredictor3D:
    """Compact-support C^1 ReLU^2 3D Field Predictor + VLM-Conditioned 3x3 SPD K(x)."""

    def __init__(
        self,
        pde: DifferentiableHarmonicPDE3D,
        hidden_dim: int = 24,
        alpha_obs: float = 3000.0,
        alpha_goal: float = 3000.0,
        k_min: float = 18.0,
        seed: int = 42,
    ) -> None:
        self.pde = pde
        self.in_dim = 10
        self.hidden_dim = hidden_dim
        self.out_dim = 8  # [raw_obs, raw_goal, l00, l11, l22, l10, l20, l21]
        self.alpha_obs = float(alpha_obs)
        self.alpha_goal = float(alpha_goal)
        self.k_min = float(k_min)

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.15, size=(hidden_dim, self.out_dim))
        self.b3 = np.array([-0.6, -0.6, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self._adam_m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._adam_t = 0

    def _params(self) -> dict[str, np.ndarray]:
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W3": self.W3,
            "b3": self.b3,
        }

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self._params().values()))

    @property
    def memory_bytes_f32(self) -> int:
        return self.num_parameters * 4

    @staticmethod
    def build_features(
        pts: np.ndarray,
        goal_xyz: np.ndarray,
        obstacles: Sequence[ObstacleBox3D],
        is_target_heavy: bool = False,
    ) -> np.ndarray:
        """Build 10-D scaled geometric-semantic features for N 3D points."""
        pts_2d = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        g = np.asarray(goal_xyz, dtype=np.float64).reshape(1, 3)
        rel = (pts_2d - g) / 0.25
        dist = np.linalg.norm(pts_2d - g, axis=1, keepdims=True) / 0.25
        sdf, normals, near_frag = box3d_sdf_and_normal(pts_2d, obstacles)
        sdf_s = np.clip(sdf[:, None] / 0.10, -2.0, 3.0)
        heavy_col = np.full((pts_2d.shape[0], 1), 1.0 if is_target_heavy else 0.0, dtype=np.float64)
        return np.hstack([rel, dist, sdf_s, normals, near_frag[:, None], heavy_col])

    def _forward_mlp(self, x: np.ndarray) -> _MLP3DCache:
        z1 = x @ self.W1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.tanh(z2)
        out = h2 @ self.W3 + self.b3
        return _MLP3DCache(x=x, z1=z1, h1=h1, z2=z2, h2=h2, out=out)

    def _backward_mlp(self, cache: _MLP3DCache, d_out: np.ndarray) -> dict[str, np.ndarray]:
        dW3 = cache.h2.T @ d_out
        db3 = np.sum(d_out, axis=0)
        dh2 = d_out @ self.W3.T
        dz2 = dh2 * (1.0 - cache.h2 * cache.h2)
        dW2 = cache.h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - cache.h1 * cache.h1)
        dW1 = cache.x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, wd: float = 1e-5) -> None:
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, param in self._params().items():
            g = np.clip(grads[name], -5.0, 5.0) + wd * param
            self._adam_m[name] = b1 * self._adam_m[name] + (1.0 - b1) * g
            self._adam_v[name] = b2 * self._adam_v[name] + (1.0 - b2) * (g * g)
            m_hat = self._adam_m[name] / (1.0 - b1**self._adam_t)
            v_hat = self._adam_v[name] / (1.0 - b2**self._adam_t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    @staticmethod
    def _softplus(z: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    def _decode_stiffness(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode raw outputs [:, 2:8] into Cholesky L (N,3,3) and SPD K = L L^T + k_min I."""
        n = out.shape[0]
        l00 = self._softplus(out[:, 2]) + 1.0
        l11 = self._softplus(out[:, 3]) + 1.0
        l22 = self._softplus(out[:, 4]) + 1.0
        l10 = out[:, 5]
        l20 = out[:, 6]
        l21 = out[:, 7]

        L = np.zeros((n, 3, 3), dtype=np.float64)
        L[:, 0, 0] = l00
        L[:, 1, 1] = l11
        L[:, 2, 2] = l22
        L[:, 1, 0] = l10
        L[:, 2, 0] = l20
        L[:, 2, 1] = l21

        K = np.einsum("nij,nkj->nik", L, L)
        K[:, 0, 0] += self.k_min
        K[:, 1, 1] += self.k_min
        K[:, 2, 2] += self.k_min
        return L, K

    def predict_density_fields(
        self,
        *,
        goal_xyz: np.ndarray,
        obstacles: Sequence[ObstacleBox3D],
        is_target_heavy: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict compact-support 3D (rho_obs, rho_goal) and solve 3D Harmonic PDE."""
        feats = self.build_features(
            self.pde.grid_coords, goal_xyz=goal_xyz, obstacles=obstacles, is_target_heavy=is_target_heavy
        )
        cache = self._forward_mlp(feats)
        pos_obs = np.maximum(cache.out[:, 0], 0.0)
        pos_goal = np.maximum(cache.out[:, 1], 0.0)
        rho_obs = (self.alpha_obs * pos_obs * pos_obs).reshape(self.pde.shape)
        rho_goal = (self.alpha_goal * pos_goal * pos_goal).reshape(self.pde.shape)
        # Ensure at least the nearest voxel to goal_xyz has active positive sink so PDE is always well-posed
        if float(np.max(rho_goal)) < 50.0:
            ix = int(np.argmin(np.abs(self.pde.xs - goal_xyz[0])))
            iy = int(np.argmin(np.abs(self.pde.ys - goal_xyz[1])))
            iz = int(np.argmin(np.abs(self.pde.zs - goal_xyz[2])))
            rho_goal[ix, iy, iz] = max(rho_goal[ix, iy, iz], 800.0)
        u_grid = self.pde.solve(rho_obs, rho_goal)
        return rho_obs, rho_goal, u_grid

    def predict_stiffness(
        self,
        *,
        pt: np.ndarray,
        goal_xyz: np.ndarray,
        obstacles: Sequence[ObstacleBox3D],
        is_target_heavy: bool = False,
    ) -> np.ndarray:
        """Predict guaranteed 3x3 SPD impedance tensor K(x) conditioned on VLM materials."""
        feats = self.build_features(
            np.asarray(pt, dtype=np.float64).reshape(1, 3),
            goal_xyz=goal_xyz,
            obstacles=obstacles,
            is_target_heavy=is_target_heavy,
        )
        cache = self._forward_mlp(feats)
        _, K = self._decode_stiffness(cache.out)
        return K[0]

    def train_step(
        self,
        *,
        goal_xyz: np.ndarray,
        obstacles: Sequence[ObstacleBox3D],
        is_target_heavy: bool,
        target_rho_obs: np.ndarray,
        target_rho_goal: np.ndarray,
        u_target: np.ndarray,
        k_targets: np.ndarray,
        lr: float = 0.015,
    ) -> float:
        """One end-to-end Implicit Adjoint PDE + compact-support + SPD stiffness step."""
        feats = self.build_features(
            self.pde.grid_coords, goal_xyz=goal_xyz, obstacles=obstacles, is_target_heavy=is_target_heavy
        )
        cache = self._forward_mlp(feats)
        raw_obs = cache.out[:, 0]
        raw_goal = cache.out[:, 1]
        pos_obs = np.maximum(raw_obs, 0.0)
        pos_goal = np.maximum(raw_goal, 0.0)
        rho_obs = (self.alpha_obs * pos_obs * pos_obs).reshape(self.pde.shape)
        rho_goal = (self.alpha_goal * pos_goal * pos_goal).reshape(self.pde.shape)

        # Solve forward 3D PDE (with small safety floor inside solver only if empty)
        rg_solve = rho_goal.copy()
        if float(np.sum(rg_solve)) < 1e-3:
            ix = int(np.argmin(np.abs(self.pde.xs - goal_xyz[0])))
            iy = int(np.argmin(np.abs(self.pde.ys - goal_xyz[1])))
            iz = int(np.argmin(np.abs(self.pde.zs - goal_xyz[2])))
            rg_solve[ix, iy, iz] = 10.0

        u_pred = self.pde.solve(rho_obs, rg_solve)
        err_u = u_pred - u_target
        loss_pde = 0.5 * float(np.mean(err_u * err_u))
        dL_du = err_u / float(self.pde.n_nodes)

        # Exact Implicit Adjoint backward through the 3D Stencil PCG PDE!
        dL_drho_obs, dL_drho_goal = self.pde.adjoint_backward(u_pred, rho_obs, rg_solve, dL_du)

        # Class-balanced compact-support boundary supervision in normalized space
        t_ro = (target_rho_obs.ravel() / self.alpha_obs)
        t_rg = (target_rho_goal.ravel() / self.alpha_goal)
        p_ro = pos_obs * pos_obs
        p_rg = pos_goal * pos_goal

        # Active boundary voxels get strong class-balanced weight so sparse 3D walls & goals lock tightly
        w_obs = np.where(t_ro > 0.05, 22.0, 2.5) / float(self.pde.n_nodes)
        w_goal = np.where(t_rg > 0.05, 55.0, 1.5) / float(self.pde.n_nodes)
        loss_bdy = 0.5 * float(np.sum(w_obs * (p_ro - t_ro) ** 2 + w_goal * (p_rg - t_rg) ** 2))

        d_raw_obs = (
            dL_drho_obs.ravel() * (2.0 * self.alpha_obs * pos_obs)
            + w_obs * (p_ro - t_ro) * (2.0 * pos_obs)
        )
        d_raw_goal = (
            dL_drho_goal.ravel() * (2.0 * self.alpha_goal * pos_goal)
            + w_goal * (p_rg - t_rg) * (2.0 * pos_goal)
        )
        # Gentle push into positive region where target is active & raw <= 0 (breaks ReLU^2 dead zone)
        dead_obs = (t_ro > 0.05) & (raw_obs <= 0.05)
        dead_goal = (t_rg > 0.05) & (raw_goal <= 0.05)
        d_raw_obs = np.where(dead_obs, d_raw_obs - 2.5 * w_obs * t_ro, d_raw_obs)
        d_raw_goal = np.where(dead_goal, d_raw_goal - 2.5 * w_goal * t_rg, d_raw_goal)
        # Keep free-space strictly negative (exact compact support rho == 0 outside obstacle/goal!)
        leak_obs = (t_ro < 1e-4) & (raw_obs > -0.22)
        leak_goal = (t_rg < 1e-4) & (raw_goal > -0.22)
        d_raw_obs = np.where(leak_obs, d_raw_obs + 1.4 * w_obs * (raw_obs + 0.22), d_raw_obs)
        d_raw_goal = np.where(leak_goal, d_raw_goal + 1.4 * w_goal * (raw_goal + 0.22), d_raw_goal)

        # SPD 3x3 Stiffness tensor K(x) loss: 0.5 * ||(K - K_target) / 60||_F^2
        L, K = self._decode_stiffness(cache.out)
        scale_k = 60.0
        dK = (K - k_targets) / (scale_k * scale_k * float(self.pde.n_nodes))
        loss_k = 0.5 * float(np.mean(((K - k_targets) / scale_k) ** 2))
        # dL_ij = 2 * (dK @ L)_ij since K = L L^T + k_min I and dK is symmetric
        dL = 2.0 * np.einsum("nij,njk->nik", dK, L)

        d_out = np.zeros_like(cache.out)
        d_out[:, 0] = d_raw_obs
        d_out[:, 1] = d_raw_goal
        d_out[:, 2] = dL[:, 0, 0] * self._sigmoid(cache.out[:, 2])
        d_out[:, 3] = dL[:, 1, 1] * self._sigmoid(cache.out[:, 3])
        d_out[:, 4] = dL[:, 2, 2] * self._sigmoid(cache.out[:, 4])
        d_out[:, 5] = dL[:, 1, 0]
        d_out[:, 6] = dL[:, 2, 0]
        d_out[:, 7] = dL[:, 2, 1]

        grads = self._backward_mlp(cache, d_out)
        self._adam_step(grads, lr=lr)
        return float(loss_pde + loss_bdy + loss_k)


def build_teacher_3d_fields(
    pde: DifferentiableHarmonicPDE3D,
    goal_xyz: np.ndarray,
    obstacles: Sequence[ObstacleBox3D],
    is_target_heavy: bool = False,
    alpha_obs: float = 3000.0,
    alpha_goal: float = 3000.0,
    goal_radius: float = 0.052,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize clean physical teacher densities, 3D harmonic u*, and SPD K*(x)."""
    pts = pde.grid_coords
    sdf, _, near_frag = box3d_sdf_and_normal(pts, obstacles)
    g_dist = np.linalg.norm(pts - goal_xyz[None, :], axis=1)

    rho_obs = np.where(sdf <= 0.012, alpha_obs, 0.0).reshape(pde.shape)
    rho_goal = np.where(g_dist <= goal_radius, alpha_goal, 0.0).reshape(pde.shape)
    if float(np.sum(rho_goal)) < 1.0:
        ix = int(np.argmin(np.abs(pde.xs - goal_xyz[0])))
        iy = int(np.argmin(np.abs(pde.ys - goal_xyz[1])))
        iz = int(np.argmin(np.abs(pde.zs - goal_xyz[2])))
        rho_goal[ix, iy, iz] = alpha_goal

    u_star = pde.solve(rho_obs, rho_goal)

    # Material-conditioned 3x3 SPD stiffness targets:
    # - Near fragile barrier (sdf < 0.09 & fragile): soft isotropic compliance (~32 N/(m/s))
    # - Heavy block pushing: crisp high translational stiffness (~105 N/(m/s))
    # - Standard free-space: balanced crisp stiffness (~72 N/(m/s))
    n = pts.shape[0]
    k_targets = np.zeros((n, 3, 3), dtype=np.float64)
    base_k = 102.0 if is_target_heavy else 74.0
    near_frag_mask = (near_frag > 0.5) & (sdf < 0.095)
    near_rigid_mask = (near_frag <= 0.5) & (sdf < 0.075)
    k_diag = np.full(n, base_k, dtype=np.float64)
    k_diag = np.where(near_rigid_mask, 52.0, k_diag)
    k_diag = np.where(near_frag_mask, 32.0, k_diag)
    k_targets[:, 0, 0] = k_diag
    k_targets[:, 1, 1] = k_diag
    k_targets[:, 2, 2] = np.where(near_frag_mask, 42.0, base_k + 8.0)
    return rho_obs, rho_goal, u_star, k_targets


def train_3d_field_predictor(
    *,
    pde: DifferentiableHarmonicPDE3D,
    demo_goals: Sequence[np.ndarray],
    epochs: int = 45,
    lr: float = 0.018,
    seed: int = 42,
) -> tuple[NeuralFieldPredictor3D, list[float]]:
    """Train NeuralFieldPredictor3D via Implicit Adjoint 3D PDE + material primitives."""
    rng = np.random.default_rng(seed)
    net = NeuralFieldPredictor3D(pde=pde, hidden_dim=24, seed=seed)

    # Build compact training scenes combining demo goals + diverse 3D barrier & material primitives
    scenes: list[tuple[np.ndarray, list[ObstacleBox3D], bool]] = []
    for g in demo_goals[:3]:
        scenes.append((np.asarray(g, dtype=np.float64), [], False))
    # Randomized 3D obstacle & material scenarios (NEVER identical to unseen test barrier!)
    scenes.extend(
        [
            (
                np.array([0.52, 0.16, 0.05], dtype=np.float64),
                [(0.52, -0.08, 0.06, 0.06, 0.025, 0.06, "fragile")],
                False,
            ),
            (
                np.array([0.44, -0.10, 0.05], dtype=np.float64),
                [(0.44, -0.22, 0.06, 0.055, 0.025, 0.06, "fragile")],
                True,
            ),
            (
                np.array([0.60, 0.18, 0.05], dtype=np.float64),
                [(0.56, 0.02, 0.06, 0.05, 0.025, 0.06, "rigid")],
                True,
            ),
            (
                np.array([0.46, -0.24, 0.08], dtype=np.float64),
                [(0.48, -0.12, 0.07, 0.07, 0.025, 0.07, "fragile")],
                False,
            ),
        ]
    )

    cached = [
        (
            g,
            obs,
            heavy,
            *build_teacher_3d_fields(
                pde, g, obs, is_target_heavy=heavy, alpha_obs=net.alpha_obs, alpha_goal=net.alpha_goal
            ),
        )
        for g, obs, heavy in scenes
    ]

    losses: list[float] = []
    for ep in range(epochs):
        order = rng.permutation(len(cached))
        ep_lr = lr * (0.975**ep)
        ep_loss = 0.0
        for idx in order:
            g, obs, heavy, t_ro, t_rg, u_star, k_star = cached[int(idx)]
            ep_loss += net.train_step(
                goal_xyz=g,
                obstacles=obs,
                is_target_heavy=heavy,
                target_rho_obs=t_ro,
                target_rho_goal=t_rg,
                u_target=u_star,
                k_targets=k_star,
                lr=ep_lr,
            )
        losses.append(ep_loss / len(cached))
    return net, losses
