"""Differentiable Soft-Dirichlet Harmonic PDE + Neural Impedance-Field Predictor.

Implements exact Implicit Function Theorem (Adjoint) differentiation through the
anisotropic elliptic committor PDE:

    -div( Sigma grad u ) + alpha_obs * obs(x) * (u - 1)
                         + alpha_goal * goal(x) * u = 0

Because the discrete operator A = L_Sigma + diag(alpha_obs*obs + alpha_goal*goal + wall)
is a strictly symmetric positive-definite M-matrix:
  - u(x) obeys the discrete Maximum Principle (0 <= u <= 1, zero unintended interior traps)
  - Backward gradients dL/d(obs) and dL/d(goal) require ONE symmetric adjoint solve:
        A lambda = dL/du
        dL/d(obs)  =  alpha_obs  * lambda * (1 - u)
        dL/d(goal) = -alpha_goal * lambda * u

NeuralFieldPredictor is a compact trainable MLP mapping local scene/clutter
invariants to both:
  - Sink/source boundary densities (obs_density, goal_density) -> harmonic committor u(x)
  - Cholesky-parameterized SPD stiffness tensor K(x) = L(x) L(x)^T + k_min I
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

# Obstacle tuple format: (cx, cy, hx, hy) axis-aligned box in 2D tabletop workspace
ObstacleBox = tuple[float, float, float, float]


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def box_sdf_and_normal(
    pts: np.ndarray, obstacles: Sequence[ObstacleBox]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed distance and outward unit normal to nearest obstacle box.

    Args:
        pts: Array of shape (N, 2).
        obstacles: Sequence of (cx, cy, hx, hy) boxes.

    Returns:
        (sdf of shape (N,), normals of shape (N, 2))
    """
    n = pts.shape[0]
    if not obstacles:
        return np.full(n, 1.0, dtype=np.float64), np.zeros((n, 2), dtype=np.float64)

    best_sdf = np.full(n, np.inf, dtype=np.float64)
    best_norm = np.zeros((n, 2), dtype=np.float64)

    for cx, cy, hx, hy in obstacles:
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        qx = np.abs(dx) - hx
        qy = np.abs(dy) - hy

        out_x = np.maximum(qx, 0.0)
        out_y = np.maximum(qy, 0.0)
        out_dist = np.hypot(out_x, out_y)
        in_dist = np.minimum(np.maximum(qx, qy), 0.0)
        sdf = out_dist + in_dist

        # Outward normal
        nx = np.where(out_dist > 1e-9, np.sign(dx) * out_x / np.maximum(out_dist, 1e-9), 0.0)
        ny = np.where(out_dist > 1e-9, np.sign(dy) * out_y / np.maximum(out_dist, 1e-9), 0.0)
        inside = out_dist <= 1e-9
        if np.any(inside):
            choose_x = qx[inside] >= qy[inside]
            nx_in = np.where(choose_x, np.where(dx[inside] >= 0.0, 1.0, -1.0), 0.0)
            ny_in = np.where(~choose_x, np.where(dy[inside] >= 0.0, 1.0, -1.0), 0.0)
            nx[inside] = nx_in
            ny[inside] = ny_in

        better = sdf < best_sdf
        best_sdf[better] = sdf[better]
        best_norm[better, 0] = nx[better]
        best_norm[better, 1] = ny[better]

    return best_sdf, best_norm


class DifferentiableHarmonicPDE2D:
    """Exact SPD M-matrix finite-volume harmonic PDE with Implicit Adjoint backward."""

    def __init__(
        self,
        *,
        bounds: tuple[tuple[float, float], tuple[float, float]],
        shape: tuple[int, int] = (29, 19),
        sigma_diag: tuple[float, float] = (1.0, 5.5),
        alpha_obs: float = 800.0,
        alpha_goal: float = 800.0,
        wall_penalty: float = 400.0,
    ) -> None:
        self.x_min, self.x_max = float(bounds[0][0]), float(bounds[0][1])
        self.y_min, self.y_max = float(bounds[1][0]), float(bounds[1][1])
        self.nx, self.ny = int(shape[0]), int(shape[1])
        self.shape = (self.nx, self.ny)
        self.n_nodes = self.nx * self.ny

        self.xs = np.linspace(self.x_min, self.x_max, self.nx, dtype=np.float64)
        self.ys = np.linspace(self.y_min, self.y_max, self.ny, dtype=np.float64)
        self.hx = (self.x_max - self.x_min) / (self.nx - 1)
        self.hy = (self.y_max - self.y_min) / (self.ny - 1)

        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.grid_pts = np.column_stack([X.ravel(), Y.ravel()])  # (n_nodes, 2)

        self.sigma_diag = np.array(sigma_diag, dtype=np.float64)
        self.alpha_obs = float(alpha_obs)
        self.alpha_goal = float(alpha_goal)

        # Build exact symmetric finite-volume anisotropic Laplacian L_Sigma
        L = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float64)
        wx = self.sigma_diag[0] / (self.hx**2)
        wy = self.sigma_diag[1] / (self.hy**2)

        for i in range(self.nx):
            for j in range(self.ny):
                p = i * self.ny + j
                if i + 1 < self.nx:
                    q = (i + 1) * self.ny + j
                    L[p, p] += wx
                    L[q, q] += wx
                    L[p, q] -= wx
                    L[q, p] -= wx
                if j + 1 < self.ny:
                    q = i * self.ny + (j + 1)
                    L[p, p] += wy
                    L[q, q] += wy
                    L[p, q] -= wy
                    L[q, p] -= wy

        self._L = L

        # Soft outer-border repulsion u -> 1 on boundary frame
        wall = np.zeros((self.nx, self.ny), dtype=np.float64)
        wall[0, :] = wall_penalty
        wall[-1, :] = wall_penalty
        wall[:, 0] = wall_penalty
        wall[:, -1] = wall_penalty
        self._wall = wall.ravel()

    def _assemble_system(
        self, obs_density: np.ndarray, goal_density: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        d_obs = self.alpha_obs * obs_density.ravel()
        d_goal = self.alpha_goal * goal_density.ravel()
        A = self._L.copy()
        idx = np.arange(self.n_nodes)
        A[idx, idx] += d_obs + d_goal + self._wall
        b = d_obs + self._wall
        return A, b

    def solve(
        self, *, obs_density: np.ndarray, goal_density: np.ndarray
    ) -> np.ndarray:
        """Solve A(obs, goal) u = b(obs) for the harmonic committor u in [0, 1]."""
        A, b = self._assemble_system(obs_density, goal_density)
        u_flat = np.linalg.solve(A, b)
        return u_flat.reshape(self.shape)

    def adjoint_backward(
        self,
        *,
        u: np.ndarray,
        obs_density: np.ndarray,
        goal_density: np.ndarray,
        grad_u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Implicit Function Theorem adjoint gradient (dL/d_obs, dL/d_goal)."""
        A, _ = self._assemble_system(obs_density, goal_density)
        lam = np.linalg.solve(A, grad_u.ravel())  # A is symmetric (A^T = A)
        u_flat = u.ravel()

        grad_obs = (self.alpha_obs * lam * (1.0 - u_flat)).reshape(self.shape)
        grad_goal = (-self.alpha_goal * lam * u_flat).reshape(self.shape)
        return grad_obs, grad_goal

    def flow_direction_and_grad_u_weights(
        self, u: np.ndarray, pt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, float, float]]]:
        """Return (-Sigma grad u, unit_flow, bilinear grid stencil for exact backprop)."""
        fx = float(np.clip((pt[0] - self.x_min) / self.hx, 0.0, self.nx - 1.001))
        fy = float(np.clip((pt[1] - self.y_min) / self.hy, 0.0, self.ny - 1.001))
        ix = int(np.floor(fx))
        iy = int(np.floor(fy))
        tx = fx - ix
        ty = fy - iy

        u00 = u[ix, iy]
        u10 = u[ix + 1, iy]
        u01 = u[ix, iy + 1]
        u11 = u[ix + 1, iy + 1]

        du_dx = ((1.0 - ty) * (u10 - u00) + ty * (u11 - u01)) / self.hx
        du_dy = ((1.0 - tx) * (u01 - u00) + tx * (u11 - u10)) / self.hy

        # v = -Sigma grad u
        vx = -self.sigma_diag[0] * du_dx
        vy = -self.sigma_diag[1] * du_dy
        v = np.array([vx, vy], dtype=np.float64)
        norm = float(np.linalg.norm(v)) + 1e-12
        unit_v = v / norm

        # Linear coefficients: (ix, iy, dvx/du, dvy/du)
        sx = -self.sigma_diag[0] / self.hx
        sy = -self.sigma_diag[1] / self.hy
        stencil = [
            (ix, iy, sx * (-(1.0 - ty)), sy * (-(1.0 - tx))),
            (ix + 1, iy, sx * (1.0 - ty), sy * (-tx)),
            (ix, iy + 1, sx * (-ty), sy * (1.0 - tx)),
            (ix + 1, iy + 1, sx * ty, sy * tx),
        ]
        return v, unit_v, stencil

    def flow_direction(self, u: np.ndarray, pt: np.ndarray) -> np.ndarray:
        """Fast query of normalized anisotropic harmonic streamline -Sigma grad u / ||.||."""
        _, unit_v, _ = self.flow_direction_and_grad_u_weights(u, pt)
        return unit_v


class NeuralFieldPredictor:
    """Compact trainable MLP predicting VMFL density fields rho(x) & SPD stiffness K(x).

    Trained end-to-end through DifferentiableHarmonicPDE2D via Implicit Adjoint
    gradients using Adam optimization in pure NumPy.
    """

    def __init__(
        self,
        *,
        pde: DifferentiableHarmonicPDE2D,
        hidden_dim: int = 32,
        k_min: float = 8.0,
        seed: int = 42,
    ) -> None:
        self.pde = pde
        self.in_dim = 6  # [dx_goal, dy_goal, dist_goal, sdf_obs, n_obs_x, n_obs_y]
        self.hidden_dim = hidden_dim
        self.out_dim = 5  # [obs_logit, goal_logit, l11_raw, l21_raw, l22_raw]
        self.k_min = float(k_min)

        rng = np.random.default_rng(seed)
        s1 = np.sqrt(2.0 / self.in_dim)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, s1 * 0.5, size=(self.in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, s2 * 0.5, size=(hidden_dim, hidden_dim)),
            "b2": np.zeros(hidden_dim, dtype=np.float64),
            "W3": rng.normal(0.0, 0.15, size=(hidden_dim, self.out_dim)),
            "b3": np.array([0.2, 0.2, 4.0, 0.0, 4.0], dtype=np.float64),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    @property
    def memory_bytes_f32(self) -> int:
        return self.num_parameters * 4

    def build_features(
        self,
        pts: np.ndarray,
        *,
        goal_xy: np.ndarray,
        obstacles: Sequence[ObstacleBox],
    ) -> np.ndarray:
        """Build 6D translation/clutter-aware geometric feature vectors for points (N, 2)."""
        diff_g = (pts - goal_xy[None, :]) * 2.0
        dist_g = np.linalg.norm(pts - goal_xy[None, :], axis=1, keepdims=True)
        dist_feat = np.clip((dist_g - 0.07) * 6.0, -3.0, 3.0)
        sdf, normals = box_sdf_and_normal(pts, obstacles)
        # Scale SDF cleanly to O(1) across the obstacle boundary for sharp tanh transitions
        sdf_feat = np.clip(sdf * 12.0, -3.0, 3.0)[:, None]
        return np.hstack([diff_g, dist_feat, sdf_feat, normals])

    def _forward_mlp(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.tanh(X @ self.params["W1"] + self.params["b1"])
        h2 = np.tanh(h1 @ self.params["W2"] + self.params["b2"])
        out = h2 @ self.params["W3"] + self.params["b3"]
        return out, (X, h1, h2)

    def _backward_mlp(
        self,
        grad_out: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> dict[str, np.ndarray]:
        X, h1, h2 = cache
        gW3 = h2.T @ grad_out
        gb3 = np.sum(grad_out, axis=0)

        gh2 = grad_out @ self.params["W3"].T
        gz2 = gh2 * (1.0 - h2**2)
        gW2 = h1.T @ gz2
        gb2 = np.sum(gz2, axis=0)

        gh1 = gz2 @ self.params["W2"].T
        gz1 = gh1 * (1.0 - h1**2)
        gW1 = X.T @ gz1
        gb1 = np.sum(gz1, axis=0)

        return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}

    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, weight_decay: float = 1e-4) -> None:
        if lr <= 0.0:
            return
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            g_clip = np.clip(g, -20.0, 20.0)
            if k.startswith("W"):
                g_clip = g_clip + weight_decay * self.params[k]
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g_clip
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g_clip**2)
            m_hat = self._m[k] / (1.0 - beta1**self._t)
            v_hat = self._v[k] / (1.0 - beta2**self._t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict_density_fields(
        self,
        *,
        goal_xy: np.ndarray,
        obstacles: Sequence[ObstacleBox],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict compactly supported (obs_density, goal_density, committor_u).

        Uses C^1 ReLU^2 activation so free space has EXACT zero sink/source
        leakage, preserving the Elliptic Maximum Principle everywhere!
        """
        X = self.build_features(self.pde.grid_pts, goal_xy=goal_xy, obstacles=obstacles)
        out, _ = self._forward_mlp(X)
        obs_density = (np.maximum(0.0, out[:, 0]) ** 2).reshape(self.pde.shape)
        goal_density = (np.maximum(0.0, out[:, 1]) ** 2).reshape(self.pde.shape)
        u = self.pde.solve(obs_density=obs_density, goal_density=goal_density)
        return obs_density, goal_density, u

    def _cholesky_stiffness_from_raw(self, raw3: np.ndarray) -> np.ndarray:
        """Map 3 unconstrained scalars -> guaranteed SPD 2x2 stiffness tensor K(x)."""
        l11 = float(_softplus(raw3[0]))
        l21 = float(raw3[1])
        l22 = float(_softplus(raw3[2]))
        L = np.array([[l11, 0.0], [l21, l22]], dtype=np.float64)
        return L @ L.T + self.k_min * np.eye(2, dtype=np.float64)

    def predict_stiffness(
        self,
        *,
        pt: np.ndarray,
        goal_xy: np.ndarray,
        obstacles: Sequence[ObstacleBox],
    ) -> np.ndarray:
        """Predict spatially varying SPD impedance stiffness tensor K(x) in R^{2x2}."""
        X = self.build_features(pt[None, :], goal_xy=goal_xy, obstacles=obstacles)
        out, _ = self._forward_mlp(X)
        return self._cholesky_stiffness_from_raw(out[0, 2:5])

    def action_residual_step(
        self,
        *,
        goal_xy: np.ndarray,
        obstacles: Sequence[ObstacleBox],
        sample_pts: np.ndarray,
        desired_dirs: np.ndarray,
        lr: float = 1e-2,
        stiffness_targets: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> float:
        """One end-to-end VMFL training step backpropagating through the Harmonic PDE!

        Minimizes:
          - Hamiltonian Action-Residual cosine loss aligning -Sigma grad u(x) with
            clean minimum-action inverse-measure directions d*(x)
          - Boundary-sparsity regularization keeping obs/goal densities sharp
          - Optional SPD Cholesky stiffness supervision (soft perpendicular to clutter,
            stiff along push direction)
        """
        X_grid = self.build_features(self.pde.grid_pts, goal_xy=goal_xy, obstacles=obstacles)
        out_grid, cache_grid = self._forward_mlp(X_grid)

        obs_raw = out_grid[:, 0]
        goal_raw = out_grid[:, 1]
        relu_obs = np.maximum(0.0, obs_raw)
        relu_goal = np.maximum(0.0, goal_raw)
        obs_density = (relu_obs**2).reshape(self.pde.shape)
        goal_density = (relu_goal**2).reshape(self.pde.shape)

        u = self.pde.solve(obs_density=obs_density, goal_density=goal_density)

        # Accumulate Hamiltonian action-residual alignment loss & dL/du
        n_pts = sample_pts.shape[0]
        grad_u = np.zeros(self.pde.shape, dtype=np.float64)
        action_loss = 0.0

        for k in range(n_pts):
            v, unit_v, stencil = self.pde.flow_direction_and_grad_u_weights(u, sample_pts[k])
            d_star = desired_dirs[k]
            cos_sim = float(np.dot(unit_v, d_star))
            action_loss += (1.0 - cos_sim) / n_pts

            # d(1 - (v . d*) / ||v||) / dv = -(d* - (unit_v . d*) unit_v) / ||v||
            norm_v = float(np.linalg.norm(v)) + 1e-12
            gv = -(d_star - cos_sim * unit_v) / (norm_v * n_pts)
            for ix, iy, dvx_du, dvy_du in stencil:
                grad_u[ix, iy] += gv[0] * dvx_du + gv[1] * dvy_du

        # Exact Implicit Adjoint solve through the Harmonic PDE!
        grad_obs, grad_goal = self.pde.adjoint_backward(
            u=u, obs_density=obs_density, goal_density=goal_density, grad_u=grad_u
        )

        # Class-balanced boundary supervision + leaky raw logit pull so zeroed neurons stay alive
        sdf_raw, _ = box_sdf_and_normal(self.pde.grid_pts, obstacles)
        sdf_grid = sdf_raw.reshape(self.pde.shape)
        dist_g_grid = np.linalg.norm(
            self.pde.grid_pts - goal_xy[None, :], axis=1
        ).reshape(self.pde.shape)
        obs_prior = np.where(sdf_grid <= 0.010, 4.0, 0.0)
        goal_prior = np.where(dist_g_grid <= 0.065, 4.0, 0.0)

        w_obs_cell = np.where(obs_prior > 0.0, 12.0, 1.0)
        w_goal_cell = np.where(goal_prior > 0.0, 12.0, 1.0)
        w_prior = 0.40
        prior_loss = w_prior * float(
            np.mean(
                w_obs_cell * (obs_density - obs_prior) ** 2
                + w_goal_cell * (goal_density - goal_prior) ** 2
            )
        )
        grad_obs += (2.0 * w_prior / self.pde.n_nodes) * w_obs_cell * (obs_density - obs_prior)
        grad_goal += (2.0 * w_prior / self.pde.n_nodes) * w_goal_cell * (goal_density - goal_prior)

        # Smooth raw-logit margin supervision so positive cells wake up cleanly from ReLU=0
        obs_logit_target = np.where(obs_prior > 0.0, 2.0, -1.0).ravel()
        goal_logit_target = np.where(goal_prior > 0.0, 2.0, -1.0).ravel()
        w_logit = 0.25 / self.pde.n_nodes

        grad_out_grid = np.zeros_like(out_grid)
        grad_out_grid[:, 0] = (
            grad_obs.ravel() * (2.0 * relu_obs)
            + w_logit * w_obs_cell.ravel() * (obs_raw - obs_logit_target)
        )
        grad_out_grid[:, 1] = (
            grad_goal.ravel() * (2.0 * relu_goal)
            + w_logit * w_goal_cell.ravel() * (goal_raw - goal_logit_target)
        )
        grads = self._backward_mlp(grad_out_grid, cache_grid)

        stiff_loss = 0.0
        if stiffness_targets is not None:
            pts_k, K_targ = stiffness_targets
            X_k = self.build_features(pts_k, goal_xy=goal_xy, obstacles=obstacles)
            out_k, cache_k = self._forward_mlp(X_k)
            nk = pts_k.shape[0]
            grad_out_k = np.zeros_like(out_k)
            for i in range(nk):
                raw3 = out_k[i, 2:5]
                l11 = float(_softplus(raw3[0]))
                l21 = float(raw3[1])
                l22 = float(_softplus(raw3[2]))
                L = np.array([[l11, 0.0], [l21, l22]], dtype=np.float64)
                K_pred = L @ L.T + self.k_min * np.eye(2)
                diff_K = (K_pred - K_targ[i]) / 40.0  # scale to O(1)
                stiff_loss += 0.5 * float(np.sum(diff_K**2)) / nk

                # dL / dL_chol = 2 * g_K @ L_chol
                gK = diff_K / (40.0 * nk)
                gL = (gK + gK.T) @ L
                grad_out_k[i, 2] = gL[0, 0] * float(_sigmoid(raw3[0]))
                grad_out_k[i, 3] = gL[1, 0]
                grad_out_k[i, 4] = gL[1, 1] * float(_sigmoid(raw3[2]))

            grads_k = self._backward_mlp(grad_out_k, cache_k)
            for k_name in grads:
                grads[k_name] = grads[k_name] + grads_k[k_name]

        self._adam_step(grads, lr=lr)
        return float(action_loss + prior_loss + stiff_loss)
