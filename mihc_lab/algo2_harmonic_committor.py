"""MIHC Algorithm 2: Anisotropic Hodge-Harmonic Committor Fields.

Replaces local artificial potential fields (which stall at saddle points behind
obstacles) with the elliptic Laplace-Beltrami boundary value problem:

    div( Sigma(x) grad u(x) ) = 0   in Omega_free
    u(x) = 0                        on dOmega_goal
    u(x) = 1                        on dOmega_obs (and outer walls)

By the Elliptic Maximum Principle, a non-constant harmonic committor u(x) in [0, 1]
cannot have any local minimum or maximum in the interior of Omega_free.
Streamlines along -Sigma(x) grad u(x) escape arbitrary concave traps (U-walls,
cabinets, shelves) globally and terminate on dOmega_goal without stalling.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


class HarmonicCommittorField2D:
    """2D anisotropic elliptic Laplace-Beltrami solver using vectorized Red-Black SOR."""

    def __init__(
        self,
        *,
        bounds: tuple[tuple[float, float], tuple[float, float]],
        shape: tuple[int, int] = (45, 45),
    ) -> None:
        self.x_min, self.x_max = float(bounds[0][0]), float(bounds[0][1])
        self.y_min, self.y_max = float(bounds[1][0]), float(bounds[1][1])
        self.nx, self.ny = int(shape[0]), int(shape[1])

        self.xs = np.linspace(self.x_min, self.x_max, self.nx, dtype=np.float64)
        self.ys = np.linspace(self.y_min, self.y_max, self.ny, dtype=np.float64)
        self.hx = (self.x_max - self.x_min) / (self.nx - 1)
        self.hy = (self.y_max - self.y_min) / (self.ny - 1)

        self.u = np.ones((self.nx, self.ny), dtype=np.float64)
        self.obstacle_mask = np.zeros((self.nx, self.ny), dtype=bool)
        self.goal_mask = np.zeros((self.nx, self.ny), dtype=bool)
        self.free_mask = np.ones((self.nx, self.ny), dtype=bool)
        self.sigma = np.eye(2, dtype=np.float64)
        self.max_residual = float("inf")
        self.solve_wall_ms = 0.0

    def world_to_grid(self, pt: np.ndarray) -> tuple[float, float]:
        fx = (float(pt[0]) - self.x_min) / self.hx
        fy = (float(pt[1]) - self.y_min) / self.hy
        return fx, fy

    def solve(
        self,
        *,
        obstacle_mask: np.ndarray,
        goal_mask: np.ndarray,
        sigma_tensor: np.ndarray | None = None,
        max_iter: int = 3000,
        tol: float = 1e-7,
        omega: float = 1.82,
    ) -> float:
        """Solve div(Sigma grad u) = 0 with Dirichlet u=0 on goal, u=1 on obstacles."""
        t0 = time.perf_counter()
        if sigma_tensor is None:
            sigma = np.eye(2, dtype=np.float64)
        else:
            sigma = np.asarray(sigma_tensor, dtype=np.float64)
            sigma = 0.5 * (sigma + sigma.T)
        self.sigma = sigma

        obs = np.asarray(obstacle_mask, dtype=bool).copy()
        goal = np.asarray(goal_mask, dtype=bool).copy()
        # Outer boundary acts as reflective/repulsive wall u = 1 (except where goal touches it)
        obs[0, :] = True
        obs[-1, :] = True
        obs[:, 0] = True
        obs[:, -1] = True
        obs[goal] = False

        self.obstacle_mask = obs
        self.goal_mask = goal
        self.free_mask = ~(obs | goal)

        # Initialize smoothly between 0 and 1
        u = np.full((self.nx, self.ny), 0.5, dtype=np.float64)
        u[obs] = 1.0
        u[goal] = 0.0

        s_xx = float(sigma[0, 0]) / (self.hx**2)
        s_yy = float(sigma[1, 1]) / (self.hy**2)
        s_xy = float(sigma[0, 1]) / (2.0 * self.hx * self.hy)
        denom = 2.0 * (s_xx + s_yy)

        # Red-black checkerboard masks for interior nodes (1..nx-2, 1..ny-2)
        ii, jj = np.meshgrid(
            np.arange(1, self.nx - 1), np.arange(1, self.ny - 1), indexing="ij"
        )
        free_int = self.free_mask[1:-1, 1:-1]
        red = free_int & (((ii + jj) % 2) == 0)
        black = free_int & (((ii + jj) % 2) == 1)

        has_cross = abs(s_xy) > 1e-12
        max_res = float("inf")

        for it in range(max_iter):
            for color_mask in (red, black):
                rhs = (
                    s_xx * (u[2:, 1:-1] + u[:-2, 1:-1])
                    + s_yy * (u[1:-1, 2:] + u[1:-1, :-2])
                )
                if has_cross:
                    rhs = rhs + s_xy * (
                        u[2:, 2:] - u[2:, :-2] - u[:-2, 2:] + u[:-2, :-2]
                    )
                u_gs = rhs / denom
                u_int = u[1:-1, 1:-1]
                u_int[color_mask] = (1.0 - omega) * u_int[color_mask] + omega * u_gs[color_mask]

            if (it + 1) % 25 == 0 or it == max_iter - 1:
                res = (
                    s_xx * (u[2:, 1:-1] + u[:-2, 1:-1])
                    + s_yy * (u[1:-1, 2:] + u[1:-1, :-2])
                    - denom * u[1:-1, 1:-1]
                )
                if has_cross:
                    res = res + s_xy * (
                        u[2:, 2:] - u[2:, :-2] - u[:-2, 2:] + u[:-2, :-2]
                    )
                max_res = float(np.max(np.abs(res[free_int]))) if np.any(free_int) else 0.0
                if max_res < tol:
                    break

        self.u = u
        self.max_residual = max_res
        self.solve_wall_ms = (time.perf_counter() - t0) * 1000.0
        return max_res

    def count_interior_local_minima(self, eps: float = 1e-10) -> int:
        """Count free interior grid nodes strictly smaller than all 4 axis neighbors."""
        u = self.u
        c = u[1:-1, 1:-1]
        is_min = (
            self.free_mask[1:-1, 1:-1]
            & (c < u[2:, 1:-1] - eps)
            & (c < u[:-2, 1:-1] - eps)
            & (c < u[1:-1, 2:] - eps)
            & (c < u[1:-1, :-2] - eps)
        )
        return int(np.sum(is_min))

    def value_and_gradient(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Return bilinearly interpolated committor u(x) and grad u(x) at pt=(x,y)."""
        fx, fy = self.world_to_grid(pt)
        fx = float(np.clip(fx, 1.0, self.nx - 2.001))
        fy = float(np.clip(fy, 1.0, self.ny - 2.001))
        ix = int(np.floor(fx))
        iy = int(np.floor(fy))
        tx = fx - ix
        ty = fy - iy

        u00 = self.u[ix, iy]
        u10 = self.u[ix + 1, iy]
        u01 = self.u[ix, iy + 1]
        u11 = self.u[ix + 1, iy + 1]

        val = (
            (1 - tx) * (1 - ty) * u00
            + tx * (1 - ty) * u10
            + (1 - tx) * ty * u01
            + tx * ty * u11
        )
        du_dx = ((1 - ty) * (u10 - u00) + ty * (u11 - u01)) / self.hx
        du_dy = ((1 - tx) * (u01 - u00) + tx * (u11 - u10)) / self.hy
        return float(val), np.array([du_dx, du_dy], dtype=np.float64)

    def flow_direction(self, pt: np.ndarray) -> np.ndarray:
        """Return normalized anisotropic committor streamline -Sigma grad u / ||.||."""
        _, grad_u = self.value_and_gradient(pt)
        v = -(self.sigma @ grad_u)
        norm = float(np.linalg.norm(v))
        if norm < 1e-15:
            # Fallback to local steepest neighbor in log(1 - u) for deep corridors
            fx, fy = self.world_to_grid(pt)
            ix = int(np.clip(round(fx), 1, self.nx - 2))
            iy = int(np.clip(round(fy), 1, self.ny - 2))
            gx = (self.u[ix + 1, iy] - self.u[ix - 1, iy]) / (2.0 * self.hx)
            gy = (self.u[ix, iy + 1] - self.u[ix, iy - 1]) / (2.0 * self.hy)
            v = -(self.sigma @ np.array([gx, gy], dtype=np.float64))
            norm = float(np.linalg.norm(v))
        return v / max(norm, 1e-15)

    def is_in_obstacle(self, pt: np.ndarray) -> bool:
        fx, fy = self.world_to_grid(pt)
        ix = int(np.clip(round(fx), 0, self.nx - 1))
        iy = int(np.clip(round(fy), 0, self.ny - 1))
        return bool(self.obstacle_mask[ix, iy])

    def obstacle_clearance(self, pt: np.ndarray) -> float:
        """Euclidean distance from pt to nearest obstacle grid center."""
        obs_idx = np.argwhere(self.obstacle_mask)
        if len(obs_idx) == 0:
            return float("inf")
        obs_pts = np.column_stack([self.xs[obs_idx[:, 0]], self.ys[obs_idx[:, 1]]])
        dists = np.linalg.norm(obs_pts - pt[None, :], axis=1)
        return float(np.min(dists))


@dataclass
class UTrapComparisonResult:
    """Head-to-head result: Harmonic Committor vs Artificial Potential Field in U-trap."""

    field: HarmonicCommittorField2D
    start: np.ndarray
    goal: np.ndarray
    harmonic_path: np.ndarray
    pf_path: np.ndarray
    harmonic_reached_goal: bool
    potential_field_reached_goal: bool
    harmonic_final_dist: float
    pf_final_dist: float
    harmonic_min_obstacle_clearance: float
    interior_local_minima_count: int
    max_pde_residual: float
    solve_wall_ms: float


def run_u_trap_comparison() -> UTrapComparisonResult:
    """Compare Harmonic Committor Field vs classical Artificial Potential Field in a U-cabinet."""
    field = HarmonicCommittorField2D(bounds=((0.0, 1.0), (0.0, 1.0)), shape=(45, 45))
    X, Y = np.meshgrid(field.xs, field.ys, indexing="ij")

    # U-shaped cabinet pocket opening to the left, goal directly behind the back wall
    back_wall = (X >= 0.48) & (X <= 0.54) & (Y >= 0.24) & (Y <= 0.76)
    top_wall = (X >= 0.24) & (X <= 0.54) & (Y >= 0.70) & (Y <= 0.76)
    bot_wall = (X >= 0.24) & (X <= 0.54) & (Y >= 0.24) & (Y <= 0.30)
    obs_mask = back_wall | top_wall | bot_wall

    start = np.array([0.36, 0.50], dtype=np.float64)
    goal = np.array([0.80, 0.50], dtype=np.float64)
    goal_mask = ((X - goal[0]) ** 2 + (Y - goal[1]) ** 2) <= (0.045**2)

    field.solve(obstacle_mask=obs_mask, goal_mask=goal_mask, max_iter=3500, tol=1e-7)

    # 1. Roll out Harmonic Committor streamline
    step_len = 0.012
    h_pts = [start.copy()]
    cur = start.copy()
    h_reached = False
    for _ in range(260):
        if float(np.linalg.norm(cur - goal)) < 0.05:
            h_reached = True
            break
        d = field.flow_direction(cur)
        cur = cur + step_len * d
        h_pts.append(cur.copy())
    harmonic_path = np.array(h_pts, dtype=np.float64)

    # 2. Roll out classical Artificial Potential Field: -grad(Phi_att + B_obs)
    obs_idx = np.argwhere(obs_mask)
    obs_pts = np.column_stack([field.xs[obs_idx[:, 0]], field.ys[obs_idx[:, 1]]])
    pf_pts = [start.copy()]
    cur_pf = start.copy()
    pf_reached = False
    rep_radius = 0.14
    for _ in range(260):
        if float(np.linalg.norm(cur_pf - goal)) < 0.05:
            pf_reached = True
            break
        f_att = 6.0 * (goal - cur_pf)
        diffs = cur_pf[None, :] - obs_pts
        dists = np.linalg.norm(diffs, axis=1)
        idx_near = dists < rep_radius
        f_rep = np.zeros(2, dtype=np.float64)
        if np.any(idx_near):
            d_near = np.maximum(dists[idx_near], 1e-3)
            mag = 0.04 * (1.0 / d_near - 1.0 / rep_radius) / (d_near**2)
            f_rep = np.sum((mag / d_near)[:, None] * diffs[idx_near], axis=0)
        f_tot = f_att + f_rep
        norm = float(np.linalg.norm(f_tot))
        if norm > 1e-9:
            cur_pf = cur_pf + min(step_len, 0.008 * norm) * (f_tot / norm)
        pf_pts.append(cur_pf.copy())
    pf_path = np.array(pf_pts, dtype=np.float64)

    # Minimum obstacle clearance along harmonic path (excluding interior of outer frame)
    inner_obs_pts = obs_pts
    min_clear = min(
        float(np.min(np.linalg.norm(inner_obs_pts - p[None, :], axis=1)))
        for p in harmonic_path
    )

    return UTrapComparisonResult(
        field=field,
        start=start,
        goal=goal,
        harmonic_path=harmonic_path,
        pf_path=pf_path,
        harmonic_reached_goal=h_reached,
        potential_field_reached_goal=pf_reached,
        harmonic_final_dist=float(np.linalg.norm(harmonic_path[-1] - goal)),
        pf_final_dist=float(np.linalg.norm(pf_path[-1] - goal)),
        harmonic_min_obstacle_clearance=min_clear,
        interior_local_minima_count=field.count_interior_local_minima(),
        max_pde_residual=field.max_residual,
        solve_wall_ms=field.solve_wall_ms,
    )
