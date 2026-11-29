"""MIHC Algorithm 3: Spectral Fused Gromov-Wasserstein (FGW) Optimal Transport.

Maps canonical task affordances (e.g., handle, rim, push-face) directly onto
unseen raw 3D point clouds under arbitrary SO(3) rotation, translation, sensor
noise, and partial occlusion—with zero neural networks and zero training data:

    pi* = argmin_{pi in Pi(nu_X, nu_Y)}
            sum_{i,j,k,l} |d_X(x_i, x_k) - d_Y(y_j, y_l)|^2 pi_{ij} pi_{kl}
            + lambda * sum_{i,j} c_curv(x_i, y_j) pi_{ij}

where d_X, d_Y are intrinsic k-NN geodesic surface distances and c_curv matches
SE(3)-invariant local surface curvature and geodesic eccentricity descriptors.
The transported affordance region directly defines the Dirichlet goal manifold
dOmega_goal for the Harmonic Committor Field (MIHC Algorithm 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


def compute_geodesic_distance_matrix(points: np.ndarray, k_neighbors: int = 8) -> np.ndarray:
    """Compute intrinsic geodesic surface distances via k-NN graph + Floyd-Warshall."""
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    diff = pts[:, None, :] - pts[None, :, :]
    euclid = np.linalg.norm(diff, axis=2)

    # Build symmetric k-NN adjacency matrix
    k = min(k_neighbors, n - 1)
    dist = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(dist, 0.0)
    nbr_idx = np.argsort(euclid, axis=1)[:, 1 : k + 1]
    row_idx = np.repeat(np.arange(n), k)
    col_idx = nbr_idx.reshape(-1)
    edge_w = euclid[row_idx, col_idx]
    dist[row_idx, col_idx] = edge_w
    dist[col_idx, row_idx] = edge_w

    # Vectorized Floyd-Warshall all-pairs shortest paths
    for mid in range(n):
        cand = dist[:, mid : mid + 1] + dist[mid : mid + 1, :]
        np.minimum(dist, cand, out=dist)

    # Bridge disconnected components gracefully if heavy occlusion split the graph
    if not np.all(np.isfinite(dist)):
        # Connect each infinite pair using Euclidean fallback scaled conservatively
        inf_mask = ~np.isfinite(dist)
        dist[inf_mask] = euclid[inf_mask] * 1.5
        for mid in range(n):
            cand = dist[:, mid : mid + 1] + dist[mid : mid + 1, :]
            np.minimum(dist, cand, out=dist)

    return dist


def compute_intrinsic_curvature_features(
    points: np.ndarray,
    geodesic_dist: np.ndarray,
    k_curv: int = 10,
) -> np.ndarray:
    """Compute SE(3)-invariant per-point intrinsic surface descriptors in R^3.

    Features per point:
      0. Surface variation lambda_0 / (lambda_0 + lambda_1 + lambda_2)
      1. Linearity (lambda_2 - lambda_1) / lambda_2  (high on handles/edges)
      2. Normalized mean geodesic eccentricity (invariant to rigid transforms)
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    diff = pts[:, None, :] - pts[None, :, :]
    euclid = np.linalg.norm(diff, axis=2)
    k = min(k_curv, n - 1)

    feats = np.zeros((n, 3), dtype=np.float64)
    diam = max(float(np.max(geodesic_dist)), 1e-9)

    for i in range(n):
        idx = np.argsort(euclid[i])[1 : k + 1]
        nbrs = pts[idx] - np.mean(pts[idx], axis=0, keepdims=True)
        cov = (nbrs.T @ nbrs) / max(k - 1, 1)
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)  # sorted: l0 <= l1 <= l2
        s = float(np.sum(eigvals)) + 1e-12
        surf_var = float(eigvals[0]) / s
        linearity = float(eigvals[2] - eigvals[1]) / (float(eigvals[2]) + 1e-12)
        ecc = float(np.mean(geodesic_dist[i])) / diam
        feats[i] = (surf_var, linearity, ecc)

    # Normalize each channel to unit scale for balanced curvature cost
    std = np.std(feats, axis=0) + 1e-6
    return (feats - np.mean(feats, axis=0)) / std


def sinkhorn_log_stabilized(
    cost: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """Fast Sinkhorn-Knopp solver with automatic log-domain fallback on underflow."""
    eps = max(epsilon, 1e-6)
    c_shift = cost - float(np.min(cost))
    K = np.exp(-c_shift / eps)

    # Fast standard-domain Sinkhorn when Gibbs kernel is well-conditioned
    if float(np.min(K.sum(axis=1))) > 1e-30 and float(np.min(K.sum(axis=0))) > 1e-30:
        u = np.ones_like(a)
        v = np.ones_like(b)
        for it in range(max_iter):
            Kv = K @ v
            if np.any(Kv <= 1e-300):
                break
            u = a / Kv
            Ktu = K.T @ u
            if np.any(Ktu <= 1e-300):
                break
            v = b / Ktu
            if (it + 1) % 10 == 0:
                row_err = float(np.max(np.abs(u * (K @ v) - a)))
                if row_err < tol:
                    return (u[:, None] * K) * v[None, :]
        else:
            return (u[:, None] * K) * v[None, :]

    # Log-domain stabilized fallback for extreme sharpness
    log_a = np.log(np.maximum(a, 1e-30))
    log_b = np.log(np.maximum(b, 1e-30))
    log_K = -c_shift / eps
    f = np.zeros_like(a)
    g = np.zeros_like(b)
    for it in range(max_iter):
        M_row = log_K + g[None, :]
        m_r = np.max(M_row, axis=1)
        f_new = log_a - (m_r + np.log(np.sum(np.exp(M_row - m_r[:, None]), axis=1)))
        M_col = log_K + f_new[:, None]
        m_c = np.max(M_col, axis=0)
        g_new = log_b - (m_c + np.log(np.sum(np.exp(M_col - m_c[None, :]), axis=0)))
        if (it + 1) % 10 == 0:
            err = max(float(np.max(np.abs(f_new - f))), float(np.max(np.abs(g_new - g))))
            f, g = f_new, g_new
            if err < tol:
                break
        else:
            f, g = f_new, g_new
    return np.exp(log_K + f[:, None] + g[None, :])


def solve_fused_gromov_wasserstein(
    C_scene: np.ndarray,
    C_template: np.ndarray,
    M_curv: np.ndarray,
    *,
    nu_scene: np.ndarray | None = None,
    nu_template: np.ndarray | None = None,
    lam: float = 0.35,
    epsilon: float = 0.03,
    n_outer: int = 18,
) -> tuple[np.ndarray, float]:
    """Solve Fused Gromov-Wasserstein OT via entropic mirror descent (Peyré et al. 2016).

    Minimizes:
        <L(pi), pi> + lam * <M_curv, pi>
    where L(pi) = (C1^2 nu1) 1^T + 1 (C2^2 nu2)^T - 2 C1 pi C2^T.

    Returns:
        (transport_plan_pi, final_fgw_objective)
    """
    n = C_scene.shape[0]
    m = C_template.shape[0]
    p = np.full(n, 1.0 / n, dtype=np.float64) if nu_scene is None else np.asarray(nu_scene, dtype=np.float64)
    q = np.full(m, 1.0 / m, dtype=np.float64) if nu_template is None else np.asarray(nu_template, dtype=np.float64)

    # Scale distance matrices by diameter so GW & curvature terms are O(1)
    scale = max(float(np.max(C_scene)), float(np.max(C_template)), 1e-9)
    C1 = C_scene / scale
    C2 = C_template / scale
    M_norm = M_curv / max(float(np.mean(M_curv)), 1e-9)

    const_C = (C1**2 @ p)[:, None] + (C2**2 @ q)[None, :]

    # Initialize from intrinsic curvature Sinkhorn plan (strong convex basin)
    pi = sinkhorn_log_stabilized(lam * M_norm, p, q, epsilon=max(epsilon * 3.0, 0.08), max_iter=120, tol=1e-5)

    for _ in range(n_outer):
        L_pi = const_C - 2.0 * (C1 @ pi @ C2.T)
        grad_cost = 2.0 * L_pi + lam * M_norm
        # Mirror-descent / damped Sinkhorn step with early stopping on plan convergence
        pi_cand = sinkhorn_log_stabilized(grad_cost, p, q, epsilon=epsilon, max_iter=150, tol=1e-5)
        pi_next = 0.65 * pi_cand + 0.35 * pi
        if float(np.max(np.abs(pi_next - pi))) < 1e-4:
            pi = pi_next
            break
        pi = pi_next

    L_final = const_C - 2.0 * (C1 @ pi @ C2.T)
    fgw_cost = float(np.sum(L_final * pi) + lam * np.sum(M_norm * pi))
    return pi, fgw_cost


def make_canonical_mug_point_cloud() -> tuple[np.ndarray, np.ndarray]:
    """Generate a canonical 3D mug (body + curved side handle) with handle affordance mask."""
    pts: list[np.ndarray] = []
    is_handle: list[bool] = []

    # Cylindrical mug body (radius 0.045 m, height 0.11 m): 4 rings x 12 points = 48 pts
    radius = 0.045
    for z in np.linspace(0.0, 0.11, 4):
        for theta in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
            pts.append(np.array([radius * np.cos(theta), radius * np.sin(theta), z]))
            is_handle.append(False)

    # Curved D-shaped side handle protruding along +X: 14 points (distinct curvature + eccentricity)
    for phi in np.linspace(-0.45 * np.pi, 0.45 * np.pi, 14):
        x = radius + 0.042 * np.cos(phi)
        y = 0.0
        z = 0.055 + 0.036 * np.sin(phi)
        pts.append(np.array([x, y, z]))
        is_handle.append(True)

    return np.array(pts, dtype=np.float64), np.array(is_handle, dtype=bool)


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniformly random 3D rotation matrix R in SO(3) via QR decomposition."""
    A = rng.normal(size=(3, 3))
    Q, R_mat = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R_mat)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


@dataclass
class FGWAffordanceResult:
    """Verification result for zero-shot 3D affordance localization via FGW."""

    scene_points: np.ndarray
    template_points: np.ndarray
    transport_plan: np.ndarray
    nu_scene: np.ndarray
    nu_template: np.ndarray
    scene_affordance_weights: np.ndarray
    true_affordance_centroid: np.ndarray
    predicted_affordance_centroid: np.ndarray
    affordance_centroid_error_m: float
    fgw_objective: float
    fgw_wall_ms: float
    rotation_matrix: np.ndarray


def run_fgw_affordance_benchmark(
    *,
    occlusion_fraction: float = 0.20,
    noise_std: float = 0.002,
    seed: int = 11,
) -> FGWAffordanceResult:
    """Test zero-shot FGW handle localization under random SO(3) pose + noise + occlusion."""
    rng = np.random.default_rng(seed)
    template_pts, handle_mask = make_canonical_mug_point_cloud()

    # Apply arbitrary 3D rotation + translation + depth noise
    R = random_rotation_matrix(rng)
    translation = np.array([0.45, -0.18, 0.08], dtype=np.float64)
    full_scene = (template_pts @ R.T) + translation[None, :]
    true_handle_centroid = np.mean(full_scene[handle_mask], axis=0)

    # Simulate partial camera occlusion: drop back-facing body points opposite handle
    n_drop = int(round(occlusion_fraction * len(template_pts)))
    body_indices = np.where(~handle_mask)[0]
    # Drop the points farthest along -X in canonical frame (back of mug occluded from camera)
    back_order = body_indices[np.argsort(template_pts[body_indices, 0])]
    drop_set = set(back_order[:n_drop].tolist())
    keep_idx = np.array([i for i in range(len(template_pts)) if i not in drop_set], dtype=int)

    scene_pts = full_scene[keep_idx] + rng.normal(0.0, noise_std, size=(len(keep_idx), 3))

    t0 = time.perf_counter()
    C_scene = compute_geodesic_distance_matrix(scene_pts, k_neighbors=8)
    C_tmpl = compute_geodesic_distance_matrix(template_pts, k_neighbors=8)
    F_scene = compute_intrinsic_curvature_features(scene_pts, C_scene, k_curv=10)
    F_tmpl = compute_intrinsic_curvature_features(template_pts, C_tmpl, k_curv=10)

    M_curv = np.sum((F_scene[:, None, :] - F_tmpl[None, :, :]) ** 2, axis=2)

    nu_scene = np.full(len(scene_pts), 1.0 / len(scene_pts), dtype=np.float64)
    nu_tmpl = np.full(len(template_pts), 1.0 / len(template_pts), dtype=np.float64)

    pi, fgw_obj = solve_fused_gromov_wasserstein(
        C_scene,
        C_tmpl,
        M_curv,
        nu_scene=nu_scene,
        nu_template=nu_tmpl,
        lam=0.55,
        epsilon=0.045,
        n_outer=14,
    )
    fgw_wall_ms = (time.perf_counter() - t0) * 1000.0

    # Transport canonical affordance indicator onto observed scene points
    w_tmpl = handle_mask.astype(np.float64)
    w_scene = (pi @ w_tmpl) / np.maximum(nu_scene, 1e-12)

    # Select top transported affordance support to form predicted goal centroid
    top_k = max(6, int(np.sum(handle_mask)))
    top_idx = np.argsort(w_scene)[-top_k:]
    weights = np.maximum(w_scene[top_idx], 0.0)
    weights = weights / max(float(np.sum(weights)), 1e-12)
    pred_centroid = np.sum(scene_pts[top_idx] * weights[:, None], axis=0)
    err_m = float(np.linalg.norm(pred_centroid - true_handle_centroid))

    return FGWAffordanceResult(
        scene_points=scene_pts,
        template_points=template_pts,
        transport_plan=pi,
        nu_scene=nu_scene,
        nu_template=nu_tmpl,
        scene_affordance_weights=w_scene,
        true_affordance_centroid=true_handle_centroid,
        predicted_affordance_centroid=pred_centroid,
        affordance_centroid_error_m=err_m,
        fgw_objective=fgw_obj,
        fgw_wall_ms=fgw_wall_ms,
        rotation_matrix=R,
    )
