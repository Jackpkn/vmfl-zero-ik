 """Live VLM-Driven Zero-Hardcoding Multi-Turn 7-DoF Panda Playground.

Completely eliminates hardcoded object/color alias dictionaries and RGB color
thresholds from the live manipulation pipeline:
  1. Captures a zoomed overhead RGB-D frame directly from MuJoCo ``overhead_cam``.
  2. Sends the raw PNG + raw user instruction (any English/Hinglish/spatial
     phrasing or multi-turn pronoun) + conversation history to a **real live VLM**:
       - Local open-source Ollama VLM (auto-detected if pulled, e.g. ``qwen2.5vl``
         or ``qwen3-vl`` via ``http://localhost:11434/api/chat``), OR
       - Live Google Cloud Vertex AI Gemini Vision (using active ADC credentials).
  3. Receives structured 2D bounding boxes (``pick_box_yxyx``, ``place_box_yxyx``
     in ``0..1000`` normalized coordinates), placement mode (``surface``,
     ``stack_on_top``, ``next_to``), upright constraint, and visual reasoning.
  4. Back-projects the VLM's 2D boxes purely through live metric 3D depth
     (``rgbd.points_world``) and clusters ALL remaining elevated 3D tabletop
     points into live 3D Harmonic VMFL obstacles — zero hardcoded object names,
     zero hardcoded color masks!
  5. Executes each step with real 7-DoF torque-controlled Franka Panda + real
     actuated 2-finger friction gripper + 3D Harmonic VMFL + sensorless 7-DoF
     MIHC unknown payload ID & soft touch-down + zero-IK SO(3) RPFC!
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

import mujoco
import numpy as np

from vmfl_stack.mihc_7dof_observer import MIHC7DoFObserver
from vmfl_stack.multi_object_playground import MultiObjectPandaEnv
from vmfl_stack.rpfc_7dof_controller import RPFC7DoFController, RPFC7DoFGains
from vmfl_stack.vlm_semantic_planner import _load_env_key, encode_rgb_png
from vmfl_stack.vmfl_3d_field_net import (
    DifferentiableHarmonicPDE3D,
    NeuralFieldPredictor3D,
    ObstacleBox3D,
    box3d_sdf_and_normal,
)
from vmfl_stack.workcell_env import RGBDFrame


# ---------------------------------------------------------------------------
# 1. Zoomed Tabletop RGB-D Capture (2.5x sharper pixels for VLM, exact 3D!)
# ---------------------------------------------------------------------------

def capture_tabletop_rgbd(
    env: MultiObjectPandaEnv,
    camera_name: str = "overhead_cam",
    width: int = 320,
    height: int = 240,
    u_crop: tuple[float, float] = (0.28, 0.74),
    v_crop: tuple[float, float] = (0.24, 0.74),
) -> RGBDFrame:
    """Render a close-up overhead RGB-D sub-frustum tightly framing the tabletop.

    Casts ``width * height`` MuJoCo rays directly inside ``u_crop x v_crop`` of
    ``overhead_cam`` so tabletop objects, cup handles, bottle caps, pads, and
    fragile barriers are ~2.5x larger for the VLM while retaining exact 1-to-1
    3D world coordinates in ``RGBDFrame.points_world``.
    """
    mujoco.mj_forward(env.model, env.data)
    cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    cam_pos = env.data.cam_xpos[cam_id].copy()
    cam_mat = env.data.cam_xmat[cam_id].reshape(3, 3).copy()
    fovy_deg = float(env.model.cam_fovy[cam_id])

    # Virtual full-frame camera intrinsics (aspect 4:3 matching overhead_cam)
    half_h_tan = np.tan(np.deg2rad(fovy_deg) / 2.0)
    full_aspect = 4.0 / 3.0
    half_w_tan = half_h_tan * full_aspect

    # Sample normalized image coords inside [u_crop] x [v_crop] (0..1 left->right, top->bottom)
    u_norm = np.linspace(u_crop[0], u_crop[1], width, dtype=np.float64)
    v_norm = np.linspace(v_crop[0], v_crop[1], height, dtype=np.float64)
    u_cam = (u_norm - 0.5) * 2.0 * half_w_tan
    v_cam = -(v_norm - 0.5) * 2.0 * half_h_tan
    uu, vv = np.meshgrid(u_cam, v_cam)
    dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_world = (dirs_cam @ cam_mat.T).astype(np.float64)

    n_rays = width * height
    geomid = np.full(n_rays, -1, dtype=np.int32)
    dist = np.full(n_rays, -1.0, dtype=np.float64)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(
        env.model, env.data, cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, None, n_rays, 4.0
    )

    valid = (geomid >= 0) & (dist > 0.0)
    pts = np.zeros((n_rays, 3), dtype=np.float64)
    pts[valid] = cam_pos[None, :] + dist[valid, None] * dirs_world[valid]
    pts_img = pts.reshape(height, width, 3)
    depth_img = np.where(valid, dist, 4.0).reshape(height, width)
    valid_img = valid.reshape(height, width)
    gid_img = geomid.reshape(height, width)

    base_rgb = np.full((n_rays, 3), 0.14, dtype=np.float64)
    if np.any(valid):
        hit_g = geomid[valid]
        rgba = env.model.geom_rgba[hit_g, :3].copy()
        mat_ids = env.model.geom_matid[hit_g]
        has_mat = mat_ids >= 0
        if np.any(has_mat):
            rgba[has_mat] = env.model.mat_rgba[mat_ids[has_mat], :3]
        base_rgb[valid] = rgba

    rgb_float = base_rgb.reshape(height, width, 3)
    dx_p = np.zeros_like(pts_img)
    dy_p = np.zeros_like(pts_img)
    dx_p[:, 1:-1] = pts_img[:, 2:] - pts_img[:, :-2]
    dy_p[1:-1, :] = pts_img[2:, :] - pts_img[:-2, :]
    normals = np.cross(dx_p, dy_p)
    n_norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(n_norm > 1e-8, normals / np.maximum(n_norm, 1e-8), np.array([0.0, 0.0, 1.0]))
    cam_dir = cam_pos[None, None, :] - pts_img
    normals = np.where(np.sum(normals * cam_dir, axis=-1, keepdims=True) < 0.0, -normals, normals)
    light_dir = np.array([-0.25, -0.20, 0.946], dtype=np.float64)
    shade = 0.58 + 0.42 * np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
    shade = np.clip(shade + 0.08 * np.clip(pts_img[:, :, 2] / 0.15, 0.0, 1.0), 0.45, 1.05)
    rgb_u8 = np.clip(
        np.round(np.where(valid_img[:, :, None], rgb_float * shade[:, :, None], 0.12) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    return RGBDFrame(rgb_u8, depth_img, pts_img, valid_img, gid_img, cam_pos, cam_mat, fovy_deg, camera_name)


# ---------------------------------------------------------------------------
# 2. Zero-Hardcoding 3D Depth Back-Projection & Dynamic Obstacle Clustering
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GroundedCluster3D:
    """Purely geometric 3D cluster back-projected from a VLM 2D box + depth cloud."""

    center: np.ndarray        # (3,) xyz
    half_extents: np.ndarray  # (3,)
    top_z: float
    bottom_z: float
    body_top_z: float         # robust body top (ignores thin bottle caps)
    n_pixels: int


def _norm_box_to_pixels(box_yxyx: Sequence[float], height: int, width: int, pad_norm: float = 0.0) -> tuple[int, int, int, int]:
    y0, x0, y1, x1 = [float(v) for v in box_yxyx[:4]]
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 > x1:
        x0, x1 = x1, x0
    r0 = max(0, int(np.floor((y0 - pad_norm) * height / 1000.0)))
    r1 = min(height, int(np.ceil((y1 + pad_norm) * height / 1000.0)))
    c0 = max(0, int(np.floor((x0 - pad_norm) * width / 1000.0)))
    c1 = min(width, int(np.ceil((x1 + pad_norm) * width / 1000.0)))
    if r1 <= r0 + 1:
        mid = (r0 + r1) // 2
        r0 = max(0, mid - 2)
        r1 = min(height, mid + 3)
    if c1 <= c0 + 1:
        mid = (c0 + c1) // 2
        c0 = max(0, mid - 2)
        c1 = min(width, mid + 3)
    return r0, c0, r1, c1


def _cluster_xy_points(
    pts_xyz: np.ndarray,
    cell_m: float = 0.018,
    min_points: int = 5,
) -> list[np.ndarray]:
    """Fast pure-NumPy 8-connected 2D grid clustering of 3D tabletop points."""
    if pts_xyz.shape[0] < min_points:
        return []
    ix = np.floor(pts_xyz[:, 0] / cell_m).astype(np.int32)
    iy = np.floor(pts_xyz[:, 1] / cell_m).astype(np.int32)
    cell_to_indices: dict[tuple[int, int], list[int]] = {}
    for k in range(pts_xyz.shape[0]):
        key = (int(ix[k]), int(iy[k]))
        cell_to_indices.setdefault(key, []).append(k)

    visited: set[tuple[int, int]] = set()
    clusters: list[np.ndarray] = []
    nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for start in cell_to_indices:
        if start in visited:
            continue
        q: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        comp_idx: list[int] = []
        while q:
            cx, cy = q.popleft()
            comp_idx.extend(cell_to_indices[(cx, cy)])
            for dx, dy in nbrs:
                nb = (cx + dx, cy + dy)
                if nb in cell_to_indices and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(comp_idx) >= min_points:
            clusters.append(pts_xyz[np.array(comp_idx, dtype=np.int32)])
    return clusters


def backproject_vlm_box_3d(
    rgbd: RGBDFrame,
    box_yxyx: Sequence[float],
    mode: str = "object",
    *,
    is_stacked: bool = False,
) -> GroundedCluster3D | None:
    """Back-project ANY VLM 2D box ``[ymin, xmin, ymax, xmax]`` (0..1000) to 3D via depth.

    Uses ZERO object names and ZERO color thresholds:
      - ``mode='object'`` (or ``'stack_on_top'``): extracts elevated 3D points
        inside the VLM's box, isolates the cluster closest to the box center
        (rejecting adjacent-object bleed), and computes sub-2mm top-surface XY.
      - ``mode='surface'``: extracts flat tabletop points inside the VLM's box
        (even if partially covered by an object, the visible rim centers accurately!).
    """
    if len(box_yxyx) < 4:
        return None
    h, w = rgbd.rgb.shape[:2]
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x_all = pts[:, :, 0]
    y_all = pts[:, :, 1]
    z_all = pts[:, :, 2]

    if mode == "surface":
        r0, c0, r1, c1 = _norm_box_to_pixels(box_yxyx, h, w, pad_norm=0.0)
        sub_pts = pts[r0:r1, c0:c1]
        sub_val = val[r0:r1, c0:c1]
        sub_x = sub_pts[:, :, 0]
        sub_z = sub_pts[:, :, 2]
        flat = sub_val & (sub_z <= 0.015) & (sub_x >= 0.22) & (sub_x <= 0.74)
        if int(np.sum(flat)) >= 6:
            p = sub_pts[flat, :2]
            c_xy = 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))
            h_xy = np.maximum(0.5 * (np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0)), 0.025)
            n_px = int(np.sum(flat))
        else:
            any_t = sub_val & (sub_z < 0.175) & (sub_x >= 0.22) & (sub_x <= 0.74)
            if int(np.sum(any_t)) < 4:
                return None
            p = sub_pts[any_t, :2]
            c_xy = 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))
            h_xy = np.maximum(0.5 * (np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0)), 0.025)
            n_px = int(np.sum(any_t))
        c_xy = np.array([np.clip(c_xy[0], 0.30, 0.65), np.clip(c_xy[1], -0.25, 0.25)], dtype=np.float64)
        return GroundedCluster3D(
            center=np.array([c_xy[0], c_xy[1], 0.0], dtype=np.float64),
            half_extents=np.array([h_xy[0], h_xy[1], 0.005], dtype=np.float64),
            top_z=0.0,
            bottom_z=0.0,
            body_top_z=0.0,
            n_pixels=n_px,
        )

    # mode == "object" or "stack_on_top"
    chosen_pts: np.ndarray | None = None
    box_center_xy: np.ndarray | None = None
    for pad in (0.0, 18.0, 35.0):
        r0, c0, r1, c1 = _norm_box_to_pixels(box_yxyx, h, w, pad_norm=pad)
        sub_pts = pts[r0:r1, c0:c1]
        sub_val = val[r0:r1, c0:c1]
        sub_x = sub_pts[:, :, 0]
        sub_z = sub_pts[:, :, 2]

        # Find approximate world XY at the 2D center of the VLM box
        rc = (r0 + r1) // 2
        cc = (c0 + c1) // 2
        if val[rc, cc]:
            box_center_xy = pts[rc, cc, :2].copy()
        elif int(np.sum(sub_val)) > 0:
            box_center_xy = np.median(sub_pts[sub_val, :2], axis=0)

        elev = sub_val & (sub_z > 0.014) & (sub_z < 0.175) & (sub_x >= 0.22) & (sub_x <= 0.74)
        if int(np.sum(elev)) >= 6:
            chosen_pts = sub_pts[elev]
            break

    if chosen_pts is None or chosen_pts.shape[0] < 6:
        return None

    # If loose VLM box touched an adjacent object/divider, isolate the cluster closest to box center
    clusters = _cluster_xy_points(chosen_pts, cell_m=0.015, min_points=5)
    if len(clusters) > 1 and box_center_xy is not None:
        chosen_pts = min(
            clusters,
            key=lambda cl: float(np.linalg.norm(np.median(cl[:, :2], axis=0) - box_center_xy)),
        )
    elif len(clusters) == 1:
        chosen_pts = clusters[0]

    # Full-object 3D connected-component recovery: if the VLM box slightly clipped one side
    # of a tall object (e.g. perspective-shifted bottle top), grow to the FULL isolated 3D object
    # cluster in the scene so top-surface centroid & height are always exact to ~2mm!
    all_elev = val & (z_all > 0.014) & (z_all < 0.175) & (x_all >= 0.22) & (x_all <= 0.74)
    all_elev_pts = pts[all_elev]
    if all_elev_pts.shape[0] >= 6:
        scene_clusters = _cluster_xy_points(all_elev_pts, cell_m=0.013, min_points=6)
        seed_med = np.median(chosen_pts[:, :2], axis=0)
        best_full: np.ndarray | None = None
        best_dist = 0.045
        for scl in scene_clusters:
            # Check minimum XY distance from seed median to any point in this full scene cluster
            d_min = float(np.min(np.linalg.norm(scl[:, :2] - seed_med[None, :], axis=1)))
            if d_min < best_dist:
                # Only adopt compact graspable clusters (never merge into a long barrier wall!)
                s_lo = np.percentile(scl, 3, axis=0)
                s_hi = np.percentile(scl, 97, axis=0)
                if max(float(s_hi[0] - s_lo[0]), float(s_hi[1] - s_lo[1])) < 0.11:
                    best_dist = d_min
                    best_full = scl
        if best_full is not None:
            chosen_pts = best_full

    # Top-surface XY is immune to protruding cup handles & side wall perspective skew!
    z_top = float(np.percentile(chosen_pts[:, 2], 95))
    body_top_z = float(np.percentile(chosen_pts[:, 2], 65))
    # Prefer crisp 4mm flat top face (sub-mm accuracy, zero side-wall bias); fallback to 12mm for curved tops
    top_slab = chosen_pts[chosen_pts[:, 2] >= z_top - 0.004]
    if top_slab.shape[0] < 8:
        top_slab = chosen_pts[chosen_pts[:, 2] >= z_top - 0.012]
    if top_slab.shape[0] < 5:
        top_slab = chosen_pts

    lo = np.percentile(top_slab, 5, axis=0)
    hi = np.percentile(top_slab, 95, axis=0)
    c_xy = 0.5 * (lo[:2] + hi[:2])
    h_xy = np.maximum(0.5 * (hi[:2] - lo[:2]), 0.018)

    # Purely geometric stacked-object height detection (no hardcoded object dimensions!)
    bottom_z = 0.0
    if is_stacked or z_top > 0.101:
        # Check immediate surrounding ring around c_xy for a supporting lower object plateau
        dist_xy = np.hypot(x_all - c_xy[0], y_all - c_xy[1])
        ring_mask = val & (dist_xy > max(float(np.max(h_xy)) + 0.004, 0.028)) & (dist_xy < 0.062) & (z_all > 0.025) & (z_all < z_top - 0.022)
        if int(np.sum(ring_mask)) >= 4:
            bottom_z = float(np.percentile(z_all[ring_mask], 75))
        elif z_top > 0.101:
            bottom_z = max(0.0, z_top - 0.052)

    cz = 0.5 * (bottom_z + z_top)
    hz = max(0.5 * (z_top - bottom_z), 0.022)
    return GroundedCluster3D(
        center=np.array([c_xy[0], c_xy[1], cz], dtype=np.float64),
        half_extents=np.array([h_xy[0], h_xy[1], hz], dtype=np.float64),
        top_z=z_top,
        bottom_z=bottom_z,
        body_top_z=body_top_z,
        n_pixels=int(chosen_pts.shape[0]),
    )


def extract_depth_obstacles_3d(
    rgbd: RGBDFrame,
    *,
    exclude_xy_radii: Sequence[tuple[float, float, float]] = (),
    fragile_boxes_yxyx: Sequence[Sequence[float]] = (),
    carry_overhang_z: float = 0.0,
) -> list[ObstacleBox3D]:
    """Convert ALL elevated 3D tabletop points outside active pick/place zones into VMFL obstacles.

    Zero hardcoded object names or divider names! Automatically treats any
    glass barrier AND every other stationary object on the table as a live
    3D Harmonic VMFL obstacle.
    """
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x_all, y_all, z_all = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]

    mask = (
        val
        & (z_all > 0.016)
        & (z_all < 0.165)
        & (x_all >= 0.24)
        & (x_all <= 0.72)
        & (y_all >= -0.32)
        & (y_all <= 0.32)
    )
    for ex, ey, rad in exclude_xy_radii:
        mask = mask & (np.hypot(x_all - ex, y_all - ey) > rad)

    # Pre-project any VLM-flagged fragile obstacle boxes into world XY envelopes
    fragile_xy_boxes: list[tuple[float, float, float, float]] = []
    h, w = rgbd.rgb.shape[:2]
    for fb in fragile_boxes_yxyx:
        if len(fb) >= 4:
            r0, c0, r1, c1 = _norm_box_to_pixels(fb, h, w, pad_norm=8.0)
            sub_m = val[r0:r1, c0:c1] & (z_all[r0:r1, c0:c1] > 0.015) & (z_all[r0:r1, c0:c1] < 0.17)
            if int(np.sum(sub_m)) >= 4:
                sp = pts[r0:r1, c0:c1][sub_m]
                fragile_xy_boxes.append(
                    (float(sp[:, 0].min()), float(sp[:, 0].max()), float(sp[:, 1].min()), float(sp[:, 1].max()))
                )

    clusters = _cluster_xy_points(pts[mask], cell_m=0.018, min_points=6)
    obs_boxes: list[ObstacleBox3D] = []
    for cl in clusters:
        lo = np.percentile(cl, 3, axis=0)
        hi = np.percentile(cl, 97, axis=0)
        zt = float(np.percentile(cl[:, 2], 95))
        cx = 0.5 * (float(lo[0]) + float(hi[0]))
        cy = 0.5 * (float(lo[1]) + float(hi[1]))
        hx = max(0.5 * (float(hi[0]) - float(lo[0])), 0.014)
        hy = max(0.5 * (float(hi[1]) - float(lo[1])), 0.012)
        hz_raw = max(0.5 * zt, 0.025)

        is_fragile = (min(hx, hy) < 0.024 and zt > 0.075)
        if not is_fragile:
            for fx0, fx1, fy0, fy1 in fragile_xy_boxes:
                if fx0 - 0.02 <= cx <= fx1 + 0.02 and fy0 - 0.02 <= cy <= fy1 + 0.02:
                    is_fragile = True
                    break

        pad_xy = 0.048 if is_fragile else 0.038
        pad_z = (0.042 if is_fragile else 0.032) + 0.5 * carry_overhang_z
        cz = 0.5 * zt + 0.5 * carry_overhang_z
        obs_boxes.append((cx, cy, cz, hx + pad_xy, hy + pad_xy, hz_raw + pad_z, "fragile" if is_fragile else "standard"))
    return obs_boxes


def find_blocking_cluster_at(
    rgbd: RGBDFrame,
    dest_xy: np.ndarray,
    *,
    exclude_xy: np.ndarray | None = None,
    radius_m: float = 0.056,
) -> GroundedCluster3D | None:
    """Detect purely from full 3D depth clusters whether an elevated object occupies ``dest_xy``."""
    pts = rgbd.points_world
    val = rgbd.valid_mask
    x_all, y_all, z_all = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]

    all_elev = val & (z_all > 0.016) & (z_all < 0.165) & (x_all >= 0.24) & (x_all <= 0.72) & (y_all >= -0.32) & (y_all <= 0.32)
    if int(np.sum(all_elev)) < 8:
        return None

    for cl in _cluster_xy_points(pts[all_elev], cell_m=0.013, min_points=8):
        lo = np.percentile(cl, 4, axis=0)
        hi = np.percentile(cl, 96, axis=0)
        span_x = float(hi[0] - lo[0])
        span_y = float(hi[1] - lo[1])
        if max(span_x, span_y) > 0.115 and min(span_x, span_y) < 0.035:
            continue  # wall/barrier, not a graspable blocking object

        z_top = float(np.percentile(cl[:, 2], 95))
        body_top = float(np.percentile(cl[:, 2], 65))
        top_slab = cl[cl[:, 2] >= z_top - 0.004]
        if top_slab.shape[0] < 8:
            top_slab = cl[cl[:, 2] >= z_top - 0.012]
        if top_slab.shape[0] < 5:
            top_slab = cl
        t_lo = np.percentile(top_slab, 5, axis=0)
        t_hi = np.percentile(top_slab, 95, axis=0)
        c_xy = 0.5 * (t_lo[:2] + t_hi[:2])

        if exclude_xy is not None and float(np.linalg.norm(c_xy - exclude_xy[:2])) < 0.055:
            continue
        if float(np.linalg.norm(c_xy - dest_xy[:2])) <= radius_m:
            h_xy = np.maximum(0.5 * (t_hi[:2] - t_lo[:2]), 0.018)
            return GroundedCluster3D(
                center=np.array([c_xy[0], c_xy[1], 0.5 * z_top], dtype=np.float64),
                half_extents=np.array([h_xy[0], h_xy[1], max(0.5 * z_top, 0.022)], dtype=np.float64),
                top_z=z_top,
                bottom_z=0.0,
                body_top_z=body_top,
                n_pixels=int(cl.shape[0]),
            )
    return None


def find_free_tabletop_spot_from_depth(
    rgbd: RGBDFrame,
    *,
    avoid_xy: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Find an open, collision-free tabletop staging spot purely from live 3D depth points."""
    pts = rgbd.points_world
    val = rgbd.valid_mask
    elev = (
        val
        & (pts[:, :, 2] > 0.016)
        & (pts[:, :, 2] < 0.165)
        & (pts[:, :, 0] >= 0.24)
        & (pts[:, :, 0] <= 0.72)
        & (pts[:, :, 1] >= -0.32)
        & (pts[:, :, 1] <= 0.32)
    )
    occ_xy = pts[elev, :2]
    if occ_xy.shape[0] > 400:
        occ_xy = occ_xy[::2]

    # Sample clean reachable tabletop grid and maximize minimum clearance from ALL elevated depth points!
    xs = np.linspace(0.35, 0.60, 7)
    ys = np.linspace(-0.20, 0.20, 9)
    best_pt = np.array([0.60, 0.16], dtype=np.float64)
    best_score = -1.0
    for gx in xs:
        for gy in ys:
            cand = np.array([gx, gy], dtype=np.float64)
            d_occ = float(np.min(np.linalg.norm(occ_xy - cand[None, :], axis=1))) if occ_xy.shape[0] > 0 else 1.0
            d_avoid = min((float(np.linalg.norm(cand - a[:2])) for a in avoid_xy), default=1.0)
            score = min(d_occ, d_avoid)
            if score > best_score:
                best_score = score
                best_pt = cand
    return best_pt


# ---------------------------------------------------------------------------
# 3. Live Multi-Turn Vision-Language Planner (Ollama local OR Vertex AI Gemini)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VLMBoxStep:
    """One visual pick-and-place step produced directly by the live VLM."""

    object_label: str
    pick_box_yxyx: list[float]          # [ymin, xmin, ymax, xmax] in 0..1000
    place_box_yxyx: list[float]         # [ymin, xmin, ymax, xmax] in 0..1000
    place_mode: str = "surface"         # "surface" | "stack_on_top" | "next_to"
    next_to_dir: str = "auto"           # "auto" | "left" | "right" | "front" | "back"
    keep_upright: bool = True
    is_pick_stacked: bool = False


@dataclass
class VLMPlaygroundPlan:
    """Structured plan returned directly by the live VLM looking at the live camera PNG."""

    backend_name: str
    reasoning: str
    reply_message: str
    steps: list[VLMBoxStep]
    fragile_obstacle_boxes_yxyx: list[list[float]] = field(default_factory=list)
    raw_json: dict | None = None


def _detect_ollama_vision_model(ollama_url: str = "http://localhost:11434") -> str | None:
    """Check if a local open-source Ollama vision model is pulled and ready."""
    try:
        req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")) for m in data.get("models", [])]
        vision_hints = ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "vl", "llava", "gemma3", "minicpm", "pixtral", "molmo", "vision")
        for hint in vision_hints:
            for name in models:
                if hint in name.lower():
                    return name
    except Exception:
        return None
    return None


def _resolve_gcloud_project(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    try:
        proj = _load_env_key("GOOGLE_CLOUD_PROJECT")
        if proj:
            return proj
    except OSError:
        pass
    try:
        tori_env = (Path.home() / ".tori" / ".env",)
        proj = _load_env_key("GOOGLE_CLOUD_PROJECT", extra_paths=tori_env)
        if proj:
            return proj
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["gcloud", "config", "get-value", "project"],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            text=True,
        ).strip()
        if out and out != "(unset)":
            return out
    except Exception:
        pass
    return None


def _extract_json_object(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        s = s[start : end + 1]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return json.loads(s)


_VLM_SYSTEM_INSTRUCTIONS = """You are the live visual brain of a 7-DoF Franka Panda robot arm looking straight down at a tabletop from an overhead camera.
Image coordinates are normalized integers in 0..1000 as [ymin, xmin, ymax, xmax] where:
  - ymin=0 is TOP of image (closer to robot base), ymax=1000 is BOTTOM of image (closer to viewer).
  - xmin=0 is LEFT of image, xmax=1000 is RIGHT of image.

Understand the user's natural language in ANY language (English, Hinglish, Hindi in Latin script, slang, spatial comparisons like "tallest", "coffee", "block on the green pad", or multi-turn pronouns like "it", "usko", "that one", "wapas").

STRICT RULES:
1. Ground EVERY object, flat zone/mat/tray/coaster, empty spot, and fragile divider PURELY from what you visually see in the current camera image.
2. NEVER pick or include the white/grey robot arm (if any part of it appears near the edge) as an object.
3. For each step, output tight accurate 2D bounding boxes in 0..1000 [ymin, xmin, ymax, xmax]:
   - pick_box_yxyx: tight box around the single movable 3D tabletop object to pick up.
   - place_box_yxyx:
       * If place_mode == "surface": box around the destination flat pad/tray/mat/coaster OR an open empty tabletop spot (avoiding the vertical translucent/cyan divider in the middle!).
       * If place_mode == "stack_on_top": tight box around the 3D object we should stack ON TOP OF.
       * If place_mode == "next_to": tight box around the reference object/zone to place next to (and set next_to_dir to "left", "right", "front", "back", or "auto").
4. MULTI-STEP REASONING:
   - If the user wants to place object A onto a zone/pad where another object B is ALREADY sitting (and NOT stacking), output Step 1: pick B -> place on an empty tabletop spot/pad, then Step 2: pick A -> place on the now-clear target zone!
   - If the user wants to SWAP two objects A and B, output 3 steps using an open empty staging spot S clearly away from the center divider:
       Step 1: pick A -> place on empty staging spot S (surface)
       Step 2: pick B -> place on A's original spot (surface)
       Step 3: pick from staging spot S -> place on B's original spot (surface)
   - If the user chains multiple instructions ("do X then Y"), output them in order.
5. Set keep_upright=true for cups, mugs, bottles, cans, or anything containing liquid.
6. Set is_pick_stacked=true ONLY if the object being picked is currently visually sitting ON TOP OF another object.
7. List any thin barrier/glass wall/fragile divider in fragile_obstacle_boxes_yxyx (do NOT put the robot arm there).
8. HONESTY / CONVERSATION: If the user is just chatting/asking a question ("what do you see?") OR asks for an object that does NOT exist on the table, return steps=[] and answer naturally in reply_message. NEVER invent or pick a random unrelated object!
"""

_VERTEX_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reasoning": {"type": "STRING"},
        "reply_message": {"type": "STRING"},
        "fragile_obstacle_boxes_yxyx": {
            "type": "ARRAY",
            "items": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        },
        "steps": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "object_label": {"type": "STRING"},
                    "pick_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "place_box_yxyx": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "place_mode": {"type": "STRING", "enum": ["surface", "stack_on_top", "next_to"]},
                    "next_to_dir": {"type": "STRING", "enum": ["auto", "left", "right", "front", "back"]},
                    "keep_upright": {"type": "BOOLEAN"},
                    "is_pick_stacked": {"type": "BOOLEAN"},
                },
                "required": [
                    "object_label",
                    "pick_box_yxyx",
                    "place_box_yxyx",
                    "place_mode",
                    "next_to_dir",
                    "keep_upright",
                    "is_pick_stacked",
                ],
            },
        },
    },
    "required": ["reasoning", "reply_message", "fragile_obstacle_boxes_yxyx", "steps"],
}


class LiveVLMPlaygroundPlanner:
    """Real live VLM vision-to-box multi-turn planner (auto: local Ollama VLM -> Vertex AI Gemini Vision)."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        ollama_model: str | None = None,
        ollama_url: str = "http://localhost:11434",
        vertex_project: str | None = None,
        vertex_location: str = "global",
        vertex_model: str | None = None,
        thinking_level: str = "LOW",
        timeout_sec: float = 35.0,
    ) -> None:
        self.requested_backend = backend.lower().strip()
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_model = ollama_model
        self.vertex_project = _resolve_gcloud_project(vertex_project)
        self.vertex_location = vertex_location or "global"
        self.vertex_model = vertex_model or os.environ.get("VERTEX_GEMINI_MODEL", "gemini-4-argon")
        self.thinking_level = thinking_level
        self.timeout_sec = float(timeout_sec)

        self._cached_token = ""
        self._token_expires_at = 0.0
        self.history: list[dict[str, str]] = []
        self.active_backend_desc = self._describe_active_backend()

    def _describe_active_backend(self) -> str:
        if self.requested_backend in ("auto", "ollama"):
            om = self.ollama_model or _detect_ollama_vision_model(self.ollama_url)
            if om:
                self.ollama_model = om
                return f"ollama:{om} (local open-source VLM)"
            if self.requested_backend == "ollama":
                return "ollama:<no vision model pulled yet>"
        if self.vertex_project:
            return f"vertex:{self.vertex_model} (project={self.vertex_project})"
        return "unconfigured"

    def _get_adc_access_token(self) -> str:
        now = time.time()
        if self._cached_token and now < self._token_expires_at:
            return self._cached_token
        adc_file = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        if not adc_file.is_file():
            raise RuntimeError(
                "Google Cloud ADC credentials not found (~/.config/gcloud/application_default_credentials.json). "
                "Run `gcloud auth application-default login` or pull a local Ollama VLM (`ollama pull qwen2.5vl:3b`)."
            )
        adc = json.loads(adc_file.read_text(encoding="utf-8"))
        form = urllib.parse.urlencode(
            {
                "client_id": adc["client_id"],
                "client_secret": adc["client_secret"],
                "refresh_token": adc["refresh_token"],
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request("https://oauth2.googleapis.com/token", data=form, method="POST")
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        self._cached_token = str(tok["access_token"])
        self._token_expires_at = now + float(tok.get("expires_in", 3600)) - 120.0
        return self._cached_token

    def _build_prompt(self, user_instruction: str, extra_context: str | None = None) -> str:
        parts = [_VLM_SYSTEM_INSTRUCTIONS]
        if self.history:
            parts.append("PREVIOUS CONVERSATION TURNS (objects have already moved as described; trust the CURRENT image for live positions; pronouns like 'it'/'usko' refer to the MOST RECENT turn's object unless stated otherwise):")
            recent = self.history[-6:]
            for i, h in enumerate(recent, start=1):
                tag = " [MOST RECENT TURN]" if i == len(recent) else ""
                parts.append(
                    f"  Turn {i}{tag} User: {h['user']!r} -> Executed: {h['executed']} | Reply: {h['reply']!r}"
                )
        if extra_context:
            parts.append(f"EXECUTION UPDATE: {extra_context}")
        parts.append(f'CURRENT USER INSTRUCTION: "{user_instruction}"')
        parts.append(
            "Return ONLY a valid JSON object matching keys: "
            "reasoning, reply_message, fragile_obstacle_boxes_yxyx, steps "
            "(where each step has object_label, pick_box_yxyx, place_box_yxyx, "
            "place_mode, next_to_dir, keep_upright, is_pick_stacked)."
        )
        return "\n\n".join(parts)

    def _parse_plan(self, raw: dict, backend_name: str) -> VLMPlaygroundPlan:
        steps: list[VLMBoxStep] = []
        for s in raw.get("steps", []) or []:
            pb = s.get("pick_box_yxyx") or []
            db = s.get("place_box_yxyx") or []
            if len(pb) < 4 or len(db) < 4:
                continue
            mode = str(s.get("place_mode", "surface")).strip().lower()
            if mode not in ("surface", "stack_on_top", "next_to"):
                mode = "surface"
            ndir = str(s.get("next_to_dir", "auto")).strip().lower()
            if ndir not in ("auto", "left", "right", "front", "back"):
                ndir = "auto"
            steps.append(
                VLMBoxStep(
                    object_label=str(s.get("object_label", "object")).strip() or "object",
                    pick_box_yxyx=[float(v) for v in pb[:4]],
                    place_box_yxyx=[float(v) for v in db[:4]],
                    place_mode=mode,
                    next_to_dir=ndir,
                    keep_upright=bool(s.get("keep_upright", True)),
                    is_pick_stacked=bool(s.get("is_pick_stacked", False)),
                )
            )
        frag_boxes: list[list[float]] = []
        for fb in raw.get("fragile_obstacle_boxes_yxyx", []) or []:
            if isinstance(fb, (list, tuple)) and len(fb) >= 4:
                frag_boxes.append([float(v) for v in fb[:4]])
        return VLMPlaygroundPlan(
            backend_name=backend_name,
            reasoning=str(raw.get("reasoning", "")).strip(),
            reply_message=str(raw.get("reply_message", "")).strip(),
            steps=steps,
            fragile_obstacle_boxes_yxyx=frag_boxes,
            raw_json=raw,
        )

    def _call_ollama(self, png_b64: str, prompt: str, model_name: str) -> VLMPlaygroundPlan:
        payload = {
            "model": model_name,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [png_b64],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = str(body.get("message", {}).get("content", ""))
        raw = _extract_json_object(content)
        return self._parse_plan(raw, backend_name=f"ollama:{model_name}")

    def _call_vertex(self, png_b64: str, prompt: str) -> VLMPlaygroundPlan:
        if not self.vertex_project:
            raise RuntimeError(
                "No Google Cloud project configured and no local Ollama vision model found. "
                "Set GOOGLE_CLOUD_PROJECT or pull a local model with `ollama pull qwen2.5vl:3b`."
            )
        token = self._get_adc_access_token()
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": _VERTEX_PLAN_SCHEMA,
                "thinkingConfig": {"thinkingLevel": self.thinking_level},
            },
        }
        host = (
            "https://aiplatform.googleapis.com"
            if self.vertex_location == "global"
            else f"https://{self.vertex_location}-aiplatform.googleapis.com"
        )
        candidates = [self.vertex_model]
        for fb in ("gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-2.5-flash"):
            if fb not in candidates:
                candidates.append(fb)

        body = None
        used_model = self.vertex_model
        last_exc: Exception | None = None
        for cand in candidates:
            url = (
                f"{host}/v1beta1/projects/{self.vertex_project}/locations/{self.vertex_location}"
                f"/publishers/google/models/{cand}:generateContent"
            )
            for attempt in range(2):
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {token}",
                        "x-goog-user-project": self.vertex_project,
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    used_model = cand
                    break
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code == 429 and attempt == 0:
                        time.sleep(2.0)
                        continue
                    if exc.code in (404, 429):
                        break
                    err_txt = exc.read().decode("utf-8", errors="replace")[:350]
                    raise RuntimeError(f"Vertex AI HTTP {exc.code}: {err_txt}") from exc
            if body is not None:
                break

        if body is None:
            raise RuntimeError(f"All Vertex AI vision models failed: {last_exc}")

        parts = body["candidates"][0]["content"]["parts"]
        chosen = ""
        for part in reversed(parts):
            if not part.get("thought") and part.get("text"):
                chosen = str(part["text"]).strip()
                break
        if not chosen:
            chosen = str(parts[-1]["text"]).strip()
        raw = _extract_json_object(chosen)
        return self._parse_plan(raw, backend_name=f"vertex:{used_model}")

    def plan_turn(
        self,
        rgbd: RGBDFrame,
        user_instruction: str,
        *,
        extra_context: str | None = None,
    ) -> VLMPlaygroundPlan:
        """Query the live VLM on the live tabletop PNG and return a structured 2D-box plan."""
        png_b64 = base64.b64encode(encode_rgb_png(rgbd.rgb)).decode("ascii")
        prompt = self._build_prompt(user_instruction, extra_context=extra_context)

        if self.requested_backend in ("auto", "ollama"):
            om = self.ollama_model or _detect_ollama_vision_model(self.ollama_url)
            if om:
                self.ollama_model = om
                return self._call_ollama(png_b64, prompt, om)
            if self.requested_backend == "ollama":
                raise RuntimeError(
                    "No local Ollama vision model installed. Run `ollama pull qwen2.5vl:3b` (or use `--vlm auto`)."
                )
        return self._call_vertex(png_b64, prompt)

    def record_turn(self, user_instruction: str, executed_summary: list[str], reply_message: str) -> None:
        self.history.append(
            {
                "user": user_instruction,
                "executed": " -> ".join(executed_summary) if executed_summary else "none",
                "reply": reply_message,
            }
        )


# ---------------------------------------------------------------------------
# 4. Closed-Loop VLM-Driven 7-DoF Execution Agent (VMFL + MIHC + RPFC)
# ---------------------------------------------------------------------------

@dataclass
class VLMTurnResult:
    """Telemetry for one live VLM-planned multi-turn execution."""

    instruction: str
    backend_name: str
    vlm_reasoning: str
    reply_message: str
    success: bool
    steps_executed: list[str]
    target_err_m: float
    stacked_z_ok: bool
    arm_hit_divider: bool
    held_hit_divider: bool
    max_upright_tilt_deg: float
    mihc_weights_n: dict[str, float]
    sim_duration_s: float
    error: str | None = None


class VLMDrivenMultiTurnAgent:
    """Zero-hardcoding multi-turn agent controlled end-to-end by a live VLM + 3D depth + VMFL/MIHC/RPFC."""

    def __init__(
        self,
        env: MultiObjectPandaEnv,
        planner: LiveVLMPlaygroundPlanner,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.planner = planner
        self.rng = np.random.default_rng(seed)
        self.home_ee = env.ee_pos.copy()

        self.pde = DifferentiableHarmonicPDE3D(
            bounds=((0.24, 0.74), (-0.34, 0.34), (0.04, 0.42)),
            shape=(13, 15, 10),
            sigma_diag=(1.0, 1.0, 1.4),
            workspace_shell_rho=35.0,
        )
        self.field_net = NeuralFieldPredictor3D(pde=self.pde, hidden_dim=20, seed=seed)
        self.obs = MIHC7DoFObserver(dt=env.dt)
        _, _, _, _, M0, _ = env.compute_arm_dynamics(env.q, env.qdot)
        self.obs.reset(q_init=env.q, M_init=M0)

        self.ctrl = RPFC7DoFController(
            env.q_min,
            env.q_max,
            env.HOME_Q,
            env.torque_limit,
            gains=RPFC7DoFGains(kp_ori=46.0, kd_ori=8.0, k_null_pos=1.2, k_null_vel=2.5),
        )
        self.upright_R = np.diag([1.0, -1.0, -1.0])

        self._q_meas = env.q.copy()
        self._qd_filt = np.zeros(7, dtype=np.float64)
        self._grip_cmd = 0.04
        self._total_k = 0
        self._phase = "READY"
        self._held_body_for_telemetry: str | None = None
        self._turn_arm_hit = False
        self._turn_held_hit = False
        self._turn_max_tilt = 0.0
        self._step_cb: Callable[[MultiObjectPandaEnv, int, str, float], None] | None = None

    def _step_ctrl(
        self,
        v_des: np.ndarray,
        K_spd: np.ndarray,
        grip_cmd: float | None = None,
        f_comp: np.ndarray | None = None,
        pos_corr: np.ndarray | None = None,
    ):
        if grip_cmd is not None:
            self._grip_cmd = float(grip_cmd)
        ee_p, ee_r, Jp, Jr, M, h = self.env.compute_arm_dynamics(self._q_meas, self._qd_filt)
        tau = self.ctrl.compute_torque(
            q=self._q_meas,
            qdot=self._qd_filt,
            ee_rot=ee_r,
            Jp=Jp,
            Jr=Jr,
            M=M,
            h_bias=h,
            v_des=v_des,
            K_spd=K_spd,
            f_comp=f_comp,
            pos_correction=pos_corr,
            R_des=self.upright_R,
        )
        info = self.env.step(tau, self._grip_cmd, held_obj_name=self._held_body_for_telemetry)
        self._total_k += 1
        if info["arm_hit_divider"]:
            self._turn_arm_hit = True
        if info["held_hit_divider"]:
            self._turn_held_hit = True
        if self._held_body_for_telemetry is not None:
            spec = self.env.obj_specs.get(self._held_body_for_telemetry)
            if spec is not None and spec.keep_upright:
                self._turn_max_tilt = max(self._turn_max_tilt, self.env.obj_tilt_deg(self._held_body_for_telemetry))

        q_next = self.env.q + self.rng.normal(0.0, 4e-5, size=7)
        self._q_meas = q_next
        out = self.obs.update_from_env(
            q_meas=q_next, tau_applied=tau, compute_arm_dynamics=self.env.compute_arm_dynamics
        )
        self._qd_filt = 0.84 * self._qd_filt + 0.16 * out.qdot_enc
        if self._step_cb is not None:
            fz_live = float(out.ee_force_sustained[2]) if out.ready_smooth else 0.0
            self._step_cb(self.env, self._total_k, self._phase, fz_live)
        return ee_p, out, info

    def _move_harmonic(
        self,
        goal_xyz: np.ndarray,
        infl_obs: list[ObstacleBox3D],
        *,
        max_ms: int = 2600,
        tol_m: float = 0.015,
        speed: float = 0.26,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
        min_z_transit: float | None = None,
    ) -> bool:
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        _, _, u_grid = self.field_net.predict_density_fields(
            goal_xyz=goal_xyz, obstacles=infl_obs, is_target_heavy=(carry_payload_n > 3.0)
        )
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        K_cur = np.diag([95.0, 95.0, 105.0])
        for step_i in range(max_ms):
            ee_p = self.env.ee_pos
            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True
            if step_i % 15 == 0:
                K_pred = self.field_net.predict_stiffness(
                    pt=ee_p, goal_xyz=goal_xyz, obstacles=infl_obs, is_target_heavy=(carry_payload_n > 3.0)
                )
                K_cur = 0.50 * K_pred + 0.50 * np.diag([95.0, 95.0, 110.0])

            if dist < 0.058:
                v_des = np.clip(5.0 * err, -0.22, 0.22)
            else:
                v_des = speed * self.pde.flow_direction(u_grid, ee_p)
                if infl_obs:
                    sd, nrm, _ = box3d_sdf_and_normal(ee_p[None, :], infl_obs)
                    if sd[0] < 0.055:
                        alpha = (0.055 - float(sd[0])) / 0.055
                        v_des = v_des + (0.30 * alpha) * np.array(
                            [0.2 * nrm[0, 0], 0.2 * nrm[0, 1], max(0.88, float(nrm[0, 2]))]
                        )
            if min_z_transit is not None and float(np.linalg.norm(err[:2])) > 0.045:
                if ee_p[2] < min_z_transit:
                    v_des[2] = max(v_des[2], 3.8 * (min_z_transit - ee_p[2]))
            pos_corr = np.clip(420.0 * err, -30.0, 30.0) if dist < 0.050 else None
            self._step_ctrl(v_des, K_cur, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.0

    def _move_precise(
        self,
        goal_xyz: np.ndarray,
        *,
        max_ms: int = 2000,
        tol_m: float = 0.005,
        max_v: float = 0.18,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
    ) -> bool:
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        K_fine = np.diag([90.0, 90.0, 100.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        err_int = np.zeros(3, dtype=np.float64)
        for _ in range(max_ms):
            ee_p = self.env.ee_pos
            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True
            if dist < 0.04:
                err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(5.2 * err, -max_v, max_v)
            pos_corr = np.clip(750.0 * err + 1800.0 * err_int, -38.0, 38.0)
            self._step_ctrl(v_des, K_fine, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.5

    def _hold(
        self,
        hold_xyz: np.ndarray,
        grip_cmd: float,
        duration_ms: int = 300,
        carry_payload_n: float = 0.0,
    ) -> float:
        hold_xyz = np.asarray(hold_xyz, dtype=np.float64)
        K_hold = np.diag([95.0, 95.0, 105.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        fz_s: list[float] = []
        err_int = np.zeros(3, dtype=np.float64)
        for i in range(duration_ms):
            ee_p = self.env.ee_pos
            err = hold_xyz - ee_p
            err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(4.5 * err, -0.14, 0.14)
            pos_corr = np.clip(750.0 * err + 1800.0 * err_int, -38.0, 38.0)
            _, out, _ = self._step_ctrl(v_des, K_hold, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
            if i >= duration_ms // 2 and out.ready_smooth:
                fz_s.append(float(out.ee_force_sustained[2]))
        return float(np.median(fz_s)) if fz_s else 0.0

    def _capture_from_home(self) -> RGBDFrame:
        """Retract safely above the tabletop to unoccluded Home vantage and capture zoomed RGB-D."""
        if float(np.linalg.norm(self.env.ee_pos - self.home_ee)) > 0.045:
            lift_z = max(float(self.env.ee_pos[2]), 0.30)
            self._move_precise(np.array([self.env.ee_pos[0], self.env.ee_pos[1], lift_z]), grip_cmd=0.04, max_v=0.22)
            self._move_precise(self.home_ee, max_ms=1800, tol_m=0.025, max_v=0.28, grip_cmd=0.04)
        return capture_tabletop_rgbd(self.env, width=320, height=240)

    def _nearest_body_for_telemetry(self, xy: np.ndarray) -> str | None:
        """Telemetry-only lookup (NEVER used for perception, planning, or control!)."""
        best_name: str | None = None
        best_d = 0.075
        for name in self.env.obj_specs:
            d = float(np.linalg.norm(self.env.obj_pos(name)[:2] - xy[:2]))
            if d < best_d:
                best_d = d
                best_name = name
        return best_name

    def _execute_cluster_pick_and_place(
        self,
        rgbd: RGBDFrame,
        pick_cl: GroundedCluster3D,
        dest_xy: np.ndarray,
        *,
        label: str,
        support_top_z: float = 0.0,
        support_exclude_xy: np.ndarray | None = None,
        fragile_boxes_yxyx: Sequence[Sequence[float]] = (),
        mihc_weights_log: dict[str, float],
        steps_log: list[str],
        allow_auto_clear: bool = True,
    ) -> tuple[bool, float, bool]:
        """Purely depth-grounded pick-and-place using 3D Harmonic VMFL + sensorless MIHC + RPFC."""
        cx, cy = float(pick_cl.center[0]), float(pick_cl.center[1])
        gx, gy = float(dest_xy[0]), float(dest_xy[1])

        # Depth-only safety precondition: if placing on flat table and another cluster blocks dest_xy, clear it first!
        if allow_auto_clear and support_exclude_xy is None and support_top_z < 0.01:
            blocker = find_blocking_cluster_at(rgbd, dest_xy, exclude_xy=np.array([cx, cy]))
            if blocker is not None:
                free_xy = find_free_tabletop_spot_from_depth(rgbd, avoid_xy=[dest_xy, np.array([cx, cy])])
                print(
                    f"    [Depth Safety] Occupied spot at ({gx:.2f}, {gy:.2f}) -> "
                    f"clearing blocker to empty spot ({free_xy[0]:.2f}, {free_xy[1]:.2f}) first!",
                    flush=True,
                )
                self._execute_cluster_pick_and_place(
                    rgbd,
                    blocker,
                    free_xy,
                    label="blocking_item",
                    support_top_z=0.0,
                    support_exclude_xy=None,
                    fragile_boxes_yxyx=fragile_boxes_yxyx,
                    mihc_weights_log=mihc_weights_log,
                    steps_log=steps_log,
                    allow_auto_clear=False,
                )
                rgbd = self._capture_from_home()

        # Grasp height strictly on solid body wall (immune to narrow bottle caps!)
        eff_top_z = min(pick_cl.top_z, pick_cl.body_top_z + 0.008)
        obj_height = max(eff_top_z - pick_cl.bottom_z, 0.044)
        grasp_offset_from_bottom = min(0.50 * obj_height, 0.044)
        cz_grasp = float(pick_cl.bottom_z) + grasp_offset_from_bottom

        # Free-air MIHC baseline right before approach
        free_fz_bias = self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)

        # 1. Navigate collision-free over ALL other elevated tabletop depth clusters
        pick_excl = [(cx, cy, max(float(np.max(pick_cl.half_extents[:2])) + 0.025, 0.055))]
        nav_obs = extract_depth_obstacles_3d(
            rgbd,
            exclude_xy_radii=pick_excl,
            fragile_boxes_yxyx=fragile_boxes_yxyx,
            carry_overhang_z=0.045,
        )
        hover_z = max(pick_cl.top_z + 0.175, 0.265)
        self._phase = f"NAVIGATE -> {label}"
        self._move_harmonic(np.array([cx, cy, hover_z]), nav_obs, grip_cmd=0.04, min_z_transit=0.265)
        self._move_precise(np.array([cx, cy, hover_z]), max_ms=1400, tol_m=0.010, max_v=0.24, grip_cmd=0.04)

        # 2. Vertical descent + real 2-finger friction grasp + sensorless MIHC unknown weight ID
        self._phase = f"GRASP + MIHC WEIGHT ID ({label})"
        grasp_pt = np.array([cx, cy, cz_grasp], dtype=np.float64)
        lift_pt = np.array([cx, cy, max(hover_z + 0.02, 0.285)], dtype=np.float64)
        self._move_precise(grasp_pt, grip_cmd=0.04, max_v=0.14)
        self._hold(grasp_pt, grip_cmd=0.0, duration_ms=340)

        picked_body_tel = self._nearest_body_for_telemetry(np.array([cx, cy]))
        self._held_body_for_telemetry = picked_body_tel

        self._move_precise(lift_pt, grip_cmd=0.0, max_v=0.15, carry_payload_n=0.0)
        lift_fz = self._hold(lift_pt, grip_cmd=0.0, duration_ms=300, carry_payload_n=0.0)
        est_w = max(-(lift_fz - free_fz_bias), 0.0)
        jaw_w = self.env.finger_width_m
        if est_w < 0.60 or jaw_w < 0.030 or jaw_w > 0.074:
            # Closed-loop grasp failure recovery once
            self._held_body_for_telemetry = None
            self._hold(lift_pt, grip_cmd=0.04, duration_ms=160)
            self._move_precise(np.array([cx, cy, hover_z]), max_ms=1200, tol_m=0.010, max_v=0.22, grip_cmd=0.04)
            self._move_precise(grasp_pt, grip_cmd=0.04, max_v=0.12)
            self._hold(grasp_pt, grip_cmd=0.0, duration_ms=360)
            self._held_body_for_telemetry = picked_body_tel
            self._move_precise(lift_pt, grip_cmd=0.0, max_v=0.15)
            lift_fz = self._hold(lift_pt, grip_cmd=0.0, duration_ms=300)
            est_w = max(-(lift_fz - free_fz_bias), 0.0)
            if est_w < 0.60:
                self._held_body_for_telemetry = None
                self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)
                return False, float("inf"), False

        mihc_weights_log[label] = est_w

        # 3. Carry upright over ALL other elevated depth clusters via 3D Harmonic VMFL
        carry_excl = list(pick_excl)
        if support_exclude_xy is not None:
            carry_excl.append((float(support_exclude_xy[0]), float(support_exclude_xy[1]), 0.058))
        carry_overhang = 0.55 * obj_height + 0.060
        carry_obs = extract_depth_obstacles_3d(
            rgbd,
            exclude_xy_radii=carry_excl,
            fragile_boxes_yxyx=fragile_boxes_yxyx,
            carry_overhang_z=carry_overhang,
        )
        carry_z = max(0.285, support_top_z + obj_height + 0.155)
        above_dest = np.array([gx, gy, carry_z], dtype=np.float64)
        self._phase = f"CARRY UPRIGHT: {label} (MIHC={est_w:.2f}N)"
        self._move_harmonic(
            above_dest,
            carry_obs,
            max_ms=2800,
            tol_m=0.015,
            speed=0.24,
            grip_cmd=0.0,
            carry_payload_n=est_w,
            min_z_transit=max(0.275, carry_z - 0.01),
        )
        self._move_precise(above_dest, max_ms=1200, tol_m=0.010, max_v=0.20, grip_cmd=0.0, carry_payload_n=est_w)

        # 4. Sensorless MIHC gentle touch-down (uses exact grasp_offset_from_bottom!)
        target_release_z = support_top_z + grasp_offset_from_bottom
        pre_place_z = target_release_z + 0.028
        self._phase = f"MIHC SOFT PLACE: {label}"
        self._move_precise(
            np.array([gx, gy, pre_place_z]),
            max_ms=2000,
            tol_m=0.007,
            max_v=0.14,
            grip_cmd=0.0,
            carry_payload_n=est_w,
        )
        air_fz_ref = self._hold(np.array([gx, gy, pre_place_z]), grip_cmd=0.0, duration_ms=160, carry_payload_n=est_w)

        K_place = np.diag([95.0, 95.0, 42.0])
        f_c_place = np.array([0.0, 0.0, est_w], dtype=np.float64)
        touchdown_thresh = max(0.35 * est_w, 0.65)
        min_z_stop = max(target_release_z - 0.004, 0.024)
        for p_step in range(1500):
            ee_p = self.env.ee_pos
            err_xy = np.array([gx - ee_p[0], gy - ee_p[1], 0.0], dtype=np.float64)
            v_des = np.array([4.0 * err_xy[0], 4.0 * err_xy[1], -0.026], dtype=np.float64)
            pos_corr = np.clip(360.0 * err_xy, -24.0, 24.0)
            _, out, _ = self._step_ctrl(v_des, K_place, grip_cmd=0.0, f_comp=f_c_place, pos_corr=pos_corr)
            if p_step >= 40 and out.ready_smooth:
                delta_fz = float(out.ee_force_sustained[2]) - air_fz_ref
                if delta_fz > touchdown_thresh or float(ee_p[2]) <= min_z_stop:
                    break

        rel_pt = self.env.ee_pos.copy()
        self._hold(rel_pt, grip_cmd=0.04, duration_ms=260, carry_payload_n=0.0)
        self._held_body_for_telemetry = None
        self._move_precise(
            np.array([gx, gy, max(target_release_z + 0.16, 0.27)]),
            max_ms=1600,
            tol_m=0.015,
            max_v=0.18,
            grip_cmd=0.04,
        )
        self._move_harmonic(
            self.home_ee, nav_obs, max_ms=1800, tol_m=0.030, speed=0.28, grip_cmd=0.04, min_z_transit=0.265
        )

        # Telemetry measurement of actual landing accuracy
        err_m = 0.0
        stacked_ok = True
        if picked_body_tel is not None:
            p_end = self.env.obj_pos(picked_body_tel)
            err_m = float(np.linalg.norm(p_end[:2] - np.array([gx, gy])))
            if support_top_z > 0.02:
                stacked_ok = bool(p_end[2] > support_top_z + 0.015)

        mode_tag = "STACK" if support_exclude_xy is not None else "PLACE"
        steps_log.append(f"{mode_tag}({label}->({gx:.2f},{gy:.2f}))")
        return True, err_m, stacked_ok

    def _resolve_next_to_xy(
        self,
        rgbd: RGBDFrame,
        ref_xy: np.ndarray,
        direction: str,
        pick_xy: np.ndarray,
    ) -> np.ndarray:
        """Choose a collision-free tabletop offset next to ``ref_xy`` purely from depth occupancy."""
        # Overhead camera axes: image right = +Y, image left = -Y, image down (front) = +X, image up (back) = -X
        dir_map = {
            "left": [(0.0, -0.095), (0.0, 0.095), (0.095, 0.0), (-0.095, 0.0)],
            "right": [(0.0, 0.095), (0.0, -0.095), (0.095, 0.0), (-0.095, 0.0)],
            "front": [(0.095, 0.0), (-0.095, 0.0), (0.0, 0.095), (0.0, -0.095)],
            "back": [(-0.095, 0.0), (0.095, 0.0), (0.0, 0.095), (0.0, -0.095)],
            "auto": [(0.0, 0.095), (0.0, -0.095), (0.095, 0.0), (-0.095, 0.0)],
        }
        pts = rgbd.points_world
        val = rgbd.valid_mask
        elev = val & (pts[:, :, 2] > 0.016) & (pts[:, :, 2] < 0.165) & (np.hypot(pts[:, :, 0] - pick_xy[0], pts[:, :, 1] - pick_xy[1]) > 0.055)
        occ_xy = pts[elev, :2]
        for dx, dy in dir_map.get(direction, dir_map["auto"]):
            cand = np.array([ref_xy[0] + dx, ref_xy[1] + dy], dtype=np.float64)
            if 0.33 <= cand[0] <= 0.62 and -0.22 <= cand[1] <= 0.22:
                d_occ = float(np.min(np.linalg.norm(occ_xy - cand[None, :], axis=1))) if occ_xy.shape[0] > 0 else 1.0
                if d_occ >= 0.068:
                    return cand
        return find_free_tabletop_spot_from_depth(rgbd, avoid_xy=[ref_xy])

    def execute_turn(
        self,
        instruction: str,
        step_callback: Callable[[MultiObjectPandaEnv, int, str, float], None] | None = None,
    ) -> VLMTurnResult:
        """Capture live overhead PNG, query live VLM, back-project boxes to 3D, and execute physically."""
        self._step_cb = step_callback
        self._turn_arm_hit = False
        self._turn_held_hit = False
        self._turn_max_tilt = 0.0
        k_start = self._total_k

        rgbd = self._capture_from_home()
        try:
            plan = self.planner.plan_turn(rgbd, instruction)
        except Exception as exc:
            return VLMTurnResult(
                instruction=instruction,
                backend_name=self.planner.active_backend_desc,
                vlm_reasoning="",
                reply_message="",
                success=False,
                steps_executed=[],
                target_err_m=float("inf"),
                stacked_z_ok=False,
                arm_hit_divider=False,
                held_hit_divider=False,
                max_upright_tilt_deg=0.0,
                mihc_weights_n={},
                sim_duration_s=0.0,
                error=f"Live VLM error: {exc}",
            )

        print(f"    [Live VLM: {plan.backend_name}] {plan.reasoning}", flush=True)
        if not plan.steps:
            msg = plan.reply_message or "No tabletop action needed."
            print(f"    [VLM Reply] {msg}", flush=True)
            self.planner.record_turn(instruction, [], msg)
            return VLMTurnResult(
                instruction=instruction,
                backend_name=plan.backend_name,
                vlm_reasoning=plan.reasoning,
                reply_message=msg,
                success=True,
                steps_executed=[],
                target_err_m=0.0,
                stacked_z_ok=True,
                arm_hit_divider=False,
                held_hit_divider=False,
                max_upright_tilt_deg=0.0,
                mihc_weights_n={},
                sim_duration_s=0.0,
            )

        for idx, st in enumerate(plan.steps, start=1):
            print(
                f"    [VLM Step {idx}/{len(plan.steps)}] pick '{st.object_label}' {st.pick_box_yxyx} "
                f"-> {st.place_mode} {st.place_box_yxyx}",
                flush=True,
            )

        mihc_weights: dict[str, float] = {}
        steps_log: list[str] = []
        all_ok = True
        last_err = 0.0
        stacked_z_ok = True
        pending = deque(plan.steps)
        frag_boxes = list(plan.fragile_obstacle_boxes_yxyx)
        replans_used = 0

        while pending:
            step = pending.popleft()
            # Always use fresh live overhead depth before every step!
            if steps_log:
                rgbd = self._capture_from_home()

            pick_cl = backproject_vlm_box_3d(
                rgbd, step.pick_box_yxyx, mode="object", is_stacked=step.is_pick_stacked
            )
            if pick_cl is None:
                # Closed-loop visual replanning if an earlier step moved the target out of the predicted box!
                if replans_used < 1 and steps_log:
                    replans_used += 1
                    print("    [Closed-Loop Replan] Re-observing table with VLM for remaining step...", flush=True)
                    replan = self.planner.plan_turn(
                        rgbd,
                        instruction,
                        extra_context=f"Already executed: {', '.join(steps_log)}. Output ONLY the remaining step(s) from this fresh image.",
                    )
                    if replan.steps:
                        frag_boxes = list(replan.fragile_obstacle_boxes_yxyx) or frag_boxes
                        pending = deque(replan.steps)
                        continue
                all_ok = False
                continue

            support_top_z = 0.0
            support_excl: np.ndarray | None = None
            if step.place_mode == "stack_on_top":
                sup_cl = backproject_vlm_box_3d(rgbd, step.place_box_yxyx, mode="object")
                if sup_cl is None:
                    all_ok = False
                    continue
                dest_xy = sup_cl.center[:2].copy()
                support_top_z = float(sup_cl.top_z)
                support_excl = sup_cl.center[:2].copy()
            elif step.place_mode == "next_to":
                ref_cl = backproject_vlm_box_3d(rgbd, step.place_box_yxyx, mode="object")
                if ref_cl is None:
                    ref_cl = backproject_vlm_box_3d(rgbd, step.place_box_yxyx, mode="surface")
                if ref_cl is None:
                    all_ok = False
                    continue
                dest_xy = self._resolve_next_to_xy(rgbd, ref_cl.center[:2], step.next_to_dir, pick_cl.center[:2])
            else:
                surf_cl = backproject_vlm_box_3d(rgbd, step.place_box_yxyx, mode="surface")
                if surf_cl is None:
                    all_ok = False
                    continue
                dest_xy = surf_cl.center[:2].copy()

            ok, err_m, st_ok = self._execute_cluster_pick_and_place(
                rgbd,
                pick_cl,
                dest_xy,
                label=step.object_label,
                support_top_z=support_top_z,
                support_exclude_xy=support_excl,
                fragile_boxes_yxyx=frag_boxes,
                mihc_weights_log=mihc_weights,
                steps_log=steps_log,
            )
            all_ok = all_ok and ok
            last_err = err_m
            stacked_z_ok = stacked_z_ok and st_ok

        reply = plan.reply_message or ("Done: " + " -> ".join(steps_log))
        self.planner.record_turn(instruction, steps_log, reply)

        success = (
            all_ok
            and (last_err < 0.038)
            and stacked_z_ok
            and (not self._turn_arm_hit)
            and (not self._turn_held_hit)
            and (self._turn_max_tilt < 10.0)
        )
        return VLMTurnResult(
            instruction=instruction,
            backend_name=plan.backend_name,
            vlm_reasoning=plan.reasoning,
            reply_message=reply,
            success=success,
            steps_executed=steps_log,
            target_err_m=last_err,
            stacked_z_ok=stacked_z_ok,
            arm_hit_divider=self._turn_arm_hit,
            held_hit_divider=self._turn_held_hit,
            max_upright_tilt_deg=self._turn_max_tilt,
            mihc_weights_n=mihc_weights,
            sim_duration_s=(self._total_k - k_start) * self.env.dt,
        )
