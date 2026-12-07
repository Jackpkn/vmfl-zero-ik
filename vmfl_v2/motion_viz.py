"""Live 3D Motion-Planning, Obstacle OBB, Pose Frame, and MIHC Force Overlay for MuJoCo Viewer.

Renders purely into ``viewer.user_scn`` (passive GUI overlay only — zero physics impact,
zero visibility to ``mj_multiRay`` depth/RGB cameras, zero simulator ground-truth leaks):
  - Planned 3D trajectory: Harmonic PDE streamlines (cyan), RRT-Connect escape paths (gold),
    deformable fold arcs (magenta), plus executed EE breadcrumb trail (mint)
  - Perceived 3D obstacle OBBs from live RGB-D depth (translucent red / fragile cyan boxes)
  - Synthesized 6-DoF target pose frame (RGB XYZ triad)
  - Placement footprint ring (green = safe, red = occupied/unstable) & verified free slot ring
  - Live MIHC sensorless external force vector arrow at EE & active ESDF repulsion arrows
"""

from __future__ import annotations

from collections import deque
import math
import threading
from typing import Any, Sequence

import mujoco
import numpy as np


_EYE3_FLAT = np.eye(3, dtype=np.float64).ravel()
_ZERO3 = np.zeros(3, dtype=np.float64)


def trace_harmonic_streamline(
    pde: Any,
    u_grid: np.ndarray,
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    *,
    step_m: float = 0.015,
    max_points: int = 34,
) -> np.ndarray:
    """Trace a smooth 3D streamline from ``start_xyz`` to ``goal_xyz`` along the Harmonic PDE flow."""
    cur = np.asarray(start_xyz, dtype=np.float64).reshape(3).copy()
    goal = np.asarray(goal_xyz, dtype=np.float64).reshape(3)
    pts: list[np.ndarray] = [cur.copy()]
    for _ in range(max(2, int(max_points) - 1)):
        err = goal - cur
        dist = float(np.linalg.norm(err))
        if dist <= step_m * 1.1:
            pts.append(goal.copy())
            break
        direct = err / max(dist, 1e-9)
        if dist > 0.055:
            pdir = pde.flow_direction(u_grid, cur)
            if float(np.linalg.norm(pdir)) > 0.5:
                w = float(np.clip((dist - 0.045) / 0.055, 0.0, 1.0))
                vdir = w * pdir + (1.0 - w) * direct
                vdir /= max(float(np.linalg.norm(vdir)), 1e-9)
            else:
                vdir = direct
        else:
            vdir = direct
        cur = cur + step_m * vdir
        pts.append(cur.copy())
    return np.asarray(pts, dtype=np.float64)


class MotionVizState:
    """Thread-safe container holding the latest planned trajectory, OBBs, pose, and live force."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        show_obstacles: bool = False,
        show_debug_extras: bool = False,
        max_trail_points: int = 44,
    ) -> None:
        self._lock = threading.Lock()
        self.enabled: bool = bool(enabled)
        self.show_obstacles: bool = bool(show_obstacles)
        self.show_debug_extras: bool = bool(show_debug_extras)
        self.planned_path_xyz: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.planner_kind: str = "harmonic_pde"  # "harmonic_pde" | "rrt_connect" | "fold_arc"
        self.goal_xyz: np.ndarray | None = None
        self.ee_trail: deque[np.ndarray] = deque(maxlen=max(4, int(max_trail_points)))
        self.obstacle_obbs: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
        self.target_pos: np.ndarray | None = None
        self.target_rot: np.ndarray | None = None
        self.placement_ring_xyz: np.ndarray | None = None
        self.placement_ring_radius: float = 0.035
        self.placement_safe: bool = True
        self.free_slot_xyz: np.ndarray | None = None
        self.free_slot_radius: float = 0.035
        self.ee_pos: np.ndarray | None = None
        self.ee_force_n: np.ndarray = np.zeros(3, dtype=np.float64)
        self.repulsion_arrows: list[tuple[np.ndarray, np.ndarray]] = []

    def clear_turn(self) -> None:
        with self._lock:
            self.planned_path_xyz = np.zeros((0, 3), dtype=np.float64)
            self.goal_xyz = None
            self.ee_trail.clear()
            self.target_pos = None
            self.target_rot = None
            self.placement_ring_xyz = None
            self.repulsion_arrows.clear()

    def set_planned_path(
        self,
        path_xyz: Sequence[Sequence[float]] | np.ndarray,
        *,
        planner_kind: str = "harmonic_pde",
        goal_xyz: np.ndarray | None = None,
        reset_trail: bool = True,
    ) -> None:
        if not self.enabled:
            return
        arr = np.asarray(path_xyz, dtype=np.float64).reshape(-1, 3)
        with self._lock:
            self.planned_path_xyz = arr.copy()
            self.planner_kind = str(planner_kind)
            self.goal_xyz = (
                np.asarray(goal_xyz, dtype=np.float64).reshape(3).copy()
                if goal_xyz is not None
                else (arr[-1].copy() if arr.shape[0] > 0 else None)
            )
            if reset_trail:
                self.ee_trail.clear()
                if arr.shape[0] > 0:
                    self.ee_trail.append(arr[0].copy())

    def set_obstacles(self, obstacles: Sequence[Any]) -> None:
        if not self.enabled:
            return
        parsed: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
        for obs in obstacles:
            if hasattr(obs, "center") and hasattr(obs, "half_extents"):
                ctr = np.asarray(obs.center, dtype=np.float64).reshape(3).copy()
                he = np.asarray(obs.half_extents, dtype=np.float64).reshape(3).copy()
                yaw = float(getattr(obs, "yaw_rad", 0.0))
                fragile = bool(getattr(obs, "is_fragile", False))
                parsed.append((ctr, he, yaw, fragile))
            elif isinstance(obs, (tuple, list)) and len(obs) >= 6:
                ctr = np.array([float(obs[0]), float(obs[1]), float(obs[2])], dtype=np.float64)
                he = np.array([float(obs[3]), float(obs[4]), float(obs[5])], dtype=np.float64)
                fragile = len(obs) >= 7 and str(obs[6]).lower() == "fragile"
                parsed.append((ctr, he, 0.0, fragile))
        with self._lock:
            self.obstacle_obbs = parsed[:14]

    def set_target_pose(self, pos: np.ndarray | None, rot: np.ndarray | None = None) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.target_pos = None if pos is None else np.asarray(pos, dtype=np.float64).reshape(3).copy()
            self.target_rot = None if rot is None else np.asarray(rot, dtype=np.float64).reshape(3, 3).copy()

    def set_placement_footprint(
        self,
        center_xyz: np.ndarray | None,
        radius_m: float = 0.035,
        *,
        is_safe: bool = True,
    ) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.placement_ring_xyz = (
                None if center_xyz is None else np.asarray(center_xyz, dtype=np.float64).reshape(3).copy()
            )
            self.placement_ring_radius = float(max(0.015, radius_m))
            self.placement_safe = bool(is_safe)

    def set_free_slot(self, center_xyz: np.ndarray | None, radius_m: float = 0.035) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.free_slot_xyz = (
                None if center_xyz is None else np.asarray(center_xyz, dtype=np.float64).reshape(3).copy()
            )
            self.free_slot_radius = float(max(0.018, radius_m))

    def update_live_state(
        self,
        ee_pos: np.ndarray,
        ee_force_n: np.ndarray | None = None,
        repulsion_arrows: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if not self.enabled:
            return
        ep = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        ef = np.zeros(3, dtype=np.float64) if ee_force_n is None else np.asarray(ee_force_n, dtype=np.float64).reshape(3)
        with self._lock:
            self.ee_pos = ep.copy()
            self.ee_force_n = ef.copy()
            if not self.ee_trail or float(np.linalg.norm(ep - self.ee_trail[-1])) >= 0.012:
                self.ee_trail.append(ep.copy())
            if repulsion_arrows is not None:
                self.repulsion_arrows = [
                    (np.asarray(p, dtype=np.float64).reshape(3).copy(), np.asarray(v, dtype=np.float64).reshape(3).copy())
                    for p, v in repulsion_arrows[:6]
                ]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "show_obstacles": self.show_obstacles,
                "show_debug_extras": self.show_debug_extras,
                "planned_path_xyz": self.planned_path_xyz.copy(),
                "planner_kind": self.planner_kind,
                "goal_xyz": None if self.goal_xyz is None else self.goal_xyz.copy(),
                "ee_trail": [p.copy() for p in self.ee_trail],
                "obstacle_obbs": list(self.obstacle_obbs),
                "target_pos": None if self.target_pos is None else self.target_pos.copy(),
                "target_rot": None if self.target_rot is None else self.target_rot.copy(),
                "placement_ring_xyz": None if self.placement_ring_xyz is None else self.placement_ring_xyz.copy(),
                "placement_ring_radius": self.placement_ring_radius,
                "placement_safe": self.placement_safe,
                "free_slot_xyz": None if self.free_slot_xyz is None else self.free_slot_xyz.copy(),
                "free_slot_radius": self.free_slot_radius,
                "ee_pos": None if self.ee_pos is None else self.ee_pos.copy(),
                "ee_force_n": self.ee_force_n.copy(),
                "repulsion_arrows": list(self.repulsion_arrows),
            }


def _add_sphere(scn: Any, idx: int, pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> int:
    if idx >= scn.maxgeom:
        return idx
    mujoco.mjv_initGeom(
        scn.geoms[idx],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        _EYE3_FLAT,
        np.array(rgba, dtype=np.float32),
    )
    return idx + 1


def _add_connector(
    scn: Any,
    idx: int,
    geom_type: int,
    width: float,
    p0: np.ndarray,
    p1: np.ndarray,
    rgba: tuple[float, float, float, float],
) -> int:
    if idx >= scn.maxgeom:
        return idx
    if float(np.linalg.norm(p1 - p0)) < 1e-4:
        return idx
    g = scn.geoms[idx]
    mujoco.mjv_initGeom(g, geom_type, _ZERO3, _ZERO3, _EYE3_FLAT, np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, geom_type, float(width), np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))
    return idx + 1


def _add_ring(
    scn: Any,
    idx: int,
    center_xyz: np.ndarray,
    radius_m: float,
    rgba: tuple[float, float, float, float],
    *,
    n_seg: int = 14,
    width: float = 0.0025,
) -> int:
    z = float(center_xyz[2]) + 0.004
    cx, cy = float(center_xyz[0]), float(center_xyz[1])
    pts = [
        np.array([cx + radius_m * math.cos(2.0 * math.pi * k / n_seg), cy + radius_m * math.sin(2.0 * math.pi * k / n_seg), z])
        for k in range(n_seg)
    ]
    for k in range(n_seg):
        idx = _add_connector(scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE, width, pts[k], pts[(k + 1) % n_seg], rgba)
    return idx


def render_motion_viz_into_scene(user_scn: Any, state: MotionVizState, *, append: bool = False) -> int:
    """Populate MuJoCo viewer ``user_scn`` or offscreen ``Renderer.scene`` with live trajectory overlays."""
    snap = state.snapshot()
    if not snap["enabled"]:
        if not append:
            user_scn.ngeom = 0
        return int(user_scn.ngeom) if append else 0

    idx = int(user_scn.ngeom) if append else 0

    # 1. Planned 3D trajectory (cyan = Harmonic PDE, gold = RRT-Connect, violet = fold arc)
    path = snap["planned_path_xyz"]
    kind = snap["planner_kind"]
    if kind == "rrt_connect":
        p_rgba = (1.0, 0.65, 0.08, 0.95)
    elif kind == "fold_arc":
        p_rgba = (0.85, 0.30, 1.0, 0.92)
    else:
        p_rgba = (0.05, 0.88, 1.0, 0.90)

    if path.shape[0] >= 2:
        for i in range(path.shape[0] - 1):
            idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0032, path[i], path[i + 1], p_rgba)
        if kind == "rrt_connect":
            for i in range(1, path.shape[0] - 1):
                idx = _add_sphere(user_scn, idx, path[i], 0.006, (1.0, 0.82, 0.25, 0.95))

    if snap["goal_xyz"] is not None:
        idx = _add_sphere(user_scn, idx, snap["goal_xyz"], 0.009, p_rgba)

    # 2. Executed EE breadcrumb trail (soft mint)
    trail = snap["ee_trail"]
    if len(trail) >= 2:
        for i in range(len(trail) - 1):
            idx = _add_connector(
                user_scn,
                idx,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.0020,
                trail[i],
                trail[i + 1],
                (0.35, 1.0, 0.65, 0.72),
            )

    # 3-7. Optional debug overlays (triad, placement rings, MIHC force arrow, obstacle OBBs)
    if snap["show_debug_extras"]:
        if snap["target_pos"] is not None:
            tp = snap["target_pos"]
            tr = snap["target_rot"] if snap["target_rot"] is not None else np.eye(3, dtype=np.float64)
            axis_len = 0.052
            idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_ARROW, 0.0026, tp, tp + axis_len * tr[:, 0], (1.0, 0.2, 0.2, 0.95))
            idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_ARROW, 0.0026, tp, tp + axis_len * tr[:, 1], (0.2, 1.0, 0.2, 0.95))
            idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_ARROW, 0.0026, tp, tp + axis_len * tr[:, 2], (0.2, 0.55, 1.0, 0.95))

        if snap["placement_ring_xyz"] is not None:
            ring_rgba = (0.15, 0.95, 0.35, 0.92) if snap["placement_safe"] else (1.0, 0.15, 0.15, 0.95)
            idx = _add_ring(user_scn, idx, snap["placement_ring_xyz"], snap["placement_ring_radius"], ring_rgba, width=0.0032)

        if snap["free_slot_xyz"] is not None:
            idx = _add_ring(
                user_scn,
                idx,
                snap["free_slot_xyz"],
                snap["free_slot_radius"],
                (0.20, 0.92, 0.78, 0.65),
                n_seg=12,
                width=0.0020,
            )

        if snap["ee_pos"] is not None:
            f_vec = snap["ee_force_n"]
            f_mag = float(np.linalg.norm(f_vec))
            if f_mag > 0.8:
                arrow_len = min(0.18, 0.015 * f_mag)
                f_end = snap["ee_pos"] + arrow_len * (f_vec / f_mag)
                f_rgba = (1.0, 0.25, 0.10, 0.95) if f_mag > 8.0 else (1.0, 0.85, 0.12, 0.92)
                idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_ARROW, 0.0045, snap["ee_pos"], f_end, f_rgba)

        for l_pos, r_vec in snap["repulsion_arrows"]:
            idx = _add_connector(user_scn, idx, mujoco.mjtGeom.mjGEOM_ARROW, 0.0030, l_pos, l_pos + r_vec, (1.0, 0.35, 0.15, 0.88))

    if snap["show_obstacles"]:
        for ctr, he, yaw, fragile in snap["obstacle_obbs"]:
            if idx >= user_scn.maxgeom:
                break
            cy, sy = math.cos(yaw), math.sin(yaw)
            rot_z = np.array([cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            obb_rgba = (0.20, 0.75, 1.0, 0.22) if fragile else (0.98, 0.32, 0.18, 0.18)
            mujoco.mjv_initGeom(
                user_scn.geoms[idx],
                mujoco.mjtGeom.mjGEOM_BOX,
                he,
                ctr,
                rot_z,
                np.array(obb_rgba, dtype=np.float32),
            )
            idx += 1

    user_scn.ngeom = idx
    return idx
