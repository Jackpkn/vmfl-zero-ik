"""Whole-Arm Tight-Clutter Collision Prediction & C-Space RRT-Connect Escape Planner.

Handles cramped 3D clutter (overhead shelves, deep compartments, narrow barriers)
where end-effector harmonic flow + local 1-DoF null-space swivel cannot prevent
elbow/forearm link collisions or local pockets:

1. ``whole_arm_min_clearance`` — Computes exact minimum distance from robot arm
   capsules (``link3..hand`` + inter-link midpoints + EE) to all perceived
   ``ObstacleBox3D``s strictly through ``RobotSensorBoundary.compute_arm_kinematics``.
2. ``predict_pde_whole_arm_clear`` — Fast (< 3 ms) virtual kinematic rollout of the
   3D Harmonic PDE + Khatib null-space controller to detect impending forearm/elbow
   collisions or traps *before* moving physically.
3. ``WholeArmRRTPlanner`` — Multi-seed null-space collision-free IK + 7-DoF
   Bidirectional RRT-Connect + path shortcutter generating verified whole-arm
   collision-free joint waypoints for 1 kHz torque-impedance execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from vmfl_v2.esdf_grid import ObstacleOBB3D, VoxelESDF3D, box_or_obb_sdf_and_normal
from vmfl_v2.se3_field_net import ObstacleBox3D, SE3HarmonicPDE3D, so3_log_error
from vmfl_v2.sensor_boundary import RobotSensorBoundary


# Physical capsule radii (m) for Panda moving links (matches link3..hand in _PANDA_SELF_FILTER_BODIES)
_PANDA_COLLISION_LINK_RADII: tuple[tuple[int, float], ...] = (
    (3, 0.058),  # link3 upper arm
    (4, 0.060),  # link4 elbow
    (5, 0.054),  # link5 forearm
    (6, 0.052),  # link6 wrist1
    (7, 0.048),  # link7 wrist2
    (8, 0.050),  # hand palm base
)
_PANDA_SEGMENTS: tuple[tuple[int, int, float], ...] = (
    (3, 4, 0.058),
    (4, 5, 0.056),
    (5, 7, 0.052),
    (7, 8, 0.048),
)


@dataclass(frozen=True)
class WholeArmPlanResult:
    """Result of whole-arm C-space RRT-Connect planning."""

    success: bool
    waypoints_q: list[np.ndarray]
    min_clearance_m: float
    message: str


def _extract_collision_spheres(
    link_spheres: Sequence[tuple[np.ndarray, float]],
    ee_pos: np.ndarray,
    *,
    ee_rot: np.ndarray | None = None,
    ee_radius_m: float = 0.024,
) -> list[tuple[np.ndarray, float, bool]]:
    """Build physical arm capsule samples from ``RobotSensorBoundary`` link spheres."""
    out: list[tuple[np.ndarray, float, bool]] = []
    n = len(link_spheres)
    if n >= 9:
        for idx, rad in _PANDA_COLLISION_LINK_RADII:
            out.append((np.asarray(link_spheres[idx][0], dtype=np.float64), rad, False))
        for i0, i1, rad in _PANDA_SEGMENTS:
            p0 = np.asarray(link_spheres[i0][0], dtype=np.float64)
            p1 = np.asarray(link_spheres[i1][0], dtype=np.float64)
            out.append((0.5 * (p0 + p1), rad, False))
            out.append((0.75 * p0 + 0.25 * p1, rad, False))
    else:
        for pos, rad in link_spheres[2:]:
            out.append((np.asarray(pos, dtype=np.float64), min(float(rad), 0.058), False))

    ee = np.asarray(ee_pos, dtype=np.float64)
    if ee_rot is not None:
        rot = np.asarray(ee_rot, dtype=np.float64)
        jaw_y = rot[:, 1]
        app_z = rot[:, 2]
        # Open parallel-jaw finger pads & housings extend +-44 mm laterally along hand Y
        for sign in (-1.0, 1.0):
            out.append((ee + sign * 0.044 * jaw_y, 0.024, True))
            out.append((ee - 0.032 * app_z + sign * 0.044 * jaw_y, 0.026, True))
            out.append((ee - 0.065 * app_z + sign * 0.036 * jaw_y, 0.036, False))
    out.append((ee, float(ee_radius_m), True))
    return out


def whole_arm_min_clearance(
    q: np.ndarray,
    obstacles: Sequence[Any],
    boundary: RobotSensorBoundary,
    *,
    ee_radius_m: float = 0.024,
    table_z: float | None = None,
    ignore_ee_near_pos: np.ndarray | None = None,
    ignore_ee_radius_m: float = 0.065,
    payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
    esdf: VoxelESDF3D | None = None,
) -> float:
    """Return signed minimum surface clearance (m) across arm capsules & oriented held payload spheres."""
    if not obstacles and esdf is None and table_z is None:
        return float("inf")

    ee_pos, ee_rot, _, _, link_spheres = boundary.compute_arm_kinematics(np.asarray(q, dtype=np.float64))
    min_clr = float("inf")

    if obstacles or esdf is not None:
        spheres = _extract_collision_spheres(
            link_spheres, ee_pos, ee_rot=ee_rot, ee_radius_m=ee_radius_m
        )
        check_centers: list[np.ndarray] = []
        check_radii: list[float] = []
        for center, rad, is_ee in spheres:
            if is_ee and ignore_ee_near_pos is not None:
                if float(np.linalg.norm(center - ignore_ee_near_pos)) < ignore_ee_radius_m:
                    continue
            check_centers.append(center)
            check_radii.append(float(rad))

        # Oriented held payload multi-spheres transformed by candidate ee_pose(q)
        for p_loc, p_rad in payload_local_spheres:
            p_w = ee_pos + ee_rot @ np.asarray(p_loc, dtype=np.float64).reshape(3)
            check_centers.append(p_w)
            check_radii.append(float(p_rad))

        if check_centers:
            c_arr = np.asarray(check_centers, dtype=np.float64)
            r_arr = np.asarray(check_radii, dtype=np.float64)
            if obstacles:
                sd_obs, _, _ = box_or_obb_sdf_and_normal(c_arr, obstacles)
                min_clr = min(min_clr, float(np.min(sd_obs - r_arr)))
            elif esdf is not None:
                sd_esdf, _ = esdf.query(c_arr)
                min_clr = min(min_clr, float(np.min(sd_esdf - r_arr)))

    # Keep forearm/elbow/wrist (plus high-transit EE & held payload) cleanly above tabletop plane
    if table_z is not None and len(link_spheres) >= 9:
        for idx, rad in _PANDA_COLLISION_LINK_RADII[:-1]:  # link3..link7 stay above table
            lz = float(link_spheres[idx][0][2])
            min_clr = min(min_clr, (lz - rad) - float(table_z))
        # When transiting above table (not descending to table target), guard EE + payload against dipping into table
        if ignore_ee_near_pos is None or float(ignore_ee_near_pos[2]) > float(table_z) + 0.08:
            min_clr = min(min_clr, (float(ee_pos[2]) - 0.025) - float(table_z))
            for p_loc, p_rad in payload_local_spheres:
                pz = float(ee_pos[2] + (ee_rot @ np.asarray(p_loc, dtype=np.float64).reshape(3))[2])
                min_clr = min(min_clr, (pz - 0.85 * float(p_rad)) - float(table_z))

    return min_clr


def predict_pde_whole_arm_clear(
    q_start: np.ndarray,
    goal_pos: np.ndarray,
    R_des: np.ndarray,
    pde: SE3HarmonicPDE3D,
    u_grid: np.ndarray,
    obstacles: Sequence[Any],
    boundary: RobotSensorBoundary,
    *,
    min_clearance_m: float = 0.002,
    ee_radius_m: float = 0.024,
    table_z: float | None = None,
    payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
    esdf: VoxelESDF3D | None = None,
) -> tuple[bool, float]:
    """Virtual kinematic check: does the 3D Harmonic PDE reach ``goal_pos`` without arm/payload collisions?"""
    if not obstacles and esdf is None:
        return True, float("inf")

    q = np.asarray(q_start, dtype=np.float64).copy()
    goal = np.asarray(goal_pos, dtype=np.float64)
    worst_clr = float("inf")
    dt_v = 0.045

    for step in range(55):
        ee_pos, ee_rot, Jp, Jr, link_spheres = boundary.compute_arm_kinematics(q)
        err_p = goal - ee_pos
        dist = float(np.linalg.norm(err_p))
        if dist < 0.030:
            return True, worst_clr

        if step >= 2:
            clr = whole_arm_min_clearance(
                q,
                obstacles,
                boundary,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=goal,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            )
            worst_clr = min(worst_clr, clr)
            if clr < min_clearance_m:
                return False, worst_clr

        direct_dir = err_p / max(dist, 1e-9)
        if dist > 0.055:
            pde_dir = pde.flow_direction(u_grid, ee_pos)
            if float(np.linalg.norm(pde_dir)) > 0.5:
                w_pde = float(np.clip((dist - 0.045) / 0.055, 0.0, 1.0))
                v_dir = w_pde * pde_dir + (1.0 - w_pde) * direct_dir
                v_dir /= max(float(np.linalg.norm(v_dir)), 1e-9)
            else:
                v_dir = direct_dir
        else:
            v_dir = direct_dir

        spd = min(0.24, max(0.06, 2.5 * dist))
        v_des = spd * v_dir
        w_des = 2.2 * so3_log_error(R_des, ee_rot)

        J = np.vstack([Jp, Jr])
        JJt = J @ J.T + 0.002 * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)
        xdot = np.concatenate([v_des, w_des])
        qd_task = J_pinv @ xdot

        # Include home pull in nullspace during virtual prediction
        N = np.eye(7) - J_pinv @ J
        qdot = qd_task + N @ (0.5 * (boundary.q_home - q))
        qd_norm = float(np.max(np.abs(qdot)))
        if qd_norm > 2.0:
            qdot *= 2.0 / qd_norm
        q = np.clip(q + dt_v * qdot, boundary.q_min + 0.04, boundary.q_max - 0.04)

    final_ee, _, _, _, _ = boundary.compute_arm_kinematics(q)
    reached = float(np.linalg.norm(goal - final_ee)) < 0.055
    return reached, worst_clr


class WholeArmRRTPlanner:
    """Whole-body 7-DoF Bidirectional RRT-Connect + Collision-Free Null-Space IK Escape."""

    def __init__(
        self,
        boundary: RobotSensorBoundary,
        *,
        clearance_margin_m: float = 0.005,
        step_rad: float = 0.22,
        edge_check_rad: float = 0.045,
        max_iters: int = 380,
        seed: int = 17,
    ) -> None:
        self.boundary = boundary
        self.clearance_margin_m = float(clearance_margin_m)
        self.step_rad = float(step_rad)
        self.edge_check_rad = float(edge_check_rad)
        self.max_iters = int(max_iters)
        self.rng = np.random.default_rng(int(seed))

    def is_config_free(
        self,
        q: np.ndarray,
        obstacles: Sequence[Any],
        *,
        ee_radius_m: float = 0.024,
        table_z: float | None = None,
        ignore_ee_near_pos: np.ndarray | None = None,
        payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> bool:
        clr = whole_arm_min_clearance(
            q,
            obstacles,
            self.boundary,
            ee_radius_m=ee_radius_m,
            table_z=table_z,
            ignore_ee_near_pos=ignore_ee_near_pos,
            payload_local_spheres=payload_local_spheres,
            esdf=esdf,
        )
        return clr >= self.clearance_margin_m

    def is_edge_free(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        obstacles: Sequence[Any],
        *,
        ee_radius_m: float = 0.024,
        table_z: float | None = None,
        ignore_ee_near_pos: np.ndarray | None = None,
        payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> bool:
        dist = float(np.linalg.norm(q1 - q0))
        n_steps = max(2, int(np.ceil(dist / self.edge_check_rad)) + 1)
        for k in range(1, n_steps):
            alpha = k / float(n_steps - 1)
            q_mid = (1.0 - alpha) * q0 + alpha * q1
            if not self.is_config_free(
                q_mid,
                obstacles,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=ignore_ee_near_pos,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            ):
                return False
        return True

    def solve_collision_free_goal_q(
        self,
        goal_pos: np.ndarray,
        R_des: np.ndarray,
        obstacles: Sequence[Any],
        q_seed: np.ndarray,
        *,
        ee_radius_m: float = 0.024,
        table_z: float | None = None,
        n_seeds: int = 10,
        payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> np.ndarray | None:
        """Multi-seed damped IK finding a collision-free joint configuration for ``(goal_pos, R_des)``."""
        q_lo = self.boundary.q_min + 0.05
        q_hi = self.boundary.q_max - 0.05
        goal = np.asarray(goal_pos, dtype=np.float64)

        seeds: list[np.ndarray] = [np.clip(q_seed, q_lo, q_hi)]
        for k in range(n_seeds):
            # Vary elbow swivel angles & shoulder configurations to escape shelves/walls
            q_s = np.clip(self.boundary.q_home.copy(), q_lo, q_hi)
            if k == 0:
                q_s = np.clip(q_seed.copy(), q_lo, q_hi)
                q_s[2] += 0.65
            elif k == 1:
                q_s = np.clip(q_seed.copy(), q_lo, q_hi)
                q_s[2] -= 0.65
            else:
                q_s = self.rng.uniform(q_lo, q_hi)
            seeds.append(q_s)

        best_free_q: np.ndarray | None = None
        best_free_score = float("inf")

        for s_q in seeds:
            q = s_q.copy()
            for _ in range(55):
                ee_pos, ee_rot, Jp, Jr, _ = self.boundary.compute_arm_kinematics(q)
                ep = goal - ee_pos
                er = so3_log_error(R_des, ee_rot)
                if float(np.linalg.norm(ep)) < 0.008 and float(np.linalg.norm(er)) < 0.08:
                    break
                J = np.vstack([Jp, Jr])
                JJt = J @ J.T + 0.0025 * np.eye(6)
                J_pinv = J.T @ np.linalg.inv(JJt)
                e6 = np.concatenate([np.clip(ep, -0.06, 0.06), np.clip(er, -0.25, 0.25)])
                N = np.eye(7) - J_pinv @ J
                dq = 0.85 * (J_pinv @ e6) + 0.15 * (N @ (self.boundary.q_home - q))
                q = np.clip(q + dq, q_lo, q_hi)

            ee_pos, ee_rot, _, _, _ = self.boundary.compute_arm_kinematics(q)
            p_err = float(np.linalg.norm(goal - ee_pos))
            r_err = float(np.linalg.norm(so3_log_error(R_des, ee_rot)))
            if p_err > 0.025 or r_err > 0.20:
                continue
            clr = whole_arm_min_clearance(
                q,
                obstacles,
                self.boundary,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=goal,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            )
            if clr >= self.clearance_margin_m:
                score = float(np.linalg.norm(q - q_seed)) + 8.0 * p_err - 1.0 * min(clr, 0.04)
                if score < best_free_score:
                    best_free_score = score
                    best_free_q = q.copy()

        return best_free_q

    def _extend(
        self,
        nodes: list[np.ndarray],
        parents: list[int],
        q_target: np.ndarray,
        obstacles: Sequence[Any],
        *,
        ee_radius_m: float,
        table_z: float | None,
        ignore_ee_near_pos: np.ndarray | None,
        payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> tuple[str, int]:
        arr = np.asarray(nodes, dtype=np.float64)
        dists = np.linalg.norm(arr - q_target[None, :], axis=1)
        near_idx = int(np.argmin(dists))
        q_near = nodes[near_idx]
        d = float(dists[near_idx])
        if d <= 1e-6:
            return "REACHED", near_idx
        q_new = q_target.copy() if d <= self.step_rad else (q_near + (self.step_rad / d) * (q_target - q_near))
        if not self.is_edge_free(
            q_near,
            q_new,
            obstacles,
            ee_radius_m=ee_radius_m,
            table_z=table_z,
            ignore_ee_near_pos=ignore_ee_near_pos,
            payload_local_spheres=payload_local_spheres,
            esdf=esdf,
        ):
            return "TRAPPED", near_idx
        nodes.append(q_new)
        parents.append(near_idx)
        return ("REACHED" if d <= self.step_rad else "ADVANCED"), len(nodes) - 1

    def plan_to_pose(
        self,
        q_start: np.ndarray,
        goal_pos: np.ndarray,
        R_des: np.ndarray,
        obstacles: Sequence[Any],
        *,
        ee_radius_m: float = 0.024,
        table_z: float | None = None,
        payload_local_spheres: Sequence[tuple[np.ndarray, float]] = (),
        esdf: VoxelESDF3D | None = None,
    ) -> WholeArmPlanResult:
        """Solve collision-free goal IK and plan shortcutted Bidirectional RRT-Connect path."""
        q_lo = self.boundary.q_min + 0.05
        q_hi = self.boundary.q_max - 0.05
        q0 = np.clip(np.asarray(q_start, dtype=np.float64), q_lo, q_hi)
        goal = np.asarray(goal_pos, dtype=np.float64)

        q_goal = self.solve_collision_free_goal_q(
            goal,
            R_des,
            obstacles,
            q0,
            ee_radius_m=ee_radius_m,
            table_z=table_z,
            payload_local_spheres=payload_local_spheres,
            esdf=esdf,
        )
        if q_goal is None:
            return WholeArmPlanResult(
                success=False,
                waypoints_q=[],
                min_clearance_m=-1.0,
                message="No collision-free 7-DoF IK configuration found around tight clutter.",
            )

        if self.is_edge_free(
            q0,
            q_goal,
            obstacles,
            ee_radius_m=ee_radius_m,
            table_z=table_z,
            ignore_ee_near_pos=goal,
            payload_local_spheres=payload_local_spheres,
            esdf=esdf,
        ):
            clr = min(
                whole_arm_min_clearance(
                    q_goal,
                    obstacles,
                    self.boundary,
                    ee_radius_m=ee_radius_m,
                    table_z=table_z,
                    ignore_ee_near_pos=goal,
                    payload_local_spheres=payload_local_spheres,
                    esdf=esdf,
                ),
                whole_arm_min_clearance(
                    0.5 * (q0 + q_goal),
                    obstacles,
                    self.boundary,
                    ee_radius_m=ee_radius_m,
                    table_z=table_z,
                    ignore_ee_near_pos=goal,
                    payload_local_spheres=payload_local_spheres,
                    esdf=esdf,
                ),
            )
            return WholeArmPlanResult(
                success=True,
                waypoints_q=[q0, q_goal],
                min_clearance_m=float(clr),
                message="Direct C-space path verified collision-free.",
            )

        nodes_a: list[np.ndarray] = [q0]
        parents_a: list[int] = [-1]
        nodes_b: list[np.ndarray] = [q_goal]
        parents_b: list[int] = [-1]
        a_is_start = True
        connected_pair: tuple[int, int] | None = None

        for _ in range(self.max_iters):
            q_rand = (
                (nodes_b[0] if self.rng.random() < 0.25 else self.rng.uniform(q_lo, q_hi))
                if a_is_start
                else (nodes_a[0] if self.rng.random() < 0.25 else self.rng.uniform(q_lo, q_hi))
            )
            st_a, idx_a = self._extend(
                nodes_a,
                parents_a,
                q_rand,
                obstacles,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=goal,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            )
            if st_a != "TRAPPED":
                q_bridge = nodes_a[idx_a]
                # RRT-Connect greedy connect steps
                for _ in range(16):
                    st_b, idx_b = self._extend(
                        nodes_b,
                        parents_b,
                        q_bridge,
                        obstacles,
                        ee_radius_m=ee_radius_m,
                        table_z=table_z,
                        ignore_ee_near_pos=goal,
                        payload_local_spheres=payload_local_spheres,
                        esdf=esdf,
                    )
                    if st_b == "REACHED":
                        connected_pair = (idx_a, idx_b) if a_is_start else (idx_b, idx_a)
                        break
                    if st_b == "TRAPPED":
                        break
            if connected_pair is not None:
                break

            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            a_is_start = not a_is_start

        if connected_pair is None:
            return WholeArmPlanResult(
                success=False,
                waypoints_q=[],
                min_clearance_m=-1.0,
                message="Whole-arm RRT-Connect could not find a collision-free C-space corridor.",
            )

        # Normalize back to start tree / goal tree before extracting trace
        start_nodes, start_parents = (nodes_a, parents_a) if a_is_start else (nodes_b, parents_b)
        goal_nodes, goal_parents = (nodes_b, parents_b) if a_is_start else (nodes_a, parents_a)

        path_start: list[np.ndarray] = []
        cur = connected_pair[0]
        while cur >= 0:
            path_start.append(start_nodes[cur])
            cur = start_parents[cur]
        path_start.reverse()

        path_goal: list[np.ndarray] = []
        cur = connected_pair[1]
        while cur >= 0:
            path_goal.append(goal_nodes[cur])
            cur = goal_parents[cur]

        raw_path = path_start + path_goal[1:]

        # Smooth path via random collision-free C-space shortcutting
        for _ in range(36):
            if len(raw_path) <= 2:
                break
            i = int(self.rng.integers(0, len(raw_path) - 2))
            j = int(self.rng.integers(i + 2, len(raw_path)))
            if self.is_edge_free(
                raw_path[i],
                raw_path[j],
                obstacles,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=goal,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            ):
                raw_path = raw_path[: i + 1] + raw_path[j:]

        min_clr = min(
            whole_arm_min_clearance(
                wp,
                obstacles,
                self.boundary,
                ee_radius_m=ee_radius_m,
                table_z=table_z,
                ignore_ee_near_pos=goal,
                payload_local_spheres=payload_local_spheres,
                esdf=esdf,
            )
            for wp in raw_path[1:]
        )
        return WholeArmPlanResult(
            success=True,
            waypoints_q=raw_path,
            min_clearance_m=float(min_clr),
            message=f"Planned collision-free C-space path ({len(raw_path)} waypoints, min_clr={min_clr*100:.1f} cm).",
        )
