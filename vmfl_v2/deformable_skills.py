"""Deformable Object Perception (Geodesic Skeleton) & Tension-Guarded Manipulation.

Addresses ropes, cables, straps, and cloth corners where rigid-body PCA grabs
empty air at the bounding-box centroid of U/C/S bends and stiff position tracking
snags or over-tensions non-rigid material:

1. ``extract_deformable_grasp_pose`` — 2-pass BFS/Dijkstra geodesic graph diameter
   over raw RGB-D foreground points guarantees landing on a real solid endpoint/corner
   and aligns parallel jaws perpendicular to the local fiber tangent.
2. ``tension_guarded_deformable_route`` — Low-elevation, compliant-impedance routing
   coupled to the 1 kHz MIHC observer; caps pulling tension and aborts cleanly into
   zero-tension hold on physical snags instead of dragging or snapping cables.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

from vmfl_v2.rgbd_affordance import GraspPose6D, TablePlane, _orthonormal_grasp_frame
from vmfl_v2.se3_field_net import ObstacleBox3D
from vmfl_v2.universal_primitives import (
    PhysicalEvent,
    PhysicalExecutionResult,
    UniversalSE3Primitives,
)


def _geodesic_bfs_distances(
    pts: np.ndarray,
    start_idx: int,
    radius_m: float = 0.036,
) -> tuple[np.ndarray, np.ndarray]:
    """Shortest-path hop/metric geodesic distances on a local 3D k-NN graph."""
    n = pts.shape[0]
    diff = pts[:, None, :] - pts[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)

    dist = np.full(n, float("inf"), dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int32)
    dist[start_idx] = 0.0

    # Adaptive local connectivity radius so sparse ends remain connected without bridging large air gaps
    r_eff = float(radius_m)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        row = dmat[i]
        nbrs = np.where((row > 1e-6) & (row <= r_eff))[0]
        if nbrs.size == 0:
            order = np.argsort(row)
            # Connect at least 2 nearest neighbors if gap <= 2.2 * radius
            cand = [int(j) for j in order[1:3] if row[j] <= 2.2 * r_eff]
            nbrs = np.asarray(cand, dtype=int)
        for j in nbrs.tolist():
            adj[i].append((j, float(row[j])))

    visited = np.zeros(n, dtype=bool)
    for _ in range(n):
        # Small-N exact Dijkstra step (N <= 220 -> ~0.3 ms)
        unvis_d = np.where(~visited, dist, float("inf"))
        u = int(np.argmin(unvis_d))
        if not np.isfinite(unvis_d[u]):
            break
        visited[u] = True
        du = dist[u]
        for v, w in adj[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
    return dist, parent


def extract_deformable_grasp_pose(
    obj_pts: np.ndarray,
    table_plane: TablePlane,
    *,
    ref_ee_rot: np.ndarray | None = None,
    direction_hint: np.ndarray | None = None,
    prefer_end_near: np.ndarray | None = None,
) -> GraspPose6D:
    """Synthesize a solid-material endpoint grasp with jaws perpendicular to local tangent."""
    pts_all = np.asarray(obj_pts, dtype=np.float64)
    if pts_all.shape[0] < 4:
        raise ValueError("Need at least 4 foreground points for deformable keypoint synthesis.")

    # Uniform index subsampling across the full deformable point cloud
    if pts_all.shape[0] > 200:
        pts = pts_all[np.linspace(0, pts_all.shape[0] - 1, 200, dtype=int)]
    else:
        pts = pts_all

    # 2-pass geodesic diameter finds both true material extremities (never empty U-bend air!)
    med = np.median(pts, axis=0)
    seed0 = int(np.argmin(np.linalg.norm(pts - med[None, :], axis=1)))
    d1, _ = _geodesic_bfs_distances(pts, seed0, radius_m=0.036)
    finite1 = np.where(np.isfinite(d1), d1, -1.0)
    end_a_idx = int(np.argmax(finite1))

    d2, _ = _geodesic_bfs_distances(pts, end_a_idx, radius_m=0.036)
    finite2 = np.where(np.isfinite(d2), d2, -1.0)
    end_b_idx = int(np.argmax(finite2))

    # 3rd-pass refine: opposite extremity starting from verified tip end_b_idx
    d3, _ = _geodesic_bfs_distances(pts, end_b_idx, radius_m=0.036)
    finite3 = np.where(np.isfinite(d3), d3, -1.0)
    end_a_idx = int(np.argmax(finite3))

    # Choose between true material extremities based on caller hint or proximity.
    # For solid 2D cloth sheets (wide in both XY axes with material at center), detect all 4
    # geometric corners so the parallel gripper drops both fingers into open air outside the
    # pointed corner instead of hitting flat interior fabric.
    end_a = pts[end_a_idx]
    end_b = pts[end_b_idx]
    span_xy = np.ptp(pts_all[:, :2], axis=0)
    has_center_material = int(np.sum(np.linalg.norm(pts_all[:, :2] - med[None, :2], axis=1) <= 0.024)) >= 6
    is_cloth_sheet = has_center_material and float(min(span_xy[0], span_xy[1])) >= 0.065

    if is_cloth_sheet:
        rel_xy = pts_all[:, :2] - med[None, :2]
        _, _, vt2 = np.linalg.svd(rel_xy, full_matrices=False)
        p_maj = rel_xy @ vt2[0]
        p_min = rel_xy @ vt2[1]
        s_maj = max(float(np.max(np.abs(p_maj))), 1e-4)
        s_min = max(float(np.max(np.abs(p_min))), 1e-4)
        corners = [
            pts_all[int(np.argmax(sm * (p_maj / s_maj) + sn * (p_min / s_min)))]
            for sm in (1.0, -1.0)
            for sn in (1.0, -1.0)
        ]
        if direction_hint is not None and float(np.linalg.norm(direction_hint)) > 0.2:
            dh = direction_hint / float(np.linalg.norm(direction_hint))
            chosen_pt = max(corners, key=lambda c: float(np.dot(c, dh)))
        elif prefer_end_near is not None:
            p_pref = np.asarray(prefer_end_near, dtype=np.float64)
            chosen_pt = min(corners, key=lambda c: float(np.linalg.norm(c[:2] - p_pref[:2])))
        else:
            chosen_pt = corners[0]
    else:
        chosen_pt = end_a
        if direction_hint is not None and float(np.linalg.norm(direction_hint)) > 0.2:
            dh = direction_hint / float(np.linalg.norm(direction_hint))
            chosen_pt = end_a if float(np.dot(end_a, dh)) >= float(np.dot(end_b, dh)) else end_b
        elif prefer_end_near is not None:
            p_pref = np.asarray(prefer_end_near, dtype=np.float64)
            chosen_pt = end_a if np.linalg.norm(end_a - p_pref) <= np.linalg.norm(end_b - p_pref) else end_b

    # Slightly step inward along local strand/corner so fingertips don't skim off the exact tip pixel
    dists_to_tip = np.linalg.norm(pts_all - chosen_pt[None, :], axis=1)
    tip_patch = pts_all[dists_to_tip <= (0.030 if is_cloth_sheet else 0.024)]
    if tip_patch.shape[0] < 4:
        order = np.argsort(dists_to_tip)
        tip_patch = pts_all[order[: min(8, pts_all.shape[0])]]

    # Use slightly larger inward strand neck (16..55 mm) to resolve strand/corner bisector tangent
    inward_band = pts_all[(dists_to_tip >= 0.016) & (dists_to_tip <= (0.075 if is_cloth_sheet else 0.055))]
    if inward_band.shape[0] >= 4:
        tangent = np.median(inward_band, axis=0) - chosen_pt
    else:
        patch_center_tmp = np.median(tip_patch, axis=0)
        rel = tip_patch - patch_center_tmp[None, :]
        _, _, vt = np.linalg.svd(rel, full_matrices=False)
        tangent = vt[0]
    patch_center = (
        0.55 * chosen_pt + 0.45 * np.median(tip_patch, axis=0)
        if is_cloth_sheet
        else np.median(tip_patch, axis=0)
    )
    tangent = tangent - float(np.dot(tangent, table_plane.normal)) * table_plane.normal
    if float(np.linalg.norm(tangent)) < 1e-6:
        tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)

    y_hint = np.cross(table_plane.normal, tangent)
    y_hint /= max(float(np.linalg.norm(y_hint)), 1e-9)
    proj_y = (tip_patch - patch_center[None, :]) @ y_hint
    strand_width = float(np.percentile(proj_y, 94) - np.percentile(proj_y, 6)) if tip_patch.shape[0] >= 4 else 0.020
    grip_w = float(np.clip(strand_width + (0.042 if is_cloth_sheet else 0.034), 0.042, 0.078))

    h_patch = table_plane.signed_height(tip_patch)
    h_top = float(np.percentile(h_patch, 92))
    # Panda finger pads extend 18 mm below ee_tip; keep fingertips grazing just above table
    h_grasp = max(0.020, 0.55 * h_top + 0.011) if is_cloth_sheet else max(0.018, 0.55 * h_top)
    z_plane = -(
        table_plane.offset
        + table_plane.normal[0] * patch_center[0]
        + table_plane.normal[1] * patch_center[1]
    ) / max(float(table_plane.normal[2]), 0.5)
    grasp_pos = np.array([patch_center[0], patch_center[1], z_plane + h_grasp], dtype=np.float64)

    R = _orthonormal_grasp_frame(-table_plane.normal, y_hint, ref_ee_rot=ref_ee_rot)
    span_total = np.ptp(pts_all, axis=0)
    return GraspPose6D(
        position=grasp_pos,
        rotation=R,
        approach_vector=R[:, 2].copy(),
        gripper_width_m=grip_w,
        affordance_type="deformable_end",
        object_extent_xyz=np.maximum(span_total, np.array([0.02, 0.02, 0.01])),
        object_top_z=float(np.percentile(pts_all[:, 2], 95)),
        n_points=int(pts_all.shape[0]),
        confidence=float(np.clip(tip_patch.shape[0] / 12.0, 0.30, 1.0)),
        object_points_world=pts_all.copy(),
    )


def tension_guarded_deformable_route(
    primitives: UniversalSE3Primitives,
    target_pos: np.ndarray,
    *,
    obstacles: Sequence[Any] = (),
    esdf: Any = None,
    drape_clearance_m: float = 0.075,
    max_tension_n: float = 9.0,
    release_on_place: bool = True,
) -> PhysicalExecutionResult:
    """Move a grasped deformable strand end cleanly with 1 kHz MIHC tension relief on snags."""
    st, est = primitives._ensure_observer_warm()
    start_pos = st.ee_pos.copy()
    R_carry = st.ee_rot.copy()
    grip_cmd = primitives._held_grip_half_m
    tz = primitives._table_z
    target = np.asarray(target_pos, dtype=np.float64).reshape(3)

    # Smooth parabolic fold arc: lift cleanly up & over the midpoint so cloth folds in half
    # without dragging the stationary half across the table (also visualizes the fold arc!).
    fold_dist = float(np.linalg.norm(target[:2] - start_pos[:2]))
    apex_z = float(
        np.clip(
            max(st.ee_pos[2] + 0.055, tz + drape_clearance_m, tz + 0.42 * fold_dist),
            tz + 0.065,
            tz + 0.23,
        )
    )
    mid_xy = 0.5 * (start_pos[:2] + target[:2])
    apex_goal = np.array([float(mid_xy[0]), float(mid_xy[1]), apex_z], dtype=np.float64)
    hover_goal = np.array(
        [float(target[0]), float(target[1]), max(tz + 0.065, float(target[2]) + 0.055)],
        dtype=np.float64,
    )
    viz = getattr(primitives, "viz", None)
    if viz is not None:
        ts_arc = np.linspace(0.0, 1.0, 18)
        arc_pts = np.column_stack(
            [
                (1.0 - ts_arc) * start_pos[0] + ts_arc * target[0],
                (1.0 - ts_arc) * start_pos[1] + ts_arc * target[1],
                (1.0 - ts_arc) * start_pos[2]
                + ts_arc * max(tz + 0.022, float(target[2]))
                + 4.0 * ts_arc * (1.0 - ts_arc) * max(0.04, apex_z - max(start_pos[2], float(target[2]))),
            ]
        )
        viz.set_planned_path(arc_pts, planner_kind="fold_arc", goal_xyz=target)

    ev, st, est, pf_1, n1 = primitives._harmonic_transit(
        apex_goal if fold_dist >= 0.06 else np.array([st.ee_pos[0], st.ee_pos[1], apex_z], dtype=np.float64),
        R_carry,
        obstacles=(),
        grip_half_m=grip_cmd,
        max_speed=0.14,
        pos_tol_m=0.018,
        max_steps=primitives._steps(1100),
        unexpected_contact_n=max_tension_n,
        allow_whole_arm_escape=False,
    )
    total_steps = n1
    peak_f = pf_1
    if ev != PhysicalEvent.SUCCESS:
        return PhysicalExecutionResult(
            primitive="deformable_route",
            event=PhysicalEvent.EVENT_JAM if ev == PhysicalEvent.EVENT_UNEXPECTED_CONTACT else ev,
            success=False,
            message=f"Deformable lift halted on tension guard ({peak_f:.1f} N > {max_tension_n:.1f} N).",
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(target - start_pos)),
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=0.0,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
        )

    ev, st, est, pf_2, n2 = primitives._harmonic_transit(
        hover_goal,
        R_carry,
        obstacles=obstacles,
        esdf=esdf,
        grip_half_m=grip_cmd,
        max_speed=0.15,
        pos_tol_m=0.016,
        max_steps=primitives._steps(2000),
        unexpected_contact_n=max_tension_n,
        check_slip=False,
        allow_whole_arm_escape=True,
    )
    total_steps += n2
    peak_f = max(peak_f, pf_2)
    if ev != PhysicalEvent.SUCCESS:
        # Gentle tension relief step backward toward start to release snag
        pull_back_dir = start_pos - st.ee_pos
        pn = float(np.linalg.norm(pull_back_dir))
        if pn > 1e-4:
            primitives._compliant_hold(
                steps=90,
                grip_half_m=grip_cmd,
                stiffness_diag=(22.0, 22.0, 35.0),
                retreat_offset=0.012 * (pull_back_dir / pn),
            )
        return PhysicalExecutionResult(
            primitive="deformable_route",
            event=PhysicalEvent.EVENT_JAM if ev == PhysicalEvent.EVENT_UNEXPECTED_CONTACT else ev,
            success=False,
            message=f"Deformable transit halted on snag/tension ({peak_f:.1f} N > {max_tension_n:.1f} N).",
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=float(np.linalg.norm(target - start_pos)),
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=0.0,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
        )

    # Settle gently to placement height with 2 N tabletop touchdown detection
    desc_goal = np.array([target[0], target[1], max(tz + 0.018, float(target[2]))], dtype=np.float64)
    K_place = np.diag([85.0, 85.0, 75.0])
    nd = 0
    for step_d in range(primitives._steps(1000)):
        err_d = desc_goal - st.ee_pos
        if float(err_d[2]) > -0.004 and float(np.linalg.norm(err_d[:2])) < 0.016:
            break
        v_des_d = np.array(
            [
                float(np.clip(3.0 * err_d[0], -0.06, 0.06)),
                float(np.clip(3.0 * err_d[1], -0.06, 0.06)),
                -0.060 if err_d[2] < -0.004 else float(np.clip(2.0 * err_d[2], -0.04, 0.04)),
            ],
            dtype=np.float64,
        )
        tau_d = primitives.controller.compute_torque(
            q=st.q,
            qdot=st.qdot,
            ee_rot=st.ee_rot,
            Jp=st.Jp,
            Jr=st.Jr,
            M=st.M,
            h_bias=st.h_bias,
            v_des=v_des_d,
            K_spd=K_place,
            R_des=R_carry,
            kp_ori_override=56.0,
        )
        st, est = primitives._step_physics(tau_d, grip_cmd)
        nd += 1
        if est.ready and step_d > 30:
            up_f = float(est.ee_force_sustained[2])
            peak_f = max(peak_f, abs(up_f))
            if up_f >= 2.0:
                break

    total_steps += nd

    if release_on_place:
        # Smooth release + straight vertical retreat so fingertips never pull the folded cloth edge open
        st, est = primitives._compliant_hold(steps=primitives._steps(40), grip_half_m=grip_cmd)
        primitives._held_grip_half_m = 0.04
        primitives._held_bottom_offset_m = 0.0
        primitives._held_payload_local_spheres = []
        primitives._held_obj_points_world = None
        open_steps = primitives._steps(130)
        p_rel = st.ee_pos.copy()
        K_rel = np.diag([45.0, 45.0, 55.0])
        for o_step in range(open_steps):
            frac = min(1.0, (o_step + 1) / float(max(open_steps, 1)))
            g_open = grip_cmd + frac * (0.04 - grip_cmd)
            v_des_r = np.clip(3.5 * (p_rel - st.ee_pos), -0.04, 0.04)
            tau_r = primitives.controller.compute_torque(
                q=st.q,
                qdot=st.qdot,
                ee_rot=st.ee_rot,
                Jp=st.Jp,
                Jr=st.Jr,
                M=st.M,
                h_bias=st.h_bias,
                v_des=v_des_r,
                K_spd=K_rel,
                R_des=R_carry,
                kp_ori_override=45.0,
            )
            st, est = primitives._step_physics(tau_r, g_open)
        total_steps += primitives._steps(40) + open_steps
        retreat_z = min(tz + 0.36, float(st.ee_pos[2]) + 0.09)
        _, st, est, _, n_ret = primitives._harmonic_transit(
            np.array([float(st.ee_pos[0]), float(st.ee_pos[1]), retreat_z], dtype=np.float64),
            R_carry,
            obstacles=(),
            grip_half_m=0.04,
            max_speed=0.16,
            pos_tol_m=0.015,
            max_steps=primitives._steps(800),
            allow_whole_arm_escape=False,
        )
        total_steps += n_ret

    return PhysicalExecutionResult(
        primitive="deformable_route",
        event=PhysicalEvent.SUCCESS,
        success=True,
        message=f"Routed deformable strand end safely (peak tension {peak_f:.1f} N).",
        start_pos=start_pos,
        end_pos=st.ee_pos.copy(),
        distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
        target_distance_m=float(np.linalg.norm(target - start_pos)),
        peak_force_n=peak_f,
        final_force_vec=est.ee_force_sustained.copy(),
        estimated_payload_n=0.0,
        refined_axis=None,
        jaw_width_m=st.finger_width_m,
        steps_taken=total_steps,
    )
