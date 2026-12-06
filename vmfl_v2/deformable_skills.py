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

    # Choose between the two geodesic ends based on caller hint or proximity
    end_a = pts[end_a_idx]
    end_b = pts[end_b_idx]
    chosen_pt = end_a
    if prefer_end_near is not None:
        p_pref = np.asarray(prefer_end_near, dtype=np.float64)
        chosen_pt = end_a if np.linalg.norm(end_a - p_pref) <= np.linalg.norm(end_b - p_pref) else end_b
    elif direction_hint is not None and float(np.linalg.norm(direction_hint)) > 0.2:
        dh = direction_hint / float(np.linalg.norm(direction_hint))
        chosen_pt = end_a if float(np.dot(end_a, dh)) >= float(np.dot(end_b, dh)) else end_b

    # Slightly step inward along local strand (~14 mm) so fingertips don't skim off the exact tip pixel
    dists_to_tip = np.linalg.norm(pts_all - chosen_pt[None, :], axis=1)
    tip_patch = pts_all[dists_to_tip <= 0.024]
    if tip_patch.shape[0] < 4:
        order = np.argsort(dists_to_tip)
        tip_patch = pts_all[order[: min(8, pts_all.shape[0])]]

    # Use slightly larger inward strand neck (16..55 mm) to resolve strand tangent unambiguously
    # even when a cloth ribbon is slightly wider than 22 mm!
    inward_band = pts_all[(dists_to_tip >= 0.016) & (dists_to_tip <= 0.055)]
    if inward_band.shape[0] >= 4:
        tangent = np.median(inward_band, axis=0) - chosen_pt
    else:
        patch_center_tmp = np.median(tip_patch, axis=0)
        rel = tip_patch - patch_center_tmp[None, :]
        _, _, vt = np.linalg.svd(rel, full_matrices=False)
        tangent = vt[0]
    patch_center = np.median(tip_patch, axis=0)
    tangent = tangent - float(np.dot(tangent, table_plane.normal)) * table_plane.normal
    if float(np.linalg.norm(tangent)) < 1e-6:
        tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)

    y_hint = np.cross(table_plane.normal, tangent)
    y_hint /= max(float(np.linalg.norm(y_hint)), 1e-9)
    proj_y = (tip_patch - patch_center[None, :]) @ y_hint
    strand_width = float(np.percentile(proj_y, 94) - np.percentile(proj_y, 6)) if tip_patch.shape[0] >= 4 else 0.020
    grip_w = float(np.clip(strand_width + 0.034, 0.042, 0.078))

    h_patch = table_plane.signed_height(tip_patch)
    h_top = float(np.percentile(h_patch, 92))
    # Panda finger pads extend 18 mm below ee_tip; keeping >= 18 mm avoids smashing tabletop
    h_grasp = max(0.018, 0.55 * h_top)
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

    # Low slack-preserving lift so draped segment glides smoothly without stretching pinned anchors
    lift_z = float(np.clip(max(st.ee_pos[2] + 0.06, tz + drape_clearance_m), tz + 0.06, tz + 0.24))
    ev, st, est, pf_1, n1 = primitives._harmonic_transit(
        np.array([st.ee_pos[0], st.ee_pos[1], lift_z], dtype=np.float64),
        R_carry,
        obstacles=(),
        grip_half_m=grip_cmd,
        max_speed=0.14,
        pos_tol_m=0.016,
        max_steps=900,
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

    hover_goal = np.array([target[0], target[1], max(lift_z, target[2] + 0.06)], dtype=np.float64)
    ev, st, est, pf_2, n2 = primitives._harmonic_transit(
        hover_goal,
        R_carry,
        obstacles=obstacles,
        esdf=esdf,
        grip_half_m=grip_cmd,
        max_speed=0.15,
        pos_tol_m=0.016,
        max_steps=2000,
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
        primitives._held_grip_half_m = 0.04
        primitives._held_payload_local_spheres = []
        primitives._held_obj_points_world = None
        st, est = primitives._compliant_hold(steps=primitives._steps(110), grip_half_m=0.04)
        total_steps += primitives._steps(110)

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
