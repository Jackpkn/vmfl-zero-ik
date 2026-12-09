"""MuJoCo typed workspace device and pure-RGB-D Set-of-Mark handle grounding."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from mem_robot.devices.base import ActionResult, DeviceObservation, RobotWorkspaceDevice
from vmfl_v2.esdf_grid import (
    ObstacleOBB3D,
    VoxelESDF3D,
    extract_obb_obstacles_from_points,
    find_free_placement_slot,
    fuse_point_clouds,
)
from vmfl_v2.placement_safety import (
    filter_non_held_foreground_points,
    project_world_disk_to_box_yxyx,
)
from vmfl_v2.rgbd_affordance import (
    GraspPose6D,
    RGBDAffordanceSynthesizer,
    TablePlane,
    _non_arm_point_mask,
    parse_coarse_direction,
)
from vmfl_v2.sensor_boundary import (
    ProprioceptiveState,
    RobotSensorBoundary,
    SanitizedRGBDFrame,
    describe_image_world_axes,
)
from vmfl_v2.som_overlay import SoMDetection, build_som_detections, draw_som_overlay
from vmfl_v2.universal_primitives import (
    PhysicalEvent,
    PhysicalExecutionResult,
    UniversalSE3Primitives,
)
from vmfl_v2.vlm.image_utils import draw_coord_grid_overlay

_NBR_26: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)


@dataclass(frozen=True)
class _ObsContext:
    """Cached pure-perception geometry from the latest ``observe()`` call."""

    rgbd: SanitizedRGBDFrame
    table_plane: TablePlane
    fg_pts: np.ndarray
    aux_fg_pts: np.ndarray | None


def _cluster_extent_xyz(pts: np.ndarray) -> np.ndarray:
    """Compute yaw-aligned horizontal PCA extents plus vertical Z span in meters."""
    if pts.shape[0] < 2:
        return np.zeros(3, dtype=np.float64)
    xy = pts[:, :2]
    dxy = xy - np.mean(xy, axis=0)[None, :]
    cov = (dxy.T @ dxy) / max(float(xy.shape[0]), 1.0)
    _, eigvecs = np.linalg.eigh(cov)
    e_min = eigvecs[:, 0]
    e_maj = eigvecs[:, 1]
    proj_maj = dxy @ e_maj
    proj_min = dxy @ e_min
    ext_maj = float(np.max(proj_maj) - np.min(proj_maj))
    ext_min = float(np.max(proj_min) - np.min(proj_min))
    ext_z = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    return np.array([ext_maj, ext_min, ext_z], dtype=np.float64)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    iy0 = max(a[0], b[0])
    ix0 = max(a[1], b[1])
    iy1 = min(a[2], b[2])
    ix1 = min(a[3], b[3])
    inter = max(0.0, iy1 - iy0) * max(0.0, ix1 - ix0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def extract_handle_som_detections(
    rgbd: SanitizedRGBDFrame,
    proprio: ProprioceptiveState | None = None,
    table_plane: TablePlane | None = None,
    *,
    resolution_m: float = 0.012,
    max_extent_m: float = 0.095,
    min_minor_extent_m: float = 0.007,
    max_minor_extent_m: float = 0.032,
    min_aspect_ratio: float = 1.8,
    min_handle_height_m: float = 0.038,
    min_points: int = 10,
    pad_norm: float = 6.0,
) -> list[SoMDetection]:
    """Detect compact warm gold/brass drawer handles purely from calibrated RGB-D."""
    h_img, w_img = rgbd.rgb.shape[:2]
    if h_img <= 1 or w_img <= 1:
        return []

    plane = table_plane
    if plane is None:
        plane = RGBDAffordanceSynthesizer().estimate_table_plane_ransac(rgbd, proprio)

    spheres = proprio.arm_link_spheres if proprio is not None else None
    keep = _non_arm_point_mask(rgbd.points_world, rgbd.valid_mask, spheres, inflate_m=0.022)
    keep_flat = keep.reshape(-1)
    if not np.any(keep_flat):
        return []

    pts_flat = rgbd.points_world.reshape(-1, 3)
    rgb_flat = rgbd.rgb.reshape(-1, 3)
    h_flat = plane.signed_height(pts_flat)
    r = rgb_flat[:, 0].astype(np.int32)
    g = rgb_flat[:, 1].astype(np.int32)
    b = rgb_flat[:, 2].astype(np.int32)

    brass_mask = (
        keep_flat
        & (h_flat > 0.010)
        & (h_flat < 0.42)
        & (r > 165)
        & (g > 125)
        & (b < 105)
    )
    brass_idx = np.flatnonzero(brass_mask)
    if brass_idx.shape[0] < min_points:
        return []

    brass_pts = pts_flat[brass_idx]
    vox_keys = np.rint(brass_pts / float(resolution_m)).astype(np.int32)
    unique_vox, inv = np.unique(vox_keys, axis=0, return_inverse=True)
    n_vox = unique_vox.shape[0]
    vox_lookup = {(int(v[0]), int(v[1]), int(v[2])): idx for idx, v in enumerate(unique_vox)}

    order = np.argsort(inv)
    sorted_inv = inv[order]
    split_pts = np.split(order, np.where(np.diff(sorted_inv) != 0)[0] + 1)
    vox_to_local_idx = {int(inv[int(g[0])]): g for g in split_pts}

    visited = np.zeros(n_vox, dtype=bool)
    raw_candidates: list[dict[str, Any]] = []

    for start in range(n_vox):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        comp_vox: list[int] = []
        while q:
            cur = q.popleft()
            comp_vox.append(cur)
            vx, vy, vz = int(unique_vox[cur, 0]), int(unique_vox[cur, 1]), int(unique_vox[cur, 2])
            for dx, dy, dz in _NBR_26:
                nid = vox_lookup.get((vx + dx, vy + dy, vz + dz))
                if nid is not None and not visited[nid]:
                    visited[nid] = True
                    q.append(nid)

        local_idx = np.concatenate([vox_to_local_idx[vid] for vid in comp_vox if vid in vox_to_local_idx])
        if local_idx.shape[0] < min_points:
            continue

        pix_idx = brass_idx[local_idx]
        c_pts = pts_flat[pix_idx]
        ext_xyz = _cluster_extent_xyz(c_pts)
        max_dim = float(np.max(ext_xyz))
        if max_dim > max_extent_m or max_dim < 0.008 or max(float(ext_xyz[1]), float(ext_xyz[2])) < min_minor_extent_m:
            continue
        top_h = float(np.percentile(h_flat[pix_idx], 95))
        if (
            float(ext_xyz[1]) > float(max_minor_extent_m)
            or float(ext_xyz[0]) < float(min_aspect_ratio) * max(float(ext_xyz[1]), 1e-4)
            or top_h < float(min_handle_height_m)
        ):
            continue

        rows = (pix_idx // w_img).astype(np.float64)
        cols = (pix_idx % w_img).astype(np.float64)
        ymin = float(np.percentile(rows, 2)) / max(h_img, 1) * 1000.0
        ymax = float(np.percentile(rows, 98)) / max(h_img, 1) * 1000.0
        xmin = float(np.percentile(cols, 2)) / max(w_img, 1) * 1000.0
        xmax = float(np.percentile(cols, 98)) / max(w_img, 1) * 1000.0

        ymin = float(np.clip(ymin - pad_norm, 0.0, 998.0))
        xmin = float(np.clip(xmin - pad_norm, 0.0, 998.0))
        ymax = float(np.clip(ymax + pad_norm, ymin + 2.0, 1000.0))
        xmax = float(np.clip(xmax + pad_norm, xmin + 2.0, 1000.0))
        if max(ymax - ymin, xmax - xmin) < 12.0:
            continue

        mean_rgb_arr = np.mean(rgb_flat[pix_idx], axis=0)
        raw_candidates.append(
            {
                "box": (ymin, xmin, ymax, xmax),
                "center": np.median(c_pts, axis=0),
                "extent": np.maximum(ext_xyz, 0.008),
                "top_z": float(np.percentile(c_pts[:, 2], 95)),
                "mean_rgb": (int(mean_rgb_arr[0]), int(mean_rgb_arr[1]), int(mean_rgb_arr[2])),
                "n_points": int(pix_idx.shape[0]),
            }
        )

    raw_candidates.sort(key=lambda d: (int(d["box"][0] // 100.0), d["box"][1]))
    return [
        SoMDetection(
            mark_id=idx + 1,
            box_yxyx=item["box"],
            center_xyz=item["center"],
            extent_xyz=item["extent"],
            top_z_m=item["top_z"],
            mean_rgb=item["mean_rgb"],
            n_points=item["n_points"],
        )
        for idx, item in enumerate(raw_candidates)
    ]


def _classify_non_handle_kind(
    det: SoMDetection,
    fg_pts: np.ndarray,
    table_plane: TablePlane,
) -> str:
    """Classify an RGB-D object detection as ``container`` or ``object`` via 3D geometry."""
    ext_xy_min = float(min(det.extent_xyz[0], det.extent_xyz[1]))
    if ext_xy_min >= 0.095 and float(det.top_z_m) <= 0.14:
        return "container"
    if fg_pts.shape[0] < 12 or ext_xy_min < 0.065:
        return "object"

    d_xy = np.hypot(fg_pts[:, 0] - det.center_xyz[0], fg_pts[:, 1] - det.center_xyz[1])
    r_outer = 0.55 * float(max(det.extent_xyz[0], det.extent_xyz[1]))
    local = fg_pts[d_xy <= r_outer]
    if local.shape[0] < 12:
        return "object"
    loc_d = d_xy[d_xy <= r_outer]
    loc_h = table_plane.signed_height(local)
    inner = loc_h[loc_d <= 0.35 * r_outer]
    outer = loc_h[loc_d >= 0.60 * r_outer]
    if inner.size >= 4 and outer.size >= 6:
        if float(np.percentile(outer, 90)) - float(np.median(inner)) >= 0.014:
            return "container"
    return "object"


def _merge_som_detections(
    obj_soms: Sequence[SoMDetection],
    handle_soms: Sequence[SoMDetection],
    fg_pts: np.ndarray,
    table_plane: TablePlane,
) -> tuple[list[SoMDetection], list[dict[str, Any]]]:
    """Merge object and brass-handle SoM candidates with contiguous, non-colliding IDs."""
    tagged: list[tuple[SoMDetection, str]] = []
    for obj in obj_soms:
        is_compact = float(np.max(obj.extent_xyz)) <= 0.095
        overlaps_handle = is_compact and any(
            float(np.linalg.norm(obj.center_xyz - h.center_xyz)) < 0.028
            or _box_iou(obj.box_yxyx, h.box_yxyx) > 0.45
            for h in handle_soms
        )
        if overlaps_handle:
            continue
        tagged.append((obj, _classify_non_handle_kind(obj, fg_pts, table_plane)))

    for handle in handle_soms:
        tagged.append((handle, "handle"))

    tagged.sort(key=lambda item: (int(item[0].box_yxyx[0] // 100.0), item[0].box_yxyx[1]))

    merged_objects: list[SoMDetection] = []
    merged_dicts: list[dict[str, Any]] = []
    for idx, (det, kind) in enumerate(tagged):
        renumbered = replace(det, mark_id=idx + 1)
        merged_objects.append(renumbered)
        entry = renumbered.to_prompt_dict()
        entry["mean_rgb"] = [int(renumbered.mean_rgb[0]), int(renumbered.mean_rgb[1]), int(renumbered.mean_rgb[2])]
        entry["kind"] = kind
        merged_dicts.append(entry)
    return merged_objects, merged_dicts


def _result_from_physical(action: str, res: PhysicalExecutionResult) -> ActionResult:
    return ActionResult(
        action=action,
        success=bool(res.success),
        event=res.event.value,
        message=res.message,
        peak_force_n=float(res.peak_force_n),
        steps_taken=int(res.steps_taken),
        telemetry=res.to_vlm_telemetry(),
    )


def _validate_box_yxyx(box_yxyx: Sequence[float]) -> list[float]:
    if len(box_yxyx) != 4:
        raise ValueError(f"box_yxyx must have 4 coordinates, got {len(box_yxyx)}")
    coords = [float(v) for v in box_yxyx]
    if not all(math.isfinite(c) for c in coords):
        raise ValueError(f"box_yxyx must contain finite numbers, got {box_yxyx!r}")
    return coords


def _shrink_container_box(
    box: Sequence[float],
    *,
    margin_frac: float = 0.15,
    min_span: float = 24.0,
) -> list[float]:
    """Trim exterior OBB/SoM padding when placing inside a badged ``container``."""
    y0, x0, y1, x1 = (float(v) for v in box)
    h = max(0.0, y1 - y0)
    w = max(0.0, x1 - x0)
    dy = max(0.0, min(margin_frac * h, 0.5 * max(0.0, h - min_span)))
    dx = max(0.0, min(margin_frac * w, 0.5 * max(0.0, w - min_span)))
    return [y0 + dy, x0 + dx, y1 - dy, x1 - dx]


class MuJoCoWorkspaceDevice(RobotWorkspaceDevice):
    """Typed MuJoCo workspace controller gated behind ``RobotSensorBoundary``."""

    def __init__(
        self,
        boundary: RobotSensorBoundary,
        *,
        synthesizer: RGBDAffordanceSynthesizer | None = None,
        primitives: UniversalSE3Primitives | None = None,
        img_width: int = 320,
        img_height: int = 240,
        zone_id: str = "table",
        default_drawer_open_dir: str = "-x",
        available_zones: Sequence[str] | None = None,
        draw_coord_grid: bool = True,
    ) -> None:
        if not isinstance(boundary, RobotSensorBoundary):
            raise TypeError(
                "MuJoCoWorkspaceDevice strictly requires a RobotSensorBoundary "
                "(never pass a raw simulator environment)."
            )
        self.boundary = boundary
        self.synthesizer = synthesizer or RGBDAffordanceSynthesizer(
            workspace_xy_bounds=boundary.workspace_bounds[:2],
        )
        self.primitives = primitives or UniversalSE3Primitives(boundary)
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.zone_id = str(zone_id)
        self.default_drawer_open_dir = str(default_drawer_open_dir)
        self.available_zones = tuple(available_zones) if available_zones else (self.zone_id,)
        self.draw_coord_grid = bool(draw_coord_grid)
        self._obs_cache: _ObsContext | None = None

    def _capture_aux(
        self,
        proprio: ProprioceptiveState,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        aux_name = self.boundary.default_aux_camera_name
        if not aux_name:
            return None, None
        try:
            aux_frame = self.boundary.capture_rgbd(
                camera_name=aux_name,
                width=self.img_width,
                height=self.img_height,
            )
            non_arm = _non_arm_point_mask(
                aux_frame.points_world,
                aux_frame.valid_mask,
                proprio.arm_link_spheres,
                inflate_m=0.024,
            )
            raw_aux = aux_frame.points_world[non_arm]
            aux_pts = (
                fuse_point_clouds(raw_aux, None, voxel_downsample_m=0.006)
                if raw_aux.shape[0] > 0
                else None
            )
            return aux_frame.rgb.copy(), aux_pts
        except Exception:
            return None, None

    def _workspace_frame(self) -> tuple[float, float, float, float, float, float]:
        """Return ``(x_lo, x_hi, y_lo, y_hi, x_base, y_center)`` with positive spans."""
        (raw_x0, raw_x1), (raw_y0, raw_y1) = self.synthesizer.workspace_xy_bounds
        x_lo, x_hi = min(float(raw_x0), float(raw_x1)), max(float(raw_x0), float(raw_x1))
        y_lo, y_hi = min(float(raw_y0), float(raw_y1)), max(float(raw_y0), float(raw_y1))
        if x_hi - x_lo < 0.02:
            mid_x = 0.5 * (x_lo + x_hi)
            x_lo, x_hi = mid_x - 0.01, mid_x + 0.01
        if y_hi - y_lo < 0.02:
            mid_y = 0.5 * (y_lo + y_hi)
            y_lo, y_hi = mid_y - 0.01, mid_y + 0.01
        x_center = 0.5 * (x_lo + x_hi)
        y_center = 0.5 * (y_lo + y_hi)
        # Nominal Panda workspace is centered around x = 0.49 m in front of base x = 0.
        x_base = x_center - 0.49
        return x_lo, x_hi, y_lo, y_hi, x_base, y_center

    def _free_slot_in_workspace(
        self,
        fg_pts: np.ndarray,
        table_z: float,
        held_radius_m: float,
        *,
        avoid_xy: tuple[float, float] | None = None,
        avoid_radius_m: float = 0.0,
    ):
        """Find a free tabletop placement slot supporting shifted X/Y and narrow workspaces."""
        x_lo, x_hi, y_lo, y_hi, x_shift, y_shift = self._workspace_frame()
        span_x = x_hi - x_lo
        span_y = y_hi - y_lo
        pad_x_lo = min(0.04, 0.15 * span_x)
        pad_x_hi = min(0.06, 0.15 * span_x)
        pad_y = min(0.04, 0.15 * span_y)

        shifted_pts = fg_pts.copy()
        if shifted_pts.shape[0] > 0:
            shifted_pts[:, 0] -= x_shift
            shifted_pts[:, 1] -= y_shift
        avoid_shifted = (
            (float(avoid_xy[0]) - x_shift, float(avoid_xy[1]) - y_shift)
            if avoid_xy is not None
            else None
        )
        ws_lo = ((x_lo - x_shift) + pad_x_lo, (y_lo - y_shift) + pad_y)
        ws_hi = ((x_hi - x_shift) - pad_x_hi, (y_hi - y_shift) - pad_y)
        max_reach = (
            0.68
            if (span_x <= 0.60 and span_y <= 0.76)
            else max(0.68, math.hypot(max(abs(ws_lo[0]), abs(ws_hi[0])), max(abs(ws_lo[1]), abs(ws_hi[1]))) + 0.02)
        )
        slot = find_free_placement_slot(
            shifted_pts,
            table_z,
            held_radius_m,
            workspace_xy_lo=ws_lo,
            workspace_xy_hi=ws_hi,
            min_reach_m=0.24 if span_x <= 0.60 else 0.0,
            max_reach_m=max_reach,
            avoid_xy=avoid_shifted,
            avoid_radius_m=float(avoid_radius_m),
        )
        world_xyz = slot.world_xyz.copy()
        world_xyz[0] += x_shift
        world_xyz[1] += y_shift
        return replace(slot, world_xyz=world_xyz) if hasattr(slot, "__dataclass_fields__") else slot

    def observe(self, camera: str = "overhead_cam", include_aux: bool = True) -> DeviceObservation:
        cam_name = camera or self.boundary.default_camera_name
        rgbd = self.boundary.capture_rgbd(
            camera_name=cam_name,
            width=self.img_width,
            height=self.img_height,
        )
        proprio = self.boundary.get_proprioception()
        aux_rgb, aux_fg_pts = self._capture_aux(proprio) if include_aux else (None, None)

        table_plane = self.synthesizer.estimate_table_plane_ransac(rgbd, proprio)
        est_table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)
        self.primitives.set_table_z(est_table_z)

        fg_pts, _ = self.synthesizer.extract_foreground_points(
            rgbd,
            proprio,
            table_plane,
            extra_points_world=aux_fg_pts,
        )
        obbs: list[ObstacleOBB3D] = (
            extract_obb_obstacles_from_points(fg_pts, pad_m=0.006, build_esdf=False)[0]
            if fg_pts.shape[0] >= 8
            else []
        )
        obj_soms = build_som_detections(rgbd, obbs)
        handle_soms = extract_handle_som_detections(rgbd, proprio, table_plane)
        som_objects, som_detections = _merge_som_detections(obj_soms, handle_soms, fg_pts, table_plane)

        base_rgb = draw_coord_grid_overlay(rgbd.rgb) if self.draw_coord_grid else rgbd.rgb
        annotated_rgb = draw_som_overlay(base_rgb, som_objects)

        holding_likely = self.primitives.is_holding_object(proprio.finger_width_m)
        proprio_summary: dict[str, Any] = {
            "zone_id": self.zone_id,
            "timestamp_s": round(float(rgbd.timestamp_s), 3),
            "ee_pos_m": [round(float(x), 3) for x in proprio.ee_pos],
            "jaw_width_mm": round(float(proprio.finger_width_m) * 1000.0, 1),
            "holding_likely": bool(holding_likely),
            "image_axes": describe_image_world_axes(rgbd),
        }
        if holding_likely:
            non_held_fg = filter_non_held_foreground_points(
                fg_pts,
                ee_pos=proprio.ee_pos,
                held_obj_points=self.primitives._held_obj_points_world,
                held_radius_m=self.primitives.held_object_centered_radius_m(),
            )
            held_rad = self.primitives.held_object_centered_radius_m()
            slot_hint = self._free_slot_in_workspace(non_held_fg, est_table_z, held_rad)
            if slot_hint.is_valid:
                proprio_summary["free_parking_slot_m"] = [round(float(x), 3) for x in slot_hint.world_xyz]
                free_box = project_world_disk_to_box_yxyx(
                    rgbd,
                    slot_hint.world_xyz,
                    radius_m=max(0.032, held_rad),
                )
                if free_box is not None:
                    proprio_summary["free_placement_box_yxyx"] = list(free_box)

        self._obs_cache = _ObsContext(
            rgbd=rgbd,
            table_plane=table_plane,
            fg_pts=fg_pts,
            aux_fg_pts=aux_fg_pts,
        )
        return DeviceObservation(
            zone_id=self.zone_id,
            rgbd=rgbd,
            aux_rgb=aux_rgb,
            annotated_rgb=annotated_rgb,
            som_detections=som_detections,
            som_objects=som_objects,
            proprio_summary=proprio_summary,
            available_zones=self.available_zones,
        )

    def _context_for_obs(
        self,
        obs: DeviceObservation,
        proprio: ProprioceptiveState,
    ) -> tuple[TablePlane, np.ndarray, np.ndarray | None]:
        if self._obs_cache is not None and self._obs_cache.rgbd is obs.rgbd:
            return self._obs_cache.table_plane, self._obs_cache.fg_pts, self._obs_cache.aux_fg_pts
        table_plane = self.synthesizer.estimate_table_plane_ransac(obs.rgbd, proprio)
        fg_pts, _ = self.synthesizer.extract_foreground_points(obs.rgbd, proprio, table_plane)
        return table_plane, fg_pts, None

    def _resolve_box(
        self,
        obs: DeviceObservation,
        *,
        target_id: int | None,
        box_yxyx: Sequence[float] | None,
    ) -> tuple[list[float] | None, str | None]:
        if target_id is not None:
            for det in obs.som_objects:
                if int(det.mark_id) == int(target_id):
                    return [float(v) for v in det.box_yxyx], None
            if box_yxyx is None:
                valid_ids = [int(d.mark_id) for d in obs.som_objects]
                return None, f"Unknown Set-of-Mark target_id={target_id}; valid IDs: {valid_ids}"
        if box_yxyx is not None:
            try:
                return _validate_box_yxyx(box_yxyx), None
            except ValueError as exc:
                return None, str(exc)
        return None, "Action requires a valid `target_id` or `box_yxyx`."

    def _grasp_target(
        self,
        *,
        action_name: str,
        obs: DeviceObservation,
        target_id: int | None,
        box_yxyx: Sequence[float] | None,
        affordance: str,
        direction: str | Sequence[float] | None,
        max_grip_force: float,
    ) -> tuple[
        GraspPose6D | None,
        list[Any],
        VoxelESDF3D | None,
        PhysicalExecutionResult | None,
        np.ndarray,
        float,
        ActionResult | None,
    ]:
        """Resolve target box, synthesize 6-DoF grasp pose, and execute ``approach_and_grasp``."""
        resolved_box, err = self._resolve_box(obs, target_id=target_id, box_yxyx=box_yxyx)
        if resolved_box is None:
            return (
                None,
                [],
                None,
                None,
                np.empty((0, 3), dtype=np.float64),
                0.0,
                ActionResult(
                    action=action_name,
                    success=False,
                    event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                    message=err or "Missing target box.",
                ),
            )

        proprio = self.boundary.get_proprioception()
        table_plane, fg_pts, aux_fg_pts = self._context_for_obs(obs, proprio)
        est_table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)
        self.primitives.set_table_z(est_table_z)

        try:
            pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                obs.rgbd,
                resolved_box,
                affordance_type=affordance,
                proprio=proprio,
                table_plane=table_plane,
                direction_hint=direction,
                extra_points_world=aux_fg_pts,
            )
        except ValueError as exc:
            return (
                None,
                [],
                None,
                None,
                fg_pts,
                est_table_z,
                ActionResult(
                    action=action_name,
                    success=False,
                    event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                    message=str(exc),
                ),
            )

        obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
            obs.rgbd,
            proprio,
            table_plane,
            exclude_centers=[pose_6d.position],
            exclude_radius_m=0.020,
            exclude_cluster_points=pose_6d.object_points_world,
            precomputed_fg_pts=fg_pts,
        )
        grasp_res = self.primitives.approach_and_grasp(
            pose_6d,
            width=None,
            max_grip_force=float(max_grip_force),
            obstacles=obstacles,
            esdf=scene_esdf,
        )
        if not grasp_res.success:
            return (
                pose_6d,
                obstacles,
                scene_esdf,
                grasp_res,
                fg_pts,
                est_table_z,
                _result_from_physical(action_name, grasp_res),
            )
        return pose_6d, obstacles, scene_esdf, grasp_res, fg_pts, est_table_z, None

    def pick(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        affordance: str = "top_grasp",
        obs: DeviceObservation,
        direction: str | Sequence[float] | None = None,
        max_grip_force: float = 45.0,
    ) -> ActionResult:
        _, _, _, grasp_res, _, _, err_res = self._grasp_target(
            action_name="pick",
            obs=obs,
            target_id=target_id,
            box_yxyx=box_yxyx,
            affordance=affordance or "top_grasp",
            direction=direction,
            max_grip_force=max_grip_force,
        )
        if err_res is not None:
            return err_res
        assert grasp_res is not None
        return _result_from_physical("pick", grasp_res)

    def place(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        upright_lock: bool = True,
        obs: DeviceObservation,
        use_free_slot: bool = False,
        allow_stacking: bool = False,
        direction: str | Sequence[float] | None = None,
    ) -> ActionResult:
        proprio = self.boundary.get_proprioception()
        if not self.primitives.is_holding_object(proprio.finger_width_m):
            return ActionResult(
                action="place",
                success=False,
                event=PhysicalEvent.EVENT_GRASP_MISS.value,
                message=(
                    f"Cannot execute place while gripper is empty "
                    f"(jaw_width={proprio.finger_width_m * 1000.0:.1f} mm)."
                ),
            )

        table_plane, fg_pts, aux_fg_pts = self._context_for_obs(obs, proprio)
        est_table_z = -float(table_plane.offset) / max(float(table_plane.normal[2]), 0.5)
        self.primitives.set_table_z(est_table_z)

        non_held_fg = filter_non_held_foreground_points(
            fg_pts,
            ee_pos=proprio.ee_pos,
            held_obj_points=self.primitives._held_obj_points_world,
            held_radius_m=self.primitives.held_object_centered_radius_m(),
        )

        if use_free_slot:
            slot = self._free_slot_in_workspace(
                non_held_fg,
                est_table_z,
                self.primitives.held_object_centered_radius_m(),
            )
            if not slot.is_valid:
                return ActionResult(
                    action="place",
                    success=False,
                    event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT.value,
                    message="No unobstructed free placement pocket available.",
                )
            R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            pose_6d = GraspPose6D(
                position=slot.world_xyz.copy(),
                rotation=R_down,
                approach_vector=R_down[:, 2].copy(),
                gripper_width_m=0.076,
                affordance_type="flat_surface",
                object_extent_xyz=np.array([0.08, 0.08, 0.01], dtype=np.float64),
                object_top_z=float(slot.world_xyz[2]),
                n_points=10,
                confidence=1.0,
            )
        else:
            resolved_box, err = self._resolve_box(obs, target_id=target_id, box_yxyx=box_yxyx)
            if resolved_box is None:
                return ActionResult(
                    action="place",
                    success=False,
                    event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                    message=err or "Missing placement target.",
                )
            is_container_target = target_id is not None and any(
                int(d.get("id", -1)) == int(target_id) and d.get("kind") == "container"
                for d in obs.som_detections
            )
            if is_container_target:
                resolved_box = _shrink_container_box(resolved_box)
            try:
                pose_6d = self.synthesizer.synthesize_pose_from_2d_box(
                    obs.rgbd,
                    resolved_box,
                    affordance_type="flat_surface",
                    proprio=proprio,
                    table_plane=table_plane,
                    direction_hint=direction,
                    extra_points_world=aux_fg_pts,
                )
            except ValueError as exc:
                return ActionResult(
                    action="place",
                    success=False,
                    event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                    message=str(exc),
                )
            if is_container_target:
                pocket_pose = self._choose_container_free_pocket_pose(
                    obs.rgbd,
                    resolved_box,
                    est_table_z,
                    non_held_fg,
                )
                if pocket_pose is not None:
                    pose_6d = pocket_pose

        obstacles, scene_esdf = self.synthesizer.extract_scene_obbs_and_esdf(
            obs.rgbd,
            proprio,
            table_plane,
            exclude_centers=[pose_6d.position, proprio.ee_pos],
            exclude_radius_m=0.025,
            exclude_cluster_points=self.primitives._held_obj_points_world,
            precomputed_fg_pts=non_held_fg,
        )
        res = self.primitives.guarded_transport_and_place(
            pose_6d,
            upright_lock=bool(upright_lock),
            touchdown_force=2.0,
            obstacles=obstacles,
            esdf=scene_esdf,
            release_on_place=True,
            allow_stacking=bool(allow_stacking),
        )
        if res.success:
            self.primitives.release_and_clear_view()
        return _result_from_physical("place", res)

    def _choose_container_free_pocket_pose(
        self,
        rgbd: SanitizedRGBDFrame,
        shrunk_box: Sequence[float],
        est_table_z: float,
        non_held_fg: np.ndarray,
    ) -> GraspPose6D | None:
        """Pick an unobstructed low-height pocket inside a container cavity purely from RGB-D."""
        h_img, w_img = rgbd.depth.shape[:2]
        y0 = max(0, min(h_img - 1, int(round(float(shrunk_box[0]) / 1000.0 * h_img))))
        x0 = max(0, min(w_img - 1, int(round(float(shrunk_box[1]) / 1000.0 * w_img))))
        y1 = max(y0 + 1, min(h_img, int(round(float(shrunk_box[2]) / 1000.0 * h_img))))
        x1 = max(x0 + 1, min(w_img, int(round(float(shrunk_box[3]) / 1000.0 * w_img))))

        valid_crop = rgbd.valid_mask[y0:y1, x0:x1]
        pts = rgbd.points_world[y0:y1, x0:x1][valid_crop]
        if pts.shape[0] < 12:
            return None

        # Interior bounds derived strictly from observed RGB-D points inside the shrunk container crop.
        px_lo, px_hi = float(np.percentile(pts[:, 0], 10)), float(np.percentile(pts[:, 0], 90))
        py_lo, py_hi = float(np.percentile(pts[:, 1], 10)), float(np.percentile(pts[:, 1], 90))
        if (px_hi - px_lo) < 0.04 or (py_hi - py_lo) < 0.04:
            return None
        inset_x = min(0.024, 0.20 * (px_hi - px_lo))
        inset_y = min(0.024, 0.20 * (py_hi - py_lo))
        gx = np.linspace(px_lo + inset_x, px_hi - inset_x, 5)
        gy = np.linspace(py_lo + inset_y, py_hi - inset_y, 5)
        cx_mid, cy_mid = 0.5 * (px_lo + px_hi), 0.5 * (py_lo + py_hi)

        # Already-placed items inside the bin sit noticeably above the bin floor (z > est_table_z + 0.015).
        occ_xy = np.empty((0, 2), dtype=np.float64)
        if non_held_fg.shape[0] > 0:
            in_bin = (
                (non_held_fg[:, 0] >= px_lo + 0.008)
                & (non_held_fg[:, 0] <= px_hi - 0.008)
                & (non_held_fg[:, 1] >= py_lo + 0.008)
                & (non_held_fg[:, 1] <= py_hi - 0.008)
                & (non_held_fg[:, 2] >= est_table_z + 0.015)
            )
            if np.any(in_bin):
                occ_xy = non_held_fg[in_bin, :2]

        # If the container interior is already empty, keep synthesize_pose_from_2d_box's pose directly.
        if occ_xy.shape[0] == 0:
            return None

        best_xy = np.array([cx_mid, cy_mid], dtype=np.float64)
        best_score = -1e9
        for cand_x in gx:
            for cand_y in gy:
                cand = np.array([float(cand_x), float(cand_y)], dtype=np.float64)
                if occ_xy.shape[0] > 0:
                    clearance = float(np.min(np.linalg.norm(occ_xy - cand[None, :], axis=1)))
                else:
                    clearance = 0.20
                center_bias = -0.15 * float(np.hypot(cand_x - cx_mid, cand_y - cy_mid))
                score = clearance + center_bias
                if score > best_score:
                    best_score = score
                    best_xy = cand

        floor_mask = pts[:, 2] <= est_table_z + 0.016
        floor_z = float(np.median(pts[floor_mask, 2])) if np.any(floor_mask) else (est_table_z + 0.006)
        R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        return GraspPose6D(
            position=np.array([float(best_xy[0]), float(best_xy[1]), floor_z], dtype=np.float64),
            rotation=R_down,
            approach_vector=R_down[:, 2].copy(),
            gripper_width_m=0.076,
            affordance_type="flat_surface",
            object_extent_xyz=np.array([px_hi - px_lo, py_hi - py_lo, 0.01], dtype=np.float64),
            object_top_z=floor_z,
            n_points=int(pts.shape[0]),
            confidence=1.0,
        )

    def _choose_free_lateral_spot(
        self,
        origin_pos: np.ndarray,
        est_table_z: float,
        non_held_fg: np.ndarray,
    ) -> np.ndarray:
        """Select a reachable tabletop spot >= 0.12 m aside maximizing clutter clearance."""
        x_lo, x_hi, y_lo, y_hi, x_base, y_center = self._workspace_frame()
        span_x = x_hi - x_lo
        span_y = y_hi - y_lo
        pad_x = min(0.045, 0.15 * span_x)
        pad_y = min(0.045, 0.15 * span_y)
        x_min, x_max = x_lo + pad_x, x_hi - pad_x
        y_min, y_max = y_lo + pad_y, y_hi - pad_y

        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        best_xy = np.array(
            [
                float(np.clip(origin_pos[0] - min(0.14, 0.4 * span_x), x_min, x_max)),
                float(np.clip(origin_pos[1], y_min, y_max)),
            ],
            dtype=np.float64,
        )
        best_score = -1e9
        min_reach = 0.25 if span_x <= 0.60 else 0.0
        max_reach = (
            0.67
            if (span_x <= 0.60 and span_y <= 0.76)
            else max(
                0.67,
                math.hypot(max(abs(x_min - x_base), abs(x_max - x_base)), max(abs(y_min - y_center), abs(y_max - y_center))),
            )
        )

        fg_xy = non_held_fg[:, :2] if non_held_fg.shape[0] > 0 else np.empty((0, 2), dtype=np.float64)
        for dist in (0.14, 0.16, 0.125):
            for ang in angles:
                cx = float(origin_pos[0] + dist * math.cos(ang))
                cy = float(origin_pos[1] + dist * math.sin(ang))
                if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
                    continue
                reach = math.hypot(cx - x_base, cy - y_center)
                if reach < min_reach or reach > max_reach:
                    continue
                if fg_xy.shape[0] > 0:
                    clr = float(np.min(np.hypot(fg_xy[:, 0] - cx, fg_xy[:, 1] - cy)))
                else:
                    clr = 0.30
                clr_origin = math.hypot(cx - float(origin_pos[0]), cy - float(origin_pos[1]))
                score = min(clr, 0.25) + 0.10 * min(clr_origin, 0.18)
                if score > best_score:
                    best_score = score
                    best_xy = np.array([cx, cy], dtype=np.float64)

        return np.array([best_xy[0], best_xy[1], est_table_z], dtype=np.float64)

    def lift_cover(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        lift_height_m: float = 0.14,
        obs: DeviceObservation,
    ) -> ActionResult:
        pose_6d, obstacles, scene_esdf, grasp_res, fg_pts, est_table_z, err_res = self._grasp_target(
            action_name="lift_cover",
            obs=obs,
            target_id=target_id,
            box_yxyx=box_yxyx,
            affordance="top_grasp",
            direction=None,
            max_grip_force=42.0,
        )
        if err_res is not None:
            return err_res
        assert pose_6d is not None and grasp_res is not None

        non_held_fg = filter_non_held_foreground_points(
            fg_pts,
            ee_pos=pose_6d.position,
            held_obj_points=pose_6d.object_points_world,
            held_radius_m=self.primitives.held_object_centered_radius_m(),
        )
        aside_xyz = self._choose_free_lateral_spot(pose_6d.position, est_table_z, non_held_fg)
        R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        aside_pose = GraspPose6D(
            position=aside_xyz,
            rotation=R_down,
            approach_vector=R_down[:, 2].copy(),
            gripper_width_m=0.076,
            affordance_type="flat_surface",
            object_extent_xyz=np.array([0.09, 0.09, 0.01], dtype=np.float64),
            object_top_z=float(aside_xyz[2]),
            n_points=10,
            confidence=1.0,
        )
        place_res = self.primitives.guarded_transport_and_place(
            aside_pose,
            upright_lock=True,
            touchdown_force=2.0,
            obstacles=obstacles,
            esdf=scene_esdf,
            lift_height_m=max(0.08, float(lift_height_m)),
            hover_clearance_m=0.09,
            release_on_place=True,
        )
        if place_res.success:
            self.primitives.release_and_clear_view()

        return ActionResult(
            action="lift_cover",
            success=bool(place_res.success),
            event=place_res.event.value,
            message=f"Lifted cover {float(lift_height_m):.2f} m and moved clear aside: {place_res.message}",
            peak_force_n=max(float(grasp_res.peak_force_n), float(place_res.peak_force_n)),
            steps_taken=int(grasp_res.steps_taken) + int(place_res.steps_taken),
            telemetry=place_res.to_vlm_telemetry(),
        )

    def _release_handle_and_clear(self, est_table_z: float) -> None:
        """Open jaws just clear of the handle bar, lift above the cabinet, then tuck to ``q_clear``."""
        st_cur = self.boundary.get_proprioception()
        safe_open_half = float(np.clip(0.5 * st_cur.finger_width_m + 0.012, 0.021, 0.028))
        self.primitives._held_grip_half_m = safe_open_half
        st_open, _ = self.primitives._compliant_hold(
            steps=self.primitives._steps(160),
            grip_half_m=safe_open_half,
        )
        lift_pt = np.array(
            [
                float(st_open.ee_pos[0]),
                float(st_open.ee_pos[1]),
                float(min(est_table_z + 0.36, max(float(st_open.ee_pos[2]) + 0.12, est_table_z + 0.16))),
            ],
            dtype=np.float64,
        )
        self.primitives._harmonic_transit(
            lift_pt,
            st_open.ee_rot.copy(),
            obstacles=(),
            grip_half_m=safe_open_half,
            max_speed=0.14,
            pos_tol_m=0.015,
            max_steps=self.primitives._steps(900),
            unexpected_contact_n=28.0,
        )
        self.primitives.release_and_clear_view()

    def _resolve_drawer_axis(
        self,
        *,
        is_open: bool,
        direction: str | Sequence[float] | None,
    ) -> np.ndarray | None:
        if direction is not None:
            return parse_coarse_direction(direction)
        base_dir = parse_coarse_direction(self.default_drawer_open_dir)
        if base_dir is None:
            return None
        return base_dir if is_open else -base_dir

    def _execute_drawer_slide(
        self,
        *,
        action_name: str,
        is_open: bool,
        target_id: int | None,
        box_yxyx: Sequence[float] | None,
        distance_m: float,
        direction: str | Sequence[float] | None,
        obs: DeviceObservation,
    ) -> ActionResult:
        axis_vec = self._resolve_drawer_axis(is_open=is_open, direction=direction)
        if axis_vec is None:
            return ActionResult(
                action=action_name,
                success=False,
                event=PhysicalEvent.EVENT_INVALID_ACTION.value,
                message=f"Invalid drawer slide direction: {direction!r}",
            )

        _, _, _, grasp_res, _, est_table_z, err_res = self._grasp_target(
            action_name=action_name,
            obs=obs,
            target_id=target_id,
            box_yxyx=box_yxyx,
            affordance="handle_pull",
            direction=axis_vec,
            max_grip_force=45.0,
        )
        if err_res is not None:
            return err_res
        assert grasp_res is not None

        dist_req = max(0.01, float(distance_m))
        slide_res = self.primitives.constrained_slide(
            axis_vec=axis_vec,
            distance=dist_req,
            max_force=22.0,
            release_at_end=True,
        )
        # Mechanical rail/back-stop contact after completing >= 72% of full stroke means drawer reached end-stop cleanly.
        endstop_reached = (
            slide_res.event == PhysicalEvent.EVENT_JAM
            and float(slide_res.distance_moved_m) >= max(0.08, 0.72 * dist_req)
        )
        self._release_handle_and_clear(est_table_z)

        success = bool(slide_res.success or endstop_reached)
        event_str = PhysicalEvent.SUCCESS.value if success else slide_res.event.value
        if success:
            msg = f"Completed {action_name} ({slide_res.distance_moved_m * 100.0:.1f} cm)."
        elif slide_res.event == PhysicalEvent.EVENT_JAM and float(slide_res.distance_moved_m) < 0.025:
            msg = (
                f"{slide_res.message} "
                f"(Jammed immediately at start — this drawer may already be fully "
                f"{'open' if is_open else 'closed'}, or the slide direction sign was reversed; "
                f"check CURRENT VIEW and leave direction=null.)"
            )
        else:
            msg = slide_res.message
        return ActionResult(
            action=action_name,
            success=success,
            event=event_str,
            message=msg,
            peak_force_n=max(float(grasp_res.peak_force_n), float(slide_res.peak_force_n)),
            steps_taken=int(grasp_res.steps_taken) + int(slide_res.steps_taken),
            telemetry=slide_res.to_vlm_telemetry(),
        )

    def open_drawer(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        pull_distance_m: float = 0.14,
        direction: str | Sequence[float] | None = None,
        obs: DeviceObservation,
    ) -> ActionResult:
        return self._execute_drawer_slide(
            action_name="open_drawer",
            is_open=True,
            target_id=target_id,
            box_yxyx=box_yxyx,
            distance_m=pull_distance_m,
            direction=direction,
            obs=obs,
        )

    def close_drawer(
        self,
        *,
        target_id: int | None = None,
        box_yxyx: Sequence[float] | None = None,
        push_distance_m: float = 0.14,
        direction: str | Sequence[float] | None = None,
        obs: DeviceObservation,
    ) -> ActionResult:
        return self._execute_drawer_slide(
            action_name="close_drawer",
            is_open=False,
            target_id=target_id,
            box_yxyx=box_yxyx,
            distance_m=push_distance_m,
            direction=direction,
            obs=obs,
        )

    def navigate_zone(self, zone_id: str) -> ActionResult:
        target = str(zone_id or "").strip()
        if target == self.zone_id:
            return ActionResult(
                action="navigate_zone",
                success=True,
                event=PhysicalEvent.SUCCESS.value,
                message=f"Already docked at zone {self.zone_id!r}.",
            )
        return ActionResult(
            action="navigate_zone",
            success=False,
            event=PhysicalEvent.EVENT_INVALID_ACTION.value,
            message=(
                f"Static workspace only supports zone {self.zone_id!r}; "
                f"cannot navigate to {target!r}."
            ),
        )
