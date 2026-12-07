"""Zero-Hardcode 3D Set-of-Mark (SoM) Visual Tagging & Overlay for Multi-Provider VLMs.

Builds tight numbered object tags ``[1], [2], [3], ...`` purely from raw sanitized
RGB-D foreground clusters (``ObstacleOBB3D``) without any class labels, color rules,
or simulator ground truth:
  - Uses exact OBB membership over ``rgbd.points_world`` when visible in Image 1
    (stays exact under crops and hand-eye extrinsic corrections!), falling back to
    pinhole OBB-corner projection for objects seen only by the auxiliary camera.
  - Draws crisp, high-contrast numbered pill badges directly onto Image 1 so ANY VLM
    (Gemini, Claude Opus, OpenAI/Astra, Qwen2.5-VL) can reference targets unambiguously
    by ``"target_id": k`` with zero 2D coordinate drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from vmfl_v2.esdf_grid import ObstacleOBB3D
from vmfl_v2.sensor_boundary import SanitizedRGBDFrame


# High-contrast visually distinct palette for SoM bounding frames & pill badges
_SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 70, 70),
    (40, 210, 95),
    (55, 145, 255),
    (255, 190, 30),
    (220, 75, 245),
    (35, 215, 225),
    (255, 125, 45),
    (165, 230, 50),
)


@dataclass(frozen=True)
class SoMDetection:
    """One geometry-grounded Set-of-Mark object candidate visible in the workspace."""

    mark_id: int
    box_yxyx: tuple[float, float, float, float]  # [ymin, xmin, ymax, xmax] in 0..1000
    center_xyz: np.ndarray  # (3,) world metric centroid
    extent_xyz: np.ndarray  # (3,) full [sx, sy, sz] meters
    top_z_m: float
    mean_rgb: tuple[int, int, int]
    n_points: int

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.mark_id),
            "box_yxyx": [round(float(v), 1) for v in self.box_yxyx],
            "center_xyz_m": [round(float(v), 3) for v in self.center_xyz],
            "size_cm": [round(float(v) * 100.0, 1) for v in self.extent_xyz],
            "top_z_cm": round(float(self.top_z_m) * 100.0, 1),
        }


def _project_world_pts_pinhole(
    pts_world: np.ndarray,
    rgbd: SanitizedRGBDFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world 3D points into normalized ``(y_1000, x_1000, in_front)`` coordinates."""
    h, w = rgbd.rgb.shape[:2]
    half_h_tan = math.tan(math.radians(float(rgbd.fovy_deg)) / 2.0)
    half_w_tan = half_h_tan * (float(w) / max(float(h), 1.0))

    rel = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3) - rgbd.cam_pos[None, :]
    p_cam = rel @ rgbd.cam_mat  # inverse of dirs_world = dirs_cam @ cam_mat.T
    z_front = -p_cam[:, 2]
    ok = z_front > 0.05
    safe_z = np.where(ok, z_front, 1.0)
    u_norm = 0.5 + (p_cam[:, 0] / safe_z) / (2.0 * max(half_w_tan, 1e-6))
    v_norm = 0.5 - (p_cam[:, 1] / safe_z) / (2.0 * max(half_h_tan, 1e-6))
    return v_norm * 1000.0, u_norm * 1000.0, ok


def _obb_corners_world(obb: ObstacleOBB3D) -> np.ndarray:
    hx, hy, hz = float(obb.half_extents[0]), float(obb.half_extents[1]), float(obb.half_extents[2])
    cy, sy = float(obb.cos_yaw), float(obb.sin_yaw)
    rot_w = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    local = np.array(
        [
            [sx * hx, sy_s * hy, sz * hz]
            for sx in (-1.0, 1.0)
            for sy_s in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    return obb.center[None, :] + local @ rot_w.T


def build_som_detections(
    rgbd: SanitizedRGBDFrame,
    obbs: Sequence[ObstacleOBB3D],
    *,
    max_marks: int = 16,
    min_box_span_norm: float = 16.0,
    max_box_span_norm: float = 650.0,
    pad_norm: float = 8.0,
) -> list[SoMDetection]:
    """Build deterministic numbered Set-of-Mark detections purely from 3D foreground OBBs."""
    if not obbs:
        return []

    h, w = rgbd.rgb.shape[:2]
    pts_flat = rgbd.points_world.reshape(-1, 3)
    valid_flat = rgbd.valid_mask.reshape(-1)
    rgb_flat = rgbd.rgb.reshape(-1, 3)

    valid_idx = np.flatnonzero(valid_flat)
    valid_pts = pts_flat[valid_idx]
    valid_rows = (valid_idx // w).astype(np.float64)
    valid_cols = (valid_idx % w).astype(np.float64)

    raw_candidates: list[dict[str, Any]] = []
    for obb in obbs:
        if not isinstance(obb, ObstacleOBB3D):
            continue
        ext = 2.0 * np.asarray(obb.half_extents, dtype=np.float64)
        # Skip tiny noise specks (< 1.2 cm max dim) or giant room-scale wall spans
        if float(np.max(ext)) < 0.012 or float(np.max(ext[:2])) > 0.55:
            continue

        # Exact vectorized OBB membership over primary camera's calibrated 3D pixels
        in_obb = np.zeros(valid_pts.shape[0], dtype=bool)
        if valid_pts.shape[0] > 0:
            rel = valid_pts - obb.center[None, :]
            cy, sy = float(obb.cos_yaw), float(obb.sin_yaw)
            lx = cy * rel[:, 0] + sy * rel[:, 1]
            ly = -sy * rel[:, 0] + cy * rel[:, 1]
            lz = rel[:, 2]
            he = obb.half_extents + 0.008
            in_obb = (np.abs(lx) <= he[0]) & (np.abs(ly) <= he[1]) & (np.abs(lz) <= he[2])

        n_pix = int(np.count_nonzero(in_obb))
        if n_pix >= 6:
            rows = valid_rows[in_obb]
            cols = valid_cols[in_obb]
            ymin = float(np.percentile(rows, 2)) / max(h, 1) * 1000.0
            ymax = float(np.percentile(rows, 98)) / max(h, 1) * 1000.0
            xmin = float(np.percentile(cols, 2)) / max(w, 1) * 1000.0
            xmax = float(np.percentile(cols, 98)) / max(w, 1) * 1000.0
            mean_rgb_arr = np.mean(rgb_flat[valid_idx[in_obb]], axis=0)
            mean_rgb = (int(mean_rgb_arr[0]), int(mean_rgb_arr[1]), int(mean_rgb_arr[2]))
        else:
            # Fallback for objects only seen by aux_cam: project 8 OBB corners
            corners = _obb_corners_world(obb)
            ys, xs, ok = _project_world_pts_pinhole(corners, rgbd)
            if not np.any(ok):
                continue
            ymin, ymax = float(np.min(ys[ok])), float(np.max(ys[ok]))
            xmin, xmax = float(np.min(xs[ok])), float(np.max(xs[ok]))
            if ymax <= 0.0 or ymin >= 1000.0 or xmax <= 0.0 or xmin >= 1000.0:
                continue
            mean_rgb = (128, 128, 128)
            n_pix = max(1, n_pix)

        ymin = float(np.clip(ymin - pad_norm, 0.0, 998.0))
        xmin = float(np.clip(xmin - pad_norm, 0.0, 998.0))
        ymax = float(np.clip(ymax + pad_norm, ymin + 2.0, 1000.0))
        xmax = float(np.clip(xmax + pad_norm, xmin + 2.0, 1000.0))

        span_y = ymax - ymin
        span_x = xmax - xmin
        if max(span_y, span_x) < min_box_span_norm:
            continue
        if span_y > max_box_span_norm and span_x > max_box_span_norm:
            continue

        raw_candidates.append(
            {
                "box": (ymin, xmin, ymax, xmax),
                "center": obb.center.copy(),
                "extent": ext,
                "top_z": float(obb.center[2] + obb.half_extents[2]),
                "mean_rgb": mean_rgb,
                "n_points": n_pix,
            }
        )

    # Sort cleanly top-to-bottom (row bands of 100 units), then left-to-right
    raw_candidates.sort(key=lambda d: (int(d["box"][0] // 100.0), d["box"][1]))
    raw_candidates = raw_candidates[: int(max_marks)]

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


def draw_som_overlay(
    rgb: np.ndarray,
    detections: Sequence[SoMDetection],
    *,
    draw_text_fn: Any | None = None,
) -> np.ndarray:
    """Draw thin color-coded outlines + crisp numbered pill badges ``1..K`` onto ``rgb``."""
    out = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
    if not detections:
        return out

    if draw_text_fn is None:
        from vmfl_v2.vlm.image_utils import _draw_text_3x5

        draw_text_fn = _draw_text_3x5

    h, w, _ = out.shape
    scale = 2 if min(h, w) >= 220 else 1

    for det in detections:
        color = _SOM_PALETTE[(det.mark_id - 1) % len(_SOM_PALETTE)]
        y0 = int(np.clip(round(det.box_yxyx[0] / 1000.0 * (h - 1)), 0, h - 1))
        x0 = int(np.clip(round(det.box_yxyx[1] / 1000.0 * (w - 1)), 0, w - 1))
        y1 = int(np.clip(round(det.box_yxyx[2] / 1000.0 * (h - 1)), y0 + 1, h - 1))
        x1 = int(np.clip(round(det.box_yxyx[3] / 1000.0 * (w - 1)), x0 + 1, w - 1))

        # Subtle blended border (1-2px) so object edges remain clearly visible
        col_arr = np.array(color, dtype=np.float64)
        out[y0, x0 : x1 + 1] = (0.30 * out[y0, x0 : x1 + 1] + 0.70 * col_arr).astype(np.uint8)
        out[y1, x0 : x1 + 1] = (0.30 * out[y1, x0 : x1 + 1] + 0.70 * col_arr).astype(np.uint8)
        out[y0 : y1 + 1, x0] = (0.30 * out[y0 : y1 + 1, x0] + 0.70 * col_arr).astype(np.uint8)
        out[y0 : y1 + 1, x1] = (0.30 * out[y0 : y1 + 1, x1] + 0.70 * col_arr).astype(np.uint8)

        label = str(det.mark_id)
        badge_w = len(label) * 4 * scale + 2
        badge_h = 5 * scale + 2
        br = int(np.clip(y0 + 1, 1, max(1, h - badge_h - 1)))
        bc = int(np.clip(x0 + 1, 1, max(1, w - badge_w - 1)))

        # Solid high-contrast color badge with crisp dark/white digits
        out[br : min(h, br + badge_h), bc : min(w, bc + badge_w)] = color
        luma = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        fg = (10, 10, 10) if luma > 140 else (255, 255, 255)
        # Draw digits cleanly directly onto the solid pill without overwriting pill background
        _draw_digits_direct(out, label, br + 1, bc + 1, fg, scale=scale)

    return out


def _draw_digits_direct(
    img: np.ndarray,
    text: str,
    r0: int,
    c0: int,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    from vmfl_v2.vlm.image_utils import _DIGITS_3X5

    h, w, _ = img.shape
    s = max(1, int(scale))
    col = c0
    for ch in text:
        glyph = _DIGITS_3X5.get(ch)
        if glyph is None:
            col += 4 * s
            continue
        for dr, row_bits in enumerate(glyph):
            for dc, bit in enumerate(row_bits):
                if bit == "1":
                    rr0, rr1 = max(0, r0 + dr * s), min(h, r0 + (dr + 1) * s)
                    cc0, cc1 = max(0, col + dc * s), min(w, col + (dc + 1) * s)
                    img[rr0:rr1, cc0:cc1] = color
        col += 4 * s
