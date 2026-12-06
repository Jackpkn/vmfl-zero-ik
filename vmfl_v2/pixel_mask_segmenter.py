"""Promptable Pixel-Exact Mask Segmentation Inside VLM 2D Bounding Boxes.

Addresses cluttered scenes where two distinct objects sit flush against each other
inside a coarse VLM ``box_yxyx`` (where pure depth clustering with a 3 cm jump radius
merges adjacent objects into a single broken cluster):

1. ``BoxMaskSegmenter`` / ``ExternalMaskSegmenter`` — Clean pluggable hook allowing
   SAM 2 / FastSAM / EdgeSAM callables ``fn(rgb, box_yxyx_norm) -> bool_mask`` to drop
   straight into ``RGBDAffordanceSynthesizer`` with zero code changes.
2. ``RGBDGeodesicSegmenter`` — Zero-training, pure-NumPy (~2-4 ms CPU) RGB-D box
   segmenter combining shadow-tolerant CIE-like opponent chromaticity, lightness,
   height-above-plane, and local depth discontinuities to cleanly separate flush-touching
   objects seeded from the box core.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Protocol, Sequence

import numpy as np

from vmfl_v2.sensor_boundary import SanitizedRGBDFrame


class BoxMaskSegmenter(Protocol):
    """Protocol for any 2D-box-prompted pixel mask segmenter."""

    def segment(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        fg_mask_full: np.ndarray,
        *,
        coord_scale: float = 1000.0,
    ) -> np.ndarray:
        """Return a ``(H, W)`` boolean object mask aligned to ``rgbd.rgb``."""
        ...


def _rgb_to_opponent_chrom_luma(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute shadow-tolerant normalized opponent chromaticity ``(H, W, 2)`` and lightness ``(H, W)``.

    Shading darkens/brightens ``R, G, B`` together while preserving ratios; separating
    opponent chromaticity ``(r-g, b-0.5*(r+g))`` from luma keeps curved shaded bowls
    intact while sharpening albedo edges between distinct adjacent objects.
    """
    f = rgb_u8.astype(np.float64) / 255.0
    luma = f.mean(axis=-1)
    denom = np.maximum(f.sum(axis=-1), 0.08)
    rn = f[..., 0] / denom
    gn = f[..., 1] / denom
    bn = f[..., 2] / denom
    c1 = rn - gn
    c2 = bn - 0.5 * (rn + gn)
    return np.stack([c1, c2], axis=-1), luma


class ExternalMaskSegmenter:
    """Drop-in adapter wrapping external SAM 2 / FastSAM / EdgeSAM segmentation models."""

    def __init__(
        self,
        segment_fn: Callable[[np.ndarray, tuple[float, float, float, float]], np.ndarray],
        *,
        intersect_fg: bool = True,
    ) -> None:
        self._segment_fn = segment_fn
        self._intersect_fg = bool(intersect_fg)

    def segment(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        fg_mask_full: np.ndarray,
        *,
        coord_scale: float = 1000.0,
    ) -> np.ndarray:
        ymin, xmin, ymax, xmax = [float(v) * (1000.0 / coord_scale) for v in box_yxyx]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        raw_mask = np.asarray(self._segment_fn(rgbd.rgb, (ymin, xmin, ymax, xmax)), dtype=bool)
        if raw_mask.shape != rgbd.rgb.shape[:2]:
            raise ValueError(
                f"External segmenter returned mask shape {raw_mask.shape}, expected {rgbd.rgb.shape[:2]}"
            )
        return (raw_mask & fg_mask_full) if self._intersect_fg else raw_mask


class RGBDGeodesicSegmenter:
    """Zero-training RGB-D core-seeded geodesic region segmenter for cluttered 2D boxes."""

    def __init__(
        self,
        *,
        max_3d_step_m: float = 0.022,
        chrom_edge_thresh: float = 0.14,
        luma_edge_thresh: float = 0.22,
        chrom_seed_thresh: float = 0.22,
        luma_seed_thresh: float = 0.34,
        min_mask_pixels: int = 8,
    ) -> None:
        self.max_3d_step_m = float(max_3d_step_m)
        self.chrom_edge_thresh = float(chrom_edge_thresh)
        self.luma_edge_thresh = float(luma_edge_thresh)
        self.chrom_seed_thresh = float(chrom_seed_thresh)
        self.luma_seed_thresh = float(luma_seed_thresh)
        self.min_mask_pixels = int(min_mask_pixels)

    def segment(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx: Sequence[float],
        fg_mask_full: np.ndarray,
        *,
        coord_scale: float = 1000.0,
    ) -> np.ndarray:
        """Segment the single object anchored in the center of ``box_yxyx``."""
        h_img, w_img = rgbd.depth.shape
        ymin, xmin, ymax, xmax = [float(v) for v in box_yxyx]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin

        r0 = int(np.clip(np.floor(ymin / coord_scale * h_img), 0, h_img - 1))
        r1 = int(np.clip(np.ceil(ymax / coord_scale * h_img), r0 + 1, h_img))
        c0 = int(np.clip(np.floor(xmin / coord_scale * w_img), 0, w_img - 1))
        c1 = int(np.clip(np.ceil(xmax / coord_scale * w_img), c0 + 1, w_img))

        crop_fg = np.asarray(fg_mask_full[r0:r1, c0:c1], dtype=bool)
        ch, cw = crop_fg.shape
        out_mask = np.zeros((h_img, w_img), dtype=bool)
        if int(np.sum(crop_fg)) < self.min_mask_pixels:
            out_mask[r0:r1, c0:c1] = crop_fg
            return out_mask

        crop_rgb = rgbd.rgb[r0:r1, c0:c1]
        crop_pts = rgbd.points_world[r0:r1, c0:c1]
        chrom, luma = _rgb_to_opponent_chrom_luma(crop_rgb)

        # Pick central foreground seed pixel weighted toward box center
        rc_grid, cc_grid = np.meshgrid(np.arange(ch), np.arange(cw), indexing="ij")
        cy = 0.5 * (ch - 1)
        cx = 0.5 * (cw - 1)
        norm_r = np.hypot((rc_grid - cy) / max(0.5 * ch, 1.0), (cc_grid - cx) / max(0.5 * cw, 1.0))

        # Prefer central 50% foreground window if non-empty
        mr, mc = max(0, int(0.25 * ch)), max(0, int(0.25 * cw))
        inner_fg = crop_fg.copy()
        if mr > 0:
            inner_fg[:mr, :] = False
            inner_fg[ch - mr :, :] = False
        if mc > 0:
            inner_fg[:, :mc] = False
            inner_fg[:, cw - mc :] = False
        seed_pool = inner_fg if np.any(inner_fg) else crop_fg

        dist_map = np.where(seed_pool, norm_r, 1e9)
        sr, sc = np.unravel_index(int(np.argmin(dist_map)), (ch, cw))

        # Local 5x5 seed appearance prototype & intrinsic variance (handles textured objects!)
        wr0, wr1 = max(0, sr - 2), min(ch, sr + 3)
        wc0, wc1 = max(0, sc - 2), min(cw, sc + 3)
        patch_fg = crop_fg[wr0:wr1, wc0:wc1]
        if int(np.sum(patch_fg)) >= 3:
            seed_chrom = np.median(chrom[wr0:wr1, wc0:wc1][patch_fg], axis=0)
            seed_luma = float(np.median(luma[wr0:wr1, wc0:wc1][patch_fg]))
            chrom_spread = float(
                np.percentile(
                    np.linalg.norm(chrom[wr0:wr1, wc0:wc1][patch_fg] - seed_chrom[None, :], axis=-1),
                    90,
                )
            )
            luma_spread = float(
                np.percentile(np.abs(luma[wr0:wr1, wc0:wc1][patch_fg] - seed_luma), 90)
            )
        else:
            seed_chrom = chrom[sr, sc]
            seed_luma = float(luma[sr, sc])
            chrom_spread = 0.04
            luma_spread = 0.08

        # Adapt tolerance upward if the object itself is patterned/multi-toned
        eff_chrom_edge = max(self.chrom_edge_thresh, 2.2 * chrom_spread)
        eff_luma_edge = max(self.luma_edge_thresh, 2.4 * luma_spread)
        eff_chrom_seed = max(self.chrom_seed_thresh, 3.0 * chrom_spread)
        eff_luma_seed = max(self.luma_seed_thresh, 3.2 * luma_spread)

        # Precompute pixel-level appearance affinity vs seed (allows gradual shading, rejects distinct hues)
        d_chrom_seed = np.linalg.norm(chrom - seed_chrom[None, None, :], axis=-1)
        d_luma_seed = np.abs(luma - seed_luma)
        seed_compatible = crop_fg & (d_chrom_seed <= eff_chrom_seed) & (d_luma_seed <= eff_luma_seed)
        seed_compatible[sr, sc] = True

        # Vectorized 4-neighbor passable edge masks inside the box crop
        step2 = self.max_3d_step_m ** 2
        if ch > 1:
            d3_v = np.sum((crop_pts[1:, :, :] - crop_pts[:-1, :, :]) ** 2, axis=-1)
            dc_v = np.linalg.norm(chrom[1:, :, :] - chrom[:-1, :, :], axis=-1)
            dl_v = np.abs(luma[1:, :] - luma[:-1, :])
            edge_v = (
                seed_compatible[1:, :]
                & seed_compatible[:-1, :]
                & (d3_v <= step2)
                & (dc_v <= eff_chrom_edge)
                & (dl_v <= eff_luma_edge)
            )
        else:
            edge_v = np.zeros((0, cw), dtype=bool)

        if cw > 1:
            d3_h = np.sum((crop_pts[:, 1:, :] - crop_pts[:, :-1, :]) ** 2, axis=-1)
            dc_h = np.linalg.norm(chrom[:, 1:, :] - chrom[:, :-1, :], axis=-1)
            dl_h = np.abs(luma[:, 1:] - luma[:, :-1])
            edge_h = (
                seed_compatible[:, 1:]
                & seed_compatible[:, :-1]
                & (d3_h <= step2)
                & (dc_h <= eff_chrom_edge)
                & (dl_h <= eff_luma_edge)
            )
        else:
            edge_h = np.zeros((ch, 0), dtype=bool)

        # Fast seed-anchored geodesic BFS
        mask_crop = np.zeros((ch, cw), dtype=bool)
        mask_crop[sr, sc] = True
        q: deque[tuple[int, int]] = deque([(sr, sc)])
        while q:
            r, c = q.popleft()
            if r > 0 and (not mask_crop[r - 1, c]) and edge_v[r - 1, c]:
                mask_crop[r - 1, c] = True
                q.append((r - 1, c))
            if r + 1 < ch and (not mask_crop[r + 1, c]) and edge_v[r, c]:
                mask_crop[r + 1, c] = True
                q.append((r + 1, c))
            if c > 0 and (not mask_crop[r, c - 1]) and edge_h[r, c - 1]:
                mask_crop[r, c - 1] = True
                q.append((r, c - 1))
            if c + 1 < cw and (not mask_crop[r, c + 1]) and edge_h[r, c]:
                mask_crop[r, c + 1] = True
                q.append((r, c + 1))

        if int(np.sum(mask_crop)) < self.min_mask_pixels:
            # Fallback to 3D geometry only if appearance edges fragmented a tiny object
            mask_crop = crop_fg

        out_mask[r0:r1, c0:c1] = mask_crop
        return out_mask
