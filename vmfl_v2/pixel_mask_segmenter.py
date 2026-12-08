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

from collections import OrderedDict, deque
import hashlib
import os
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


class MobileSAMBoxSegmenter:
    """Zero-training MobileSAM ONNX box-prompted instance segmenter (~37 MB, cached per frame)."""

    _REPO_ID = "PulpCut/mobilesam-onnx"
    _ENCODER_FILE = "mobilesam.encoder.onnx"
    _DECODER_FILE = "mobilesam.decoder.quant.onnx"

    def __init__(
        self,
        *,
        intra_threads: int = 2,
        auto_download: bool = False,
        cache_embeddings: int = 4,
    ) -> None:
        self._intra_threads = int(intra_threads)
        self._auto_download = bool(auto_download)
        self._cache_size = max(1, int(cache_embeddings))
        self._emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._enc_sess: object | None = None
        self._dec_sess: object | None = None
        self._load_attempted: bool = False

    def _ensure_loaded(self) -> bool:
        if self._enc_sess is not None and self._dec_sess is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            try:
                enc_p = hf_hub_download(self._REPO_ID, self._ENCODER_FILE, local_files_only=True)
                dec_p = hf_hub_download(self._REPO_ID, self._DECODER_FILE, local_files_only=True)
            except Exception:
                if not self._auto_download:
                    return False
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                enc_p = hf_hub_download(self._REPO_ID, self._ENCODER_FILE)
                dec_p = hf_hub_download(self._REPO_ID, self._DECODER_FILE)

            so = ort.SessionOptions()
            so.intra_op_num_threads = self._intra_threads
            so.inter_op_num_threads = 1
            self._enc_sess = ort.InferenceSession(enc_p, sess_options=so, providers=["CPUExecutionProvider"])
            self._dec_sess = ort.InferenceSession(dec_p, sess_options=so, providers=["CPUExecutionProvider"])
            return True
        except Exception:
            return False

    @property
    def is_available(self) -> bool:
        """Whether MobileSAM ONNX weights and runtime loaded cleanly."""
        return self._ensure_loaded()

    def _encode_image(self, rgb_u8: np.ndarray) -> np.ndarray:
        h, w, _ = rgb_u8.shape
        key = f"{h}x{w}:" + hashlib.blake2b(np.ascontiguousarray(rgb_u8).tobytes(), digest_size=12).hexdigest()
        emb = self._emb_cache.get(key)
        if emb is not None:
            self._emb_cache.move_to_end(key)
            return emb
        assert self._enc_sess is not None
        emb = self._enc_sess.run(None, {"input_image": np.ascontiguousarray(rgb_u8, dtype=np.float32)})[0]  # type: ignore[attr-defined]
        self._emb_cache[key] = emb
        while len(self._emb_cache) > self._cache_size:
            self._emb_cache.popitem(last=False)
        return emb

    def segment(
        self,
        rgb: np.ndarray,
        box_yxyx: Sequence[float],
        fg_mask_full: np.ndarray | None = None,
        *,
        coord_scale: float = 1000.0,
    ) -> np.ndarray | None:
        """Predict pixel mask inside ``box_yxyx`` (returns ``None`` if ONNX unavailable)."""
        if not self._ensure_loaded():
            return None
        assert self._dec_sess is not None
        h, w, _ = rgb.shape
        ymin, xmin, ymax, xmax = [float(v) / float(coord_scale) for v in box_yxyx]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin

        r0 = int(np.clip(np.floor(ymin * h), 0, h - 1))
        r1 = int(np.clip(np.ceil(ymax * h), r0 + 1, h))
        c0 = int(np.clip(np.floor(xmin * w), 0, w - 1))
        c1 = int(np.clip(np.ceil(xmax * w), c0 + 1, w))

        scale = 1024.0 / float(max(h, w))
        pt_list = [[c0 * scale, r0 * scale], [c1 * scale, r1 * scale]]
        lbl_list = [2.0, 3.0]

        # Anchor dense foreground pixel near box center for tight uniform-color boxes
        box_frac = float((r1 - r0) * (c1 - c0)) / float(max(1, h * w))
        if fg_mask_full is not None and box_frac < 0.14:
            sub_fg = fg_mask_full[r0:r1, c0:c1]
            rr, cc = np.where(sub_fg)
            if rr.size >= 4:
                cy_loc = 0.5 * (r1 - r0 - 1)
                cx_loc = 0.5 * (c1 - c0 - 1)
                idx = int(np.argmin((rr - cy_loc) ** 2 + (cc - cx_loc) ** 2))
                pt_list.append([(c0 + float(cc[idx])) * scale, (r0 + float(rr[idx])) * scale])
                lbl_list.append(1.0)

        emb = self._encode_image(rgb)
        masks, _, _ = self._dec_sess.run(  # type: ignore[attr-defined]
            None,
            {
                "image_embeddings": emb,
                "point_coords": np.asarray([pt_list], dtype=np.float32),
                "point_labels": np.asarray([lbl_list], dtype=np.float32),
                "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
                "has_mask_input": np.zeros((1,), dtype=np.float32),
                "orig_im_size": np.array([float(h), float(w)], dtype=np.float32),
            },
        )
        m = np.asarray(masks[0, 0] > 0.0, dtype=bool)
        win = np.zeros((h, w), dtype=bool)
        pad_r = min(4, h)
        pad_c = min(4, w)
        win[max(0, r0 - pad_r) : min(h, r1 + pad_r), max(0, c0 - pad_c) : min(w, c1 + pad_c)] = True
        return m & win


class ExternalMaskSegmenter:
    """Zero-training SAM primary segmenter with automatic ``RGBDGeodesicSegmenter`` fallback.

    Accepts an optional custom ``segment_fn(rgb, box_yxyx_norm) -> bool_mask``; when omitted,
    uses bundled ``MobileSAMBoxSegmenter`` (box-prompted ONNX) and cleanly falls back to
    ``RGBDGeodesicSegmenter`` if weights are absent or produce too few foreground pixels.
    """

    def __init__(
        self,
        segment_fn: Callable[[np.ndarray, tuple[float, float, float, float]], np.ndarray] | None = None,
        *,
        intersect_fg: bool = True,
        min_mask_pixels: int = 8,
        fallback_segmenter: BoxMaskSegmenter | None = None,
        auto_download: bool = False,
        always_run_sam: bool = False,
    ) -> None:
        self._segment_fn = segment_fn
        self._intersect_fg = bool(intersect_fg)
        self._min_mask_pixels = int(min_mask_pixels)
        self._always_run_sam = bool(always_run_sam)
        self._mobilesam = None if segment_fn is not None else MobileSAMBoxSegmenter(auto_download=auto_download)
        self._fallback = fallback_segmenter or RGBDGeodesicSegmenter(min_mask_pixels=min_mask_pixels)
        self.last_backend_used: str = "init"

    @staticmethod
    def _top_two_cc_sizes(mask: np.ndarray) -> tuple[int, int]:
        """Return sizes of the two largest 4-connected foreground components in a crop mask."""
        h, w = mask.shape
        # Downsample very large crops by 2x for sub-millisecond BFS while preserving components
        if h * w > 2400:
            mask = mask[::2, ::2]
            h, w = mask.shape
        vis = np.zeros((h, w), dtype=bool)
        rs, cs = np.where(mask)
        best1 = 0
        best2 = 0
        for r0, c0 in zip(rs.tolist(), cs.tolist()):
            if vis[r0, c0]:
                continue
            vis[r0, c0] = True
            q: deque[tuple[int, int]] = deque([(r0, c0)])
            sz = 0
            while q:
                r, c = q.popleft()
                sz += 1
                if r > 0 and mask[r - 1, c] and not vis[r - 1, c]:
                    vis[r - 1, c] = True
                    q.append((r - 1, c))
                if r + 1 < h and mask[r + 1, c] and not vis[r + 1, c]:
                    vis[r + 1, c] = True
                    q.append((r + 1, c))
                if c > 0 and mask[r, c - 1] and not vis[r, c - 1]:
                    vis[r, c - 1] = True
                    q.append((r, c - 1))
                if c + 1 < w and mask[r, c + 1] and not vis[r, c + 1]:
                    vis[r, c + 1] = True
                    q.append((r, c + 1))
            if sz >= best1:
                best2 = best1
                best1 = sz
            elif sz > best2:
                best2 = sz
        return best1, best2

    def _box_has_uniform_clutter_ambiguity(
        self,
        rgbd: SanitizedRGBDFrame,
        box_yxyx_1000: tuple[float, float, float, float],
        fg_mask_full: np.ndarray,
        m_geo: np.ndarray,
    ) -> bool:
        """Return True only when a crop spans multiple uniform-color objects needing SAM separation.

        Single solid objects (bowls, pitchers, drawers, boxes) form one connected unimodal mass
        and are handled cleanly in ~2-4 ms by ``RGBDGeodesicSegmenter`` without running the
        heavy ViT-Tiny MobileSAM ONNX encoder on CPU.
        """
        h, w = rgbd.depth.shape
        r0 = int(np.clip(np.floor(box_yxyx_1000[0] / 1000.0 * h), 0, h - 1))
        r1 = int(np.clip(np.ceil(box_yxyx_1000[2] / 1000.0 * h), r0 + 1, h))
        c0 = int(np.clip(np.floor(box_yxyx_1000[1] / 1000.0 * w), 0, w - 1))
        c1 = int(np.clip(np.ceil(box_yxyx_1000[3] / 1000.0 * w), c0 + 1, w))
        sub_fg = fg_mask_full[r0:r1, c0:c1]
        if int(np.sum(sub_fg)) < max(24, self._min_mask_pixels):
            return False
        sub_pts = rgbd.points_world[r0:r1, c0:c1][sub_fg]
        span_box = float(max(np.ptp(sub_pts[:, 0]), np.ptp(sub_pts[:, 1])))
        if span_box <= 0.085:
            return False
        sub_rgb = rgbd.rgb[r0:r1, c0:c1][sub_fg].astype(np.float64)
        std_box = float(np.mean(np.std(sub_rgb, axis=0)))
        if std_box >= 28.0:
            return False

        # Case 1: >= 2 substantial separated uniform-color objects inside the coarse box
        c1_sz, c2_sz = self._top_two_cc_sizes(sub_fg)
        min_second = 10 if (sub_fg.shape[0] * sub_fg.shape[1] > 2400) else 25
        if c1_sz > 0 and c2_sz >= max(min_second, int(0.20 * c1_sz)):
            return True

        # Case 2: flush-touching uniform-color objects where geodesic merged a wide bimodal mass
        if int(np.sum(m_geo)) >= max(30, self._min_mask_pixels):
            g_pts = rgbd.points_world[m_geo]
            span_g = float(max(np.ptp(g_pts[:, 0]), np.ptp(g_pts[:, 1])))
            if span_g > 0.095:
                xy = g_pts[:, :2] - g_pts[:, :2].mean(axis=0)
                _, _, vt = np.linalg.svd(xy, full_matrices=False)
                proj = xy @ vt[0]
                hist, _ = np.histogram(proj, bins=9)
                l_pk = int(hist[:4].max())
                r_pk = int(hist[5:].max())
                mid_min = int(hist[2:7].min())
                if min(l_pk, r_pk) > 0 and (float(mid_min) / float(min(l_pk, r_pk))) < 0.12:
                    return True
        return False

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

        if self._segment_fn is not None:
            raw_mask = np.asarray(self._segment_fn(rgbd.rgb, (ymin, xmin, ymax, xmax)), dtype=bool)
            if raw_mask.shape != rgbd.rgb.shape[:2]:
                raise ValueError(
                    f"External segmenter returned mask shape {raw_mask.shape}, expected {rgbd.rgb.shape[:2]}"
                )
            self.last_backend_used = "external_fn"
            out = (raw_mask & fg_mask_full) if self._intersect_fg else raw_mask
            if int(np.sum(out)) >= self._min_mask_pixels:
                return out

        # Fast path (~3 ms): run RGB-D geodesic segmentation first and only invoke heavy MobileSAM
        # ONNX ViT encoder when the crop actually shows uniform-color merged-clutter ambiguity.
        m_geo = self._fallback.segment(rgbd, box_yxyx, fg_mask_full, coord_scale=coord_scale)
        n_geo = int(np.sum(m_geo))
        needs_sam = (
            self._mobilesam is not None
            and (
                self._always_run_sam
                or n_geo < self._min_mask_pixels
                or self._box_has_uniform_clutter_ambiguity(rgbd, (ymin, xmin, ymax, xmax), fg_mask_full, m_geo)
            )
        )

        if needs_sam and self._mobilesam is not None:
            sam_mask = self._mobilesam.segment(
                rgbd.rgb,
                (ymin, xmin, ymax, xmax),
                fg_mask_full=fg_mask_full,
                coord_scale=1000.0,
            )
            if sam_mask is not None:
                out = (sam_mask & fg_mask_full) if self._intersect_fg else sam_mask
                if int(np.sum(out)) >= self._min_mask_pixels:
                    # Cross-check against RGB-D geodesic core so RGB-only SAM never jumps onto
                    # a peripheral neighbor or bleeds across distinct-color / height boundaries.
                    overlap = int(np.sum(out & m_geo))
                    bleed_rejected = False
                    if n_geo >= 16 and overlap < 0.25 * n_geo:
                        bleed_rejected = True
                    elif n_geo >= 24 and overlap >= 0.65 * n_geo:
                        extra = out & (~m_geo)
                        if int(np.sum(extra)) >= max(45, int(0.35 * n_geo)):
                            delta_rgb = float(
                                np.linalg.norm(
                                    rgbd.rgb[extra].astype(np.float64).mean(axis=0)
                                    - rgbd.rgb[m_geo].astype(np.float64).mean(axis=0)
                                )
                            )
                            z_geo_p92 = float(np.percentile(rgbd.points_world[m_geo, 2], 92))
                            z_ext_p92 = float(np.percentile(rgbd.points_world[extra, 2], 92))
                            if delta_rgb > 62.0 or abs(z_ext_p92 - z_geo_p92) > 0.040:
                                bleed_rejected = True
                    if not bleed_rejected:
                        self.last_backend_used = "mobilesam_onnx"
                        return out
                    self.last_backend_used = "rgbd_geodesic_fallback"
                    return m_geo
            self.last_backend_used = "rgbd_geodesic_fallback"
            return m_geo

        self.last_backend_used = "rgbd_geodesic_fallback"
        return m_geo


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
