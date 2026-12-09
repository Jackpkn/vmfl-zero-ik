"""Timestamped visual history buffer with adaptive change-triggered keyframe compression."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
from PIL import Image

FrameSource = Literal["live", "video_prompt"]
_VALID_SOURCES: frozenset[str] = frozenset({"live", "video_prompt"})


@dataclass(frozen=True)
class MemoryFrame:
    """Single timestamped RGB observation stored in visual memory."""

    frame_id: int
    timestamp_s: float
    camera_name: str
    zone_id: str
    source: FrameSource
    rgb: np.ndarray
    change_score: float


def _normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """Validate and return an isolated uint8 (H, W, 3) RGB array."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image shape (H, W, 3), got {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 and float(np.max(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr.copy()


def _resize_thumb_int16(rgb: np.ndarray, thumb_size: tuple[int, int]) -> np.ndarray:
    """Resize RGB array cleanly via Pillow when dimensions differ."""
    img = Image.fromarray(rgb)
    resized = img.resize(thumb_size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.int16)


def uniform_sample_indices(total: int, count: int) -> list[int]:
    """Return ``count`` uniformly spaced distinct indices in ``[0, total - 1]``."""
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    raw = np.round(np.linspace(0, total - 1, num=count)).astype(int)
    return [int(idx) for idx in raw]


class KeyframeBuffer:
    """Compresses high-rate timestamped RGB streams into budgeted visual keyframes."""

    def __init__(
        self,
        change_threshold: float = 0.035,
        max_gap_s: float = 4.0,
        thumb_size: tuple[int, int] = (64, 48),
    ) -> None:
        if change_threshold < 0.0:
            raise ValueError(f"change_threshold must be >= 0, got {change_threshold}")
        if max_gap_s < 0.0:
            raise ValueError(f"max_gap_s must be >= 0, got {max_gap_s}")
        tw, th = int(thumb_size[0]), int(thumb_size[1])
        if tw <= 0 or th <= 0:
            raise ValueError(f"thumb_size dimensions must be > 0, got {thumb_size}")

        self.change_threshold = float(change_threshold)
        self.max_gap_s = float(max_gap_s)
        self.thumb_size = (tw, th)
        self._raw_frames: list[MemoryFrame] = []
        self._keyframes: list[MemoryFrame] = []
        self._last_kept: dict[tuple[str, str], tuple[float, np.ndarray, tuple[int, int]]] = {}
        self._next_frame_id = 0

    @property
    def raw_count(self) -> int:
        return len(self._raw_frames)

    @property
    def keyframe_count(self) -> int:
        return len(self._keyframes)

    def clear(self) -> None:
        """Reset all stored raw frames and keyframes."""
        self._raw_frames.clear()
        self._keyframes.clear()
        self._last_kept.clear()
        self._next_frame_id = 0

    def _fast_thumb(self, rgb: np.ndarray) -> np.ndarray:
        """Compute downsampled int16 thumbnail without PIL overhead for common sizes."""
        tw, th = self.thumb_size
        h, w = rgb.shape[:2]
        if h < th or w < tw:
            return _resize_thumb_int16(rgb, self.thumb_size)
        sh = max(1, math.ceil(h / th))
        sw = max(1, math.ceil(w / tw))
        return rgb[::sh, ::sw].astype(np.int16)

    def _compute_change_score(
        self,
        rgb: np.ndarray,
        thumb: np.ndarray,
        prev_thumb: np.ndarray,
        prev_src_shape: tuple[int, int],
    ) -> float:
        """Mean normalized L1 difference in [0.0, 1.0] against previous kept frame."""
        if thumb.shape == prev_thumb.shape and rgb.shape[:2] == prev_src_shape:
            diff = np.abs(thumb - prev_thumb)
        else:
            cur_exact = _resize_thumb_int16(rgb, self.thumb_size)
            if prev_thumb.shape[:2] != (self.thumb_size[1], self.thumb_size[0]):
                prev_img = Image.fromarray(np.clip(prev_thumb, 0, 255).astype(np.uint8))
                prev_exact = np.asarray(
                    prev_img.resize(self.thumb_size, Image.Resampling.BILINEAR),
                    dtype=np.int16,
                )
            else:
                prev_exact = prev_thumb
            diff = np.abs(cur_exact - prev_exact)
        return float(diff.mean()) / 255.0

    def ingest(
        self,
        timestamp_s: float,
        rgb: np.ndarray,
        *,
        camera_name: str = "overhead_cam",
        zone_id: str = "table",
        source: str = "live",
    ) -> MemoryFrame:
        """Ingest one timestamped frame and promote it to a keyframe when warranted."""
        if source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported frame source {source!r}; expected one of {sorted(_VALID_SOURCES)}")

        ts = float(timestamp_s)
        rgb_clean = _normalize_rgb(rgb)
        thumb = self._fast_thumb(rgb_clean)
        stream_key = (source, zone_id)
        prev = self._last_kept.get(stream_key)

        if prev is None:
            change_score = 1.0
            keep = True
        else:
            prev_t, prev_thumb, prev_shape = prev
            change_score = self._compute_change_score(rgb_clean, thumb, prev_thumb, prev_shape)
            elapsed = ts - prev_t
            keep = (
                change_score >= self.change_threshold
                or elapsed >= (self.max_gap_s - 1e-9)
                or ts < prev_t
            )

        frame = MemoryFrame(
            frame_id=self._next_frame_id,
            timestamp_s=ts,
            camera_name=camera_name,
            zone_id=zone_id,
            source=source,  # type: ignore[arg-type]
            rgb=rgb_clean,
            change_score=change_score,
        )
        self._next_frame_id += 1
        self._raw_frames.append(frame)

        if keep:
            self._keyframes.append(frame)
            self._last_kept[stream_key] = (ts, thumb, rgb_clean.shape[:2])

        return frame

    def select_keyframes(
        self,
        *,
        max_frames: int = 16,
        source: str | None = "live",
        query_zones: Sequence[str] | None = None,
        pinned_timestamps: Sequence[float] = (),
    ) -> list[MemoryFrame]:
        """Select a budgeted, chronologically ordered set of keyframes."""
        if max_frames <= 0:
            return []

        zone_set = set(query_zones) if query_zones else None
        candidates = [
            f
            for f in self._keyframes
            if (source is None or f.source == source)
            and (zone_set is None or f.zone_id in zone_set)
        ]
        candidates.sort(key=lambda f: (f.timestamp_s, f.frame_id))

        if len(candidates) <= max_frames:
            return candidates

        selected: set[int] = {0}
        if max_frames >= 2:
            selected.add(len(candidates) - 1)

        # Honor explicit pinned timestamps first by selecting the nearest chronological keyframe.
        for pin_t in pinned_timestamps:
            if len(selected) >= max_frames:
                break
            target = float(pin_t)
            best_idx = min(
                range(len(candidates)),
                key=lambda idx: (abs(candidates[idx].timestamp_s - target), idx),
            )
            selected.add(best_idx)

        # Ensure at least one representative anchor per visited zone when budget allows.
        seen_zones: set[str] = {candidates[i].zone_id for i in selected}
        for idx, frame in enumerate(candidates):
            if len(selected) >= max_frames:
                break
            if frame.zone_id not in seen_zones:
                selected.add(idx)
                seen_zones.add(frame.zone_id)

        # Allocate up to ~65% of remaining slots to motion/change peaks, keeping non-adjacent
        # peaks first so multiple distinct events are never crowded out by one wide spike.
        remaining = max_frames - len(selected)
        if remaining > 0:
            peak_budget = math.ceil(remaining * 0.65)
            peak_order = sorted(
                (idx for idx in range(len(candidates)) if idx not in selected and candidates[idx].change_score >= self.change_threshold),
                key=lambda idx: (-candidates[idx].change_score, candidates[idx].frame_id),
            )
            added_peaks = 0
            deferred_peaks: list[int] = []
            for idx in peak_order:
                if added_peaks >= peak_budget:
                    break
                if (idx - 1) in selected or (idx + 1) in selected:
                    deferred_peaks.append(idx)
                    continue
                selected.add(idx)
                added_peaks += 1
            for idx in deferred_peaks:
                if added_peaks >= peak_budget:
                    break
                if idx not in selected:
                    selected.add(idx)
                    added_peaks += 1

        # Fill remaining budget uniformly across the episode timeline.
        if len(selected) < max_frames:
            grid_count = min(len(candidates), max_frames)
            for grid_idx in uniform_sample_indices(len(candidates), grid_count):
                if len(selected) >= max_frames:
                    break
                if grid_idx not in selected:
                    selected.add(grid_idx)

        # Backfill sequentially if any grid slot collided with an anchor/peak.
        if len(selected) < max_frames:
            for idx in range(len(candidates)):
                if len(selected) >= max_frames:
                    break
                selected.add(idx)

        return [candidates[idx] for idx in sorted(selected)]

    def frames_in_window(
        self,
        t_start_s: float,
        t_end_s: float,
        *,
        max_frames: int = 16,
        source: str | None = "live",
    ) -> list[MemoryFrame]:
        """Return uniformly subsampled raw frames inside ``[t_start_s, t_end_s]``."""
        if max_frames <= 0:
            return []

        lo = min(float(t_start_s), float(t_end_s))
        hi = max(float(t_start_s), float(t_end_s))
        in_window = [
            f
            for f in self._raw_frames
            if (source is None or f.source == source)
            and (lo - 1e-9) <= f.timestamp_s <= (hi + 1e-9)
        ]
        in_window.sort(key=lambda f: (f.timestamp_s, f.frame_id))

        if len(in_window) <= max_frames:
            return in_window

        indices = uniform_sample_indices(len(in_window), max_frames)
        return [in_window[idx] for idx in indices]
