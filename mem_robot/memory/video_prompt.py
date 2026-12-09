"""Real video (.mp4/.mov/.webm), image folder, and in-memory sequence ingestion."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from mem_robot.memory.frame_buffer import KeyframeBuffer, MemoryFrame, uniform_sample_indices

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def _find_ffmpeg() -> str:
    """Locate the ``ffmpeg`` CLI binary on PATH or standard Homebrew location."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    homebrew_bin = Path("/opt/homebrew/bin/ffmpeg")
    if homebrew_bin.is_file():
        return str(homebrew_bin)
    raise FileNotFoundError("ffmpeg executable not found on PATH or /opt/homebrew/bin/ffmpeg")


def _read_rgb_image(path: Path) -> np.ndarray:
    """Read an image file safely into an RGB uint8 NumPy array."""
    try:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Unreadable image frame {path}: {exc}") from exc


def load_frames_into_buffer(
    frames: Sequence[tuple[float, np.ndarray]],
    buffer: KeyframeBuffer,
    *,
    zone_id: str = "demo",
) -> list[MemoryFrame]:
    """Ingest a sequence of ``(timestamp_s, rgb)`` pairs tagged as ``video_prompt``."""
    loaded: list[MemoryFrame] = []
    for timestamp_s, rgb in frames:
        mem_frame = buffer.ingest(
            timestamp_s=float(timestamp_s),
            rgb=rgb,
            camera_name="video_prompt",
            zone_id=zone_id,
            source="video_prompt",
        )
        loaded.append(mem_frame)
    return loaded


def _load_image_folder_frames(
    folder: Path,
    *,
    fps: float,
    max_frames: int,
) -> list[tuple[float, np.ndarray]]:
    image_paths = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )
    if not image_paths:
        raise ValueError(f"Image directory contains no readable frames: {folder}")

    chosen = uniform_sample_indices(len(image_paths), max_frames)
    return [(idx / fps, _read_rgb_image(image_paths[idx])) for idx in chosen]


def _load_video_file_frames(
    video_path: Path,
    *,
    fps: float,
    max_frames: int,
) -> list[tuple[float, np.ndarray]]:
    if video_path.stat().st_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {video_path}")

    ffmpeg_bin = _find_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="mem_robot_vp_") as tmp:
        tmp_dir = Path(tmp)
        pattern = str(tmp_dir / "frame_%05d.png")
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps}",
            pattern,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Timed out decoding video {video_path}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise ValueError(f"ffmpeg failed decoding {video_path}: {err or 'unknown error'}")

        extracted = sorted(tmp_dir.glob("frame_*.png"))
        if not extracted:
            raise ValueError(f"Video produced 0 decodable frames: {video_path}")

        chosen = uniform_sample_indices(len(extracted), max_frames)
        return [(idx / fps, _read_rgb_image(extracted[idx])) for idx in chosen]


def load_video_prompt_into_buffer(
    path: str | Path,
    buffer: KeyframeBuffer,
    *,
    fps: float = 1.5,
    max_frames: int = 48,
    zone_id: str = "demo",
) -> list[MemoryFrame]:
    """Decode a real video (.mp4/.mov/.webm) or image folder into ``buffer``."""
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if max_frames <= 0:
        raise ValueError(f"max_frames must be > 0, got {max_frames}")

    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Video prompt path does not exist: {src_path}")

    if src_path.is_dir():
        frame_pairs = _load_image_folder_frames(src_path, fps=fps, max_frames=max_frames)
    else:
        frame_pairs = _load_video_file_frames(src_path, fps=fps, max_frames=max_frames)

    return load_frames_into_buffer(frame_pairs, buffer, zone_id=zone_id)
