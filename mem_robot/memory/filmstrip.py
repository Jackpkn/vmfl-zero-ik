"""Contact-sheet filmstrip compositor with high-contrast temporal and zone headers."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from mem_robot.memory.frame_buffer import MemoryFrame, uniform_sample_indices


@dataclass(frozen=True)
class FilmstripBatch:
    """Rendered filmstrip PNG sheets paired with structured metadata per tile."""

    images_png: list[bytes]
    frame_refs: list[dict[str, Any]]


def _load_banner_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load crisp Pillow bitmap/TrueType font cross-platform."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _format_tile_label(frame: MemoryFrame, tile_idx: int, tag_prefix: str) -> str:
    """Format compact high-contrast header label for one filmstrip tile."""
    clean_prefix = tag_prefix.strip()
    if clean_prefix:
        prefix = f"{clean_prefix} "
    elif frame.source == "video_prompt":
        prefix = "DEMO "
    else:
        prefix = ""

    idx_str = f"#{tile_idx + 1:02d}"
    time_str = f"t={frame.timestamp_s:04.1f}s"
    if frame.source == "video_prompt" and frame.zone_id == "demo" and clean_prefix in ("", "DEMO"):
        return f"[{prefix}{idx_str} {time_str}]"
    return f"[{prefix}{idx_str} {time_str} | {frame.zone_id}]"


def _subsample_frames(frames: Sequence[MemoryFrame], capacity: int) -> list[MemoryFrame]:
    """Uniformly downsample frames to fit within sheet capacity while preserving ends."""
    return [frames[idx] for idx in uniform_sample_indices(len(frames), capacity)]


def compose_filmstrips(
    frames: Sequence[MemoryFrame],
    *,
    cols: int = 4,
    rows: int = 3,
    tile_size: tuple[int, int] = (256, 192),
    max_sheets: int = 2,
    tag_prefix: str = "",
) -> FilmstripBatch:
    """Render timestamped keyframes into labeled grid contact-sheet PNG images."""
    if not frames or cols <= 0 or rows <= 0 or max_sheets <= 0:
        return FilmstripBatch(images_png=[], frame_refs=[])

    tile_w, tile_h = int(tile_size[0]), int(tile_size[1])
    if tile_w <= 16 or tile_h <= 32:
        raise ValueError(f"tile_size too small for banner + image: {tile_size}")

    per_sheet = cols * rows
    selected = _subsample_frames(frames, per_sheet * max_sheets)
    banner_h = max(20, min(30, tile_h // 7))
    font = _load_banner_font(max(11, banner_h - 9))

    images_png: list[bytes] = []
    frame_refs: list[dict[str, Any]] = []
    sheet_w = cols * tile_w
    sheet_h = rows * tile_h

    n_sheets = math.ceil(len(selected) / per_sheet)
    for sheet_idx in range(n_sheets):
        sheet = Image.new("RGB", (sheet_w, sheet_h), color=(14, 17, 23))
        draw = ImageDraw.Draw(sheet)
        chunk = selected[sheet_idx * per_sheet : (sheet_idx + 1) * per_sheet]

        for local_idx, frame in enumerate(chunk):
            global_idx = sheet_idx * per_sheet + local_idx
            row_idx = local_idx // cols
            col_idx = local_idx % cols
            x0 = col_idx * tile_w
            y0 = row_idx * tile_h

            # Reserve top banner inside the cell so scene tops are never occluded.
            content_w = tile_w - 2
            content_h = tile_h - banner_h - 2
            tile_img = Image.fromarray(frame.rgb).resize(
                (content_w, content_h),
                Image.Resampling.BILINEAR,
            )
            sheet.paste(tile_img, (x0 + 1, y0 + banner_h + 1))

            # Crisp dark border + opaque dark banner header.
            draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(52, 60, 76), width=1)
            banner_bg = (28, 36, 54) if frame.source == "video_prompt" else (18, 22, 30)
            draw.rectangle([x0 + 1, y0 + 1, x0 + tile_w - 2, y0 + banner_h], fill=banner_bg)

            label = _format_tile_label(frame, global_idx, tag_prefix)
            text_color = (255, 226, 138) if frame.source == "video_prompt" else (248, 250, 252)
            draw.text((x0 + 6, y0 + 4), label, fill=text_color, font=font)

            frame_refs.append(
                {
                    "tile_index": global_idx,
                    "sheet_index": sheet_idx,
                    "grid_pos": (row_idx, col_idx),
                    "frame_id": int(frame.frame_id),
                    "timestamp_s": round(float(frame.timestamp_s), 3),
                    "camera_name": frame.camera_name,
                    "zone_id": frame.zone_id,
                    "source": frame.source,
                    "change_score": round(float(frame.change_score), 4),
                    "label": label,
                }
            )

        buf = BytesIO()
        sheet.save(buf, format="PNG")
        images_png.append(buf.getvalue())

    return FilmstripBatch(images_png=images_png, frame_refs=frame_refs)
