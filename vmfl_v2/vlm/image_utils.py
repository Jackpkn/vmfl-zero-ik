"""Pure-NumPy PNG encoder and 0..1000 coordinate ruler grid overlay."""

from __future__ import annotations

import struct
import zlib

import numpy as np

_DIGITS_3X5: dict[str, tuple[str, ...]] = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
}


def _draw_text_3x5(
    img: np.ndarray,
    text: str,
    r0: int,
    c0: int,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    h, w, _ = img.shape
    s = max(1, int(scale))
    text_w = len(text) * 4 * s
    text_h = 5 * s
    br0, br1 = max(0, r0 - 1), min(h, r0 + text_h + 1)
    bc0, bc1 = max(0, c0 - 1), min(w, c0 + text_w + 1)
    img[br0:br1, bc0:bc1] = (0.45 * img[br0:br1, bc0:bc1] + 0.55 * 255.0).astype(np.uint8)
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


def draw_coord_grid_overlay(rgb: np.ndarray, step: int = 100) -> np.ndarray:
    """Draw a crisp 0..1000 coordinate ruler grid (every 100 units) for accurate VLM 2D pointing."""
    out = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
    h, w, _ = out.shape
    scale = 2 if min(h, w) >= 220 else 1
    for val in range(step, 1000, step):
        r = int(round(val / 1000.0 * h))
        c = int(round(val / 1000.0 * w))
        if 0 <= r < h:
            out[r, :, :] = (0.72 * out[r, :, :] + 0.28 * np.array([255, 255, 255])).astype(np.uint8)
            _draw_text_3x5(out, str(val), max(1, min(h - 6 * scale, r - 3 * scale)), 3, (15, 15, 15), scale=scale)
        if 0 <= c < w:
            out[:, c, :] = (0.72 * out[:, c, :] + 0.28 * np.array([255, 255, 255])).astype(np.uint8)
            _draw_text_3x5(out, str(val), 3, max(1, min(w - 13 * scale, c - 5 * scale)), (15, 15, 15), scale=scale)
    return out


def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 NumPy RGB array to valid PNG bytes using stdlib ``zlib``."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    if ch != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
