"""Zero-Dependency Dual-View H.264 MP4 Video Recorder for vmfl_v2 Rollouts.

External observer recorder (strictly outside ``RealRobotSensorBoundary`` — never feeds
state back into perception or control!). Captures synchronized side-by-side
``overhead_cam`` + ``front_cam`` (3/4 perspective) frames with a clean HUD banner and
streams raw RGB24 frames directly into ``ffmpeg`` to produce a native H.264 MP4.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any

import mujoco
import numpy as np

from vmfl_v2.kitchen_env import SE3KitchenEnv
from vmfl_v2.motion_viz import MotionVizState, render_motion_viz_into_scene

# Crisp 5x7 uppercase ASCII bitmap font (stdlib-only, zero PIL/OpenCV required)
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _draw_text_5x7(
    img: np.ndarray,
    text: str,
    y0: int,
    x0: int,
    color: tuple[int, int, int],
    scale: int = 1,
) -> None:
    h, w, _ = img.shape
    s = max(1, int(scale))
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        if cx + 5 * s > w:
            break
        for r, row_bits in enumerate(glyph):
            for c, bit in enumerate(row_bits):
                if bit == "1":
                    rr0, rr1 = max(0, y0 + r * s), min(h, y0 + (r + 1) * s)
                    cc0, cc1 = max(0, cx + c * s), min(w, cx + (c + 1) * s)
                    if rr0 < rr1 and cc0 < cc1:
                        img[rr0:rr1, cc0:cc1] = color
        cx += 6 * s


class DualViewMP4Recorder:
    """Streams synchronized Overhead + 3/4 Perspective frames into an H.264 MP4 via ffmpeg."""

    def __init__(
        self,
        env: SE3KitchenEnv,
        output_path: str | Path,
        *,
        task_prompt: str,
        backend_name: str = "",
        panel_width: int = 384,
        panel_height: int = 288,
        hud_height: int = 48,
        step_stride: int = 80,
        fps: int = 20,
        viz: MotionVizState | None = None,
    ) -> None:
        self.env = env
        self.output_path = Path(output_path)
        self.task_prompt = str(task_prompt)
        self.backend_name = str(backend_name)
        self.panel_w = int(panel_width)
        self.panel_h = int(panel_height)
        self.hud_h = int(hud_height)
        self.frame_w = 2 * self.panel_w
        self.frame_h = self.hud_h + self.panel_h
        self.step_stride = max(1, int(step_stride))
        self.fps = max(1, int(fps))
        self.viz = viz

        self._renderer: mujoco.Renderer | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._orig_step: Any = None
        self._step_counter = 0
        self.frames_written = 0

        # Live HUD state updated by ClosedLoopPhysicalReasoner callback
        self.turn_index: int = 0
        self.primitive: str = "INIT"
        self.status: str = "STARTING"
        self.detail: str = ""

    def set_task_prompt(self, task_prompt: str, *, hold_frames: int = 16) -> None:
        """Update the top HUD task caption cleanly between prompts in a multi-turn video."""
        self.task_prompt = str(task_prompt)
        self.turn_index = 0
        self.primitive = "NEW_PROMPT"
        self.status = "PLANNING"
        self.detail = ""
        if self._proc is not None and hold_frames > 0:
            self._write_current_frame(repeat=int(hold_frames))

    def update_status(self, turn: int, primitive: str, status: str, detail: str = "") -> None:
        self.turn_index = int(turn)
        self.primitive = str(primitive)
        self.status = str(status)
        self.detail = str(detail)
        # Capture an instant keyframe on turn/event transitions so viewers see every state change
        if self._proc is not None:
            self._write_current_frame(repeat=6 if status in ("DONE", "FAIL") or status.startswith("EVENT_") else 2)

    def _render_panel(self, camera_name: str) -> np.ndarray:
        if self._renderer is not None:
            self._renderer.update_scene(self.env.data, camera=camera_name)
            if self.viz is not None and self.viz.enabled:
                render_motion_viz_into_scene(self._renderer.scene, self.viz, append=True)
            return self._renderer.render()
        # Headless fallback when OpenGL context is unavailable (e.g. sandboxed CI)
        u_crop = (0.20, 0.80) if camera_name == "overhead_cam" else (0.0, 1.0)
        v_crop = (0.18, 0.82) if camera_name == "overhead_cam" else (0.0, 1.0)
        raw = self.env.capture_rgbd(
            camera_name,
            width=self.panel_w // 2,
            height=self.panel_h // 2,
            u_crop=u_crop,
            v_crop=v_crop,
        ).rgb
        # Crisp 2x nearest upscale to exact panel dimensions
        return np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)

    def _compose_frame(self) -> np.ndarray:
        canvas = np.zeros((self.frame_h, self.frame_w, 3), dtype=np.uint8)
        canvas[: self.hud_h, :, :] = (18, 22, 30)  # sleek slate HUD header

        ov = self._render_panel("overhead_cam")
        fr = self._render_panel("front_cam")
        canvas[self.hud_h :, : self.panel_w] = ov
        canvas[self.hud_h :, self.panel_w :] = fr
        # Crisp 2 px center divider between views
        canvas[self.hud_h :, self.panel_w - 1 : self.panel_w + 1] = (45, 52, 66)

        # HUD Line 1: Task + Model (auto-fit width cleanly for 768..1280px frames)
        max_chars = max(56, (self.frame_w - 60) // 6)
        task_str = self.task_prompt if len(self.task_prompt) <= max_chars else (self.task_prompt[: max_chars - 3] + "...")
        _draw_text_5x7(canvas, f"TASK: {task_str}", 8, 12, (238, 242, 248), scale=1)

        # HUD Line 2: Turn | Primitive | Status | Jaw | Time
        jaw_mm = float(self.env.finger_width_m) * 1000.0
        sim_t = float(self.env.data.time)
        st_up = self.status.upper()
        if st_up in ("SUCCESS", "DONE"):
            st_col = (78, 224, 128)
        elif st_up.startswith("EVENT_") or st_up == "FAIL":
            st_col = (248, 98, 92)
        else:
            st_col = (250, 204, 72)

        left_meta = f"T{self.turn_index} | {self.primitive} | "
        _draw_text_5x7(canvas, left_meta, 27, 12, (176, 190, 210), scale=1)
        x_st = 12 + len(left_meta) * 6
        _draw_text_5x7(canvas, st_up, 27, x_st, st_col, scale=1)
        right_meta = f" | JAW {jaw_mm:4.1f}MM | TIME {sim_t:4.1f}S"
        _draw_text_5x7(canvas, right_meta, 27, x_st + len(st_up) * 6, (176, 190, 210), scale=1)

        # View tags in lower corners
        tag_y = self.frame_h - 15
        canvas[tag_y - 3 : self.frame_h - 3, 8:106] = (18, 22, 30)
        _draw_text_5x7(canvas, "OVERHEAD CAM", tag_y, 14, (220, 230, 242), scale=1)
        canvas[tag_y - 3 : self.frame_h - 3, self.panel_w + 8 : self.panel_w + 128] = (18, 22, 30)
        _draw_text_5x7(canvas, "3/4 PERSPECTIVE", tag_y, self.panel_w + 14, (220, 230, 242), scale=1)
        return canvas

    def _write_current_frame(self, repeat: int = 1) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        frame_bytes = np.ascontiguousarray(self._compose_frame(), dtype=np.uint8).tobytes()
        for _ in range(max(1, int(repeat))):
            self._proc.stdin.write(frame_bytes)
            self.frames_written += 1

    def start(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg binary not found on PATH; cannot record MP4 video.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._renderer = mujoco.Renderer(self.env.model, height=self.panel_h, width=self.panel_w)
        except Exception:
            self._renderer = None

        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.frame_w}x{self.frame_h}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._step_counter = 0
        self.frames_written = 0

        # Hook env.step strictly as a passive external camera observer
        self._orig_step = self.env.step

        def _wrapped_step(tau_arm: np.ndarray, gripper_half_target: float):
            out = self._orig_step(tau_arm, gripper_half_target)
            self._step_counter += 1
            if self._step_counter % self.step_stride == 0:
                self._write_current_frame(repeat=1)
            return out

        self.env.step = _wrapped_step  # type: ignore[method-assign]
        self._write_current_frame(repeat=8)  # 0.4 s clean opening shot

    def close(self) -> None:
        if self._orig_step is not None:
            self.env.step = self._orig_step  # type: ignore[method-assign]
            self._orig_step = None
        if self._proc is not None:
            try:
                self._write_current_frame(repeat=16)  # 0.8 s final hold shot
            except Exception:
                pass
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            self._proc.wait(timeout=30)
            self._proc = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def __enter__(self) -> DualViewMP4Recorder:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
