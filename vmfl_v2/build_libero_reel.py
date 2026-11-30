"""Assemble the 30s HD Official LIBERO (agentview + wrist) 6-Proof Highlight Reel + 3x2 Summary Wall.

Uses Pillow for crisp vector-font title banners (no ffmpeg drawtext/freetype dependency)
and ffmpeg libx264 (yuv420p +faststart) for social-ready HD MP4 output.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
VID_DIR = REPO_ROOT / "vmfl_v2" / "videos"
OUT_MP4 = VID_DIR / "libero_6proof_showcase_reel.mp4"

CLIPS: list[tuple[str, str, str, str]] = [
    (
        "libero_01_spatial_bowl_on_plate.mp4",
        "1/6  OFFICIAL LIBERO-SPATIAL  |  Wide-Rim Bowl Grasp -> Plate",
        "ZERO LIBERO DEMOS  |  3 Turns  |  0 Interrupts  |  check_success = PASS",
        "#16A34A",
    ),
    (
        "libero_03_goal_cream_cheese_in_bowl.mp4",
        "2/6  OFFICIAL LIBERO-GOAL  |  Thin 19mm Object (42.1mm Pinch) -> Bowl",
        "ZERO LIBERO DEMOS  |  3 Turns  |  0 Interrupts  |  check_success = PASS",
        "#16A34A",
    ),
    (
        "libero_case4_bowl_on_cabinet.mp4",
        "3/6  OFFICIAL LIBERO-GOAL  |  3D Harmonic PDE Elevation -> Top of Cabinet",
        "ZERO LIBERO DEMOS  |  3 Turns  |  0 Interrupts  |  check_success = PASS",
        "#16A34A",
    ),
    (
        "libero_case6_cream_cheese_R1_CamBump.mp4",
        "4/6  LIBERO-PhysOOD R1_CamBump  |  -15 deg Yaw / +5 deg Pitch / +7.1 cm Knock",
        "CALIBRATED MOUNT  |  3 Turns  |  0 Interrupts  |  check_success = PASS",
        "#2563EB",
    ),
    (
        "libero_case3_open_middle_drawer.mp4",
        "5/6  OFFICIAL LIBERO-GOAL  |  Frontal Articulated Cabinet Drawer Pull",
        "14.5 / 15.0 cm Pull @ 6.1 N Peak MIHC  |  0 Interrupts  (Top Drawer Boxed)",
        "#D97706",
    ),
    (
        "libero_05_goal_bowl_on_plate.mp4",
        "6/6  OFFICIAL LIBERO-GOAL  |  Zero-Shot Cross-Task Bowl -> Plate",
        "ZERO LIBERO DEMOS  |  3 Turns  |  0 Interrupts  |  check_success = PASS",
        "#16A34A",
    ),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_banner(path: Path, width: int, height: int, title: str, subtitle: str, badge_hex: str) -> None:
    img = Image.new("RGB", (width, height), color=(15, 20, 28))
    draw = ImageDraw.Draw(img)
    # Left accent bar
    r = int(badge_hex[1:3], 16)
    g = int(badge_hex[3:5], 16)
    b = int(badge_hex[5:7], 16)
    draw.rectangle([0, 0, 10, height], fill=(r, g, b))
    draw.line([0, height - 2, width, height - 2], fill=(45, 55, 72), width=2)

    f_title = _load_font(22)
    f_sub = _load_font(15)
    draw.text((24, 9), title, font=f_title, fill=(244, 247, 252))
    draw.text((24, 38), subtitle, font=f_sub, fill=(148, 210, 189))
    img.save(path)


def _probe_duration(mp4: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp4),
        ],
        text=True,
    ).strip()
    return float(out)


def main() -> int:
    w_out, h_banner, h_vid = 1280, 64, 576
    h_total = h_banner + h_vid  # 640 (clean 1280x640 HD!)
    target_clip_s = 4.5
    wall_s = 5.0

    for fname, _, _, _ in CLIPS:
        p = VID_DIR / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing clip: {p}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        seg_paths: list[Path] = []

        # 1. Render each of the 6 full-res sequential chapters with its crisp PIL banner
        for idx, (fname, title, subtitle, color_hex) in enumerate(CLIPS):
            src = VID_DIR / fname
            dur = _probe_duration(src)
            # Speed up smoothly so entire episode + 0.6s hold on final frame fits in target_clip_s
            active_s = target_clip_s - 0.6
            pts_factor = min(1.0, active_s / max(dur, 0.5))
            banner_png = tmp / f"banner_{idx}.png"
            _make_banner(banner_png, w_out, h_banner, title, subtitle, color_hex)

            seg_mp4 = tmp / f"seg_{idx}.mp4"
            fc = (
                f"[1:v]setpts={pts_factor:.5f}*PTS,"
                f"scale={w_out}:{h_vid}:force_original_aspect_ratio=decrease,"
                f"pad={w_out}:{h_vid}:(ow-iw)/2:(oh-ih)/2:color=#0F141C,"
                f"tpad=stop_mode=clone:stop_duration=2.0[vid];"
                f"[0:v][vid]vstack=inputs=2[out]"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    str(banner_png),
                    "-i",
                    str(src),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[out]",
                    "-t",
                    f"{target_clip_s:.2f}",
                    "-r",
                    "24",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "19",
                    str(seg_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            seg_paths.append(seg_mp4)
            print(f"[REEL] Rendered chapter {idx+1}/6 ({fname}, raw={dur:.1f}s -> {target_clip_s:.1f}s)", flush=True)

        # 2. Render 5.0s 3x2 Summary Wall showing all 6 Official LIBERO clips simultaneously
        wall_banner = tmp / "banner_wall.png"
        _make_banner(
            wall_banner,
            w_out,
            h_banner,
            "ZERO-TRAINING ROBOTICS  |  6 OFFICIAL MUJOCO LIBERO PROOFS (AGENTVIEW + WRIST)",
            "VLM Planner + Metric RGB-D PCA + 3D Harmonic PDE + 500Hz Sensorless MIHC  |  0 LIBERO Demos  |  0 Ground Truth",
            "#16A34A",
        )
        tile_w, tile_h = 426, 288  # 3 * 426 = 1278 -> pad 2 px to 1280; 2 * 288 = 576
        cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(wall_banner)]
        f_parts: list[str] = []
        for idx, (fname, _, _, _) in enumerate(CLIPS):
            src = VID_DIR / fname
            dur = _probe_duration(src)
            pts_factor = min(1.0, (wall_s - 0.6) / max(dur, 0.5))
            cmd.extend(["-i", str(src)])
            in_i = idx + 1
            f_parts.append(
                f"[{in_i}:v]setpts={pts_factor:.5f}*PTS,"
                f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
                f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=#0F141C,"
                f"tpad=stop_mode=clone:stop_duration=3.0[t{idx}]"
            )
        f_parts.append("[t0][t1][t2]hstack=inputs=3[row0]")
        f_parts.append("[t3][t4][t5]hstack=inputs=3[row1]")
        f_parts.append(f"[row0][row1]vstack=inputs=2,pad={w_out}:{h_vid}:(ow-iw)/2:0:color=#0F141C[grid]")
        f_parts.append("[0:v][grid]vstack=inputs=2[out]")

        wall_mp4 = tmp / "wall_3x2.mp4"
        cmd.extend(
            [
                "-filter_complex",
                ";".join(f_parts),
                "-map",
                "[out]",
                "-t",
                f"{wall_s:.2f}",
                "-r",
                "24",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "19",
                str(wall_mp4),
            ]
        )
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seg_paths.append(wall_mp4)
        print(f"[REEL] Rendered 3x2 summary wall ({wall_s:.1f}s)", flush=True)

        # 3. Concatenate all 7 segments cleanly into final social-ready HD MP4
        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_paths) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "19",
                "-movflags",
                "+faststart",
                str(OUT_MP4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    final_dur = _probe_duration(OUT_MP4)
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"[REEL] SUCCESS -> {OUT_MP4} ({w_out}x{h_total}, {final_dur:.1f}s, {size_mb:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
