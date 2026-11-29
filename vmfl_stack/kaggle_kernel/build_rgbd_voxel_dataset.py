"""Generate Real Single-View MuJoCo RGB-D 3D Voxel Dataset + Eval Frames for Kaggle GPU.

Runs locally (where MuJoCo 3.17 is installed) to render:
  1. ``rgbd_voxel_dataset.npz``: 360 randomized cluttered tabletop scenes captured
     through MuJoCo's native C ``mj_multiRay`` RGB-D camera, splatted with noisy
     VLM-like 2D boxes into 6-channel 3D voxel tensors ``(6, 13, 15, 8)`` paired
     with exact physical teacher 3D harmonic fields & SPD stiffness tensors.
  2. ``eval_scenes_rgbd.npz`` + PNG images: the 4 canonical 7-DoF Franka Panda
     evaluation camera frames (256x192) for offline ``Qwen2.5-VL-3B-Instruct``
     vision-language grounding on Kaggle T4 GPU (zero internet required!).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_stack.vmfl_3d_field_net import (
    DifferentiableHarmonicPDE3D,
    ObstacleBox3D,
    build_teacher_3d_fields,
)
from vmfl_stack.voxel_vmfl_bridge import VLMBoxDetections2D, rgbd_and_vlm_to_voxel_tensor
from vmfl_stack.workcell_env import (
    BlockSpec,
    ObstacleSpec3D,
    PandaWorkcellEnv,
    WorkcellConfig,
    ZoneSpec,
    encode_rgb_png,
)


def _box_from_world_aabb(
    rgbd,
    center: tuple[float, float, float],
    half_ext: tuple[float, float, float],
    rng: np.random.Generator,
    jitter_px: float = 16.0,
) -> tuple[float, float, float, float]:
    pts = rgbd.points_world
    valid = rgbd.valid_mask
    in_box = (
        valid
        & (np.abs(pts[:, :, 0] - center[0]) <= half_ext[0] + 0.015)
        & (np.abs(pts[:, :, 1] - center[1]) <= half_ext[1] + 0.015)
        & (np.abs(pts[:, :, 2] - center[2]) <= half_ext[2] + 0.025)
    )
    ys, xs = np.where(in_box)
    h, w, _ = rgbd.rgb.shape
    if ys.size < 2:
        return (400.0, 400.0, 500.0, 500.0)
    y0 = float(ys.min()) * 1000.0 / h + float(rng.normal(0.0, jitter_px))
    x0 = float(xs.min()) * 1000.0 / w + float(rng.normal(0.0, jitter_px))
    y1 = float(ys.max() + 1) * 1000.0 / h + float(rng.normal(0.0, jitter_px))
    x1 = float(xs.max() + 1) * 1000.0 / w + float(rng.normal(0.0, jitter_px))
    y0, y1 = float(np.clip(y0, 0, 990)), float(np.clip(max(y1, y0 + 15), 10, 1000))
    x0, x1 = float(np.clip(x0, 0, 990)), float(np.clip(max(x1, x0 + 15), 10, 1000))
    return (y0, x0, y1, x1)


def generate_kaggle_dataset(out_dir: Path, num_scenes: int = 320, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pde = DifferentiableHarmonicPDE3D()
    nx, ny, nz = pde.shape
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    X_vox = np.zeros((num_scenes, 6, nx, ny, nz), dtype=np.float32)
    Y_u = np.zeros((num_scenes, nx, ny, nz), dtype=np.float32)
    Y_ro = np.zeros((num_scenes, nx, ny, nz), dtype=np.float32)
    Y_rg = np.zeros((num_scenes, nx, ny, nz), dtype=np.float32)
    Y_k = np.zeros((num_scenes, nx, ny, nz, 3, 3), dtype=np.float32)

    for s_idx in range(num_scenes):
        blk_x = float(rng.uniform(0.42, 0.64))
        blk_y = float(rng.uniform(-0.06, 0.04))
        goal_y = float(rng.uniform(0.14, 0.25))
        is_heavy = bool(rng.random() < 0.5)
        has_obs = bool(rng.random() < 0.72)

        obs_specs: list[ObstacleSpec3D] = []
        obs_infl: list[ObstacleBox3D] = []
        if has_obs:
            ox = float(np.clip(blk_x + rng.uniform(-0.05, 0.05), 0.36, 0.64))
            oy = float(rng.uniform(-0.21, -0.14))
            ohx = float(rng.uniform(0.045, 0.072))
            ohy = float(rng.uniform(0.012, 0.018))
            ohz = float(rng.uniform(0.045, 0.070))
            mat_tag = "fragile" if rng.random() < 0.65 else "rigid"
            obs_specs.append(
                ObstacleSpec3D(
                    name="obs_0",
                    center=(ox, oy, ohz),
                    half_extents=(ohx, ohy, ohz),
                    rgba=(0.08, 0.82, 0.88, 1.0),
                    material_tag=mat_tag,
                )
            )
            obs_infl.append((ox, oy, ohz, ohx + 0.044, ohy + 0.020, ohz + 0.024, mat_tag))

        mode = s_idx % 3
        if mode == 0:
            active_goal = np.array([blk_x, blk_y - 0.085, 0.045], dtype=np.float64)
        elif mode == 1:
            active_goal = np.array([blk_x, goal_y, 0.045], dtype=np.float64)
        else:
            active_goal = np.array([0.483, -0.264, 0.080], dtype=np.float64)

        cfg = WorkcellConfig(
            blocks=(BlockSpec("red_block", "red", (blk_x, blk_y, 0.035), mass=1.0, friction=0.25),),
            zones=(ZoneSpec("green_zone", "green", (blk_x, goal_y)),),
            obstacles=tuple(obs_specs),
        )
        env = PandaWorkcellEnv(cfg)
        rgbd = env.capture_rgbd("overhead_cam", width=96, height=72)

        t_box = _box_from_world_aabb(rgbd, (blk_x, blk_y, 0.035), (0.035, 0.035, 0.035), rng)
        g_box = _box_from_world_aabb(rgbd, (blk_x, goal_y, 0.002), (0.065, 0.065, 0.01), rng)
        o_boxes = tuple(
            (*_box_from_world_aabb(rgbd, ob.center, ob.half_extents, rng), ob.material_tag)
            for ob in obs_specs
        )
        dets = VLMBoxDetections2D(
            target_box=t_box,
            goal_box=g_box,
            obstacle_boxes=o_boxes,
            target_material=("heavy" if is_heavy else "standard"),
        )
        X_vox[s_idx] = rgbd_and_vlm_to_voxel_tensor(rgbd, dets, pde, active_goal_xyz=active_goal)
        ro_t, rg_t, u_t, k_t = build_teacher_3d_fields(pde, active_goal, obs_infl, is_target_heavy=is_heavy)
        Y_u[s_idx] = u_t
        Y_ro[s_idx] = ro_t
        Y_rg[s_idx] = rg_t
        Y_k[s_idx] = k_t.reshape(nx, ny, nz, 3, 3)

    ds_path = out_dir / "rgbd_voxel_dataset.npz"
    np.savez_compressed(
        ds_path,
        X_vox=X_vox,
        Y_u=Y_u,
        Y_ro=Y_ro,
        Y_rg=Y_rg,
        Y_k=Y_k,
        shape=np.array(pde.shape, dtype=np.int32),
        bounds=np.array(pde.bounds, dtype=np.float64),
    )
    mb = ds_path.stat().st_size / (1024 * 1024)
    print(f"Saved {num_scenes} real MuJoCo RGB-D 3D voxel scenes to {ds_path.name} ({mb:.2f} MB) in {time.perf_counter()-t0:.1f}s")

    # Also render the 4 canonical 256x192 MuJoCo eval camera frames for offline Qwen2.5-VL on Kaggle GPU
    eval_cfgs = [
        (
            "1_nominal",
            WorkcellConfig(),
            "Push the red block to the green zone",
            "red_block",
            (0.48, 0.22),
        ),
        (
            "2_heavy_5x",
            WorkcellConfig(),
            "Push the heavy red block to the green zone",
            "red_block",
            (0.48, 0.22),
        ),
        (
            "3_fragile_barrier",
            WorkcellConfig(
                obstacles=(
                    ObstacleSpec3D("glass_barrier", (0.48, -0.175, 0.055), (0.058, 0.013, 0.055), material_tag="fragile"),
                )
            ),
            "Push the heavy red block to the green zone while avoiding the fragile glass barrier",
            "red_block",
            (0.48, 0.22),
        ),
        (
            "4_lang_switch_blue",
            WorkcellConfig(),
            "Push the blue block to the yellow zone",
            "blue_block",
            (0.61, 0.22),
        ),
    ]
    eval_meta = []
    for key, cfg, instr, blk_name, gz in eval_cfgs:
        env = PandaWorkcellEnv(cfg)
        rgbd = env.capture_rgbd("overhead_cam", width=256, height=192)
        png_name = f"eval_{key}.png"
        (out_dir / png_name).write_bytes(encode_rgb_png(rgbd.rgb))
        eval_meta.append(
            {
                "key": key,
                "png": png_name,
                "width": 256,
                "height": 192,
                "instruction": instr,
                "true_block_xy": [float(env.block_pos(blk_name)[0]), float(env.block_pos(blk_name)[1])],
                "true_goal_xy": [float(gz[0]), float(gz[1])],
            }
        )
    (out_dir / "eval_scenes_meta.json").write_text(json.dumps(eval_meta, indent=2), encoding="utf-8")
    print(f"Saved {len(eval_meta)} 256x192 MuJoCo eval camera PNGs for offline Qwen2.5-VL GPU grounding.")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "staged_data"
    generate_kaggle_dataset(out, num_scenes=320, seed=42)
