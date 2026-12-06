"""RealSense D435i Sensor Noise, Specular Dropouts, and Extrinsic Calibration Drift."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import mujoco
import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Realistic RGB-D camera degradation profile for Sim-to-Real stress testing."""

    depth_sigma_m: float = 0.0
    depth_z2_coeff: float = 0.0
    random_dropout_prob: float = 0.0
    specular_dropout_prob: float = 0.0
    edge_flyer_prob: float = 0.0
    rgb_noise_std: float = 0.0
    extrinsic_yaw_deg: float = 0.0
    extrinsic_pitch_deg: float = 0.0
    extrinsic_xyz_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stale_calibration: bool = False
    target_camera_name: str = "overhead_cam"


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _axis_angle_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    half = 0.5 * float(angle_rad)
    return np.array([math.cos(half), *(a * math.sin(half))], dtype=np.float64)


def apply_extrinsic_drift(model: mujoco.MjModel, cfg: SensorNoiseConfig) -> dict[str, object]:
    """Mutate the simulator camera mount pose on ``model`` to reflect physical mount drift."""
    has_rot = abs(cfg.extrinsic_yaw_deg) > 1e-6 or abs(cfg.extrinsic_pitch_deg) > 1e-6
    off = np.asarray(cfg.extrinsic_xyz_offset_m, dtype=np.float64)
    has_trans = float(np.linalg.norm(off)) > 1e-7
    if not has_rot and not has_trans:
        return {"applied": False}

    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cfg.target_camera_name)
    if cid < 0:
        return {"applied": False}

    if has_trans:
        model.cam_pos[cid] = model.cam_pos[cid] + off
    if has_rot:
        q_cur = model.cam_quat[cid].copy()
        q_yaw = _axis_angle_wxyz(np.array([0.0, 0.0, 1.0]), math.radians(cfg.extrinsic_yaw_deg))
        q_pitch = _axis_angle_wxyz(np.array([1.0, 0.0, 0.0]), math.radians(cfg.extrinsic_pitch_deg))
        q_new = _quat_mul_wxyz(q_yaw, _quat_mul_wxyz(q_cur, q_pitch))
        q_new /= max(float(np.linalg.norm(q_new)), 1e-9)
        model.cam_quat[cid] = q_new

    return {
        "applied": True,
        "camera_name": cfg.target_camera_name,
        "yaw_deg": float(cfg.extrinsic_yaw_deg),
        "pitch_deg": float(cfg.extrinsic_pitch_deg),
        "xyz_offset_m": off.tolist(),
        "stale_calibration": bool(cfg.stale_calibration),
    }


def apply_rgbd_sensor_noise(
    frame: RGBDFrameV2,
    cfg: SensorNoiseConfig,
    *,
    rng: np.random.Generator,
    specular_geom_ids: Iterable[int] = (),
) -> RGBDFrameV2:
    """Inject depth holes, specular glass dropouts, flying edge pixels, and Gaussian range noise."""
    spec_set = {int(g) for g in specular_geom_ids}
    if (
        cfg.depth_sigma_m <= 0.0
        and cfg.depth_z2_coeff <= 0.0
        and cfg.random_dropout_prob <= 0.0
        and (cfg.specular_dropout_prob <= 0.0 or not spec_set)
        and cfg.edge_flyer_prob <= 0.0
        and cfg.rgb_noise_std <= 0.0
    ):
        return frame

    rgb = frame.rgb.copy()
    dep = frame.depth.copy()
    pts = frame.points_world.copy()
    val = frame.valid_mask.copy()
    gids = frame.geom_ids

    if cfg.rgb_noise_std > 0.0:
        grain = rng.normal(0.0, float(cfg.rgb_noise_std), size=rgb.shape)
        rgb = np.clip(rgb.astype(np.float64) + grain, 0.0, 255.0).astype(np.uint8)

    # 1. Specular/thin-wall dropouts strictly on translucent glass geoms (real optical effect)
    drop_mask = np.zeros_like(val, dtype=bool)
    if cfg.specular_dropout_prob > 0.0 and spec_set:
        is_spec = np.isin(gids, np.fromiter(spec_set, dtype=np.int32))
        drop_mask |= val & is_spec & (rng.random(val.shape) < float(cfg.specular_dropout_prob))

    # 2. General random RealSense NaN dropouts
    if cfg.random_dropout_prob > 0.0:
        drop_mask |= val & (rng.random(val.shape) < float(cfg.random_dropout_prob))

    # 3. Flying depth artifacts along high-gradient silhouettes
    if cfg.edge_flyer_prob > 0.0 and dep.shape[0] > 2 and dep.shape[1] > 2:
        dx = np.abs(np.diff(dep, axis=1, prepend=dep[:, :1]))
        dy = np.abs(np.diff(dep, axis=0, prepend=dep[:1, :]))
        edges = val & ((dx > 0.025) | (dy > 0.025))
        flyers = edges & (rng.random(val.shape) < float(cfg.edge_flyer_prob))
        if np.any(flyers):
            dep[flyers] = np.maximum(0.05, dep[flyers] + rng.uniform(-0.045, 0.055, size=int(np.sum(flyers))))

    # 4. Gaussian + z^2 stereo depth noise on remaining valid pixels
    keep = val & (~drop_mask) & (dep > 0.02)
    if (cfg.depth_sigma_m > 0.0 or cfg.depth_z2_coeff > 0.0) and np.any(keep):
        sig = float(cfg.depth_sigma_m) + float(cfg.depth_z2_coeff) * (dep[keep] ** 2)
        dep_noisy = np.maximum(0.03, dep[keep] + rng.normal(0.0, sig))
        scale = dep_noisy / np.maximum(dep[keep], 1e-6)
        cam_p = frame.cam_pos[None, :]
        pts_keep = pts[keep]
        pts[keep] = cam_p + scale[:, None] * (pts_keep - cam_p)
        dep[keep] = dep_noisy

    if np.any(drop_mask):
        val[drop_mask] = False
        dep[drop_mask] = 0.0
        pts[drop_mask] = 0.0

    return RGBDFrameV2(
        rgb=rgb,
        depth=dep,
        points_world=pts,
        valid_mask=val,
        geom_ids=frame.geom_ids,
        cam_pos=frame.cam_pos,
        cam_mat=frame.cam_mat,
        fovy_deg=frame.fovy_deg,
        camera_name=frame.camera_name,
    )
