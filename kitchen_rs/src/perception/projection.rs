//! Calibrated Pinhole Projection, Dual-Arm URDF Self-Filter Mask & Table Plane Estimator.

use crate::physics::types::CameraPose;
use crate::render::engine::RgbdFrame;
use crate::scene::config::{COUNTER_X_MAX, COUNTER_X_MIN, COUNTER_Y_MAX, COUNTER_Y_MIN};
use glam::Vec3;
use nalgebra::Vector3;

pub fn project_world_to_norm_uv(cam: &CameraPose, width: u32, height: u32, p: [f64; 3]) -> Option<(f64, f64)> {
    let pw = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
    let p_cam = cam.rot.transpose() * (pw - cam.pos);
    let z = -p_cam.z;
    if z <= 0.05 {
        return None;
    }
    let half_h = (0.5 * cam.fovy_deg.to_radians()).tan();
    let half_w = half_h * (width as f32 / height.max(1) as f32);
    let u = 0.5 + (p_cam.x / z) / (2.0 * half_w.max(1e-6));
    let v = 0.5 - (p_cam.y / z) / (2.0 * half_h.max(1e-6));
    Some((v as f64, u as f64))
}

pub fn project_disk_to_box_yxyx(frame: &RgbdFrame, center: [f64; 3], radius_m: f64) -> Option<[f64; 4]> {
    let mut ymin = 1000.0f64;
    let mut xmin = 1000.0f64;
    let mut ymax = 0.0f64;
    let mut xmax = 0.0f64;
    let mut any = false;
    for k in 0..8 {
        let th = (k as f64) * std::f64::consts::TAU / 8.0;
        let pt = [center[0] + radius_m * th.cos(), center[1] + radius_m * th.sin(), center[2]];
        if let Some((v, u)) = project_world_to_norm_uv(&frame.cam, frame.width, frame.height, pt) {
            ymin = ymin.min((v * 1000.0).clamp(0.0, 1000.0));
            ymax = ymax.max((v * 1000.0).clamp(0.0, 1000.0));
            xmin = xmin.min((u * 1000.0).clamp(0.0, 1000.0));
            xmax = xmax.max((u * 1000.0).clamp(0.0, 1000.0));
            any = true;
        }
    }
    if !any || (ymax - ymin) < 4.0 || (xmax - xmin) < 4.0 {
        return None;
    }
    Some([ymin, xmin, ymax, xmax])
}

/// Strictly robot-only dual-arm URDF link-sphere self-filter across the 1.48 m kitchen workspace.
pub fn non_arm_mask(
    frame: &RgbdFrame,
    all_link_spheres: &[(Vector3<f64>, f64)],
    inflate_m: f64,
) -> Vec<bool> {
    let n = frame.points_world.len();
    let mut keep = frame.valid_mask.clone();
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let p = frame.points_world[i];
        if p[0] < COUNTER_X_MIN
            || p[0] > COUNTER_X_MAX
            || p[1] < COUNTER_Y_MIN
            || p[1] > COUNTER_Y_MAX
            || p[2] < -0.05
            || p[2] > 0.45
        {
            keep[i] = false;
            continue;
        }
        for (c, r) in all_link_spheres {
            let rr = r + inflate_m;
            let dx = p[0] - c.x;
            let dy = p[1] - c.y;
            let dz = p[2] - c.z;
            if dx * dx + dy * dy + dz * dz < rr * rr {
                keep[i] = false;
                break;
            }
        }
    }
    keep
}

pub fn estimate_table_z(frame: &RgbdFrame, all_link_spheres: &[(Vector3<f64>, f64)]) -> f64 {
    let keep = non_arm_mask(frame, all_link_spheres, 0.025);
    let mut zs = Vec::with_capacity(4096);
    for (i, &ok) in keep.iter().enumerate() {
        if ok {
            let z = frame.points_world[i][2];
            if z > -0.04 && z < 0.04 {
                zs.push(z);
            }
        }
    }
    if zs.len() < 30 {
        return 0.0;
    }
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs[zs.len() / 2]
}
