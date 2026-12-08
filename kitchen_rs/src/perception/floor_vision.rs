//! Multi-Camera Studio Floor RGB-D Object Localization & Dynamic Obstacle Map.
//!
//! Fuses the opposing low-angle floor cameras (`floor_cam_corridor` + `floor_cam_kitchen`)
//! purely from 3D depth points + robot proprioception self-filtering:
//! - Detects any floor-level object (`floor_storage_bin`, `floor_yoga_block`, dropped items)
//!   without hardcoded object OR furniture coordinates, using overhead-clearance filtering to
//!   exclude under-bed legs / coffee-table pedestals / large fixed furniture.
//! - Outputs Set-of-Mark `[id]` detections projected onto the primary floor camera AND live
//!   2D obstacle circles `([x, y], radius_m)` fed dynamically into Valet's A* navigation planner!

use crate::perception::projection::project_world_to_norm_uv;
use crate::perception::som::{SoMDetection, box_core_mean_rgb};
use crate::render::engine::RgbdFrame;
use nalgebra::Vector3;
use std::collections::VecDeque;

const STUDIO_FLOOR_X_MIN: f64 = -3.08;
const STUDIO_FLOOR_X_MAX: f64 = -0.18;
const STUDIO_FLOOR_Y_MIN: f64 = -1.86;
const STUDIO_FLOOR_Y_MAX: f64 = 2.08;

/// Live multi-camera floor scan output (pure RGB-D, zero sim-state access).
#[derive(Clone, Debug, Default)]
pub struct FloorScanResult {
    /// Unified fused floor detections `[1..K]` across ALL floor cameras.
    pub detections: Vec<SoMDetection>,
    /// Subset projected into `frames[0]` (`floor_cam_corridor`) with matching global IDs.
    pub corridor_overlay: Vec<SoMDetection>,
    /// Subset projected into `frames[1]` (`floor_cam_kitchen`, if provided) with matching global IDs.
    pub kitchen_overlay: Vec<SoMDetection>,
    /// Live dynamic 2D obstacle circles `([x, y], radius_m)` for Valet A* collision avoidance.
    pub dynamic_obstacles_xy_r: Vec<([f64; 2], f64)>,
}

fn pct(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p / 100).min(sorted.len() - 1)]
}

fn project_pts_to_frame(frame: &RgbdFrame, pts: &[[f64; 3]]) -> Option<[f64; 4]> {
    let mut ymin = 1000.0f64;
    let mut xmin = 1000.0f64;
    let mut ymax = 0.0f64;
    let mut xmax = 0.0f64;
    let mut n_in = 0usize;
    let w = frame.width as usize;
    let h = frame.height as usize;
    for pt in pts {
        if let Some((v, u)) = project_world_to_norm_uv(&frame.cam, frame.width, frame.height, *pt) {
            if (0.0..=1.0).contains(&v) && (0.0..=1.0).contains(&u) {
                // Z-buffer visibility check so occluded objects never draw ghost boxes through furniture!
                let ux = ((u * w as f64) as usize).min(w.saturating_sub(1));
                let vy = ((v * h as f64) as usize).min(h.saturating_sub(1));
                let pw = glam::Vec3::new(pt[0] as f32, pt[1] as f32, pt[2] as f32);
                let p_cam = frame.cam.rot.transpose() * (pw - frame.cam.pos);
                let pt_depth = -p_cam.z;
                let buf_depth = frame.depth_m[vy * w + ux];
                if buf_depth > 0.05 && pt_depth > buf_depth + 0.10 {
                    continue;
                }
                ymin = ymin.min(v * 1000.0);
                ymax = ymax.max(v * 1000.0);
                xmin = xmin.min(u * 1000.0);
                xmax = xmax.max(u * 1000.0);
                n_in += 1;
            }
        }
    }
    if n_in >= 8 && (ymax - ymin) >= 6.0 && (xmax - xmin) >= 6.0 {
        Some([ymin.round(), xmin.round(), ymax.round(), xmax.round()])
    } else {
        None
    }
}

/// Scans the apartment floor across one or more calibrated floor-level RGB-D cameras.
pub fn scan_floor_from_cameras(
    frames: &[&RgbdFrame],
    all_robot_spheres: &[(Vector3<f64>, f64)],
    floor_z: f64,
) -> FloorScanResult {
    let Some(primary) = frames.first().copied() else {
        return FloorScanResult::default();
    };
    let secondary = frames.get(1).copied();

    let cell = 0.022f64;
    let gx_n = ((STUDIO_FLOOR_X_MAX - STUDIO_FLOOR_X_MIN) / cell).ceil() as usize;
    let gy_n = ((STUDIO_FLOOR_Y_MAX - STUDIO_FLOOR_Y_MIN) / cell).ceil() as usize;
    let mut low_bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); gx_n * gy_n];
    let mut high_occ = vec![false; gx_n * gy_n];

    let is_robot = |p: [f64; 3]| -> bool {
        for (c, r) in all_robot_spheres {
            let rr = r + 0.055;
            let dx = p[0] - c.x;
            let dy = p[1] - c.y;
            let dz = p[2] - c.z;
            if dx * dx + dy * dy + dz * dz < rr * rr {
                return true;
            }
        }
        false
    };

    // 1. Fuse 3D world points from ALL floor cameras into low-floor vs tall-furniture cells
    for &frame in frames {
        for (i, &valid) in frame.valid_mask.iter().enumerate() {
            if !valid {
                continue;
            }
            let p = frame.points_world[i];
            if p[0] < STUDIO_FLOOR_X_MIN
                || p[0] > STUDIO_FLOOR_X_MAX
                || p[1] < STUDIO_FLOOR_Y_MIN
                || p[1] > STUDIO_FLOOR_Y_MAX
            {
                continue;
            }
            let h = p[2] - floor_z;
            if h < 0.025 || h > 0.78 {
                continue;
            }
            if is_robot(p) {
                continue;
            }
            let ix = ((p[0] - STUDIO_FLOOR_X_MIN) / cell) as isize;
            let iy = ((p[1] - STUDIO_FLOOR_Y_MIN) / cell) as isize;
            if ix < 0 || iy < 0 || (ix as usize) >= gx_n || (iy as usize) >= gy_n {
                continue;
            }
            let idx = (iy as usize) * gx_n + (ix as usize);
            if h >= 0.34 {
                high_occ[idx] = true;
            } else {
                low_bins[idx].push(p);
            }
        }
    }

    // 2. Dilate tall-furniture overhead footprint by 3 cells (~6.6 cm) so bed legs, sofa bases,
    //    nightstand bases, laundry hamper, and coffee-table pedestal are cleanly excluded purely by geometry!
    let mut under_furniture = vec![false; gx_n * gy_n];
    for iy in 0..gy_n {
        for ix in 0..gx_n {
            if !high_occ[iy * gx_n + ix] {
                continue;
            }
            for dy in -3isize..=3 {
                for dx in -3isize..=3 {
                    let nx = ix as isize + dx;
                    let ny = iy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gx_n && (ny as usize) < gy_n {
                        under_furniture[(ny as usize) * gx_n + (nx as usize)] = true;
                    }
                }
            }
        }
    }

    // 3. 8-connected components over open-air floor objects
    let mut visited = vec![false; gx_n * gy_n];
    let mut raw: Vec<(Option<[f64; 4]>, Option<[f64; 4]>, [f64; 3], [f64; 3], f64)> = Vec::new();
    for iy in 0..gy_n {
        for ix in 0..gx_n {
            let idx = iy * gx_n + ix;
            if visited[idx] || under_furniture[idx] || low_bins[idx].is_empty() {
                continue;
            }
            let mut q = VecDeque::new();
            let mut pts = Vec::new();
            q.push_back((ix, iy));
            visited[idx] = true;
            while let Some((cx, cy)) = q.pop_front() {
                pts.extend_from_slice(&low_bins[cy * gx_n + cx]);
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < gx_n && (ny as usize) < gy_n {
                            let nidx = (ny as usize) * gx_n + (nx as usize);
                            if !visited[nidx] && !under_furniture[nidx] && !low_bins[nidx].is_empty() {
                                visited[nidx] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }

            if pts.len() < 20 {
                continue;
            }
            let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
            let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
            let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            let sx = (pct(&xs, 95) - pct(&xs, 5)).max(0.02);
            let sy = (pct(&ys, 95) - pct(&ys, 5)).max(0.02);
            let zmax = pct(&zs, 95);
            let sz = (zmax - floor_z).max(0.02);
            if sx.max(sy) < 0.04 || sx > 0.48 || sy > 0.48 {
                continue;
            }

            let cx = 0.5 * (pct(&xs, 5) + pct(&xs, 95));
            let cy = 0.5 * (pct(&ys, 5) + pct(&ys, 95));
            let cz = 0.5 * (floor_z + zmax);
            let radius_m = (0.5 * (sx * sx + sy * sy).sqrt()).clamp(0.05, 0.28);

            let box_corridor = project_pts_to_frame(primary, &pts);
            let box_kitchen = secondary.and_then(|sec| project_pts_to_frame(sec, &pts));

            raw.push((
                box_corridor,
                box_kitchen,
                [
                    (cx * 1000.0).round() / 1000.0,
                    (cy * 1000.0).round() / 1000.0,
                    (cz * 1000.0).round() / 1000.0,
                ],
                [(sx * 100.0).round(), (sy * 100.0).round(), (sz * 100.0).round()],
                radius_m,
            ));
        }
    }

    raw.sort_by(|a, b| {
        a.2[0]
            .partial_cmp(&b.2[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2[1].partial_cmp(&b.2[1]).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut detections = Vec::with_capacity(raw.len());
    let mut corridor_overlay = Vec::new();
    let mut kitchen_overlay = Vec::new();
    let mut dynamic_obstacles_xy_r = Vec::with_capacity(raw.len());
    for (i, (box_c, box_k, center_xyz_m, size_cm, radius_m)) in raw.into_iter().enumerate() {
        let id = i + 1;
        dynamic_obstacles_xy_r.push(([center_xyz_m[0], center_xyz_m[1]], radius_m));
        let mean_rgb = if let Some(bc) = box_c {
            box_core_mean_rgb(primary, bc)
        } else if let (Some(sec), Some(bk)) = (secondary, box_k) {
            box_core_mean_rgb(sec, bk)
        } else {
            [0, 0, 0]
        };
        let main_box = box_c.or(box_k).unwrap_or([0.0; 4]);
        detections.push(SoMDetection {
            id,
            box_yxyx: main_box,
            center_xyz_m,
            size_cm,
            mean_rgb,
        });
        if let Some(bc) = box_c {
            corridor_overlay.push(SoMDetection {
                id,
                box_yxyx: bc,
                center_xyz_m,
                size_cm,
                mean_rgb,
            });
        }
        if let Some(bk) = box_k {
            kitchen_overlay.push(SoMDetection {
                id,
                box_yxyx: bk,
                center_xyz_m,
                size_cm,
                mean_rgb,
            });
        }
    }

    FloorScanResult {
        detections,
        corridor_overlay,
        kitchen_overlay,
        dynamic_obstacles_xy_r,
    }
}
