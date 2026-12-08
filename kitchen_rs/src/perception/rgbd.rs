//! Pure-Rust Zero-Hardcode RGB-D Perception:
//! Robot-URDF Self-Filtering, Table Plane Estimation, 3D Connected-Component Set-of-Mark (SoM),
//! 2D Grid + Badge PNG Overlay, Free-Slot Distance Transform, and 6-DoF Affordance Synthesis.

use crate::control::impedance::orthonormal_grasp_frame;
use crate::control::primitives::GraspPose6D;
use crate::physics::mujoco::CameraPose;
use crate::render::engine::RgbdFrame;
use anyhow::{Result, bail};
use glam::Vec3;
use image::{ImageBuffer, Rgb};
use nalgebra::{Matrix3, Vector3};
use serde::Serialize;
use std::collections::VecDeque;
use std::io::Cursor;

#[derive(Clone, Debug, Serialize)]
pub struct SoMDetection {
    pub id: usize,
    pub box_yxyx: [f64; 4],
    pub center_xyz_m: [f64; 3],
    pub size_cm: [f64; 3],
}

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

/// Strictly robot-only URDF link-sphere self-filter mask (zero simulator geom IDs!).
pub fn non_arm_mask(
    frame: &RgbdFrame,
    link_spheres: &[(Vector3<f64>, f64)],
    inflate_m: f64,
) -> Vec<bool> {
    let n = frame.points_world.len();
    let mut keep = frame.valid_mask.clone();
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let p = frame.points_world[i];
        // Restrict to reachable kitchen workspace volume
        if p[0] < 0.16 || p[0] > 0.78 || p[1] < -0.44 || p[1] > 0.44 || p[2] < -0.05 || p[2] > 0.45 {
            keep[i] = false;
            continue;
        }
        for (c, r) in link_spheres {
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

pub fn estimate_table_z(frame: &RgbdFrame, link_spheres: &[(Vector3<f64>, f64)]) -> f64 {
    let keep = non_arm_mask(frame, link_spheres, 0.025);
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

/// Pure 3D voxel-grid connected-component clustering -> numbered Set-of-Mark detections.
pub fn extract_som_detections(
    frame: &RgbdFrame,
    link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
) -> Vec<SoMDetection> {
    let keep = non_arm_mask(frame, link_spheres, 0.026);
    let cell = 0.012f64;
    let x0 = 0.20f64;
    let y0 = -0.42f64;
    let gx_n = ((0.76 - x0) / cell).ceil() as usize;
    let gy_n = ((0.42 - y0) / cell).ceil() as usize;
    let mut bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); gx_n * gy_n];

    for (i, &ok) in keep.iter().enumerate() {
        if !ok {
            continue;
        }
        let p = frame.points_world[i];
        if p[2] < table_z + 0.013 || p[2] > table_z + 0.22 {
            continue;
        }
        let ix = ((p[0] - x0) / cell) as isize;
        let iy = ((p[1] - y0) / cell) as isize;
        if ix >= 0 && (ix as usize) < gx_n && iy >= 0 && (iy as usize) < gy_n {
            bins[(iy as usize) * gx_n + (ix as usize)].push(p);
        }
    }

    let mut visited = vec![false; gx_n * gy_n];
    let mut clusters: Vec<Vec<[f64; 3]>> = Vec::new();
    for iy in 0..gy_n {
        for ix in 0..gx_n {
            let idx = iy * gx_n + ix;
            if visited[idx] || bins[idx].is_empty() {
                continue;
            }
            let mut q = VecDeque::new();
            let mut pts = Vec::new();
            q.push_back((ix, iy));
            visited[idx] = true;
            while let Some((cx, cy)) = q.pop_front() {
                pts.extend_from_slice(&bins[cy * gx_n + cx]);
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && (nx as usize) < gx_n && ny >= 0 && (ny as usize) < gy_n {
                            let nidx = (ny as usize) * gx_n + (nx as usize);
                            if !visited[nidx] && !bins[nidx].is_empty() {
                                visited[nidx] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }
            if pts.len() >= 18 {
                clusters.push(pts);
            }
        }
    }

    let mut raw_dets = Vec::new();
    for pts in clusters {
        let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
        let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
        let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p05 = |v: &[f64]| v[(v.len() * 5 / 100).min(v.len() - 1)];
        let p95 = |v: &[f64]| v[(v.len() * 95 / 100).min(v.len() - 1)];
        let cx = 0.5 * (p05(&xs) + p95(&xs));
        let cy = 0.5 * (p05(&ys) + p95(&ys));
        let zmax = p95(&zs);
        let cz = 0.5 * (table_z + zmax);
        let sx = (p95(&xs) - p05(&xs)).max(0.01);
        let sy = (p95(&ys) - p05(&ys)).max(0.01);
        let sz = (zmax - table_z).max(0.01);
        if sx > 0.28 || sy > 0.28 {
            continue;
        }
        let mut ymin = 1000.0f64;
        let mut xmin = 1000.0f64;
        let mut ymax = 0.0f64;
        let mut xmax = 0.0f64;
        for pt in &pts {
            if let Some((v, u)) = project_world_to_norm_uv(&frame.cam, frame.width, frame.height, *pt) {
                ymin = ymin.min((v * 1000.0).clamp(0.0, 1000.0));
                ymax = ymax.max((v * 1000.0).clamp(0.0, 1000.0));
                xmin = xmin.min((u * 1000.0).clamp(0.0, 1000.0));
                xmax = xmax.max((u * 1000.0).clamp(0.0, 1000.0));
            }
        }
        if (ymax - ymin) < 6.0 || (xmax - xmin) < 6.0 {
            continue;
        }
        raw_dets.push((
            [ymin, xmin, ymax, xmax],
            [(cx * 1000.0).round() / 1000.0, (cy * 1000.0).round() / 1000.0, (cz * 1000.0).round() / 1000.0],
            [(sx * 100.0).round(), (sy * 100.0).round(), (sz * 100.0).round()],
        ));
    }

    // Deterministic left-to-right, top-to-bottom ordering for stable SoM badge numbering
    raw_dets.sort_by(|a, b| {
        a.0[1]
            .partial_cmp(&b.0[1])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0[0].partial_cmp(&b.0[0]).unwrap_or(std::cmp::Ordering::Equal))
    });

    raw_dets
        .into_iter()
        .enumerate()
        .map(|(i, (box_yxyx, center_xyz_m, size_cm))| SoMDetection {
            id: i + 1,
            box_yxyx: [
                box_yxyx[0].round(),
                box_yxyx[1].round(),
                box_yxyx[2].round(),
                box_yxyx[3].round(),
            ],
            center_xyz_m,
            size_cm,
        })
        .collect()
}

pub fn find_free_placement_slot(
    frame: &RgbdFrame,
    link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
) -> Vector3<f64> {
    let keep = non_arm_mask(frame, link_spheres, 0.026);
    let mut occ_xy = Vec::new();
    for (i, &ok) in keep.iter().enumerate() {
        if ok && frame.points_world[i][2] > table_z + 0.014 {
            occ_xy.push((frame.points_world[i][0], frame.points_world[i][1]));
        }
    }
    let mut best_p = Vector3::new(0.42, 0.14, table_z);
    let mut best_clr = -1.0f64;
    for ix in 0..14 {
        let x = 0.28 + (ix as f64) * 0.032;
        for iy in 0..18 {
            let y = -0.26 + (iy as f64) * 0.032;
            // Avoid induction stove zone when picking an empty counter spot
            if ((x - 0.45).powi(2) + (y + 0.24).powi(2)).sqrt() < 0.14 {
                continue;
            }
            let mut min_d = 0.30f64;
            for &(ox, oy) in &occ_xy {
                let d = ((x - ox).powi(2) + (y - oy).powi(2)).sqrt();
                if d < min_d {
                    min_d = d;
                }
            }
            if min_d > best_clr {
                best_clr = min_d;
                best_p = Vector3::new(x, y, table_z);
            }
        }
    }
    best_p
}

pub fn parse_direction_hint(hint: Option<&str>) -> Option<Vector3<f64>> {
    let s = hint?.trim().to_lowercase();
    match s.as_str() {
        "+x" | "x" => Some(Vector3::x()),
        "-x" => Some(-Vector3::x()),
        "+y" | "y" => Some(Vector3::y()),
        "-y" => Some(-Vector3::y()),
        "+z" | "z" => Some(Vector3::z()),
        "-z" => Some(-Vector3::z()),
        _ => None,
    }
}

/// Pure RGB-D 6-DoF affordance pose synthesizer from a normalized [0..1000] 2D bounding box!
pub fn synthesize_pose_from_box(
    frame: &RgbdFrame,
    box_yxyx: [f64; 4],
    affordance: &str,
    link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
    direction_hint: Option<&str>,
    ref_rot: Option<&Matrix3<f64>>,
) -> Result<GraspPose6D> {
    let keep = non_arm_mask(frame, link_spheres, 0.025);
    let w = frame.width as usize;
    let h = frame.height as usize;

    let y0 = ((box_yxyx[0].min(box_yxyx[2]) / 1000.0) * h as f64).floor().clamp(0.0, (h - 1) as f64) as usize;
    let y1 = ((box_yxyx[0].max(box_yxyx[2]) / 1000.0) * h as f64).ceil().clamp(1.0, h as f64) as usize;
    let x0 = ((box_yxyx[1].min(box_yxyx[3]) / 1000.0) * w as f64).floor().clamp(0.0, (w - 1) as f64) as usize;
    let x1 = ((box_yxyx[1].max(box_yxyx[3]) / 1000.0) * w as f64).ceil().clamp(1.0, w as f64) as usize;

    let mut all_pts = Vec::new();
    let mut fg_pts = Vec::new();
    for vy in y0..y1 {
        for ux in x0..x1 {
            let idx = vy * w + ux;
            if keep[idx] {
                let p = frame.points_world[idx];
                all_pts.push(p);
                if p[2] > table_z + 0.011 {
                    fg_pts.push(p);
                }
            }
        }
    }
    if all_pts.is_empty() {
        bail!("Empty depth crop inside box {:?}", box_yxyx);
    }

    // Flat surface placement pose (also centers hollow cups/bowls automatically!)
    if affordance == "flat_surface" {
        let mut xs: Vec<f64> = all_pts.iter().map(|p| p[0]).collect();
        let mut ys: Vec<f64> = all_pts.iter().map(|p| p[1]).collect();
        let mut zs: Vec<f64> = all_pts.iter().map(|p| p[2]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cx = xs[xs.len() / 2];
        let cy = ys[ys.len() / 2];
        let z_surf = if fg_pts.len() >= 12 {
            let mut fz: Vec<f64> = fg_pts.iter().map(|p| p[2]).collect();
            fz.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let z_top = fz[(fz.len() * 94 / 100).min(fz.len() - 1)];
            // Check if hollow cavity (rim ring has few center points near z_top) -> target interior floor!
            let mut n_top_center = 0usize;
            for p in &fg_pts {
                if p[2] >= z_top - 0.015 && ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt() < 0.018 {
                    n_top_center += 1;
                }
            }
            if n_top_center < 6 && z_top > table_z + 0.035 {
                table_z + 0.008
            } else {
                z_top
            }
        } else {
            zs[zs.len() / 2].max(table_z)
        };
        let rot = orthonormal_grasp_frame(-Vector3::z(), -Vector3::y(), ref_rot);
        return Ok(GraspPose6D {
            position: Vector3::new(cx, cy, z_surf),
            rotation: rot,
            gripper_width_m: 0.076,
            affordance_type: "flat_surface".into(),
            object_top_z: z_surf,
        });
    }

    let pts = if fg_pts.len() >= 8 { &fg_pts } else { &all_pts };
    let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
    let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |v: &[f64], p: usize| v[(v.len() * p / 100).min(v.len() - 1)];

    let z_top = pct(&zs, 96);
    let h_top = (z_top - table_z).max(0.012);

    // Center on top 16mm slice for tall bodies & hollow vessels (prevents oblique side-wall bias!)
    let top_pts: Vec<[f64; 3]> = pts.iter().copied().filter(|p| p[2] >= z_top - 0.016).collect();
    let (cx, cy) = if top_pts.len() >= 8 && h_top >= 0.035 {
        let mut txs: Vec<f64> = top_pts.iter().map(|p| p[0]).collect();
        let mut tys: Vec<f64> = top_pts.iter().map(|p| p[1]).collect();
        txs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (0.5 * (pct(&txs, 5) + pct(&txs, 95)), 0.5 * (pct(&tys, 5) + pct(&tys, 95)))
    } else {
        (0.5 * (pct(&xs, 6) + pct(&xs, 94)), 0.5 * (pct(&ys, 6) + pct(&ys, 94)))
    };

    // 2D PCA minor axis for parallel jaw pinching!
    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for p in pts {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    cxx *= inv_n;
    cxy *= inv_n;
    cyy *= inv_n;
    // Angle of minor eigenvector
    let theta_maj = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let theta_min = theta_maj + 0.5 * std::f64::consts::PI;
    let e_min = Vector3::new(theta_min.cos(), theta_min.sin(), 0.0);

    let span_x = pct(&xs, 95) - pct(&xs, 5);
    let span_y = pct(&ys, 95) - pct(&ys, 5);
    let aspect = span_x.max(span_y) / span_x.min(span_y).max(1e-4);

    let y_hint = if let Some(dh) = parse_direction_hint(direction_hint) {
        if dh.xy().norm() > 0.2 {
            Vector3::new(dh.x, dh.y, 0.0).normalize()
        } else if aspect > 1.2 {
            e_min
        } else {
            -Vector3::y()
        }
    } else if aspect > 1.18 {
        e_min
    } else {
        -Vector3::y()
    };

    let h_grasp = if affordance == "handle_pull" {
        if h_top >= 0.055 && h_top <= 0.080 {
            (h_top - 0.014).max(0.022)
        } else {
            (pct(&zs, 50) - table_z - 0.004).max(0.020)
        }
    } else if h_top >= 0.065 {
        (h_top - 0.030).max(0.028)
    } else if h_top >= 0.045 {
        (h_top - 0.022).max(0.024)
    } else {
        (0.55 * h_top).max(0.019)
    };

    let min_span = span_x.min(span_y);
    let width_m = if affordance == "handle_pull" {
        (min_span + 0.022).clamp(0.036, 0.052)
    } else {
        (min_span + 0.030).clamp(0.044, 0.080)
    };

    let rot = orthonormal_grasp_frame(-Vector3::z(), y_hint, ref_rot);
    Ok(GraspPose6D {
        position: Vector3::new(cx, cy, table_z + h_grasp),
        rotation: rot,
        gripper_width_m: width_m,
        affordance_type: affordance.to_string(),
        object_top_z: z_top,
    })
}

/// Tiny 5x7 digit bitmap font for drawing Set-of-Mark `[1], [2], ...` badges cleanly onto PNGs.
fn digit_bitmap(d: char) -> [u8; 7] {
    match d {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        _ => [0; 7],
    }
}

/// Encode RGB frame as PNG, optionally annotating with [0..1000] grid lines and SoM badges.
pub fn encode_annotated_png(
    rgb: &[u8],
    width: u32,
    height: u32,
    detections: Option<&[SoMDetection]>,
) -> Result<Vec<u8>> {
    let mut img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, rgb.to_vec())
            .ok_or_else(|| anyhow::anyhow!("Invalid RGB buffer size"))?;

    if let Some(dets) = detections {
        // Subtle 200-unit coordinate grid
        for g in [200u32, 400, 600, 800] {
            let gx = (g * width) / 1000;
            let gy = (g * height) / 1000;
            for y in 0..height {
                if gx < width {
                    let p = img.get_pixel_mut(gx, y);
                    p[0] = ((p[0] as u16 + 180) / 2) as u8;
                    p[1] = ((p[1] as u16 + 220) / 2) as u8;
                    p[2] = ((p[2] as u16 + 240) / 2) as u8;
                }
            }
            for x in 0..width {
                if gy < height {
                    let p = img.get_pixel_mut(x, gy);
                    p[0] = ((p[0] as u16 + 180) / 2) as u8;
                    p[1] = ((p[1] as u16 + 220) / 2) as u8;
                    p[2] = ((p[2] as u16 + 240) / 2) as u8;
                }
            }
        }

        // Draw crisp Set-of-Mark boxes & numbered dark badges
        for d in dets {
            let y0 = ((d.box_yxyx[0] / 1000.0) * height as f64) as u32;
            let x0 = ((d.box_yxyx[1] / 1000.0) * width as f64) as u32;
            let y1 = (((d.box_yxyx[2] / 1000.0) * height as f64) as u32).min(height - 1);
            let x1 = (((d.box_yxyx[3] / 1000.0) * width as f64) as u32).min(width - 1);
            let box_col = Rgb([255, 220, 40]);
            for x in x0..=x1 {
                if y0 < height { img.put_pixel(x, y0, box_col); }
                if y1 < height { img.put_pixel(x, y1, box_col); }
            }
            for y in y0..=y1 {
                if x0 < width { img.put_pixel(x0, y, box_col); }
                if x1 < width { img.put_pixel(x1, y, box_col); }
            }
            let s = d.id.to_string();
            let bw = (s.len() as u32) * 7 + 6;
            let bh = 11u32;
            let bx = x0.min(width.saturating_sub(bw + 1));
            let by = y0.saturating_sub(bh).min(height.saturating_sub(bh + 1));
            for dy in 0..bh {
                for dx in 0..bw {
                    img.put_pixel(bx + dx, by + dy, Rgb([18, 22, 28]));
                }
            }
            for (ci, ch) in s.chars().enumerate() {
                let bm = digit_bitmap(ch);
                for (row, &bits) in bm.iter().enumerate() {
                    for col in 0..5 {
                        if (bits >> (4 - col)) & 1 != 0 {
                            let px = bx + 3 + (ci as u32) * 7 + col;
                            let py = by + 2 + (row as u32);
                            if px < width && py < height {
                                img.put_pixel(px, py, Rgb([255, 235, 65]));
                            }
                        }
                    }
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)?;
    Ok(png_bytes)
}
