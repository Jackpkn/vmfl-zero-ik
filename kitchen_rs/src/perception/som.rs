//! 3D Voxel + Shadow-Invariant Flat-Surface Set-of-Mark (SoM) Clustering & Annotated PNG Overlay.
//!
//! Pure RGB-D perception across Kitchen Overhead, Bedroom Overhead, and Studio Floor cameras.

use crate::perception::cloth_vision::{detect_flat_surface_som, non_robot_roi_mask};
use crate::perception::projection::project_world_to_norm_uv;
use crate::render::engine::RgbdFrame;
use crate::scene::config::{COUNTER_X_MAX, COUNTER_Y_MAX, COUNTER_Y_MIN};
use anyhow::Result;
use image::{ImageBuffer, Rgb};
use nalgebra::Vector3;
use serde::Serialize;
use std::collections::VecDeque;
use std::io::Cursor;

#[derive(Clone, Debug, Serialize)]
pub struct SoMDetection {
    pub id: usize,
    pub box_yxyx: [f64; 4],
    pub center_xyz_m: [f64; 3],
    pub size_cm: [f64; 3],
    /// Pure rendered pixel mean RGB `[0..255]` inside the central core of `box_yxyx` (zero hardcoding!).
    pub mean_rgb: [u8; 3],
}

/// Computes the mean rendered RGB `[0..255]` inside the inner 60% core of a normalized `[0..1000]` box.
pub fn box_core_mean_rgb(frame: &RgbdFrame, box_yxyx: [f64; 4]) -> [u8; 3] {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.rgb.len() < w * h * 3 {
        return [0, 0, 0];
    }
    let y_a = box_yxyx[0].min(box_yxyx[2]);
    let y_b = box_yxyx[0].max(box_yxyx[2]);
    let x_a = box_yxyx[1].min(box_yxyx[3]);
    let x_b = box_yxyx[1].max(box_yxyx[3]);
    let pad_y = 0.20 * (y_b - y_a);
    let pad_x = 0.20 * (x_b - x_a);
    let y0 = (((y_a + pad_y) / 1000.0) * h as f64).floor().clamp(0.0, (h - 1) as f64) as usize;
    let y1 = (((y_b - pad_y) / 1000.0) * h as f64).ceil().clamp((y0 + 1) as f64, h as f64) as usize;
    let x0 = (((x_a + pad_x) / 1000.0) * w as f64).floor().clamp(0.0, (w - 1) as f64) as usize;
    let x1 = (((x_b - pad_x) / 1000.0) * w as f64).ceil().clamp((x0 + 1) as f64, w as f64) as usize;
    let (mut sr, mut sg, mut sb, mut n) = (0u64, 0u64, 0u64, 0u64);
    for vy in y0..y1 {
        for ux in x0..x1 {
            let o = (vy * w + ux) * 3;
            sr += frame.rgb[o] as u64;
            sg += frame.rgb[o + 1] as u64;
            sb += frame.rgb[o + 2] as u64;
            n += 1;
        }
    }
    if n == 0 {
        [0, 0, 0]
    } else {
        [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8]
    }
}

/// Reusable 3D height-voxel connected-component clustering inside an arbitrary horizontal ROI.
#[allow(clippy::too_many_arguments)]
fn extract_3d_roi_clusters(
    frame: &RgbdFrame,
    robot_spheres: &[(Vector3<f64>, f64)],
    surface_z: f64,
    z_min_above: f64,
    z_max_above: f64,
    xy_min: [f64; 2],
    xy_max: [f64; 2],
    cell: f64,
    min_pts: usize,
    max_span_m: f64,
) -> Vec<SoMDetection> {
    let keep = non_robot_roi_mask(
        frame,
        robot_spheres,
        0.026,
        xy_min,
        xy_max,
        surface_z + z_min_above,
        surface_z + z_max_above,
    );
    let x0 = xy_min[0];
    let y0 = xy_min[1];
    let gx_n = ((xy_max[0] - x0) / cell).ceil().max(1.0) as usize;
    let gy_n = ((xy_max[1] - y0) / cell).ceil().max(1.0) as usize;
    let mut bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); gx_n * gy_n];

    for (i, &ok) in keep.iter().enumerate() {
        if !ok {
            continue;
        }
        let p = frame.points_world[i];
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
            if pts.len() >= min_pts {
                clusters.push(pts);
            }
        }
    }

    let mut out = Vec::new();
    for pts in clusters {
        let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
        let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
        let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p05 = |v: &[f64]| v[(v.len() * 5 / 100).min(v.len() - 1)];
        let p95 = |v: &[f64]| v[(v.len() * 95 / 100).min(v.len() - 1)];
        let cx = 0.5 * (p05(&xs) + p95(&xs));
        let cy = 0.5 * (p05(&ys) + p95(&ys));
        let zmax = p95(&zs);
        let cz = 0.5 * (surface_z + zmax);
        let sx = (p95(&xs) - p05(&xs)).max(0.01);
        let sy = (p95(&ys) - p05(&ys)).max(0.01);
        let sz = (zmax - surface_z).max(0.01);
        if sx > max_span_m || sy > max_span_m {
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
        out.push(SoMDetection {
            id: 0,
            box_yxyx: [ymin.round(), xmin.round(), ymax.round(), xmax.round()],
            center_xyz_m: [
                (cx * 1000.0).round() / 1000.0,
                (cy * 1000.0).round() / 1000.0,
                (cz * 1000.0).round() / 1000.0,
            ],
            size_cm: [(sx * 100.0).round(), (sy * 100.0).round(), (sz * 100.0).round()],
            mean_rgb: [0, 0, 0],
        });
    }
    out
}

fn finalize_som_ids(frame: &RgbdFrame, mut dets: Vec<SoMDetection>) -> Vec<SoMDetection> {
    dets.sort_by(|a, b| {
        a.box_yxyx[1]
            .partial_cmp(&b.box_yxyx[1])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.box_yxyx[0]
                    .partial_cmp(&b.box_yxyx[0])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    for (i, d) in dets.iter_mut().enumerate() {
        d.id = i + 1;
        d.mean_rgb = box_core_mean_rgb(frame, d.box_yxyx);
    }
    dets
}

/// Kitchen Overhead RGB-D SoM: fuses 3D height clusters (mug, kettle, dough, sponge, knobs, fruit)
/// with shadow-invariant flat-surface segmentation (woven linen towel, serving coaster!).
pub fn extract_som_detections(
    frame: &RgbdFrame,
    all_link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
) -> Vec<SoMDetection> {
    // Include the front serving edge (x down to 0.095 m, clear of Chef mounting bases at x = 0.0)
    let xy_min = [0.095, COUNTER_Y_MIN + 0.02];
    let xy_max = [COUNTER_X_MAX - 0.02, COUNTER_Y_MAX - 0.02];
    let mut dets = extract_3d_roi_clusters(
        frame,
        all_link_spheres,
        table_z,
        0.013,
        0.34,
        xy_min,
        xy_max,
        0.014,
        14,
        0.34,
    );
    let flat = detect_flat_surface_som(
        frame,
        all_link_spheres,
        table_z,
        xy_min,
        xy_max,
        &dets,
        22.0,
        0.26,
    );
    dets.extend(flat);
    finalize_som_ids(frame, dets)
}

/// Bedroom Overhead RGB-D SoM (`bedroom_overhead_cam`): detects bed clothes (`bed_shirt`,
/// `bed_blanket`), pillows, nightstand tea coaster, bedside lamp, and any delivered mug purely
/// from top-down RGB-D!
pub fn extract_bedroom_som_detections(
    frame: &RgbdFrame,
    all_robot_spheres: &[(Vector3<f64>, f64)],
    bed_z: f64,
    nightstand_z: f64,
) -> Vec<SoMDetection> {
    // 1. Platform Bed Mattress ROI
    let bed_min = [-2.56, 0.54];
    let bed_max = [-1.44, 1.98];
    let mut dets = extract_3d_roi_clusters(
        frame,
        all_robot_spheres,
        bed_z,
        0.022,
        0.26,
        bed_min,
        bed_max,
        0.018,
        18,
        0.56,
    );
    let bed_flat = detect_flat_surface_som(
        frame,
        all_robot_spheres,
        bed_z,
        bed_min,
        bed_max,
        &dets,
        24.0,
        0.54,
    );
    dets.extend(bed_flat);

    // 2. Oak Bedside Nightstand Top ROI (lamp, coaster, and any delivered mug!)
    let ns_min = [-1.30, 1.58];
    let ns_max = [-0.82, 2.06];
    let ns_3d = extract_3d_roi_clusters(
        frame,
        all_robot_spheres,
        nightstand_z,
        0.015,
        0.42,
        ns_min,
        ns_max,
        0.014,
        14,
        0.30,
    );
    let ns_flat = detect_flat_surface_som(
        frame,
        all_robot_spheres,
        nightstand_z,
        ns_min,
        ns_max,
        &ns_3d,
        24.0,
        0.24,
    );
    dets.extend(ns_3d);
    dets.extend(ns_flat);

    finalize_som_ids(frame, dets)
}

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
            let label = d.id.to_string();
            let bw = (label.len() as u32) * 12 + 8;
            let bh = 18u32;
            let bx0 = x0.min(width.saturating_sub(bw + 1));
            let by0 = y0.saturating_sub(bh).min(height.saturating_sub(bh + 1));
            for py in by0..(by0 + bh).min(height) {
                for px in bx0..(bx0 + bw).min(width) {
                    img.put_pixel(px, py, Rgb([18, 22, 30]));
                }
            }
            for (ci, ch) in label.chars().enumerate() {
                let bm = digit_bitmap(ch);
                for (r, row_bits) in bm.iter().enumerate() {
                    for c in 0..5 {
                        if (row_bits >> (4 - c)) & 1 == 1 {
                            for sy in 0..2 {
                                for sx in 0..2 {
                                    let px = bx0 + 4 + (ci as u32) * 12 + c * 2 + sx;
                                    let py = by0 + 2 + (r as u32) * 2 + sy;
                                    if px < width && py < height {
                                        img.put_pixel(px, py, Rgb([255, 232, 68]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}
