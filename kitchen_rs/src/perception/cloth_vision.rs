//! Pure RGB-D Cloth, Flat-Surface & Soft-Body Vision (Zero Simulator State Access).
//!
//! Segments thin deformable garments (`kitchen_towel`, `bed_shirt`, `bed_blanket`) and flat
//! coasters purely from calibrated camera RGB + 3D unprojected depth using shadow-invariant
//! chromatic-projection color distance against the local supporting plane.

use crate::perception::projection::project_world_to_norm_uv;
use crate::perception::som::SoMDetection;
use crate::render::engine::RgbdFrame;
use anyhow::{Result, bail};
use nalgebra::Vector3;
use std::collections::VecDeque;

/// Fold direction for bimanual top-down cloth folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClothFoldAxis {
    /// Kitchen Chef (arms along +Y / -Y): folds back `+X` edge onto front `-X` edge.
    FoldAlongX,
    /// Mobile Valet facing `+Y` onto bed (arms along -X / +X): folds far `+Y` edge onto near `-Y` edge.
    FoldAlongY,
}

/// Pure RGB-D detected 3D cloth bounding geometry and bimanual pinch/fold targets.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct DetectedCloth3D {
    pub axis: ClothFoldAxis,
    pub min_xy: [f64; 2],
    pub max_xy: [f64; 2],
    pub center: Vector3<f64>,
    pub surface_z: f64,
    pub span_x: f64,
    pub span_y: f64,
    pub grasp_left: Vector3<f64>,
    pub grasp_right: Vector3<f64>,
    pub place_left: Vector3<f64>,
    pub place_right: Vector3<f64>,
    pub mask_pixels: usize,
}

/// Shadow-invariant perceptual distance between a pixel RGB and a supporting surface RGB.
///
/// Shadows scale surface RGB approximately along the ray `alpha * bg_rgb`, so the component
/// perpendicular to `bg_rgb` stays near zero for shadows while chromatic cloths/coasters pop!
#[inline]
pub fn shadow_invariant_color_dist(rgb: [f64; 3], bg: [f64; 3]) -> f64 {
    let bg_n2 = bg[0] * bg[0] + bg[1] * bg[1] + bg[2] * bg[2];
    if bg_n2 < 4.0 {
        let dr = rgb[0] - bg[0];
        let dg = rgb[1] - bg[1];
        let db = rgb[2] - bg[2];
        return (dr * dr + dg * dg + db * db).sqrt();
    }
    let dot = rgb[0] * bg[0] + rgb[1] * bg[1] + rgb[2] * bg[2];
    let scale = (dot / bg_n2).clamp(0.42, 1.28);
    let pr = rgb[0] - scale * bg[0];
    let pg = rgb[1] - scale * bg[1];
    let pb = rgb[2] - scale * bg[2];
    let perp = (pr * pr + pg * pg + pb * pb).sqrt();

    let luma_px = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let luma_bg = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2];
    perp + 0.14 * (luma_px - luma_bg).abs()
}

/// Builds a boolean mask keeping valid RGB-D pixels inside an arbitrary 3D world ROI
/// and strictly outside all robot link-sphere colliders.
pub fn non_robot_roi_mask(
    frame: &RgbdFrame,
    robot_spheres: &[(Vector3<f64>, f64)],
    inflate_m: f64,
    xy_min: [f64; 2],
    xy_max: [f64; 2],
    z_min: f64,
    z_max: f64,
) -> Vec<bool> {
    let n = frame.points_world.len();
    let mut keep = frame.valid_mask.clone();
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let p = frame.points_world[i];
        if p[0] < xy_min[0]
            || p[0] > xy_max[0]
            || p[1] < xy_min[1]
            || p[1] > xy_max[1]
            || p[2] < z_min
            || p[2] > z_max
        {
            keep[i] = false;
            continue;
        }
        for (c, r) in robot_spheres {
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

/// Estimates the supporting surface height `z` inside a 3D ROI purely from median depth points.
pub fn estimate_surface_z_in_roi(
    frame: &RgbdFrame,
    robot_spheres: &[(Vector3<f64>, f64)],
    roi_xy_min: [f64; 2],
    roi_xy_max: [f64; 2],
    z_min: f64,
    z_max: f64,
    fallback_z: f64,
) -> f64 {
    let keep = non_robot_roi_mask(frame, robot_spheres, 0.03, roi_xy_min, roi_xy_max, z_min, z_max);
    let mut zs = Vec::with_capacity(4096);
    for (i, &ok) in keep.iter().enumerate() {
        if ok {
            zs.push(frame.points_world[i][2]);
        }
    }
    if zs.len() < 30 {
        return fallback_z;
    }
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs[zs.len() / 2]
}

fn median_rgb(samples: &mut [Vec<f64>; 3]) -> Option<[f64; 3]> {
    if samples[0].len() < 8 {
        return None;
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        samples[c].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[c] = samples[c][samples[c].len() / 2];
    }
    Some(out)
}

fn pct(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p / 100).min(sorted.len() - 1)]
}

/// Detects a cloth item's 3D footprint and bimanual pinch/fold targets purely from a calibrated
/// RGB-D camera frame and a 2D normalized `[0..1000]` `[ymin, xmin, ymax, xmax]` box.
pub fn detect_cloth_from_rgbd_box(
    frame: &RgbdFrame,
    box_yxyx: [f64; 4],
    robot_spheres: &[(Vector3<f64>, f64)],
    surface_z: f64,
    axis: ClothFoldAxis,
) -> Result<DetectedCloth3D> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.rgb.len() < w * h * 3 || frame.points_world.len() < w * h {
        bail!("Invalid RGB-D frame dimensions for cloth vision");
    }

    let y0 = ((box_yxyx[0].min(box_yxyx[2]) / 1000.0) * h as f64)
        .floor()
        .clamp(0.0, (h - 1) as f64) as usize;
    let y1 = ((box_yxyx[0].max(box_yxyx[2]) / 1000.0) * h as f64)
        .ceil()
        .clamp(1.0, h as f64) as usize;
    let x0 = ((box_yxyx[1].min(box_yxyx[3]) / 1000.0) * w as f64)
        .floor()
        .clamp(0.0, (w - 1) as f64) as usize;
    let x1 = ((box_yxyx[1].max(box_yxyx[3]) / 1000.0) * w as f64)
        .ceil()
        .clamp(1.0, w as f64) as usize;

    let is_robot = |p: [f64; 3]| -> bool {
        for (c, r) in robot_spheres {
            let rr = r + 0.028;
            let dx = p[0] - c.x;
            let dy = p[1] - c.y;
            let dz = p[2] - c.z;
            if dx * dx + dy * dy + dz * dz < rr * rr {
                return true;
            }
        }
        false
    };

    // 1. Sample surrounding surface ring (16 px outside the box) to estimate local surface RGB
    let ring = 16usize;
    let ry0 = y0.saturating_sub(ring);
    let ry1 = (y1 + ring).min(h);
    let rx0 = x0.saturating_sub(ring);
    let rx1 = (x1 + ring).min(w);
    let mut bg_samples = [Vec::new(), Vec::new(), Vec::new()];
    for vy in ry0..ry1 {
        for ux in rx0..rx1 {
            if vy >= y0 && vy < y1 && ux >= x0 && ux < x1 {
                continue;
            }
            let idx = vy * w + ux;
            if !frame.valid_mask[idx] {
                continue;
            }
            let p = frame.points_world[idx];
            if (p[2] - surface_z).abs() > 0.025 || is_robot(p) {
                continue;
            }
            let o = idx * 3;
            bg_samples[0].push(frame.rgb[o] as f64);
            bg_samples[1].push(frame.rgb[o + 1] as f64);
            bg_samples[2].push(frame.rgb[o + 2] as f64);
        }
    }
    let bg_rgb = median_rgb(&mut bg_samples);

    // 2. Collect cloth pixels inside (slightly padded) box using shadow-invariant color segmentation
    let pad = 4usize;
    let iy0 = y0.saturating_sub(pad);
    let iy1 = (y1 + pad).min(h);
    let ix0 = x0.saturating_sub(pad);
    let ix1 = (x1 + pad).min(w);

    let mut scored: Vec<([f64; 3], f64)> = Vec::new();
    let mut inner_all: Vec<[f64; 3]> = Vec::new();
    for vy in iy0..iy1 {
        for ux in ix0..ix1 {
            let idx = vy * w + ux;
            if !frame.valid_mask[idx] {
                continue;
            }
            let p = frame.points_world[idx];
            if p[2] < surface_z - 0.020 || p[2] > surface_z + 0.14 || is_robot(p) {
                continue;
            }
            if vy >= y0 && vy < y1 && ux >= x0 && ux < x1 {
                inner_all.push(p);
            }
            if let Some(bg) = bg_rgb {
                let o = idx * 3;
                let px = [frame.rgb[o] as f64, frame.rgb[o + 1] as f64, frame.rgb[o + 2] as f64];
                let d = shadow_invariant_color_dist(px, bg);
                scored.push((p, d));
            }
        }
    }

    let mut cloth_pts: Vec<[f64; 3]> = scored
        .iter()
        .filter(|(_, d)| *d > 22.0)
        .map(|(p, _)| *p)
        .collect();
    if cloth_pts.len() < 20 {
        cloth_pts = scored
            .iter()
            .filter(|(_, d)| *d > 13.0)
            .map(|(p, _)| *p)
            .collect();
    }
    if cloth_pts.len() < 16 {
        cloth_pts = inner_all;
    }
    if cloth_pts.len() < 12 {
        bail!("Insufficient RGB-D points inside cloth box {:?}", box_yxyx);
    }

    let mut xs: Vec<f64> = cloth_pts.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = cloth_pts.iter().map(|p| p[1]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let min_x = pct(&xs, 1);
    let max_x = pct(&xs, 99);
    let min_y = pct(&ys, 1);
    let max_y = pct(&ys, 99);
    let span_x = (max_x - min_x).max(0.02);
    let span_y = (max_y - min_y).max(0.02);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    let (grasp_left, grasp_right, place_left, place_right) = match axis {
        ClothFoldAxis::FoldAlongX => {
            // Kitchen Chef: Left arm owns +Y, Right arm owns -Y; fold back (+X) onto front (-X).
            let inset_x = (0.008f64).min(0.18 * span_x);
            let inset_y = (0.010f64).min(0.18 * span_y);
            let gx = max_x - inset_x;
            let px = min_x + (0.016f64).min(0.22 * span_x);
            let yl = max_y - inset_y;
            let yr = min_y + inset_y;
            (
                Vector3::new(gx, yl, surface_z + 0.014),
                Vector3::new(gx, yr, surface_z + 0.014),
                Vector3::new(px, yl, surface_z + 0.028),
                Vector3::new(px, yr, surface_z + 0.028),
            )
        }
        ClothFoldAxis::FoldAlongY => {
            // Mobile Valet facing +Y onto bed: mob_left owns -X, mob_right owns +X; fold far (+Y) onto near (-Y).
            let inset_x = (0.012f64).min(0.18 * span_x);
            let inset_y = (0.008f64).min(0.18 * span_y);
            let xl = min_x + inset_x;
            let xr = max_x - inset_x;
            let y_far = max_y - inset_y;
            let y_near = min_y + (0.014f64).min(0.22 * span_y);
            (
                Vector3::new(xl, y_far, surface_z + 0.0185),
                Vector3::new(xr, y_far, surface_z + 0.0185),
                Vector3::new(xl, y_near, surface_z + 0.028),
                Vector3::new(xr, y_near, surface_z + 0.028),
            )
        }
    };

    Ok(DetectedCloth3D {
        axis,
        min_xy: [min_x, min_y],
        max_xy: [max_x, max_y],
        center: Vector3::new(cx, cy, surface_z),
        surface_z,
        span_x,
        span_y,
        grasp_left,
        grasp_right,
        place_left,
        place_right,
        mask_pixels: cloth_pts.len(),
    })
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let iy0 = a[0].max(b[0]);
    let ix0 = a[1].max(b[1]);
    let iy1 = a[2].min(b[2]);
    let ix1 = a[3].min(b[3]);
    let inter = (iy1 - iy0).max(0.0) * (ix1 - ix0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}

/// Pure RGB-D flat-object SoM detector for thin cloths (`kitchen_towel`, `bed_shirt`, `bed_blanket`)
/// and flat coasters (`kitchen_serve_coaster`, `nightstand_coaster`) that sit `< 13 mm` above a plane.
#[allow(clippy::too_many_arguments)]
pub fn detect_flat_surface_som(
    frame: &RgbdFrame,
    robot_spheres: &[(Vector3<f64>, f64)],
    surface_z: f64,
    roi_xy_min: [f64; 2],
    roi_xy_max: [f64; 2],
    existing_3d: &[SoMDetection],
    min_color_dist: f64,
    max_span_m: f64,
) -> Vec<SoMDetection> {
    let keep = non_robot_roi_mask(
        frame,
        robot_spheres,
        0.028,
        roi_xy_min,
        roi_xy_max,
        surface_z - 0.014,
        surface_z + 0.022,
    );

    // 1. Dominant supporting-surface RGB from median of all flat pixels in ROI
    let mut surf_rgb = [Vec::new(), Vec::new(), Vec::new()];
    for (i, &ok) in keep.iter().enumerate() {
        if !ok {
            continue;
        }
        let o = i * 3;
        surf_rgb[0].push(frame.rgb[o] as f64);
        surf_rgb[1].push(frame.rgb[o + 1] as f64);
        surf_rgb[2].push(frame.rgb[o + 2] as f64);
    }
    let Some(bg_rgb) = median_rgb(&mut surf_rgb) else {
        return Vec::new();
    };

    // 2. Bin contrasting flat pixels onto a 10 mm world XY grid with per-cell mean RGB
    //    so touching differently-colored flat objects (e.g. coaster + linen towel) stay separate!
    let cell = 0.010f64;
    let x0 = roi_xy_min[0];
    let y0 = roi_xy_min[1];
    let gx_n = ((roi_xy_max[0] - x0) / cell).ceil().max(1.0) as usize;
    let gy_n = ((roi_xy_max[1] - y0) / cell).ceil().max(1.0) as usize;
    let mut bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); gx_n * gy_n];
    let mut rgb_sum: Vec<[f64; 3]> = vec![[0.0; 3]; gx_n * gy_n];

    for (i, &ok) in keep.iter().enumerate() {
        if !ok {
            continue;
        }
        let o = i * 3;
        let px = [frame.rgb[o] as f64, frame.rgb[o + 1] as f64, frame.rgb[o + 2] as f64];
        if shadow_invariant_color_dist(px, bg_rgb) < min_color_dist {
            continue;
        }
        let p = frame.points_world[i];
        let ix = ((p[0] - x0) / cell) as isize;
        let iy = ((p[1] - y0) / cell) as isize;
        if ix >= 0 && (ix as usize) < gx_n && iy >= 0 && (iy as usize) < gy_n {
            let bidx = (iy as usize) * gx_n + (ix as usize);
            bins[bidx].push(p);
            rgb_sum[bidx][0] += px[0];
            rgb_sum[bidx][1] += px[1];
            rgb_sum[bidx][2] += px[2];
        }
    }

    let cell_rgb = |bidx: usize| -> [f64; 3] {
        let n = bins[bidx].len().max(1) as f64;
        [rgb_sum[bidx][0] / n, rgb_sum[bidx][1] / n, rgb_sum[bidx][2] / n]
    };

    let mut visited = vec![false; gx_n * gy_n];
    let mut out = Vec::new();
    for iy in 0..gy_n {
        for ix in 0..gx_n {
            let idx = iy * gx_n + ix;
            if visited[idx] || bins[idx].is_empty() {
                continue;
            }
            let mut q = VecDeque::new();
            let mut pts = Vec::new();
            let mut sum_col = [0.0f64; 3];
            q.push_back((ix, iy));
            visited[idx] = true;
            while let Some((cx, cy)) = q.pop_front() {
                let cidx = cy * gx_n + cx;
                let c_col = cell_rgb(cidx);
                pts.extend_from_slice(&bins[cidx]);
                sum_col[0] += rgb_sum[cidx][0];
                sum_col[1] += rgb_sum[cidx][1];
                sum_col[2] += rgb_sum[cidx][2];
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
                                let n_col = cell_rgb(nidx);
                                let dc = ((c_col[0] - n_col[0]).powi(2)
                                    + (c_col[1] - n_col[1]).powi(2)
                                    + (c_col[2] - n_col[2]).powi(2))
                                .sqrt();
                                if dc < 26.0 {
                                    visited[nidx] = true;
                                    q.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }
            }
            if pts.len() < 24 {
                continue;
            }
            // Skip dark achromatic built-in counter/sink/stove glass fixtures (low brightness & near-gray chroma)
            // while keeping all real colored/bright cloths, mats, and coasters!
            let inv_n = 1.0 / (pts.len() as f64);
            let mr = sum_col[0] * inv_n;
            let mg = sum_col[1] * inv_n;
            let mb = sum_col[2] * inv_n;
            let luma = 0.299 * mr + 0.587 * mg + 0.114 * mb;
            let chroma_span = mr.max(mg).max(mb) - mr.min(mg).min(mb);
            if luma < 145.0 && chroma_span < 24.0 {
                continue;
            }
            let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
            let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
            let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let sx = (pct(&xs, 97) - pct(&xs, 3)).max(0.01);
            let sy = (pct(&ys, 97) - pct(&ys, 3)).max(0.01);
            let sz = (pct(&zs, 95) - surface_z).clamp(0.004, 0.03);
            if sx < 0.040 || sy < 0.040 || sx > max_span_m || sy > max_span_m {
                continue;
            }
            let cx = 0.5 * (pct(&xs, 3) + pct(&xs, 97));
            let cy = 0.5 * (pct(&ys, 3) + pct(&ys, 97));
            let cz = surface_z + 0.5 * sz;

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
            if (ymax - ymin) < 10.0 || (xmax - xmin) < 10.0 {
                continue;
            }
            let cand_box = [ymin.round(), xmin.round(), ymax.round(), xmax.round()];

            // Skip duplicates already covered by a 3D height cluster
            let overlaps_3d = existing_3d.iter().any(|e| {
                if box_iou(cand_box, e.box_yxyx) > 0.25 {
                    return true;
                }
                let d_xy = ((cx - e.center_xyz_m[0]).powi(2) + (cy - e.center_xyz_m[1]).powi(2)).sqrt();
                let e_rad = 0.5 * (e.size_cm[0].max(e.size_cm[1]) / 100.0) + 0.020;
                d_xy < e_rad
            });
            if overlaps_3d {
                continue;
            }

            out.push(SoMDetection {
                id: 0,
                box_yxyx: cand_box,
                center_xyz_m: [
                    (cx * 1000.0).round() / 1000.0,
                    (cy * 1000.0).round() / 1000.0,
                    (cz * 1000.0).round() / 1000.0,
                ],
                size_cm: [(sx * 100.0).round(), (sy * 100.0).round(), (sz * 100.0).round().max(1.0)],
                mean_rgb: [mr.round().clamp(0.0, 255.0) as u8, mg.round().clamp(0.0, 255.0) as u8, mb.round().clamp(0.0, 255.0) as u8],
            });
        }
    }
    out
}
