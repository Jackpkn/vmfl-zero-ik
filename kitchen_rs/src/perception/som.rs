//! 3D Voxel Connected-Component Set-of-Mark (SoM) Clustering & Annotated PNG Overlay.

use crate::perception::projection::{non_arm_mask, project_world_to_norm_uv};
use crate::render::engine::RgbdFrame;
use crate::scene::config::{COUNTER_X_MAX, COUNTER_X_MIN, COUNTER_Y_MAX, COUNTER_Y_MIN};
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
}

pub fn extract_som_detections(
    frame: &RgbdFrame,
    all_link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
) -> Vec<SoMDetection> {
    let keep = non_arm_mask(frame, all_link_spheres, 0.026);
    let cell = 0.014f64;
    let x0 = COUNTER_X_MIN + 0.02;
    let y0 = COUNTER_Y_MIN + 0.02;
    let gx_n = ((COUNTER_X_MAX - x0) / cell).ceil() as usize;
    let gy_n = ((COUNTER_Y_MAX - y0) / cell).ceil() as usize;
    let mut bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); gx_n * gy_n];

    for (i, &ok) in keep.iter().enumerate() {
        if !ok {
            continue;
        }
        let p = frame.points_world[i];
        if p[2] < table_z + 0.013 || p[2] > table_z + 0.34 {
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
            if pts.len() >= 14 {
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
        if sx > 0.34 || sy > 0.34 {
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
            box_yxyx: [box_yxyx[0].round(), box_yxyx[1].round(), box_yxyx[2].round(), box_yxyx[3].round()],
            center_xyz_m,
            size_cm,
        })
        .collect()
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
