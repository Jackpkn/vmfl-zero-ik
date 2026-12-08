//! 6-DoF RGB-D Grasp & Placement Affordance Synthesis + Free Countertop Slot Finder.

use crate::control::impedance::orthonormal_grasp_frame;
use crate::control::types::GraspPose6D;
use crate::perception::projection::non_arm_mask;
use crate::render::engine::RgbdFrame;
use anyhow::{Result, bail};
use nalgebra::{Matrix3, Vector3};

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

pub fn find_free_placement_slot(
    frame: &RgbdFrame,
    all_link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
) -> Vector3<f64> {
    let keep = non_arm_mask(frame, all_link_spheres, 0.026);
    let mut occ_xy = Vec::new();
    for (i, &ok) in keep.iter().enumerate() {
        if ok && frame.points_world[i][2] > table_z + 0.014 {
            occ_xy.push((frame.points_world[i][0], frame.points_world[i][1]));
        }
    }
    let mut best_p = Vector3::new(0.42, 0.10, table_z);
    let mut best_clr = -1.0f64;
    for ix in 0..14 {
        let x = 0.28 + (ix as f64) * 0.032;
        for iy in 0..24 {
            let y = -0.30 + (iy as f64) * 0.032;
            // Avoid the 2-burner induction stove glass plate
            if x > 0.31 && x < 0.65 && y < -0.20 {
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

/// Pure RGB-D 6-DoF grasp & flat-surface affordance synthesizer from a normalized `[0..1000]` 2D box.
/// Works on ANY calibrated camera across the entire apartment (kitchen, bed, nightstand, coffee table, or floor!).
pub fn synthesize_pose_from_box(
    frame: &RgbdFrame,
    box_yxyx: [f64; 4],
    affordance: &str,
    all_link_spheres: &[(Vector3<f64>, f64)],
    table_z: f64,
    direction_hint: Option<&str>,
    ref_rot: Option<&Matrix3<f64>>,
) -> Result<GraspPose6D> {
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
            if !frame.valid_mask[idx] {
                continue;
            }
            let p = frame.points_world[idx];
            if p[2] < table_z - 0.06 || p[2] > table_z + 0.55 {
                continue;
            }
            let mut hit_robot = false;
            for (c, r) in all_link_spheres {
                let rr = r + 0.025;
                let dx = p[0] - c.x;
                let dy = p[1] - c.y;
                let dz = p[2] - c.z;
                if dx * dx + dy * dy + dz * dz < rr * rr {
                    hit_robot = true;
                    break;
                }
            }
            if hit_robot {
                continue;
            }
            all_pts.push(p);
            if p[2] > table_z + 0.011 {
                fg_pts.push(p);
            }
        }
    }
    if all_pts.is_empty() {
        bail!("Empty depth crop inside box {:?}", box_yxyx);
    }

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
            let mut n_top_center = 0usize;
            for p in &fg_pts {
                if p[2] >= z_top - 0.015 && ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt() < 0.018 {
                    n_top_center += 1;
                }
            }
            if n_top_center < 6 && z_top > table_z + 0.04 {
                // Hollow ceramic mug opening -> release safely above rim!
                z_top + 0.032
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
            object_bottom_z: table_z,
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
    let mut all_zs: Vec<f64> = all_pts.iter().map(|p| p[2]).collect();
    all_zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let base_support_z = pct(&all_zs, 10).clamp(table_z, table_z + 0.015);
    let h_top = (z_top - base_support_z).max(0.012);

    // Center on top 16mm slice for tall vessels (avoids oblique camera side-wall bias!)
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
    let theta_min = 0.5 * (2.0 * cxy).atan2(cxx - cyy) + 0.5 * std::f64::consts::PI;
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
    } else if aspect > 1.22 {
        e_min
    } else {
        // Default pinch along X on cylindrical vessels so the perpendicular pour axis is +Y/-Y!
        Vector3::x()
    };

    let h_grasp = if affordance == "handle_pull" {
        if h_top >= 0.055 && h_top <= 0.080 {
            (h_top - 0.014).max(0.022)
        } else {
            (pct(&zs, 50) - base_support_z - 0.004).max(0.020)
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
        position: Vector3::new(cx, cy, base_support_z + h_grasp),
        rotation: rot,
        gripper_width_m: width_m,
        affordance_type: affordance.to_string(),
        object_top_z: z_top,
        object_bottom_z: base_support_z,
    })
}
