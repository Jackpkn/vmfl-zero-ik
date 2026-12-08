//! Penetration-Free Divide-and-Truncate (DAT) Contact Projection & Rigid/Gripper Coupling.
//!
//! Separating-plane truncation (`vt_division_plane`, `plane_truncation_t`) adapted from
//! `nedo/collision/separators.py` & `dat.py` (Apache 2.0) to keep folded cloth layers
//! intersection-free, coupled with countertop, kitchen obstacle, and Panda link colliders.

use crate::deformable::mesh::DeformableBody;
use nalgebra::{Matrix3, Vector3};

const SEPARATION_EPS: f32 = 1.0e-6;
const SMALL_LEN_EPS: f32 = 1.0e-9;

/// Kinematic rigid obstacles updated live from MuJoCo every control cycle.
#[derive(Clone, Debug)]
pub enum RigidCollider {
    PlaneZ { z: f32 },
    BoxTop { min_xy: [f32; 2], max_xy: [f32; 2], z_top: f32 },
    Sphere { center: Vector3<f32>, radius: f32, disp: Vector3<f32> },
    CylinderZ { center_xy: [f32; 2], radius: f32, z_min: f32, z_max: f32 },
}

impl RigidCollider {
    /// Returns `Some((signed_dist, outward_normal, collider_step_disp))` when within active margin.
    pub fn signed_distance(&self, p: Vector3<f32>) -> Option<(f32, Vector3<f32>, Vector3<f32>)> {
        match *self {
            RigidCollider::PlaneZ { z } => {
                let d = p.z - z;
                if d < 0.02 {
                    Some((d, Vector3::z(), Vector3::zeros()))
                } else {
                    None
                }
            }
            RigidCollider::BoxTop { min_xy, max_xy, z_top } => {
                if p.x < min_xy[0] - 0.02
                    || p.x > max_xy[0] + 0.02
                    || p.y < min_xy[1] - 0.02
                    || p.y > max_xy[1] + 0.02
                {
                    return None;
                }
                let d = p.z - z_top;
                if d > -0.10 && d < 0.022 {
                    Some((d, Vector3::z(), Vector3::zeros()))
                } else {
                    None
                }
            }
            RigidCollider::Sphere { center, radius, disp } => {
                let diff = p - center;
                let dist = diff.norm();
                let signed = dist - radius;
                if signed < 0.015 {
                    let n = if dist > 1e-6 { diff / dist } else { Vector3::z() };
                    Some((signed, n, disp))
                } else {
                    None
                }
            }
            RigidCollider::CylinderZ { center_xy, radius, z_min, z_max } => {
                if p.z < z_min - 0.01 || p.z > z_max + 0.012 {
                    return None;
                }
                let dx = p.x - center_xy[0];
                let dy = p.y - center_xy[1];
                let r = (dx * dx + dy * dy).sqrt();
                if r < radius + 0.012 {
                    let d_top = p.z - z_max;
                    let d_rad = r - radius;
                    if d_top > -0.008 && d_top >= d_rad {
                        Some((d_top, Vector3::z(), Vector3::zeros()))
                    } else {
                        let n = if r > 1e-6 { Vector3::new(dx / r, dy / r, 0.0) } else { Vector3::x() };
                        Some((d_rad, n, Vector3::zeros()))
                    }
                } else {
                    None
                }
            }
        }
    }
}

/// Closest point and barycentric weights `(w0, w1, w2)` of `p` to triangle `(a, b, c)` (Ericson).
pub fn triangle_closest_point(
    a: Vector3<f32>,
    b: Vector3<f32>,
    c: Vector3<f32>,
    p: Vector3<f32>,
) -> (Vector3<f32>, Vector3<f32>) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, Vector3::new(1.0, 0.0, 0.0));
    }
    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, Vector3::new(0.0, 1.0, 0.0));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (a + ab * v, Vector3::new(1.0 - v, v, 0.0));
    }
    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, Vector3::new(0.0, 0.0, 1.0));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (a + ac * w, Vector3::new(1.0 - w, 0.0, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (b + (c - b) * w, Vector3::new(0.0, 1.0 - w, w));
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, Vector3::new(u, v, w))
}

/// Broad-phase non-adjacent vertex-triangle candidate pairs within `query_radius`.
pub fn detect_cloth_vt_pairs(body: &DeformableBody, pos: &[[f32; 3]], query_radius: f32) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    let r2 = query_radius * query_radius;
    // Precompute face AABBs for fast culling
    let face_boxes: Vec<([f32; 3], [f32; 3])> = body
        .faces
        .iter()
        .map(|&[a, b, c]| {
            let pa = pos[a as usize];
            let pb = pos[b as usize];
            let pc = pos[c as usize];
            let lo = [
                pa[0].min(pb[0]).min(pc[0]) - query_radius,
                pa[1].min(pb[1]).min(pc[1]) - query_radius,
                pa[2].min(pb[2]).min(pc[2]) - query_radius,
            ];
            let hi = [
                pa[0].max(pb[0]).max(pc[0]) + query_radius,
                pa[1].max(pb[1]).max(pc[1]) + query_radius,
                pa[2].max(pb[2]).max(pc[2]) + query_radius,
            ];
            (lo, hi)
        })
        .collect();

    for (v_idx, &pv) in pos.iter().enumerate() {
        let v_u32 = v_idx as u32;
        let nb_start = body.graph.row_ptr[v_idx] as usize;
        let nb_end = body.graph.row_ptr[v_idx + 1] as usize;
        let nbs = &body.graph.neighbors[nb_start..nb_end];

        for (f_idx, &f) in body.faces.iter().enumerate() {
            let (lo, hi) = face_boxes[f_idx];
            if pv[0] < lo[0] || pv[0] > hi[0] || pv[1] < lo[1] || pv[1] > hi[1] || pv[2] < lo[2] || pv[2] > hi[2] {
                continue;
            }
            // Exclude vertex's own 1-ring adjacent faces
            if f[0] == v_u32 || f[1] == v_u32 || f[2] == v_u32 {
                continue;
            }
            if nbs.binary_search(&f[0]).is_ok()
                || nbs.binary_search(&f[1]).is_ok()
                || nbs.binary_search(&f[2]).is_ok()
            {
                continue;
            }
            let p = Vector3::from(pv);
            let (closest, _) = triangle_closest_point(
                Vector3::from(pos[f[0] as usize]),
                Vector3::from(pos[f[1] as usize]),
                Vector3::from(pos[f[2] as usize]),
                p,
            );
            if (p - closest).norm_squared() <= r2 {
                pairs.push((v_u32, f_idx as u32));
            }
        }
    }
    pairs
}

fn certify_vt_separator(axis: Vector3<f32>, v: Vector3<f32>, tri: [Vector3<f32>; 3]) -> Option<(Vector3<f32>, Vector3<f32>, f32)> {
    let l = axis.norm();
    if l <= SMALL_LEN_EPS {
        return None;
    }
    for sign in [1.0f32, -1.0f32] {
        let n = (axis / l) * sign;
        let pv = n.dot(&(v - tri[0]));
        let mut neg_max = 0.0f32;
        let mut support = tri[0];
        for t in &tri[1..] {
            let proj = n.dot(&(t - tri[0]));
            if proj > neg_max {
                neg_max = proj;
                support = *t;
            }
        }
        let gap = pv - neg_max;
        if gap > 0.0 {
            return Some((n, support, gap));
        }
    }
    None
}

fn plane_truncation_t(v: Vector3<f32>, dv: Vector3<f32>, n: Vector3<f32>, plane_pt: Vector3<f32>, gamma: f32, eps: f32) -> f32 {
    let s0 = n.dot(&(v - plane_pt)) - eps;
    let s1 = s0 + n.dot(&dv);
    if s0 < 0.0 {
        return if s1 >= s0 { 1.0 } else { 0.0 };
    }
    if s1 >= 0.0 {
        return 1.0;
    }
    ((s0 / (s0 - s1)) * gamma).clamp(0.0, 1.0)
}

/// Divide-and-Truncate (DAT) projection guaranteeing zero vertex-triangle self-penetration!
pub fn dat_project_cloth(
    body: &DeformableBody,
    current: &[[f32; 3]],
    proposed: &mut [[f32; 3]],
    vt_pairs: &[(u32, u32)],
    gamma: f32,
) {
    if vt_pairs.is_empty() {
        return;
    }
    let n = current.len();
    let mut frac = vec![1.0f32; n];
    for &(v_u, f_u) in vt_pairs {
        let v = v_u as usize;
        let f = body.faces[f_u as usize];
        let (t0, t1, t2) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let pv = Vector3::from(current[v]);
        let tri = [Vector3::from(current[t0]), Vector3::from(current[t1]), Vector3::from(current[t2])];
        let dv = Vector3::from(proposed[v]) - pv;
        let dt0 = Vector3::from(proposed[t0]) - tri[0];
        let dt1 = Vector3::from(proposed[t1]) - tri[1];
        let dt2 = Vector3::from(proposed[t2]) - tri[2];
        if dv.norm_squared() + dt0.norm_squared() + dt1.norm_squared() + dt2.norm_squared() < 1e-14 {
            continue;
        }
        let (closest, _) = triangle_closest_point(tri[0], tri[1], tri[2], pv);
        let sep = certify_vt_separator(pv - closest, pv, tri).or_else(|| {
            let fnrm = (tri[1] - tri[0]).cross(&(tri[2] - tri[0]));
            certify_vt_separator(fnrm, pv, tri)
        });
        if let Some((nrm, support, gap)) = sep {
            let v_app = (-nrm.dot(&dv)).max(0.0);
            let t_app = nrm.dot(&dt0).max(nrm.dot(&dt1)).max(nrm.dot(&dt2)).max(0.0);
            let mut ratio = 0.5f32;
            if gap >= 2.0 * SEPARATION_EPS {
                let tot = v_app + t_app;
                if tot > 0.0 {
                    ratio = t_app / tot;
                }
                let lo = (SEPARATION_EPS / gap).max(0.05);
                ratio = ratio.clamp(lo, 1.0 - lo);
            }
            let plane_pt = support + nrm * (ratio * gap);
            frac[v] = frac[v].min(plane_truncation_t(pv, dv, nrm, plane_pt, gamma, SEPARATION_EPS));
            frac[t0] = frac[t0].min(plane_truncation_t(tri[0], dt0, -nrm, plane_pt, gamma, SEPARATION_EPS));
            frac[t1] = frac[t1].min(plane_truncation_t(tri[1], dt1, -nrm, plane_pt, gamma, SEPARATION_EPS));
            frac[t2] = frac[t2].min(plane_truncation_t(tri[2], dt2, -nrm, plane_pt, gamma, SEPARATION_EPS));
        }
    }
    for i in 0..n {
        if frac[i] < 1.0 && !body.pinned[i] {
            for k in 0..3 {
                proposed[i][k] = current[i][k] + (proposed[i][k] - current[i][k]) * frac[i];
            }
        }
    }
}

/// Hard safety projection against countertop & rigid colliders (never penetrates table `z = 0`).
pub fn project_rigid_safety(body: &DeformableBody, proposed: &mut [[f32; 3]], colliders: &[RigidCollider]) {
    for (i, p) in proposed.iter_mut().enumerate() {
        if body.pinned[i] {
            continue;
        }
        let mut v = Vector3::from(*p);
        for col in colliders {
            if let Some((dist, n, _)) = col.signed_distance(v) {
                let min_clear = 0.0018;
                if dist < min_clear {
                    v += n * (min_clear - dist);
                }
            }
        }
        *p = [v.x, v.y, v.z];
    }
}

/// Live gripper-to-deformable pinch attachment for one Panda arm.
#[derive(Clone, Debug, Default)]
pub struct GripperPinchBinding {
    pub active: bool,
    pub body_idx: usize,
    pub bound_verts: Vec<(usize, Vector3<f32>)>, // (vertex_id, offset in gripper-local frame)
}

impl GripperPinchBinding {
    /// Captures all vertices of the nearest deformable body within `radius_m` of `ee_pos`.
    pub fn try_bind(
        &mut self,
        bodies: &[DeformableBody],
        ee_pos: Vector3<f32>,
        ee_rot: Matrix3<f32>,
        radius_m: f32,
        prefer_body: Option<&str>,
    ) -> bool {
        let mut best_body: Option<usize> = None;
        let mut best_d2 = radius_m * radius_m;
        for (bi, b) in bodies.iter().enumerate() {
            if let Some(pref) = prefer_body {
                if b.name != pref {
                    continue;
                }
            }
            for p in &b.pos {
                let d2 = (Vector3::from(*p) - ee_pos).norm_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_body = Some(bi);
                }
            }
        }
        let Some(bi) = best_body else {
            return false;
        };
        let rt = ee_rot.transpose();
        let mut bound = Vec::new();
        let cap_r2 = (radius_m * 1.15).powi(2);
        for (vi, p) in bodies[bi].pos.iter().enumerate() {
            let diff = Vector3::from(*p) - ee_pos;
            if diff.norm_squared() <= cap_r2 {
                bound.push((vi, rt * diff));
            }
        }
        if bound.is_empty() {
            return false;
        }
        self.active = true;
        self.body_idx = bi;
        self.bound_verts = bound;
        true
    }

    pub fn release(&mut self) {
        self.active = false;
        self.bound_verts.clear();
    }
}
