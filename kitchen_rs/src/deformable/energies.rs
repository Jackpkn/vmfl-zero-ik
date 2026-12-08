//! Analytical NeDO Incremental Potential Gradients + Von Mises Plasticity.
//!
//! Direct Rust translation of `nedo/energy/kernels.py`, `nedo/energy/tet.py`, and
//! `nedo/energy/contact.py` (Apache 2.0):
//! - Implicit Euler inertia + gravity (Z-up)
//! - StVK triangle membrane stretching with C1 determinant clamp
//! - Exact 4-vertex dihedral hinge bending gradient
//! - Volumetric Stable Neo-Hookean tetrahedral elasticity + Von Mises plastic yield
//! - Smooth C1 barrier contact potential & regularized Coulomb friction

use crate::deformable::contact::{RigidCollider, triangle_closest_point};
use crate::deformable::mesh::{DeformableBody, DeformableKind};
use nalgebra::{Matrix3, Vector3};

pub const GRAVITY_Z: f32 = 9.81;

/// Smooth quadratic contact barrier matching `contact_potential` in `nedo/energy/contact.py`.
#[inline]
pub fn contact_potential_load(distance: f32, radius: f32, stiffness: f32) -> f32 {
    let pen = (radius - distance).max(0.0);
    if pen <= 0.0 {
        0.0
    } else {
        stiffness * (pen / radius.max(1e-6)) * pen
    }
}

/// Smooth C1 Coulomb friction gradient matching `friction_work` in `nedo/energy/contact.py`.
#[inline]
pub fn friction_gradient(rel_disp: Vector3<f32>, normal: Vector3<f32>, load: f32, eps: f32) -> Vector3<f32> {
    if load <= 0.0 {
        return Vector3::zeros();
    }
    let tangent = rel_disp - normal * rel_disp.dot(&normal);
    let dist = tangent.norm();
    if dist <= 1e-10 {
        return Vector3::zeros();
    }
    let ratio = (dist / eps.max(1e-7)).min(1.0);
    let deriv = if dist < eps {
        load * ratio * (2.0 - ratio)
    } else {
        load
    };
    let mut g = (tangent / dist) * deriv;
    g -= normal * g.dot(&normal);
    g
}

/// Computes the exact analytical incremental potential gradient `dE/dx` for `body` at `candidate`.
pub fn compute_total_gradient(
    body: &DeformableBody,
    candidate: &[[f32; 3]],
    inertial: &[[f32; 3]],
    dt: f32,
    colliders: &[RigidCollider],
    vt_pairs: &[(u32, u32)],
    grad_out: &mut [[f32; 3]],
) {
    let n = body.pos.len();
    let inv_dt2 = 1.0 / (dt * dt).max(1e-10);
    let mat = &body.material;
    let fric_eps = 0.01 * dt;

    // 1. Inertia + Gravity + Rigid Body Contact & Friction
    for i in 0..n {
        let xi = Vector3::from(candidate[i]);
        let x_in = Vector3::from(inertial[i]);
        let x_cur = Vector3::from(body.pos[i]);
        let m = body.mass[i];

        let mut g = (xi - x_in) * (m * inv_dt2);
        g.z += GRAVITY_Z * m;

        if !body.pinned[i] {
            for col in colliders {
                if let Some((dist, normal, body_disp)) = col.signed_distance(xi) {
                    let load = contact_potential_load(dist, mat.body_contact_radius, mat.body_contact_stiffness);
                    if load > 0.0 {
                        g -= normal * load;
                        let rel = (xi - x_cur) - body_disp;
                        g += friction_gradient(rel, normal, mat.friction * load, fric_eps);
                    }
                }
            }
        }
        grad_out[i] = [g.x, g.y, g.z];
    }

    // 2. Cloth Membrane Stretching + Dihedral Bending
    if body.kind == DeformableKind::Cloth {
        let mu = mat.tri_ke;
        let bulk = mat.tri_ka + mat.tri_ke;
        let slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;

        for (f_idx, &[i0, i1, i2]) in body.faces.iter().enumerate() {
            let p0 = Vector3::from(candidate[i0 as usize]);
            let a = Vector3::from(candidate[i1 as usize]) - p0;
            let b = Vector3::from(candidate[i2 as usize]) - p0;
            let [dm00, dm10, dm01, dm11] = body.dm_inv_2x2[f_idx];
            let area = body.face_area[f_idx];

            let f0 = a * dm00 + b * dm10;
            let f1 = a * dm01 + b * dm11;
            let cross = f0.cross(&f1);
            let det = cross.dot(&cross);
            let ratio = det.max(1e-20).sqrt();
            let deriv = if det < 1e-20 {
                slope
            } else {
                (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
            };
            let p_col0 = (f0 * mu + f1.cross(&cross) * (2.0 * deriv)) * area;
            let p_col1 = (f1 * mu + cross.cross(&f0) * (2.0 * deriv)) * area;
            let g1 = p_col0 * dm00 + p_col1 * dm01;
            let g2 = p_col0 * dm10 + p_col1 * dm11;
            let g0 = -(g1 + g2);

            add_g(grad_out, i0 as usize, g0);
            add_g(grad_out, i1 as usize, g1);
            add_g(grad_out, i2 as usize, g2);
        }

        for (h_idx, &[h0, h1, h2, h3]) in body.hinges.iter().enumerate() {
            let x0 = Vector3::from(candidate[h0 as usize]);
            let x1 = Vector3::from(candidate[h1 as usize]);
            let x2 = Vector3::from(candidate[h2 as usize]);
            let x3 = Vector3::from(candidate[h3 as usize]);
            let (gi, gj, gk, gl) = dihedral_bending_grad(x0, x1, x2, x3, body.bending_weight[h_idx]);
            add_g(grad_out, h0 as usize, gi);
            add_g(grad_out, h1 as usize, gj);
            add_g(grad_out, h2 as usize, gk);
            add_g(grad_out, h3 as usize, gl);
        }

        // Cloth self-contact VT repulsion & friction
        if mat.cloth_contact_stiffness > 0.0 {
            for &(v_id, f_id) in vt_pairs {
                let f = body.faces[f_id as usize];
                let pv = Vector3::from(candidate[v_id as usize]);
                let pa = Vector3::from(candidate[f[0] as usize]);
                let pb = Vector3::from(candidate[f[1] as usize]);
                let pc = Vector3::from(candidate[f[2] as usize]);
                let (closest, bary) = triangle_closest_point(pa, pb, pc, pv);
                let sep = pv - closest;
                let dist = sep.norm();
                if dist > 1e-7 && dist < mat.cloth_contact_radius {
                    let normal = sep / dist;
                    let load = contact_potential_load(dist, mat.cloth_contact_radius, mat.cloth_contact_stiffness);
                    let w = [1.0f32, -bary.x, -bary.y, -bary.z];
                    let ids = [v_id as usize, f[0] as usize, f[1] as usize, f[2] as usize];
                    let mut rel = Vector3::zeros();
                    for c in 0..4 {
                        rel += (Vector3::from(candidate[ids[c]]) - Vector3::from(body.pos[ids[c]])) * w[c];
                    }
                    let slip_g = friction_gradient(rel, normal, mat.friction * 0.45 * load, fric_eps);
                    let force = slip_g - normal * load;
                    for c in 0..4 {
                        add_g(grad_out, ids[c], force * w[c]);
                    }
                }
            }
        }
    }

    // 3. Volumetric Stable Neo-Hookean Tetrahedra (matching `nedo/energy/tet.py`)
    if !body.tets.is_empty() {
        let (mu, lam) = mat.lame();
        for (t_idx, &[i, j, k, l]) in body.tets.iter().enumerate() {
            let pi = Vector3::from(candidate[i as usize]);
            let dm = body.tet_dm_inv[t_idx];
            let ds = Matrix3::from_columns(&[
                Vector3::from(candidate[j as usize]) - pi,
                Vector3::from(candidate[k as usize]) - pi,
                Vector3::from(candidate[l as usize]) - pi,
            ]);
            let f = ds * dm;
            let f0 = f.column(0).into_owned();
            let f1 = f.column(1).into_owned();
            let f2 = f.column(2).into_owned();
            let c0 = f1.cross(&f2);
            let c1 = f2.cross(&f0);
            let c2 = f0.cross(&f1);
            let pressure = lam * (f0.dot(&c0) - 1.0 - mu / lam);
            let stress = Matrix3::from_columns(&[
                f0 * mu + c0 * pressure,
                f1 * mu + c1 * pressure,
                f2 * mu + c2 * pressure,
            ]);
            let h = stress * dm.transpose() * body.tet_volume[t_idx];
            let gj = h.column(0).into_owned();
            let gk = h.column(1).into_owned();
            let gl = h.column(2).into_owned();
            add_g(grad_out, i as usize, -(gj + gk + gl));
            add_g(grad_out, j as usize, gj);
            add_g(grad_out, k as usize, gk);
            add_g(grad_out, l as usize, gl);
        }
    }
}

/// Von Mises / multiplicative plastic yield relaxation for kneadable pastry dough:
/// when a tetrahedron's deviatoric deformation exceeds `plastic_yield_strain`, gently blends its
/// rest-shape `Dm^-1` toward the current deformed shape while preserving volume!
pub fn apply_tet_plasticity(body: &mut DeformableBody) {
    if body.kind != DeformableKind::PlasticTet || body.material.plastic_yield_strain <= 0.0 {
        return;
    }
    let yield_lim = body.material.plastic_yield_strain;
    let alpha = body.material.plastic_relax_rate.clamp(0.0, 0.85);
    for (t_idx, &[i, j, k, l]) in body.tets.iter().enumerate() {
        let pi = Vector3::from(body.pos[i as usize]);
        let ds = Matrix3::from_columns(&[
            Vector3::from(body.pos[j as usize]) - pi,
            Vector3::from(body.pos[k as usize]) - pi,
            Vector3::from(body.pos[l as usize]) - pi,
        ]);
        let det_ds = ds.determinant();
        if det_ds <= 1e-8 {
            continue;
        }
        let f = ds * body.tet_dm_inv[t_idx];
        let strain = (f - Matrix3::identity()).norm();
        if strain > yield_lim {
            // Volume-preserving blend of rest shape toward deformed shape!
            let j_det = f.determinant().clamp(0.35, 2.5);
            let iso_scale = j_det.powf(-1.0 / 3.0);
            let target_dm_inv = ds.try_inverse().map(|inv| inv * (1.0 / iso_scale));
            if let Some(t_inv) = target_dm_inv {
                let blended = body.tet_dm_inv[t_idx] * (1.0 - alpha) + t_inv * alpha;
                if blended.determinant().is_finite() && blended.determinant() > 1e-6 {
                    body.tet_dm_inv[t_idx] = blended;
                }
            }
        }
    }
}

#[inline]
fn add_g(out: &mut [[f32; 3]], idx: usize, v: Vector3<f32>) {
    out[idx][0] += v.x;
    out[idx][1] += v.y;
    out[idx][2] += v.z;
}

#[inline]
fn normal_deriv(n: Vector3<f32>, len: f32, g: Vector3<f32>) -> Vector3<f32> {
    (g - n * n.dot(&g)) / len
}

fn dihedral_bending_grad(
    x0: Vector3<f32>,
    x1: Vector3<f32>,
    x2: Vector3<f32>,
    x3: Vector3<f32>,
    weight: f32,
) -> (Vector3<f32>, Vector3<f32>, Vector3<f32>, Vector3<f32>) {
    let a = x2 - x0;
    let b = x3 - x0;
    let c = x3 - x1;
    let d = x2 - x1;
    let first = a.cross(&b);
    let second = c.cross(&d);
    let edge = x3 - x2;
    let al = first.norm();
    let bl = second.norm();
    let el = edge.norm();
    if al < 1e-6 || bl < 1e-6 || el < 1e-6 {
        return (Vector3::zeros(), Vector3::zeros(), Vector3::zeros(), Vector3::zeros());
    }
    let n1 = first / al;
    let n2 = second / bl;
    let tangent = edge / el;
    let cross = n1.cross(&n2);
    let cosine = n1.dot(&n2);
    let sine = tangent.dot(&cross);
    let angle = sine.atan2(cosine);
    let scale = weight * angle / (cosine * cosine + sine * sine).max(1e-9);
    let dc = -sine * scale;
    let ds = cosine * scale;

    let g1 = normal_deriv(n1, al, n2 * dc + n2.cross(&tangent) * ds);
    let g2 = normal_deriv(n2, bl, n1 * dc + tangent.cross(&n1) * ds);
    let ge = normal_deriv(tangent, el, cross * ds);
    let ga = b.cross(&g1);
    let gb = g1.cross(&a);
    let gc = d.cross(&g2);
    let gd = g2.cross(&c);
    (-(ga + gb), -(gc + gd), ga + gd - ge, gb + gc + ge)
}
