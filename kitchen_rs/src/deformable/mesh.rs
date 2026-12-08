//! Deformable Cloth & Volumetric Tetrahedral Mesh Builders for NeDO Kitchen Simulation.
//!
//! Constructs:
//! - Woven Linen Kitchen Towel (cloth triangle mesh + dihedral bending hinges + 2x2 rest Dm^-1)
//! - Squishable Elastic Dish Sponge (3D tetrahedral mesh + 3x3 rest Dm^-1)
//! - Kneadable Soft Plastic Pastry Dough (rounded 3D tetrahedral mesh with Von Mises plasticity)

use crate::deformable::network::{MeshGraphCsr, OptimizerHistory};
use nalgebra::{Matrix2, Matrix3, Vector3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeformableKind {
    Cloth,
    SoftTet,
    PlasticTet,
}

#[derive(Clone, Debug)]
pub struct DeformableMaterial {
    pub density: f32,
    pub tri_ke: f32,
    pub tri_ka: f32,
    pub edge_ke: f32,
    pub young_modulus: f32,
    pub poisson_ratio: f32,
    pub friction: f32,
    pub cloth_contact_radius: f32,
    pub cloth_contact_stiffness: f32,
    pub body_contact_radius: f32,
    pub body_contact_stiffness: f32,
    pub damping_rate: f32,
    pub plastic_yield_strain: f32,
    pub plastic_relax_rate: f32,
}

impl DeformableMaterial {
    pub fn linen_cloth() -> Self {
        // Tuned directly from official `examples/configs/franka.yaml`
        Self {
            density: 0.35,
            tri_ke: 22.0,
            tri_ka: 36.0,
            edge_ke: 0.0018,
            young_modulus: 0.0,
            poisson_ratio: 0.35,
            friction: 0.78,
            cloth_contact_radius: 0.0045,
            cloth_contact_stiffness: 260.0,
            body_contact_radius: 0.004,
            body_contact_stiffness: 850.0,
            damping_rate: 4.5,
            plastic_yield_strain: 0.0,
            plastic_relax_rate: 0.0,
        }
    }

    pub fn dish_sponge() -> Self {
        Self {
            density: 260.0,
            tri_ke: 0.0,
            tri_ka: 0.0,
            edge_ke: 0.0,
            young_modulus: 12_000.0,
            poisson_ratio: 0.32,
            friction: 0.85,
            cloth_contact_radius: 0.003,
            cloth_contact_stiffness: 0.0,
            body_contact_radius: 0.004,
            body_contact_stiffness: 1200.0,
            damping_rate: 8.0,
            plastic_yield_strain: 0.0,
            plastic_relax_rate: 0.0,
        }
    }

    pub fn pastry_dough() -> Self {
        Self {
            density: 920.0,
            tri_ke: 0.0,
            tri_ka: 0.0,
            edge_ke: 0.0,
            young_modulus: 16_000.0,
            poisson_ratio: 0.40,
            friction: 0.80,
            cloth_contact_radius: 0.003,
            cloth_contact_stiffness: 0.0,
            body_contact_radius: 0.004,
            body_contact_stiffness: 1200.0,
            damping_rate: 10.0,
            plastic_yield_strain: 0.08,
            plastic_relax_rate: 0.42,
        }
    }

    /// Lamé parameters `(mu, lambda_shifted)` matching `TetMaterial.lame` in `nedo/config.py`.
    pub fn lame(&self) -> (f32, f32) {
        let e = self.young_modulus;
        let nu = self.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        (mu, lam + mu)
    }
}

/// Renderable GPU-ready dynamic triangle soup passed into `SharedRenderSnapshot` for Metal PBR + RGB-D.
#[derive(Clone, Debug)]
pub struct DeformableRenderMesh {
    #[allow(dead_code)]
    pub name: String,
    pub vertices_p3_n3: Vec<f32>,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub style: f32,
}

#[derive(Clone, Debug)]
pub struct DeformableBody {
    pub name: String,
    pub kind: DeformableKind,
    pub material: DeformableMaterial,
    pub base_color: [f32; 4],
    pub pbr_style: f32,
    pub roughness: f32,

    #[allow(dead_code)]
    pub rest: Vec<[f32; 3]>,
    pub pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
    pub prev_vel: Vec<[f32; 3]>,
    pub mass: Vec<f32>,
    pub pinned: Vec<bool>,
    pub pin_targets: Vec<[f32; 3]>,

    // Surface / Cloth topology
    pub faces: Vec<[u32; 3]>,
    #[allow(dead_code)]
    pub edges: Vec<[u32; 2]>,
    pub dm_inv_2x2: Vec<[f32; 4]>, // [dm00, dm10, dm01, dm11] matching kernels.py
    pub face_area: Vec<f32>,
    pub hinges: Vec<[u32; 4]>,     // [opp0, opp1, shared0, shared1]
    pub bending_weight: Vec<f32>,

    // Volumetric tetrahedral topology (empty for cloth)
    pub tets: Vec<[u32; 4]>,
    pub tet_dm_inv: Vec<Matrix3<f32>>,
    pub tet_volume: Vec<f32>,

    // 1-ring graph & NeDO optimizer state
    pub graph: MeshGraphCsr,
    pub history: OptimizerHistory,
    pub grid_dims: Option<(usize, usize)>, // (nx, ny) for corner lookups on rectangular cloth
}

impl DeformableBody {
    /// Builds a woven rectangular kitchen cloth (`nx x ny` vertices) lying flat on the countertop.
    pub fn linen_towel(
        name: impl Into<String>,
        center_xy: [f32; 2],
        size_xy: [f32; 2],
        nx: usize,
        ny: usize,
        initial_scale: f32,
    ) -> Self {
        Self::cloth_sheet_at(
            name,
            center_xy,
            0.0028,
            size_xy,
            nx,
            ny,
            [0.76, 0.84, 0.78, 1.0], // Soft woven sage linen
            initial_scale,
        )
    }

    /// Builds a woven rectangular cloth garment/blanket (`nx x ny`) on any elevated horizontal surface.
    #[allow(clippy::too_many_arguments)]
    pub fn cloth_sheet_at(
        name: impl Into<String>,
        center_xy: [f32; 2],
        z_surface: f32,
        size_xy: [f32; 2],
        nx: usize,
        ny: usize,
        base_color: [f32; 4],
        initial_scale: f32,
    ) -> Self {
        let mat = DeformableMaterial::linen_cloth();
        let n_verts = nx * ny;
        let mut rest = Vec::with_capacity(n_verts);
        for iy in 0..ny {
            let fy = (iy as f32) / ((ny - 1) as f32) - 0.5;
            for ix in 0..nx {
                let fx = (ix as f32) / ((nx - 1) as f32) - 0.5;
                rest.push([
                    center_xy[0] + fx * size_xy[0],
                    center_xy[1] + fy * size_xy[1],
                    z_surface,
                ]);
            }
        }
        let mut faces = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let i00 = (iy * nx + ix) as u32;
                let i10 = (iy * nx + ix + 1) as u32;
                let i01 = ((iy + 1) * nx + ix) as u32;
                let i11 = ((iy + 1) * nx + ix + 1) as u32;
                // Alternating diagonal pattern prevents anisotropic cloth bias!
                if (ix + iy) % 2 == 0 {
                    faces.push([i00, i10, i11]);
                    faces.push([i00, i11, i01]);
                } else {
                    faces.push([i00, i10, i01]);
                    faces.push([i10, i11, i01]);
                }
            }
        }

        let mut dm_inv_2x2 = Vec::with_capacity(faces.len());
        let mut face_area = Vec::with_capacity(faces.len());
        let mut vertex_area = vec![0.0f32; n_verts];
        for &[i0, i1, i2] in &faces {
            let p0 = Vector3::from(rest[i0 as usize]);
            let p1 = Vector3::from(rest[i1 as usize]);
            let p2 = Vector3::from(rest[i2 as usize]);
            let first = p1 - p0;
            let second = p2 - p0;
            let cross = first.cross(&second);
            let area = 0.5 * cross.norm();
            face_area.push(area);
            vertex_area[i0 as usize] += area / 3.0;
            vertex_area[i1 as usize] += area / 3.0;
            vertex_area[i2 as usize] += area / 3.0;

            let b0 = first.normalize();
            let b1 = cross.normalize().cross(&b0).normalize();
            let dm = Matrix2::new(b0.dot(&first), b0.dot(&second), b1.dot(&first), b1.dot(&second));
            let inv = dm.try_inverse().unwrap_or_else(Matrix2::identity);
            dm_inv_2x2.push([inv[(0, 0)], inv[(1, 0)], inv[(0, 1)], inv[(1, 1)]]);
        }

        let (edges, hinges, bending_weight) = build_cloth_topology(&rest, &faces, mat.edge_ke);
        let mass: Vec<f32> = vertex_area.iter().map(|&a| (a * mat.density).max(1e-5)).collect();
        let graph = MeshGraphCsr::from_undirected_edges(n_verts, &edges);
        let pos = rest.clone();

        Self {
            name: name.into(),
            kind: DeformableKind::Cloth,
            material: mat,
            base_color,
            pbr_style: 9.0,
            roughness: 0.82,
            rest,
            pos: pos.clone(),
            vel: vec![[0.0; 3]; n_verts],
            prev_vel: vec![[0.0; 3]; n_verts],
            mass,
            pinned: vec![false; n_verts],
            pin_targets: pos,
            faces,
            edges,
            dm_inv_2x2,
            face_area,
            hinges,
            bending_weight,
            tets: Vec::new(),
            tet_dm_inv: Vec::new(),
            tet_volume: Vec::new(),
            graph,
            history: OptimizerHistory::zeros(n_verts, initial_scale),
            grid_dims: Some((nx, ny)),
        }
    }

    /// Builds a 3D tetrahedral soft/plastic body from a `(nx, ny, nz)` grid with optional spheroid shaping.
    #[allow(clippy::too_many_arguments)]
    pub fn tetrahedral_block(
        name: impl Into<String>,
        kind: DeformableKind,
        mat: DeformableMaterial,
        base_color: [f32; 4],
        center_xy: [f32; 2],
        size_xyz: [f32; 3],
        dims: [usize; 3],
        round_ellipsoid: bool,
        initial_scale: f32,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let n_verts = nx * ny * nz;
        let mut rest = Vec::with_capacity(n_verts);
        let idx3 = |ix: usize, iy: usize, iz: usize| -> u32 { ((iz * ny + iy) * nx + ix) as u32 };

        for iz in 0..nz {
            let fz = (iz as f32) / ((nz - 1) as f32);
            for iy in 0..ny {
                let fy = (iy as f32) / ((ny - 1) as f32) * 2.0 - 1.0;
                for ix in 0..nx {
                    let fx = (ix as f32) / ((nx - 1) as f32) * 2.0 - 1.0;
                    let (mut dx, mut dy, mut dz) = (fx * 0.5 * size_xyz[0], fy * 0.5 * size_xyz[1], fz * size_xyz[2]);
                    if round_ellipsoid {
                        // Smooth mound profile (flat bottom on counter, rounded dome top like real pastry dough!)
                        let r2 = fx * fx + fy * fy;
                        let shrink = 1.0 - 0.16 * fz * fz;
                        let dome = (1.0 - 0.34 * r2.min(1.0)).max(0.28);
                        dx *= shrink;
                        dy *= shrink;
                        dz *= dome;
                    }
                    rest.push([center_xy[0] + dx, center_xy[1] + dy, 0.002 + dz]);
                }
            }
        }

        // 5-tetrahedra Freudenthal-alternating cube decomposition (watertight & positive volume!)
        let mut tets = Vec::with_capacity((nx - 1) * (ny - 1) * (nz - 1) * 5);
        for iz in 0..(nz - 1) {
            for iy in 0..(ny - 1) {
                for ix in 0..(nx - 1) {
                    let v000 = idx3(ix, iy, iz);
                    let v100 = idx3(ix + 1, iy, iz);
                    let v010 = idx3(ix, iy + 1, iz);
                    let v110 = idx3(ix + 1, iy + 1, iz);
                    let v001 = idx3(ix, iy, iz + 1);
                    let v101 = idx3(ix + 1, iy, iz + 1);
                    let v011 = idx3(ix, iy + 1, iz + 1);
                    let v111 = idx3(ix + 1, iy + 1, iz + 1);

                    let cand = if (ix + iy + iz) % 2 == 0 {
                        [
                            [v000, v100, v110, v101],
                            [v000, v110, v010, v011],
                            [v000, v001, v101, v011],
                            [v111, v110, v101, v011],
                            [v000, v110, v101, v011],
                        ]
                    } else {
                        [
                            [v100, v110, v010, v111],
                            [v000, v100, v010, v001],
                            [v100, v101, v001, v111],
                            [v010, v001, v011, v111],
                            [v100, v010, v001, v111],
                        ]
                    };
                    for mut tet in cand {
                        let p0 = Vector3::from(rest[tet[0] as usize]);
                        let dm = Matrix3::from_columns(&[
                            Vector3::from(rest[tet[1] as usize]) - p0,
                            Vector3::from(rest[tet[2] as usize]) - p0,
                            Vector3::from(rest[tet[3] as usize]) - p0,
                        ]);
                        if dm.determinant() < 0.0 {
                            tet.swap(2, 3);
                        }
                        tets.push(tet);
                    }
                }
            }
        }

        let mut tet_dm_inv = Vec::with_capacity(tets.len());
        let mut tet_volume = Vec::with_capacity(tets.len());
        let mut vertex_vol = vec![0.0f32; n_verts];
        let mut face_counts: HashMap<[u32; 3], (usize, [u32; 3])> = HashMap::new();
        let mut edge_set: Vec<[u32; 2]> = Vec::new();

        for &[i0, i1, i2, i3] in &tets {
            let p0 = Vector3::from(rest[i0 as usize]);
            let dm = Matrix3::from_columns(&[
                Vector3::from(rest[i1 as usize]) - p0,
                Vector3::from(rest[i2 as usize]) - p0,
                Vector3::from(rest[i3 as usize]) - p0,
            ]);
            let vol = (dm.determinant() / 6.0).max(1e-9);
            tet_volume.push(vol);
            tet_dm_inv.push(dm.try_inverse().unwrap_or_else(Matrix3::identity));
            for v in [i0, i1, i2, i3] {
                vertex_vol[v as usize] += vol * 0.25;
            }
            // Outward boundary triangles matching TetModelBuilder
            for tri in [[i0, i2, i1], [i0, i3, i2], [i0, i1, i3], [i1, i2, i3]] {
                let mut key = tri;
                key.sort_unstable();
                face_counts
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, tri));
            }
            for (a, b) in [(i0, i1), (i0, i2), (i0, i3), (i1, i2), (i1, i3), (i2, i3)] {
                edge_set.push([a.min(b), a.max(b)]);
            }
        }
        edge_set.sort_unstable();
        edge_set.dedup();
        let faces: Vec<[u32; 3]> = face_counts
            .into_values()
            .filter_map(|(cnt, tri)| if cnt == 1 { Some(tri) } else { None })
            .collect();
        let mass: Vec<f32> = vertex_vol.iter().map(|&v| (v * mat.density).max(1e-5)).collect();
        let graph = MeshGraphCsr::from_undirected_edges(n_verts, &edge_set);
        let pos = rest.clone();

        Self {
            name: name.into(),
            kind,
            material: mat,
            base_color,
            pbr_style: 10.0,
            roughness: 0.72,
            rest,
            pos: pos.clone(),
            vel: vec![[0.0; 3]; n_verts],
            prev_vel: vec![[0.0; 3]; n_verts],
            mass,
            pinned: vec![false; n_verts],
            pin_targets: pos,
            faces,
            edges: edge_set,
            dm_inv_2x2: Vec::new(),
            face_area: Vec::new(),
            hinges: Vec::new(),
            bending_weight: Vec::new(),
            tets,
            tet_dm_inv,
            tet_volume,
            graph,
            history: OptimizerHistory::zeros(n_verts, initial_scale),
            grid_dims: None,
        }
    }

    pub fn kitchen_sponge(name: impl Into<String>, center_xy: [f32; 2], initial_scale: f32) -> Self {
        Self::tetrahedral_block(
            name,
            DeformableKind::SoftTet,
            DeformableMaterial::dish_sponge(),
            [0.95, 0.80, 0.20, 1.0],
            center_xy,
            [0.068, 0.044, 0.024],
            [4, 3, 2],
            false,
            initial_scale,
        )
    }

    pub fn pastry_dough(name: impl Into<String>, center_xy: [f32; 2], initial_scale: f32) -> Self {
        Self::tetrahedral_block(
            name,
            DeformableKind::PlasticTet,
            DeformableMaterial::pastry_dough(),
            [0.94, 0.87, 0.72, 1.0],
            center_xy,
            [0.056, 0.056, 0.032],
            [4, 4, 3],
            true,
            initial_scale,
        )
    }

    /// Computes live centroid and `[min, max]` bounding box.
    pub fn aabb_and_center(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut sum = [0.0f32; 3];
        for p in &self.pos {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
                sum[k] += p[k];
            }
        }
        let inv = 1.0 / (self.pos.len().max(1) as f32);
        (lo, hi, [sum[0] * inv, sum[1] * inv, sum[2] * inv])
    }

    /// Returns the 4 corner vertex indices `(front_right, front_left, back_right, back_left)` for grid cloth.
    pub fn cloth_corner_indices(&self) -> Option<[usize; 4]> {
        let (nx, ny) = self.grid_dims?;
        Some([0, (ny - 1) * nx, nx - 1, ny * nx - 1])
    }

    /// Builds smooth per-vertex normals and packed `[px, py, pz, nx, ny, nz]` triangles for Metal PBR.
    pub fn to_render_mesh(&self) -> DeformableRenderMesh {
        let mut normals = vec![Vector3::zeros(); self.pos.len()];
        for &[i0, i1, i2] in &self.faces {
            let p0 = Vector3::from(self.pos[i0 as usize]);
            let p1 = Vector3::from(self.pos[i1 as usize]);
            let p2 = Vector3::from(self.pos[i2 as usize]);
            let n = (p1 - p0).cross(&(p2 - p0));
            normals[i0 as usize] += n;
            normals[i1 as usize] += n;
            normals[i2 as usize] += n;
        }
        for n in &mut normals {
            let l = n.norm();
            if l > 1e-9 {
                *n /= l;
            } else {
                *n = Vector3::z();
            }
        }

        let mut verts = Vec::with_capacity(self.faces.len() * 18);
        for &[i0, i1, i2] in &self.faces {
            for vi in [i0, i1, i2] {
                let p = self.pos[vi as usize];
                let n = normals[vi as usize];
                verts.extend_from_slice(&[p[0], p[1], p[2], n.x, n.y, n.z]);
            }
        }
        DeformableRenderMesh {
            name: self.name.clone(),
            vertices_p3_n3: verts,
            base_color: self.base_color,
            metallic: 0.02,
            roughness: self.roughness,
            style: self.pbr_style,
        }
    }
}

fn build_cloth_topology(
    rest: &[[f32; 3]],
    faces: &[[u32; 3]],
    edge_ke: f32,
) -> (Vec<[u32; 2]>, Vec<[u32; 4]>, Vec<f32>) {
    let mut edge_map: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
    for &[a, b, c] in faces {
        for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = [u.min(v), u.max(v)];
            edge_map.entry(key).or_default().push(opp);
        }
    }
    let mut edges = Vec::with_capacity(edge_map.len());
    let mut hinges = Vec::new();
    let mut bending_weight = Vec::new();
    for ([e0, e1], opps) in edge_map {
        edges.push([e0, e1]);
        if opps.len() == 2 {
            let len = (Vector3::from(rest[e1 as usize]) - Vector3::from(rest[e0 as usize])).norm();
            hinges.push([opps[0], opps[1], e0, e1]);
            bending_weight.push(edge_ke * len);
        }
    }
    edges.sort_unstable();
    (edges, hinges, bending_weight)
}
