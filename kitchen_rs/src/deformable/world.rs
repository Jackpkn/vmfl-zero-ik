//! Hybrid NeDO Deformable World — Couples Pretrained 113K NeDO Optimizer with Dual-Arm MuJoCo.
//!
//! Owns the kitchen's deformable assets (`kitchen_towel`, `dish_sponge`, `pastry_dough`), steps
//! them via the exact NeDO implicit Euler + DAT neural optimizer loop synchronized with live
//! Franka Panda gripper transforms and link-sphere colliders, and produces GPU-ready render meshes.

use crate::deformable::contact::{
    GripperPinchBinding, RigidCollider, dat_project_cloth, detect_cloth_vt_pairs, project_rigid_safety,
};
use crate::deformable::energies::{GRAVITY_Z, apply_tet_plasticity, compute_total_gradient};
use crate::deformable::mesh::{DeformableBody, DeformableKind, DeformableRenderMesh};
use crate::deformable::network::{NedoNetwork, NedoScratch, y_up_to_z_up, z_up_to_y_up};
use crate::physics::types::{ArmId, DualArmProprio, HouseholdProprio, ProprioState};
use crate::scene::apartment::BED_TOP_Z;
use crate::scene::config::KitchenConfig;
use anyhow::Result;
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

pub struct DeformableWorld {
    pub network: Arc<NedoNetwork>,
    pub bodies: Vec<DeformableBody>,
    pub bindings: [GripperPinchBinding; 4],
    pub arm_press_mode: [bool; 4],
    release_cooldown: [usize; 4],
    pub iterations_per_step: usize,
    scratch: NedoScratch,
    prev_link_pos: [[Vector3<f32>; 11]; 4],
    prev_ee_pos: [Vector3<f32>; 4],
    has_prev_links: bool,
    sleep_counters: Vec<usize>,
    cfg: KitchenConfig,
}

impl DeformableWorld {
    pub fn new(cfg: &KitchenConfig) -> Result<Self> {
        let network = Arc::new(NedoNetwork::load_embedded()?);
        let init_s = network.initial_scale;
        let bodies = Self::spawn_bodies(init_s);
        let n_b = bodies.len();
        Ok(Self {
            network,
            bodies,
            bindings: std::array::from_fn(|_| GripperPinchBinding::default()),
            arm_press_mode: [false; 4],
            release_cooldown: [0; 4],
            iterations_per_step: 5, // Matches `examples/configs/franka.yaml`
            scratch: NedoScratch::default(),
            prev_link_pos: [[Vector3::zeros(); 11]; 4],
            prev_ee_pos: [Vector3::zeros(); 4],
            has_prev_links: false,
            sleep_counters: vec![0; n_b],
            cfg: cfg.clone(),
        })
    }

    fn spawn_bodies(init_s: f32) -> Vec<DeformableBody> {
        let bed_z = (BED_TOP_Z + 0.0028) as f32;
        vec![
            // Kitchen Countertop Deformables (z = 0.00 m):
            // 1. Woven sage linen kitchen dish towel centered in front shared dual-arm zone (clear of serve coaster!)
            DeformableBody::linen_towel("kitchen_towel", [0.24, 0.16], [0.115, 0.165], 13, 15, init_s),
            // 2. Squishable yellow elastic dish sponge right beside the stainless sink
            DeformableBody::kitchen_sponge("dish_sponge", [0.64, -0.01], init_s),
            // 3. Kneadable soft plastic pastry dough mound on front-right prep counter
            DeformableBody::pastry_dough("pastry_dough", [0.25, -0.17], init_s),
            // Bedroom Mattress Deformables (z = -0.26 m — manipulated by Mobile Valet!):
            // 4. Dusty-blue folded/unfolded cotton shirt right at the front-accessible bed folding zone
            DeformableBody::cloth_sheet_at(
                "bed_shirt",
                [-1.88, 0.76],
                bed_z,
                [0.24, 0.18],
                13,
                13,
                [0.32, 0.50, 0.72, 1.0],
                init_s,
            ),
            // 5. Warm terracotta-linen throw blanket draped across the lower bed
            DeformableBody::cloth_sheet_at(
                "bed_blanket",
                [-2.28, 1.24],
                bed_z,
                [0.34, 0.42],
                11,
                13,
                [0.80, 0.46, 0.34, 1.0],
                init_s,
            ),
        ]
    }

    pub fn reset(&mut self, cfg: &KitchenConfig) {
        self.cfg = cfg.clone();
        let init_s = self.network.initial_scale;
        self.bodies = Self::spawn_bodies(init_s);
        self.bindings = std::array::from_fn(|_| GripperPinchBinding::default());
        self.arm_press_mode = [false; 4];
        self.release_cooldown = [0; 4];
        self.has_prev_links = false;
        self.sleep_counters = vec![0; self.bodies.len()];
    }

    pub fn set_press_mode(&mut self, arm: ArmId, pressing: bool) {
        self.arm_press_mode[arm.index()] = pressing;
        if pressing {
            self.bindings[arm.index()].release();
        }
    }

    pub fn body_by_name(&self, name: &str) -> Option<&DeformableBody> {
        self.bodies.iter().find(|b| b.name == name)
    }

    /// Explicitly binds any arm (`0=chef_l, 1=chef_r, 2=valet_l, 3=valet_r`) to nearby deformable vertices.
    pub fn bind_arm_idx(
        &mut self,
        arm_idx: usize,
        ee_pos: Vector3<f64>,
        ee_rot: Matrix3<f64>,
        radius_m: f32,
        prefer_body: Option<&str>,
    ) -> bool {
        if arm_idx >= 4 {
            return false;
        }
        let p = Vector3::new(ee_pos.x as f32, ee_pos.y as f32, ee_pos.z as f32);
        let r = ee_rot.cast::<f32>();
        self.bindings[arm_idx].try_bind(&self.bodies, p, r, radius_m, prefer_body)
    }

    pub fn release_arm_idx(&mut self, arm_idx: usize) {
        if arm_idx < 4 {
            self.bindings[arm_idx].release();
            self.release_cooldown[arm_idx] = 24; // Prevent auto-rebind while opening jaws & retracting!
        }
    }

    /// Explicitly binds a kitchen arm's gripper to nearby deformable vertices.
    pub fn bind_arm(
        &mut self,
        arm: ArmId,
        ee_pos: Vector3<f64>,
        ee_rot: Matrix3<f64>,
        radius_m: f32,
        prefer_body: Option<&str>,
    ) -> bool {
        self.bind_arm_idx(arm.index(), ee_pos, ee_rot, radius_m, prefer_body)
    }

    pub fn release_arm(&mut self, arm: ArmId) {
        self.release_arm_idx(arm.index());
    }

    /// Advances ALL NeDO deformables synchronously with ONLY the 2 Kitchen Chef arms (benchmark/legacy).
    pub fn step_with_robots(&mut self, dual: &DualArmProprio, dt: f32) {
        self.step_with_arm_list(&[&dual.left, &dual.right], dt);
    }

    /// Advances ALL NeDO deformables (Kitchen + Bedroom) synchronously with ALL 4 Household arms!
    pub fn step_with_household(&mut self, hh: &HouseholdProprio, dt: f32) {
        let arms = hh.all_arms();
        self.step_with_arm_list(&arms, dt);
    }

    fn step_with_arm_list(&mut self, arms: &[&ProprioState], dt: f32) {
        // 1. Auto-bind / auto-release on jaw close/open (skipped during press mode or post-release cooldown)
        for (idx, st) in arms.iter().enumerate() {
            if self.release_cooldown[idx] > 0 {
                self.release_cooldown[idx] -= 1;
            }
            let p = Vector3::new(st.ee_pos.x as f32, st.ee_pos.y as f32, st.ee_pos.z as f32);
            let r = st.ee_rot.cast::<f32>();
            if self.arm_press_mode[idx] || st.finger_width_m > 0.056 {
                if self.bindings[idx].active {
                    self.bindings[idx].release();
                }
            } else if self.release_cooldown[idx] == 0
                && st.finger_width_m > 0.004
                && st.finger_width_m < 0.024
                && !self.bindings[idx].active
            {
                let pref = if idx < 2 { Some("kitchen_towel") } else { Some("bed_shirt") };
                self.bindings[idx].try_bind(&self.bodies, p, r, 0.028, pref);
            }
        }

        // 2. Build live multi-zone rigid colliders:
        //    Studio floor (-0.82) + Kitchen Countertop (0.00) + Bed Mattress (-0.26) + Nightstand (-0.22) + Mug + All Panda links!
        let mut colliders = Vec::with_capacity(6 + arms.len() * 12);
        colliders.push(RigidCollider::PlaneZ { z: -0.82 });
        colliders.push(RigidCollider::BoxTop {
            min_xy: [-0.15, -0.76],
            max_xy: [0.93, 0.76],
            z_top: 0.0,
        });
        colliders.push(RigidCollider::BoxTop {
            min_xy: [-2.58, 0.52],
            max_xy: [-1.42, 2.06],
            z_top: BED_TOP_Z as f32,
        });
        colliders.push(RigidCollider::BoxTop {
            min_xy: [-1.31, 1.57],
            max_xy: [-0.81, 2.07],
            z_top: -0.22,
        });
        colliders.push(RigidCollider::CylinderZ {
            center_xy: [self.cfg.cup_xy[0] as f32, self.cfg.cup_xy[1] as f32],
            radius: 0.042,
            z_min: 0.0,
            z_max: 0.075,
        });

        let mut robot_pts: Vec<Vector3<f32>> = Vec::with_capacity(arms.len() * 12);
        for (a_idx, st) in arms.iter().enumerate() {
            let is_bound = self.bindings[a_idx].active;
            let is_pressing = self.arm_press_mode[a_idx];
            let ee_p = Vector3::new(st.ee_pos.x as f32, st.ee_pos.y as f32, st.ee_pos.z as f32);
            let ee_disp = if self.has_prev_links {
                ee_p - self.prev_ee_pos[a_idx]
            } else {
                Vector3::zeros()
            };
            self.prev_ee_pos[a_idx] = ee_p;
            robot_pts.push(ee_p);
            if !is_bound {
                let pad_center = if is_pressing {
                    ee_p + Vector3::new(0.0, 0.0, 0.010)
                } else {
                    ee_p
                };
                colliders.push(RigidCollider::Sphere {
                    center: pad_center,
                    radius: if is_pressing { 0.022 } else { 0.014 },
                    disp: ee_disp,
                });
            }
            for (l_idx, &(pos_d, rad_d)) in st.link_spheres.iter().enumerate() {
                let p = Vector3::new(pos_d.x as f32, pos_d.y as f32, pos_d.z as f32);
                let disp = if self.has_prev_links {
                    p - self.prev_link_pos[a_idx][l_idx]
                } else {
                    Vector3::zeros()
                };
                self.prev_link_pos[a_idx][l_idx] = p;
                robot_pts.push(p);
                let r_eff = if l_idx >= 9 {
                    if is_bound { 0.008 } else if is_pressing { 0.026 } else { 0.020 }
                } else if l_idx == 8 {
                    0.036
                } else {
                    (rad_d as f32) * 0.85
                };
                colliders.push(RigidCollider::Sphere {
                    center: p,
                    radius: r_eff,
                    disp,
                });
            }
        }
        self.has_prev_links = true;

        // 3. Apply live gripper pin targets into pinned arrays
        for b in &mut self.bodies {
            b.pinned.fill(false);
        }
        let mut body_bound = vec![false; self.bodies.len()];
        for (a_idx, st) in arms.iter().enumerate() {
            let binding = &self.bindings[a_idx];
            if !binding.active || binding.body_idx >= self.bodies.len() {
                continue;
            }
            body_bound[binding.body_idx] = true;
            let ee_p = Vector3::new(st.ee_pos.x as f32, st.ee_pos.y as f32, st.ee_pos.z as f32);
            let ee_r = st.ee_rot.cast::<f32>();
            let body = &mut self.bodies[binding.body_idx];
            // Floor-guard matches kitchen (0.003) vs bed (-0.257) automatically!
            let min_z = if body.name.starts_with("bed_") {
                (BED_TOP_Z + 0.003) as f32
            } else {
                0.003
            };
            for &(vi, local_off) in &binding.bound_verts {
                if vi < body.pos.len() {
                    let wp = ee_p + ee_r * local_off;
                    body.pinned[vi] = true;
                    body.pin_targets[vi] = [wp.x, wp.y, wp.z.max(min_z)];
                }
            }
        }

        // 4. Step each awake deformable body through the exact pretrained NeDO optimizer loop!
        //    Undisturbed settled bodies sleep cleanly until a Panda link approaches within 16 cm.
        let iters = self.iterations_per_step;
        let network = self.network.clone();
        for (b_idx, body) in self.bodies.iter_mut().enumerate() {
            let (lo, hi, _) = body.aabb_and_center();
            let near_robot = body_bound[b_idx]
                || robot_pts.iter().any(|p| {
                    let dx = (lo[0] - p.x).max(0.0).max(p.x - hi[0]);
                    let dy = (lo[1] - p.y).max(0.0).max(p.y - hi[1]);
                    let dz = (lo[2] - p.z).max(0.0).max(p.z - hi[2]);
                    dx * dx + dy * dy + dz * dz < 0.16 * 0.16
                });
            if near_robot {
                self.sleep_counters[b_idx] = 0;
            } else if self.sleep_counters[b_idx] >= 12 {
                continue;
            }

            step_single_body(body, &network, &mut self.scratch, &colliders, dt, iters);

            let max_v2 = body
                .vel
                .iter()
                .map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                .fold(0.0f32, f32::max);
            if !near_robot && max_v2 < 0.005 * 0.005 {
                self.sleep_counters[b_idx] += 1;
            } else {
                self.sleep_counters[b_idx] = 0;
            }
        }
    }

    pub fn snapshot_render_meshes(&self) -> Vec<DeformableRenderMesh> {
        self.bodies.iter().map(|b| b.to_render_mesh()).collect()
    }
}

/// Runs one implicit-Euler time step of NeDO (`prepare` -> `K x neural iterate + DAT` -> `finish`).
fn step_single_body(
    body: &mut DeformableBody,
    network: &NedoNetwork,
    scratch: &mut NedoScratch,
    colliders: &[RigidCollider],
    dt: f32,
    iterations: usize,
) {
    let n = body.pos.len();
    let damp = (-body.material.damping_rate * dt).exp();
    let grav_step = GRAVITY_Z * dt * dt;

    // 1. Adaptive inertia + gravity predictor (matching `_predict_step` in `nedo/solver/solver.py`)
    let mut inertial = vec![[0.0f32; 3]; n];
    let mut candidate = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if body.pinned[i] {
            body.pos[i] = body.pin_targets[i];
            inertial[i] = body.pin_targets[i];
            candidate[i] = body.pin_targets[i];
            continue;
        }
        let v = body.vel[i];
        let inert = [
            body.pos[i][0] + dt * damp * v[0],
            body.pos[i][1] + dt * damp * v[1],
            body.pos[i][2] + dt * damp * v[2],
        ];
        inertial[i] = inert;
        let dz = ((body.prev_vel[i][2] - v[2]) * dt).clamp(0.0, grav_step);
        candidate[i] = [inert[0], inert[1], inert[2] - dz];
    }

    // Broad-phase cloth self-contact pairs for VT repulsion & DAT truncation
    let vt_pairs = if body.kind == DeformableKind::Cloth {
        detect_cloth_vt_pairs(body, &body.pos, 0.016)
    } else {
        Vec::new()
    };

    if body.kind == DeformableKind::Cloth {
        dat_project_cloth(body, &body.pos, &mut candidate, &vt_pairs, 0.85);
    }
    project_rigid_safety(body, &mut candidate, colliders);

    let mut grad_z = vec![[0.0f32; 3]; n];
    let mut grad_y = vec![[0.0f32; 3]; n];
    let mut proposed = vec![[0.0f32; 3]; n];

    // 2. Pretrained NeDO neural optimizer iterations (in Y-up frame isomorphic to training!)
    for _ in 0..iterations {
        compute_total_gradient(body, &candidate, &inertial, dt, colliders, &vt_pairs, &mut grad_z);
        for i in 0..n {
            grad_y[i] = z_up_to_y_up(grad_z[i]);
        }
        let (updates_y, new_log_scale, raw_g_y) =
            network.forward(&grad_y, &body.history, &body.pinned, &body.graph, scratch);

        for i in 0..n {
            if body.pinned[i] {
                proposed[i] = body.pin_targets[i];
            } else {
                let u_z = y_up_to_z_up(updates_y[i]);
                // Guard max single-iteration displacement to keep real-time contact stability
                let lim = 0.014f32;
                proposed[i] = [
                    candidate[i][0] + u_z[0].clamp(-lim, lim),
                    candidate[i][1] + u_z[1].clamp(-lim, lim),
                    candidate[i][2] + u_z[2].clamp(-lim, lim),
                ];
            }
        }

        if body.kind == DeformableKind::Cloth {
            dat_project_cloth(body, &candidate, &mut proposed, &vt_pairs, 0.85);
        }
        project_rigid_safety(body, &mut proposed, colliders);

        // Store actual post-DAT displacement back into NeDO Y-up history
        for i in 0..n {
            let actual_dz = [
                proposed[i][0] - candidate[i][0],
                proposed[i][1] - candidate[i][1],
                proposed[i][2] - candidate[i][2],
            ];
            body.history.last_gradient[i] = raw_g_y[i];
            body.history.last_update[i] = z_up_to_y_up(actual_dz);
            candidate[i] = proposed[i];
        }
        body.history.log_scale = new_log_scale;
    }

    // 3. Finish implicit Euler step + optional Von Mises plasticity (for pastry dough!)
    let inv_dt = 1.0 / dt.max(1e-6);
    for i in 0..n {
        body.prev_vel[i] = body.vel[i];
        if body.pinned[i] {
            body.vel[i] = [
                (candidate[i][0] - body.pos[i][0]) * inv_dt,
                (candidate[i][1] - body.pos[i][1]) * inv_dt,
                (candidate[i][2] - body.pos[i][2]) * inv_dt,
            ];
        } else {
            // Mild velocity cap protects against sudden rigid contact impulses
            let vx = ((candidate[i][0] - body.pos[i][0]) * inv_dt).clamp(-2.5, 2.5);
            let vy = ((candidate[i][1] - body.pos[i][1]) * inv_dt).clamp(-2.5, 2.5);
            let vz = ((candidate[i][2] - body.pos[i][2]) * inv_dt).clamp(-2.5, 2.5);
            body.vel[i] = [vx, vy, vz];
        }
        body.pos[i] = candidate[i];
    }

    if body.kind == DeformableKind::PlasticTet {
        apply_tet_plasticity(body);
    }
}
