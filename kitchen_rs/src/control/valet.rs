//! Concurrent Holonomic Mobile Bimanual Robot ("Valet") Controller & Household Delivery Skills.
//!
//! Runs a non-blocking 500 Hz multi-step task queue inside `DualArmController::step_both_arms`
//! so Valet physically navigates the studio apartment and folds NeDO 113K bed clothes AT THE
//! EXACT SAME TIME Chef cooks and brews tea in the kitchen — plus executes cooperative
//! cross-room tea delivery from the kitchen counter to the bedside nightstand!

use crate::control::impedance::{OperationalSpaceController, rot_axis_angle};
use crate::control::motion::DualArmController;
use crate::control::navigation::{RoomZone, plan_room_path, wrap_angle_diff};
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::deformable::world::DeformableWorld;
use crate::physics::types::{
    ArmId, HouseholdProprio, PANDA_LEFT_OBS_Q, PANDA_RIGHT_OBS_Q, PANDA_TORQUE_LIMIT,
};
use crate::scene::apartment::{
    BED_TOP_Z, FLOOR_Z, KITCHEN_SERVE_XY, NIGHTSTAND_COASTER_XYZ, VALET_BED_FOLD_POSE,
    VALET_HOME_POSE, VALET_KITCHEN_DOCK_POSE, VALET_NIGHTSTAND_POSE,
};
use glam::Vec3;
use nalgebra::{Matrix3, SVector, Vector3};
use std::collections::VecDeque;

/// Top-down Panda wrist orientation aligned to a mobile base heading `yaw`.
pub fn top_down_rot_for_yaw(yaw: f64) -> Matrix3<f64> {
    rot_axis_angle(Vector3::z(), yaw)
        * Matrix3::from_columns(&[Vector3::x(), -Vector3::y(), -Vector3::z()])
}

/// Rim-pinch orientation aligned so jaws open along the robot's forward axis (`+X_base`).
pub fn forward_rim_pinch_rot(yaw: f64) -> Matrix3<f64> {
    rot_axis_angle(Vector3::z(), yaw + std::f64::consts::FRAC_PI_2)
        * Matrix3::from_columns(&[Vector3::x(), -Vector3::y(), -Vector3::z()])
}

#[derive(Clone, Debug)]
enum ValetStep {
    DrivePath {
        waypoints: Vec<[f64; 2]>,
        wp_idx: usize,
        target_yaw: f64,
        target_lift: f64,
        max_speed: f64,
        label: String,
    },
    DualArmTransit {
        left_goal: Vector3<f64>,
        left_rot: Matrix3<f64>,
        left_grip: f64,
        right_goal: Vector3<f64>,
        right_rot: Matrix3<f64>,
        right_grip: f64,
        max_speed: f64,
        tol: f64,
        steps_left: usize,
        label: String,
    },
    RightArmTransit {
        goal: Vector3<f64>,
        rot: Matrix3<f64>,
        grip: f64,
        max_speed: f64,
        tol: f64,
        f_comp: Vector3<f64>,
        steps_left: usize,
        label: String,
    },
    BindBedCloth {
        cloth_name: String,
        radius_m: f32,
    },
    ReleaseBedCloth,
    SetCarryingRight(bool),
    Hold {
        left_grip: f64,
        right_grip: f64,
        f_comp_r: Vector3<f64>,
        lock_left_pose: Option<(Vector3<f64>, Matrix3<f64>)>,
        lock_right_pose: Option<(Vector3<f64>, Matrix3<f64>)>,
        steps_left: usize,
        label: String,
    },
    TuckArms {
        steps_left: usize,
        preserve_right: bool,
    },
}

/// Non-blocking 500 Hz runtime for Mobile Valet (4-DoF mobile base + dual 7-DoF Panda arms).
pub struct ValetRuntime {
    pub controllers: [OperationalSpaceController; 2],
    pub cmd_base: [f64; 4],
    pub hold_q: [SVector<f64, 7>; 2],
    pub hold_grip: [f64; 2],
    pub carrying_right: bool,
    pub active_path_3d: Vec<Vec3>,
    pub status: String,
    pub last_bound_ok: [bool; 2],
    queue: VecDeque<ValetStep>,
}

impl Default for ValetRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl ValetRuntime {
    pub fn new() -> Self {
        Self {
            controllers: [
                OperationalSpaceController::for_arm(ArmId::Left),
                OperationalSpaceController::for_arm(ArmId::Right),
            ],
            cmd_base: VALET_HOME_POSE,
            hold_q: [
                SVector::<f64, 7>::from_column_slice(&PANDA_LEFT_OBS_Q),
                SVector::<f64, 7>::from_column_slice(&PANDA_RIGHT_OBS_Q),
            ],
            hold_grip: [0.04, 0.04],
            carrying_right: false,
            active_path_3d: Vec::new(),
            status: "Valet: Standby in central studio".into(),
            last_bound_ok: [false, false],
            queue: VecDeque::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn is_idle(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn enqueue_drive_to_pose(
        &mut self,
        start_xy: [f64; 2],
        target_pose: [f64; 4],
        max_speed: f64,
        label: impl Into<String>,
    ) {
        let waypoints = plan_room_path(start_xy, [target_pose[0], target_pose[1]]);
        self.queue.push_back(ValetStep::DrivePath {
            waypoints,
            wp_idx: 1,
            target_yaw: target_pose[2],
            target_lift: target_pose[3],
            max_speed,
            label: label.into(),
        });
    }

    /// Computes one 500 Hz tick of `(tau_mob_left, grip_l, tau_mob_right, grip_r, base_cmd4)`.
    pub fn compute_step(
        &mut self,
        hh: &HouseholdProprio,
        deformables: &mut DeformableWorld,
        dt: f64,
    ) -> (SVector<f64, 7>, f64, SVector<f64, 7>, f64, [f64; 4]) {
        let st_l = &hh.valet_arms.left;
        let st_r = &hh.valet_arms.right;
        let base = hh.valet_base;

        // Default: smoothly hold mobile arms (or keep carried cup upright in Valet torso frame!)
        let mut tau_l = self.controllers[0].compute_joint_hold(st_l, &self.hold_q[0]);
        let mut grip_l = self.hold_grip[0];
        let (mut tau_r, mut grip_r) = if self.carrying_right {
            let (p_carry, r_carry) = Self::carry_right_pose(base.x, base.y, base.yaw, base.lift);
            let vr = (5.0 * (p_carry - st_r.ee_pos)).map(|c| c.clamp(-0.22, 0.22));
            let tr = self.controllers[1].compute_torque(
                st_r,
                vr,
                Vector3::new(165.0, 165.0, 175.0),
                &r_carry,
                Vector3::new(0.0, 0.0, 5.2),
                120.0,
                None,
            );
            (tr, 0.0)
        } else {
            (self.controllers[1].compute_joint_hold(st_r, &self.hold_q[1]), self.hold_grip[1])
        };

        // Drain instantaneous command markers first
        loop {
            match self.queue.front() {
                Some(ValetStep::BindBedCloth { cloth_name, radius_m }) => {
                    let cname = cloth_name.clone();
                    let rad = *radius_m;
                    let bl = deformables.bind_arm_idx(2, st_l.ee_pos, st_l.ee_rot, rad, Some(&cname));
                    let br = deformables.bind_arm_idx(3, st_r.ee_pos, st_r.ee_rot, rad, Some(&cname));
                    self.last_bound_ok = [bl, br];
                    self.queue.pop_front();
                }
                Some(ValetStep::ReleaseBedCloth) => {
                    deformables.release_arm_idx(2);
                    deformables.release_arm_idx(3);
                    self.queue.pop_front();
                }
                Some(ValetStep::SetCarryingRight(carry)) => {
                    self.carrying_right = *carry;
                    self.hold_grip[1] = if *carry { 0.0 } else { 0.04 };
                    self.queue.pop_front();
                }
                _ => break,
            }
        }

        let mut pop_step = false;
        if let Some(step) = self.queue.front_mut() {
            match step {
                ValetStep::DrivePath {
                    waypoints,
                    wp_idx,
                    target_yaw,
                    target_lift,
                    max_speed,
                    label,
                } => {
                    self.status = label.clone();
                    self.active_path_3d = waypoints
                        .iter()
                        .map(|p| Vec3::new(p[0] as f32, p[1] as f32, (FLOOR_Z + 0.025) as f32))
                        .collect();

                    let idx = (*wp_idx).min(waypoints.len().saturating_sub(1));
                    let wp = waypoints[idx];
                    let dx = wp[0] - self.cmd_base[0];
                    let dy = wp[1] - self.cmd_base[1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    let step_xy = (*max_speed) * dt;
                    if dist <= step_xy.max(0.015) {
                        self.cmd_base[0] = wp[0];
                        self.cmd_base[1] = wp[1];
                        if *wp_idx + 1 < waypoints.len() {
                            *wp_idx += 1;
                        }
                    } else {
                        self.cmd_base[0] += (dx / dist) * step_xy;
                        self.cmd_base[1] += (dy / dist) * step_xy;
                    }

                    // Smoothly rotate heading toward travel direction mid-route, then exact dock yaw near goal!
                    let at_final_leg = *wp_idx + 1 >= waypoints.len();
                    let desired_yaw = if at_final_leg || dist < 0.22 {
                        *target_yaw
                    } else {
                        dy.atan2(dx)
                    };
                    let dyaw = wrap_angle_diff(desired_yaw, self.cmd_base[2]);
                    let max_dyaw = (if self.carrying_right { 0.85 } else { 1.35 }) * dt;
                    self.cmd_base[2] += dyaw.clamp(-max_dyaw, max_dyaw);

                    let dlift = *target_lift - self.cmd_base[3];
                    let max_dlift = 0.24 * dt;
                    self.cmd_base[3] += dlift.clamp(-max_dlift, max_dlift);

                    // Keep carried mug locked smoothly to live torso pose during motion
                    if self.carrying_right {
                        let (p_c, r_c) = Self::carry_right_pose(base.x, base.y, base.yaw, base.lift);
                        let vr = (5.0 * (p_c - st_r.ee_pos)).map(|c| c.clamp(-0.24, 0.24));
                        tau_r = self.controllers[1].compute_torque(
                            st_r,
                            vr,
                            Vector3::new(170.0, 170.0, 180.0),
                            &r_c,
                            Vector3::new(0.0, 0.0, 5.2),
                            130.0,
                            None,
                        );
                        grip_r = 0.0;
                    }

                    let last_wp = waypoints[waypoints.len() - 1];
                    let err_pos = ((last_wp[0] - base.x).powi(2) + (last_wp[1] - base.y).powi(2)).sqrt();
                    let err_yaw = wrap_angle_diff(*target_yaw, base.yaw).abs();
                    let err_lift = (*target_lift - base.lift).abs();
                    if at_final_leg && err_pos < 0.025 && err_yaw < 0.045 && err_lift < 0.012 {
                        self.cmd_base = [last_wp[0], last_wp[1], *target_yaw, *target_lift];
                        self.active_path_3d.clear();
                        pop_step = true;
                    }
                }
                ValetStep::DualArmTransit {
                    left_goal,
                    left_rot,
                    left_grip,
                    right_goal,
                    right_rot,
                    right_grip,
                    max_speed,
                    tol,
                    steps_left,
                    label,
                } => {
                    self.status = label.clone();
                    let err_l = *left_goal - st_l.ee_pos;
                    let err_r = *right_goal - st_r.ee_pos;
                    let dl = err_l.norm();
                    let dr = err_r.norm();
                    let vl = if dl <= *tol {
                        (4.0 * err_l).map(|c| c.clamp(-0.04, 0.04))
                    } else {
                        (err_l / dl.max(1e-9)) * (4.2 * dl).clamp(0.045, *max_speed)
                    };
                    let vr = if dr <= *tol {
                        (4.0 * err_r).map(|c| c.clamp(-0.04, 0.04))
                    } else {
                        (err_r / dr.max(1e-9)) * (4.2 * dr).clamp(0.045, *max_speed)
                    };
                    tau_l = self.controllers[0].compute_torque(
                        st_l,
                        vl,
                        Vector3::new(145.0, 145.0, 155.0),
                        left_rot,
                        Vector3::zeros(),
                        82.0,
                        None,
                    );
                    tau_r = self.controllers[1].compute_torque(
                        st_r,
                        vr,
                        Vector3::new(145.0, 145.0, 155.0),
                        right_rot,
                        Vector3::zeros(),
                        82.0,
                        None,
                    );
                    grip_l = *left_grip;
                    grip_r = *right_grip;
                    self.hold_q[0] = st_l.q;
                    self.hold_q[1] = st_r.q;
                    self.hold_grip = [grip_l, grip_r];

                    *steps_left = steps_left.saturating_sub(1);
                    if (dl <= *tol && dr <= *tol) || *steps_left == 0 {
                        pop_step = true;
                    }
                }
                ValetStep::RightArmTransit {
                    goal,
                    rot,
                    grip,
                    max_speed,
                    tol,
                    f_comp,
                    steps_left,
                    label,
                } => {
                    self.status = label.clone();
                    let err = *goal - st_r.ee_pos;
                    let d = err.norm();
                    let vr = if d <= *tol {
                        (4.5 * err).map(|c| c.clamp(-0.04, 0.04))
                    } else {
                        (err / d.max(1e-9)) * (4.2 * d).clamp(0.045, *max_speed)
                    };
                    tau_r = self.controllers[1].compute_torque(
                        st_r,
                        vr,
                        Vector3::new(160.0, 160.0, 170.0),
                        rot,
                        *f_comp,
                        115.0,
                        None,
                    );
                    grip_r = *grip;
                    self.hold_q[1] = st_r.q;
                    self.hold_grip[1] = grip_r;

                    *steps_left = steps_left.saturating_sub(1);
                    if d <= *tol || *steps_left == 0 {
                        pop_step = true;
                    }
                }
                ValetStep::Hold {
                    left_grip,
                    right_grip,
                    f_comp_r,
                    lock_left_pose,
                    lock_right_pose,
                    steps_left,
                    label,
                } => {
                    self.status = label.clone();
                    if let Some((pl, rl)) = lock_left_pose {
                        let vl = (4.0 * (*pl - st_l.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
                        tau_l = self.controllers[0].compute_torque(
                            st_l,
                            vl,
                            Vector3::new(130.0, 130.0, 140.0),
                            rl,
                            Vector3::zeros(),
                            82.0,
                            None,
                        );
                        self.hold_q[0] = st_l.q;
                    }
                    if let Some((pr, rr)) = lock_right_pose {
                        let vr = (4.5 * (*pr - st_r.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
                        tau_r = self.controllers[1].compute_torque(
                            st_r,
                            vr,
                            Vector3::new(150.0, 150.0, 160.0),
                            rr,
                            *f_comp_r,
                            115.0,
                            None,
                        );
                        self.hold_q[1] = st_r.q;
                    }
                    grip_l = *left_grip;
                    grip_r = *right_grip;
                    self.hold_grip = [grip_l, grip_r];

                    *steps_left = steps_left.saturating_sub(1);
                    if *steps_left == 0 {
                        pop_step = true;
                    }
                }
                ValetStep::TuckArms { steps_left, preserve_right } => {
                    self.status = "Valet: Tucking arms for transit".into();
                    let ql = SVector::<f64, 7>::from_column_slice(&PANDA_LEFT_OBS_Q);
                    let qr = SVector::<f64, 7>::from_column_slice(&PANDA_RIGHT_OBS_Q);
                    tau_l = st_l.h_bias + 78.0 * (ql - st_l.q) - 16.0 * st_l.qdot;
                    for i in 0..7 {
                        tau_l[i] = tau_l[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
                    }
                    grip_l = 0.04;
                    self.hold_q[0] = ql;
                    self.hold_grip[0] = 0.04;

                    let mut done_r = true;
                    if !*preserve_right {
                        tau_r = st_r.h_bias + 78.0 * (qr - st_r.q) - 16.0 * st_r.qdot;
                        for i in 0..7 {
                            tau_r[i] = tau_r[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
                        }
                        grip_r = 0.04;
                        self.hold_q[1] = qr;
                        self.hold_grip[1] = 0.04;
                        done_r = (qr - st_r.q).norm() < 0.06 && st_r.qdot.norm() < 0.12;
                    }
                    let done_l = (ql - st_l.q).norm() < 0.06 && st_l.qdot.norm() < 0.12;
                    *steps_left = steps_left.saturating_sub(1);
                    if (done_l && done_r) || *steps_left == 0 {
                        pop_step = true;
                    }
                }
                ValetStep::BindBedCloth { .. }
                | ValetStep::ReleaseBedCloth
                | ValetStep::SetCarryingRight(_) => {}
            }
        }
        if pop_step {
            self.queue.pop_front();
            if self.queue.is_empty() {
                self.status = "Valet: Task complete (ready)".into();
            }
        }

        (tau_l, grip_l, tau_r, grip_r, self.cmd_base)
    }

    /// World-frame chest carry pose for `mob_right` so a grasped mug travels 100% level across the room!
    fn carry_right_pose(bx: f64, by: f64, yaw: f64, lift: f64) -> (Vector3<f64>, Matrix3<f64>) {
        let (sy, cy) = yaw.sin_cos();
        // Straight ahead of mob_right's shoulder (local y = -0.26) -> dead center between Chef pedestals at KitchenDock!
        let local_x = 0.42;
        let local_y = -0.26;
        let wx = bx + cy * local_x - sy * local_y;
        let wy = by + sy * local_x + cy * local_y;
        let wz = BED_TOP_Z + lift + 0.15;
        (Vector3::new(wx, wy, wz), forward_rim_pinch_rot(yaw))
    }
}

impl DualArmController {
    /// Queues Valet to drive to the Bed, fold `cloth_name` bimanually using NeDO 113K + DAT,
    /// and then drive to the Kitchen Delivery Dock — runs CONCURRENTLY while Chef works in the kitchen!
    pub fn valet_enqueue_fold_bed_and_dock(&mut self, cloth_name: &str, dock_after: bool) -> bool {
        let Some((lo, hi)) = self.deformables.body_by_name(cloth_name).map(|b| {
            let (lo, hi, _) = b.aabb_and_center();
            (lo, hi)
        }) else {
            return false;
        };

        let start_xy = [self.valet.cmd_base[0], self.valet.cmd_base[1]];
        let bed_pose = VALET_BED_FOLD_POSE;
        let yaw = bed_pose[2]; // +pi/2 (facing +Y onto bed!)
        let r_down = top_down_rot_for_yaw(yaw);

        // At yaw = +pi/2: mob_left owns -X edge (lo[0]), mob_right owns +X edge (hi[0])!
        // Fold far bed edge (hi[1]) smoothly forward onto near bed edge (lo[1])!
        let xl = (lo[0] as f64) + 0.012;
        let xr = (hi[0] as f64) - 0.012;
        let y_far = (hi[1] as f64) - 0.008;
        let y_near = (lo[1] as f64) + 0.014;
        let y_mid = 0.5 * (y_far + y_near);
        let z0 = BED_TOP_Z;

        // Fingertip bottom sits 0.5 mm cleanly above rigid mattress while tightly pinching only outer corner vertices!
        let grasp_l = Vector3::new(xl, y_far, z0 + 0.0185);
        let grasp_r = Vector3::new(xr, y_far, z0 + 0.0185);
        let place_l = Vector3::new(xl, y_near, z0 + 0.028);
        let place_r = Vector3::new(xr, y_near, z0 + 0.028);

        self.valet.enqueue_drive_to_pose(
            start_xy,
            bed_pose,
            0.78,
            format!("Valet: Navigating to bed to fold '{cloth_name}'"),
        );

        let dt = self.dt();
        let ms = |m: f64| ((m * 1e-3) / dt).round().max(1.0) as usize;
        // 1. Hover & descend onto far corners
        self.valet.queue.push_back(ValetStep::DualArmTransit {
            left_goal: Vector3::new(xl, y_far, z0 + 0.145),
            left_rot: r_down,
            left_grip: 0.036,
            right_goal: Vector3::new(xr, y_far, z0 + 0.145),
            right_rot: r_down,
            right_grip: 0.036,
            max_speed: 0.30,
            tol: 0.016,
            steps_left: ms(2200.0),
            label: format!("Valet: Hovering over '{cloth_name}' corners"),
        });
        self.valet.queue.push_back(ValetStep::DualArmTransit {
            left_goal: grasp_l,
            left_rot: r_down,
            left_grip: 0.032,
            right_goal: grasp_r,
            right_rot: r_down,
            right_grip: 0.032,
            max_speed: 0.16,
            tol: 0.012,
            steps_left: ms(1600.0),
            label: format!("Valet: Pinching '{cloth_name}' far corners"),
        });
        self.valet.queue.push_back(ValetStep::BindBedCloth {
            cloth_name: cloth_name.to_string(),
            radius_m: 0.038,
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.0,
            right_grip: 0.0,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: Some((grasp_l, r_down)),
            lock_right_pose: Some((grasp_r, r_down)),
            steps_left: ms(180.0),
            label: format!("Valet: Gripping '{cloth_name}'"),
        });

        // 2. Smooth 3-stage semicircular NeDO + DAT fold arc!
        for (y_wp, z_wp, spd, dur) in [
            (y_far - 0.015, z0 + 0.115, 0.18, 1200.0),
            (y_mid, z0 + 0.130, 0.18, 1200.0),
            (y_near, z0 + 0.028, 0.15, 1600.0),
        ] {
            self.valet.queue.push_back(ValetStep::DualArmTransit {
                left_goal: Vector3::new(xl, y_wp, z_wp),
                left_rot: r_down,
                left_grip: 0.0,
                right_goal: Vector3::new(xr, y_wp, z_wp),
                right_rot: r_down,
                right_grip: 0.0,
                max_speed: spd,
                tol: 0.014,
                steps_left: ms(dur),
                label: format!("Valet: Folding '{cloth_name}' (NeDO + DAT)"),
            });
        }

        // 3. Release, lift clear, settle cloth, and tuck arms
        self.valet.queue.push_back(ValetStep::ReleaseBedCloth);
        self.valet.queue.push_back(ValetStep::DualArmTransit {
            left_goal: Vector3::new(place_l.x, place_l.y, z0 + 0.145),
            left_rot: r_down,
            left_grip: 0.04,
            right_goal: Vector3::new(place_r.x, place_r.y, z0 + 0.145),
            right_rot: r_down,
            right_grip: 0.04,
            max_speed: 0.24,
            tol: 0.018,
            steps_left: ms(900.0),
            label: format!("Valet: Settling folded '{cloth_name}'"),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.04,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: None,
            lock_right_pose: None,
            steps_left: ms(360.0),
            label: format!("Valet: Letting '{cloth_name}' drape flat"),
        });
        self.valet.queue.push_back(ValetStep::TuckArms {
            steps_left: ms(950.0),
            preserve_right: false,
        });

        if dock_after {
            self.valet.enqueue_drive_to_pose(
                [bed_pose[0], bed_pose[1]],
                VALET_KITCHEN_DOCK_POSE,
                0.78,
                "Valet: Driving to kitchen dock for tea pickup",
            );
        }
        true
    }

    /// Ticks physics (with Chef holding steady) until Valet finishes all queued jobs.
    pub fn valet_wait_until_idle(&mut self, max_ms: f64) -> usize {
        let max_steps = self.steps_for_ms(max_ms);
        let mut steps = 0usize;
        while !self.valet.is_idle() && steps < max_steps {
            let dual_pre = self.sim.lock().unwrap().get_dual_proprio();
            let tl = self.controllers[0].compute_joint_hold(&dual_pre.left, &self.hold_q[0]);
            let tr = self.controllers[1].compute_joint_hold(&dual_pre.right, &self.hold_q[1]);
            let gl = self.arm_states[0].held_grip_half_m;
            let gr = self.arm_states[1].held_grip_half_m;
            let saved = self.hold_q;
            self.step_both_arms(&tl, gl, &tr, gr, ArmId::Right);
            self.hold_q = saved;
            steps += 1;
        }
        steps
    }

    /// Synchronously drives Valet along an obstacle-free A* path to any named `RoomZone`.
    pub fn valet_navigate_to_zone(&mut self, zone: RoomZone) -> ExecutionResult {
        let pose = zone.dock_pose();
        let start = [self.valet.cmd_base[0], self.valet.cmd_base[1]];
        self.valet.enqueue_drive_to_pose(
            start,
            pose,
            0.78,
            format!("Valet: Navigating to {}", zone.as_str()),
        );
        let steps = self.valet_wait_until_idle(9000.0);
        let hh = self.sim.lock().unwrap().get_household_proprio();
        let dist = ((hh.valet_base.x - pose[0]).powi(2) + (hh.valet_base.y - pose[1]).powi(2)).sqrt();
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_navigate".into(),
            event: if dist < 0.08 { PrimitiveEvent::Success } else { PrimitiveEvent::Timeout },
            success: dist < 0.08,
            message: format!(
                "[Valet] Arrived at {} [{:.2}, {:.2}, yaw={:.0}deg, lift={:.2}m].",
                zone.as_str(),
                hh.valet_base.x,
                hh.valet_base.y,
                hh.valet_base.yaw.to_degrees(),
                hh.valet_base.lift
            ),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: steps,
        }
    }

    /// Synchronously drives Valet to the bed and folds `cloth_name` bimanually using NeDO 113K + DAT.
    pub fn valet_fold_bed_cloth(&mut self, cloth_name: &str) -> ExecutionResult {
        let span_before = self
            .deformables
            .body_by_name(cloth_name)
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[1] - lo[1]) as f64
            })
            .unwrap_or(0.0);
        if !self.valet_enqueue_fold_bed_and_dock(cloth_name, false) {
            return ExecutionResult {
                arm: ArmId::Right,
                primitive: "valet_fold_cloth".into(),
                event: PrimitiveEvent::UnexpectedContact,
                success: false,
                message: format!("[Valet] Cloth '{cloth_name}' not found."),
                jaw_width_mm: 80.0,
                payload_n: 0.0,
                peak_force_n: 0.0,
                steps_taken: 0,
            };
        }
        let steps = self.valet_wait_until_idle(16000.0);
        let span_after = self
            .deformables
            .body_by_name(cloth_name)
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[1] - lo[1]) as f64
            })
            .unwrap_or(span_before);
        let pct = ((1.0 - span_after / span_before.max(1e-6)) * 100.0).clamp(0.0, 100.0);
        let ok = self.valet.last_bound_ok[0] && self.valet.last_bound_ok[1] && span_after < span_before * 0.78;
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_fold_cloth".into(),
            event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::GraspMiss },
            success: ok,
            message: format!(
                "[Valet NeDO] Folded '{cloth_name}' on bed (Y-span {:.1} mm -> {:.1} mm, -{:.0}%, L={} R={}).",
                span_before * 1000.0,
                span_after * 1000.0,
                pct,
                self.valet.last_bound_ok[0],
                self.valet.last_bound_ok[1],
            ),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: steps,
        }
    }

    /// Chef's Left Arm smoothly grasps the freshly brewed 68 mm terracotta mug centered across its
    /// body (clear of the +Y C-handle!) and carries it onto the Kitchen Serving Coaster for Valet!
    pub fn chef_move_mug_to_serve_coaster(&mut self) -> ExecutionResult {
        self.set_status("[Chef] Moving freshly brewed tea mug to front serving coaster...");
        let (cup_p, _) = self
            .sim
            .lock()
            .unwrap()
            .get_body_pose("tea_cup")
            .unwrap_or((Vector3::new(self.cfg.cup_xy[0], self.cfg.cup_xy[1], 0.0), Matrix3::identity()));
        let r_grip = forward_rim_pinch_rot(0.0); // Jaws open along X (clear of +Y handle!)
        let pick_pt = Vector3::new(cup_p.x, cup_p.y, self.table_z + 0.044);
        let dst_pt = Vector3::new(KITCHEN_SERVE_XY[0], KITCHEN_SERVE_XY[1], self.table_z + 0.046);
        let mut total_steps = 0usize;

        // 1. Hover wide-open (80 mm over 68.4 mm mug) & descend centered on mug
        let (_, _, _, _, n1) = self.transit_to(
            ArmId::Left,
            Vector3::new(pick_pt.x, pick_pt.y, self.table_z + 0.17),
            &r_grip,
            0.04,
            0.28,
            0.012,
            1800.0,
            Vector3::zeros(),
            92.0,
            None,
        );
        let (_, _, _, _, n2) = self.transit_to(
            ArmId::Left,
            pick_pt,
            &r_grip,
            0.04,
            0.12,
            0.008,
            1500.0,
            Vector3::zeros(),
            95.0,
            None,
        );
        total_steps += n1 + n2;

        // 2. Firm centered full-body pinch + smooth level carry to serving coaster
        self.compliant_hold(ArmId::Left, 300.0, 0.0, Vector3::zeros());
        let f_cup = Vector3::new(0.0, 0.0, 4.4);
        for (wp, spd, ms) in [
            (Vector3::new(pick_pt.x, pick_pt.y, self.table_z + 0.135), 0.12, 1200.0),
            (Vector3::new(dst_pt.x, dst_pt.y, self.table_z + 0.135), 0.15, 1900.0),
            (dst_pt, 0.08, 1500.0),
        ] {
            let (_, _, _, _, n) = self.transit_to(ArmId::Left, wp, &r_grip, 0.0, spd, 0.010, ms, f_cup, 125.0, None);
            total_steps += n;
        }
        self.compliant_hold(ArmId::Left, 200.0, 0.04, Vector3::zeros());
        let (_, _, _, _, n_up) = self.transit_to(
            ArmId::Left,
            Vector3::new(dst_pt.x, dst_pt.y, self.table_z + 0.18),
            &r_grip,
            0.04,
            0.22,
            0.016,
            900.0,
            Vector3::zeros(),
            75.0,
            None,
        );
        let clr = self.release_and_clear(ArmId::Left);
        total_steps += n_up + clr.steps_taken;

        let (cup_after, _) = self
            .sim
            .lock()
            .unwrap()
            .get_body_pose("tea_cup")
            .unwrap_or((Vector3::zeros(), Matrix3::identity()));
        let err = ((cup_after.x - KITCHEN_SERVE_XY[0]).powi(2) + (cup_after.y - KITCHEN_SERVE_XY[1]).powi(2)).sqrt();
        ExecutionResult {
            arm: ArmId::Left,
            primitive: "chef_move_mug_to_serve_coaster".into(),
            event: if err < 0.08 { PrimitiveEvent::Success } else { PrimitiveEvent::Slip },
            success: err < 0.08,
            message: format!("[Chef] Placed hot tea mug on front serve coaster [{:.2}, {:.2}] (err={:.0} mm).", cup_after.x, cup_after.y, err * 1000.0),
            jaw_width_mm: 80.0,
            payload_n: 4.4,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Mobile Valet docks at the Kitchen Counter, grasps the 68 mm terracotta mug centered across
    /// its body, drives across the studio apartment corridor, and serves it onto the Bedside Nightstand!
    pub fn valet_deliver_tea_to_nightstand(&mut self) -> ExecutionResult {
        self.set_status("[Valet] Picking up hot tea mug from kitchen and delivering to bedside nightstand...");
        // 1. Finish any in-flight transit, then ensure Valet is cleanly docked at Kitchen Counter (lift = 0.26 m)
        let mut total_steps = self.valet_wait_until_idle(9000.0);
        let cur = self.valet.cmd_base;
        let d_dock = ((cur[0] - VALET_KITCHEN_DOCK_POSE[0]).powi(2)
            + (cur[1] - VALET_KITCHEN_DOCK_POSE[1]).powi(2))
        .sqrt();
        if d_dock > 0.05 || (cur[3] - VALET_KITCHEN_DOCK_POSE[3]).abs() > 0.02 {
            self.valet.enqueue_drive_to_pose(
                [cur[0], cur[1]],
                VALET_KITCHEN_DOCK_POSE,
                0.78,
                "Valet: Docking at kitchen serving coaster",
            );
            total_steps += self.valet_wait_until_idle(9000.0);
        }

        let (cup_p, _) = self
            .sim
            .lock()
            .unwrap()
            .get_body_pose("tea_cup")
            .unwrap_or((Vector3::new(KITCHEN_SERVE_XY[0], KITCHEN_SERVE_XY[1], 0.0), Matrix3::identity()));
        let r_pick = forward_rim_pinch_rot(0.0);
        let pick_pt = Vector3::new(cup_p.x, cup_p.y, self.table_z + 0.044);
        let dt = self.dt();
        let ms = |m: f64| ((m * 1e-3) / dt).round().max(1.0) as usize;

        // 2. Swing mob_right cleanly into the center corridor BEHIND Chef pedestals, then glide forward onto the mug!
        let corridor_in = Vector3::new(VALET_KITCHEN_DOCK_POSE[0] + 0.34, 0.0, self.table_z + 0.32);
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: corridor_in,
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.32,
            tol: 0.022,
            f_comp: Vector3::zeros(),
            steps_left: ms(1800.0),
            label: "Valet: Swinging arm into center kitchen corridor".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(pick_pt.x, pick_pt.y, self.table_z + 0.185),
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.26,
            tol: 0.014,
            f_comp: Vector3::zeros(),
            steps_left: ms(2200.0),
            label: "Valet: Aligning over hot tea mug".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: pick_pt,
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.12,
            tol: 0.008,
            f_comp: Vector3::zeros(),
            steps_left: ms(2000.0),
            label: "Valet: Grasping hot tea mug".into(),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.0,
            f_comp_r: Vector3::new(0.0, 0.0, 2.0),
            lock_left_pose: None,
            lock_right_pose: Some((pick_pt, r_pick)),
            steps_left: ms(320.0),
            label: "Valet: Securing hot tea mug".into(),
        });
        let f_cup = Vector3::new(0.0, 0.0, 4.4);
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(pick_pt.x, pick_pt.y, self.table_z + 0.145),
            rot: r_pick,
            grip: 0.0,
            max_speed: 0.12,
            tol: 0.012,
            f_comp: f_cup,
            steps_left: ms(1200.0),
            label: "Valet: Lifting hot tea mug clear".into(),
        });
        // Pull smoothly into Valet's chest carry pose, then drive across the studio to the Nightstand!
        let (carry_p0, carry_r0) = ValetRuntime::carry_right_pose(
            VALET_KITCHEN_DOCK_POSE[0],
            VALET_KITCHEN_DOCK_POSE[1],
            VALET_KITCHEN_DOCK_POSE[2],
            VALET_KITCHEN_DOCK_POSE[3],
        );
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: carry_p0,
            rot: carry_r0,
            grip: 0.0,
            max_speed: 0.15,
            tol: 0.014,
            f_comp: f_cup,
            steps_left: ms(1300.0),
            label: "Valet: Bringing tea mug to carry posture".into(),
        });
        self.valet.queue.push_back(ValetStep::SetCarryingRight(true));
        self.valet.enqueue_drive_to_pose(
            [VALET_KITCHEN_DOCK_POSE[0], VALET_KITCHEN_DOCK_POSE[1]],
            VALET_NIGHTSTAND_POSE,
            0.52,
            "Valet: Carrying hot tea across apartment to bedside nightstand",
        );

        // 3. Place mug DEAD CENTER onto Bedside Nightstand Coaster!
        self.valet.queue.push_back(ValetStep::SetCarryingRight(false));
        let r_place = forward_rim_pinch_rot(VALET_NIGHTSTAND_POSE[2]);
        let dst = Vector3::new(
            NIGHTSTAND_COASTER_XYZ[0],
            NIGHTSTAND_COASTER_XYZ[1],
            NIGHTSTAND_COASTER_XYZ[2] + 0.046,
        );
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(dst.x, dst.y, NIGHTSTAND_COASTER_XYZ[2] + 0.17),
            rot: r_place,
            grip: 0.0,
            max_speed: 0.16,
            tol: 0.014,
            f_comp: f_cup,
            steps_left: ms(1600.0),
            label: "Valet: Positioning hot tea over bedside coaster".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: dst,
            rot: r_place,
            grip: 0.0,
            max_speed: 0.08,
            tol: 0.010,
            f_comp: f_cup,
            steps_left: ms(1500.0),
            label: "Valet: Setting hot tea gently on bedside nightstand".into(),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.04,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: None,
            lock_right_pose: Some((dst, r_place)),
            steps_left: ms(220.0),
            label: "Valet: Releasing tea mug on nightstand".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(dst.x, dst.y, NIGHTSTAND_COASTER_XYZ[2] + 0.18),
            rot: r_place,
            grip: 0.04,
            max_speed: 0.22,
            tol: 0.016,
            f_comp: Vector3::zeros(),
            steps_left: ms(1000.0),
            label: "Valet: Lifting clear of bedside tea".into(),
        });
        self.valet.queue.push_back(ValetStep::TuckArms {
            steps_left: ms(950.0),
            preserve_right: false,
        });
        // Step back cleanly like a human server so the bedside tea & lamp stay unobstructed!
        self.valet.enqueue_drive_to_pose(
            [VALET_NIGHTSTAND_POSE[0], VALET_NIGHTSTAND_POSE[1]],
            [-1.06, 0.64, VALET_NIGHTSTAND_POSE[2], 0.04],
            0.55,
            "Valet: Stepping back from bedside nightstand",
        );

        total_steps += self.valet_wait_until_idle(26000.0);

        let (cup_end, _) = self
            .sim
            .lock()
            .unwrap()
            .get_body_pose("tea_cup")
            .unwrap_or((Vector3::zeros(), Matrix3::identity()));
        let dist_ns = ((cup_end.x - NIGHTSTAND_COASTER_XYZ[0]).powi(2)
            + (cup_end.y - NIGHTSTAND_COASTER_XYZ[1]).powi(2))
        .sqrt();
        let ok = dist_ns < 0.16 && cup_end.z > NIGHTSTAND_COASTER_XYZ[2] - 0.03;
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_deliver_tea_to_nightstand".into(),
            event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::Slip },
            success: ok,
            message: format!(
                "[Valet] Served hot tea mug on bedside nightstand [{:.2}, {:.2}, {:.2}] (coaster err={:.0} mm).",
                cup_end.x,
                cup_end.y,
                cup_end.z,
                dist_ns * 1000.0
            ),
            jaw_width_mm: 80.0,
            payload_n: 4.4,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
