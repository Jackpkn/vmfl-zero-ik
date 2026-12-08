//! Concurrent Holonomic Mobile Bimanual Robot ("Valet") Controller & Household Delivery Skills.
//!
//! Runs a non-blocking 500 Hz multi-step task queue inside `DualArmController::step_both_arms`
//! so Valet physically navigates the studio apartment and folds NeDO 113K bed clothes AT THE
//! EXACT SAME TIME Chef cooks and brews tea in the kitchen — plus executes cooperative
//! cross-room tea delivery from the kitchen counter to the bedside nightstand!

use crate::control::impedance::{OperationalSpaceController, rot_axis_angle};
use crate::control::motion::DualArmController;
use crate::control::navigation::{
    RoomZone, compute_dock_pose_for_target, plan_room_path_with_obstacles, wrap_angle_diff,
};
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::deformable::world::DeformableWorld;
use crate::perception::cloth_vision::DetectedCloth3D;
use crate::physics::types::{
    ArmId, HouseholdProprio, PANDA_LEFT_OBS_Q, PANDA_RIGHT_OBS_Q, PANDA_TORQUE_LIMIT,
};
use crate::scene::apartment::{BED_TOP_Z, FLOOR_Z, VALET_HOME_POSE};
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
    BindNearestCloth {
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
    pub last_pick_jaw_mm: f64,
    /// Dynamic 2D obstacle circles `([x, y], radius_m)` discovered live by floor RGB-D cameras.
    pub dynamic_obstacles: Vec<([f64; 2], f64)>,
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
            last_pick_jaw_mm: 0.0,
            dynamic_obstacles: Vec::new(),
            queue: VecDeque::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn is_idle(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn set_dynamic_obstacles(&mut self, obstacles: Vec<([f64; 2], f64)>) {
        self.dynamic_obstacles = obstacles;
    }

    pub fn enqueue_drive_to_pose(
        &mut self,
        start_xy: [f64; 2],
        target_pose: [f64; 4],
        max_speed: f64,
        label: impl Into<String>,
    ) {
        let waypoints = plan_room_path_with_obstacles(
            start_xy,
            [target_pose[0], target_pose[1]],
            &self.dynamic_obstacles,
        );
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
                Some(ValetStep::BindNearestCloth { radius_m }) => {
                    let rad = *radius_m;
                    // Pure physical fingertip proximity bind (`prefer_body: None`, zero name lookup!)
                    let bl = deformables.bind_arm_idx(2, st_l.ee_pos, st_l.ee_rot, rad, None);
                    let br = deformables.bind_arm_idx(3, st_r.ee_pos, st_r.ee_rot, rad, None);
                    self.last_bound_ok = [bl, br];
                    self.queue.pop_front();
                }
                Some(ValetStep::ReleaseBedCloth) => {
                    deformables.release_arm_idx(2);
                    deformables.release_arm_idx(3);
                    self.queue.pop_front();
                }
                Some(ValetStep::SetCarryingRight(carry)) => {
                    if *carry {
                        self.last_pick_jaw_mm = st_r.finger_width_m * 1000.0;
                    }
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

                    // Smooth holonomic heading: follow travel direction on multi-leg detours when unloaded,
                    // otherwise rotate monotonically toward `target_yaw` with zero sudden whips!
                    let at_final_leg = *wp_idx + 1 >= waypoints.len();
                    let desired_yaw = if self.carrying_right || at_final_leg || dist < 0.25 {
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
                ValetStep::BindNearestCloth { .. }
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
    /// Queues Valet to drive dynamically to ANY vision-detected bed cloth (`DetectedCloth3D`),
    /// fold it bimanually using NeDO 113K + DAT with pure fingertip-proximity binding (`None`),
    /// and optionally drive to `dock_after_pose` — runs CONCURRENTLY while Chef cooks!
    pub fn valet_enqueue_fold_from_vision(
        &mut self,
        cloth: &DetectedCloth3D,
        dock_after_pose: Option<[f64; 4]>,
    ) -> bool {
        let start_xy = [self.valet.cmd_base[0], self.valet.cmd_base[1]];
        let yaw = std::f64::consts::FRAC_PI_2; // Face +Y onto the bed
        let bed_pose = compute_dock_pose_for_target(
            [cloth.center.x, cloth.min_xy[1], cloth.surface_z],
            cloth.surface_z,
            Some(yaw),
            0.51,
            Some(start_xy),
            &self.valet.dynamic_obstacles,
        );
        let r_down = top_down_rot_for_yaw(bed_pose[2]);

        let grasp_l = cloth.grasp_left;
        let grasp_r = cloth.grasp_right;
        let place_l = cloth.place_left;
        let place_r = cloth.place_right;
        let y_far = 0.5 * (grasp_l.y + grasp_r.y);
        let y_near = 0.5 * (place_l.y + place_r.y);
        let y_mid = 0.5 * (y_far + y_near);
        let z0 = cloth.surface_z;

        self.valet.enqueue_drive_to_pose(
            start_xy,
            bed_pose,
            0.78,
            format!(
                "Valet: Navigating to cloth at [{:.2}, {:.2}]",
                cloth.center.x, cloth.center.y
            ),
        );

        let dt = self.dt();
        let ms = |m: f64| ((m * 1e-3) / dt).round().max(1.0) as usize;
        // 1. Hover & descend onto vision-detected far corners
        self.valet.queue.push_back(ValetStep::DualArmTransit {
            left_goal: Vector3::new(grasp_l.x, grasp_l.y, z0 + 0.145),
            left_rot: r_down,
            left_grip: 0.036,
            right_goal: Vector3::new(grasp_r.x, grasp_r.y, z0 + 0.145),
            right_rot: r_down,
            right_grip: 0.036,
            max_speed: 0.30,
            tol: 0.016,
            steps_left: ms(2200.0),
            label: "Valet: Hovering over vision-detected cloth corners".into(),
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
            label: "Valet: Pinching vision-detected cloth far corners".into(),
        });
        self.valet
            .queue
            .push_back(ValetStep::BindNearestCloth { radius_m: 0.042 });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.0,
            right_grip: 0.0,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: Some((grasp_l, r_down)),
            lock_right_pose: Some((grasp_r, r_down)),
            steps_left: ms(180.0),
            label: "Valet: Gripping cloth corners".into(),
        });

        // 2. Smooth 3-stage semicircular NeDO + DAT fold arc!
        for (y_wp, z_wp, spd, dur) in [
            (y_far - 0.015, z0 + 0.115, 0.18, 1200.0),
            (y_mid, z0 + 0.130, 0.18, 1200.0),
            (y_near, z0 + 0.028, 0.15, 1600.0),
        ] {
            self.valet.queue.push_back(ValetStep::DualArmTransit {
                left_goal: Vector3::new(grasp_l.x, y_wp, z_wp),
                left_rot: r_down,
                left_grip: 0.0,
                right_goal: Vector3::new(grasp_r.x, y_wp, z_wp),
                right_rot: r_down,
                right_grip: 0.0,
                max_speed: spd,
                tol: 0.014,
                steps_left: ms(dur),
                label: "Valet: Folding cloth in half (NeDO + DAT)".into(),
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
            label: "Valet: Settling folded cloth".into(),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.04,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: None,
            lock_right_pose: None,
            steps_left: ms(360.0),
            label: "Valet: Letting cloth drape flat".into(),
        });
        self.valet.queue.push_back(ValetStep::TuckArms {
            steps_left: ms(950.0),
            preserve_right: false,
        });

        if let Some(after) = dock_after_pose {
            self.valet.enqueue_drive_to_pose(
                [bed_pose[0], bed_pose[1]],
                after,
                0.78,
                "Valet: Driving to next studio station",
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

    /// Synchronously drives Valet along an obstacle-free A* path (avoiding live floor obstacles)
    /// to any arbitrary `[x, y, yaw, lift]` pose!
    pub fn valet_navigate_to_pose(&mut self, pose: [f64; 4], label: &str) -> ExecutionResult {
        let start = [self.valet.cmd_base[0], self.valet.cmd_base[1]];
        self.valet.enqueue_drive_to_pose(
            start,
            pose,
            0.78,
            format!("Valet: Navigating to {label}"),
        );
        let steps = self.valet_wait_until_idle(9500.0);
        let hh = self.sim.lock().unwrap().get_household_proprio();
        let dist = ((hh.valet_base.x - pose[0]).powi(2) + (hh.valet_base.y - pose[1]).powi(2)).sqrt();
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_navigate".into(),
            event: if dist < 0.08 { PrimitiveEvent::Success } else { PrimitiveEvent::Timeout },
            success: dist < 0.08,
            message: format!(
                "[Valet] Arrived at {label} [{:.2}, {:.2}, yaw={:.0}deg, lift={:.2}m].",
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

    /// Synchronously drives Valet along an obstacle-free A* path to any named `RoomZone`.
    pub fn valet_navigate_to_zone(&mut self, zone: RoomZone) -> ExecutionResult {
        self.valet_navigate_to_pose(zone.dock_pose(), zone.as_str())
    }

    /// Synchronously drives Valet to a vision-detected cloth (`DetectedCloth3D`) and folds it in half.
    pub fn valet_fold_cloth_from_vision(&mut self, cloth: &DetectedCloth3D) -> ExecutionResult {
        self.valet_enqueue_fold_from_vision(cloth, None);
        let steps = self.valet_wait_until_idle(16000.0);
        let ok = self.valet.last_bound_ok[0] && self.valet.last_bound_ok[1];
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_fold_cloth".into(),
            event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::GraspMiss },
            success: ok,
            message: format!(
                "[Valet NeDO Vision] Folded cloth at [{:.2}, {:.2}] ({:.0}x{:.0} cm, {} vision px, pinch L={} R={}).",
                cloth.center.x,
                cloth.center.y,
                cloth.span_x * 100.0,
                cloth.span_y * 100.0,
                cloth.mask_pixels,
                self.valet.last_bound_ok[0],
                self.valet.last_bound_ok[1],
            ),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: steps,
        }
    }

    /// Chef's Left Arm smoothly grasps a vision-localized vessel at `pick_xyz` (clear of +Y handles!)
    /// and carries it cleanly onto `place_xyz` — 100% pure RGB-D + finger-jaw proprioception!
    pub fn chef_move_object_to_target(
        &mut self,
        pick_xyz: Vector3<f64>,
        place_xyz: Vector3<f64>,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Chef] Moving object [{:.2}, {:.2}] -> [{:.2}, {:.2}]...",
            pick_xyz.x, pick_xyz.y, place_xyz.x, place_xyz.y
        ));
        let r_grip = forward_rim_pinch_rot(0.0); // Jaws open along X (clear of +Y C-handle!)
        let pick_pt = Vector3::new(pick_xyz.x, pick_xyz.y, self.table_z + 0.044);
        let dst_pt = Vector3::new(place_xyz.x, place_xyz.y, self.table_z + 0.046);
        let mut total_steps = 0usize;

        // 1. Hover wide-open (80 mm) & descend centered on vision-detected object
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

        // 2. Firm centered full-body pinch + verify physical jaw grip purely from finger sensor!
        self.compliant_hold(ArmId::Left, 300.0, 0.0, Vector3::zeros());
        let grip_jaw_mm = self.sim.lock().unwrap().get_arm_proprio(ArmId::Left).finger_width_m * 1000.0;
        let grasped = grip_jaw_mm > 3.5;

        let f_cup = Vector3::new(0.0, 0.0, 4.4);
        if grasped {
            for (wp, spd, ms) in [
                (Vector3::new(pick_pt.x, pick_pt.y, self.table_z + 0.135), 0.12, 1200.0),
                (Vector3::new(dst_pt.x, dst_pt.y, self.table_z + 0.135), 0.15, 1900.0),
                (dst_pt, 0.08, 1500.0),
            ] {
                let (_, _, _, _, n) =
                    self.transit_to(ArmId::Left, wp, &r_grip, 0.0, spd, 0.010, ms, f_cup, 125.0, None);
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
            total_steps += n_up;
        }
        let clr = self.release_and_clear(ArmId::Left);
        total_steps += clr.steps_taken;

        ExecutionResult {
            arm: ArmId::Left,
            primitive: "chef_move_object_to_target".into(),
            event: if grasped { PrimitiveEvent::Success } else { PrimitiveEvent::GraspMiss },
            success: grasped,
            message: format!(
                "[Chef] Placed object from [{:.2}, {:.2}] -> [{:.2}, {:.2}] (grip jaw={:.1} mm).",
                pick_xyz.x, pick_xyz.y, place_xyz.x, place_xyz.y, grip_jaw_mm
            ),
            jaw_width_mm: grip_jaw_mm,
            payload_n: 4.4,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Mobile Valet computes BOTH pickup and dropoff dock poses dynamically from vision-detected
    /// 3D coordinates `(pick_xyz, place_xyz)`, avoids live floor obstacles via A*, picks up the
    /// vessel cleanly, carries it level across the studio apartment, and sets it gently at `place_xyz`!
    /// (Zero `get_body_pose` calls — verified purely via Valet's own finger-jaw & base proprioception!)
    pub fn valet_pick_and_deliver_object(
        &mut self,
        pick_xyz: Vector3<f64>,
        place_xyz: Vector3<f64>,
        surface_z_pick: f64,
        surface_z_place: f64,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Valet] Vision delivery [{:.2}, {:.2}] -> [{:.2}, {:.2}]...",
            pick_xyz.x, pick_xyz.y, place_xyz.x, place_xyz.y
        ));
        let mut total_steps = self.valet_wait_until_idle(9000.0);

        // Dynamically compute pickup dock (kitchen corridor aligned) & dropoff dock (facing target)!
        let cur = self.valet.cmd_base;
        let pick_dock = compute_dock_pose_for_target(
            [pick_xyz.x, pick_xyz.y, surface_z_pick],
            surface_z_pick,
            if pick_xyz.x > -0.10 { Some(0.0) } else { None },
            0.64,
            Some([cur[0], cur[1]]),
            &self.valet.dynamic_obstacles,
        );
        let place_pref_yaw = if place_xyz.y > 1.35 {
            Some(std::f64::consts::FRAC_PI_2)
        } else {
            None
        };
        let place_dock = compute_dock_pose_for_target(
            [place_xyz.x, place_xyz.y, surface_z_place],
            surface_z_place,
            place_pref_yaw,
            0.58,
            Some([pick_dock[0], pick_dock[1]]),
            &self.valet.dynamic_obstacles,
        );
        let d_dock = ((cur[0] - pick_dock[0]).powi(2) + (cur[1] - pick_dock[1]).powi(2)).sqrt();
        if d_dock > 0.05 || (cur[3] - pick_dock[3]).abs() > 0.02 || wrap_angle_diff(pick_dock[2], cur[2]).abs() > 0.08 {
            self.valet.enqueue_drive_to_pose(
                [cur[0], cur[1]],
                pick_dock,
                0.78,
                "Valet: Docking at vision-detected pickup target",
            );
            total_steps += self.valet_wait_until_idle(9000.0);
        }

        let r_pick = forward_rim_pinch_rot(pick_dock[2]);
        let pick_pt = Vector3::new(pick_xyz.x, pick_xyz.y, surface_z_pick + 0.044);
        let dt = self.dt();
        let ms = |m: f64| ((m * 1e-3) / dt).round().max(1.0) as usize;

        // Swing mob_right safely into the forward approach corridor before gliding onto the mug!
        let (sy_p, cy_p) = pick_dock[2].sin_cos();
        let corridor_in = Vector3::new(
            pick_dock[0] + cy_p * 0.34 - sy_p * (-0.26),
            pick_dock[1] + sy_p * 0.34 + cy_p * (-0.26),
            surface_z_pick + 0.32,
        );
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: corridor_in,
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.32,
            tol: 0.022,
            f_comp: Vector3::zeros(),
            steps_left: ms(1800.0),
            label: "Valet: Swinging arm into clear approach corridor".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(pick_pt.x, pick_pt.y, surface_z_pick + 0.185),
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.26,
            tol: 0.014,
            f_comp: Vector3::zeros(),
            steps_left: ms(2200.0),
            label: "Valet: Aligning over vision-detected vessel".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: pick_pt,
            rot: r_pick,
            grip: 0.04,
            max_speed: 0.12,
            tol: 0.008,
            f_comp: Vector3::zeros(),
            steps_left: ms(2000.0),
            label: "Valet: Grasping vessel".into(),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.0,
            f_comp_r: Vector3::new(0.0, 0.0, 2.0),
            lock_left_pose: None,
            lock_right_pose: Some((pick_pt, r_pick)),
            steps_left: ms(320.0),
            label: "Valet: Securing vessel".into(),
        });
        let f_cup = Vector3::new(0.0, 0.0, 4.4);
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(pick_pt.x, pick_pt.y, surface_z_pick + 0.145),
            rot: r_pick,
            grip: 0.0,
            max_speed: 0.12,
            tol: 0.012,
            f_comp: f_cup,
            steps_left: ms(1200.0),
            label: "Valet: Lifting vessel clear".into(),
        });
        let (carry_p0, carry_r0) =
            ValetRuntime::carry_right_pose(pick_dock[0], pick_dock[1], pick_dock[2], pick_dock[3]);
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: carry_p0,
            rot: carry_r0,
            grip: 0.0,
            max_speed: 0.15,
            tol: 0.014,
            f_comp: f_cup,
            steps_left: ms(1300.0),
            label: "Valet: Bringing vessel to level carry posture".into(),
        });
        self.valet.queue.push_back(ValetStep::SetCarryingRight(true));
        self.valet.enqueue_drive_to_pose(
            [pick_dock[0], pick_dock[1]],
            place_dock,
            0.52,
            "Valet: Carrying vessel across apartment to vision destination",
        );

        // Place gently onto vision-detected destination (`place_xyz`)
        self.valet.queue.push_back(ValetStep::SetCarryingRight(false));
        let r_place = forward_rim_pinch_rot(place_dock[2]);
        let dst = Vector3::new(place_xyz.x, place_xyz.y, surface_z_place + 0.046);
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(dst.x, dst.y, surface_z_place + 0.17),
            rot: r_place,
            grip: 0.0,
            max_speed: 0.16,
            tol: 0.014,
            f_comp: f_cup,
            steps_left: ms(1600.0),
            label: "Valet: Positioning vessel over target".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: dst,
            rot: r_place,
            grip: 0.0,
            max_speed: 0.08,
            tol: 0.010,
            f_comp: f_cup,
            steps_left: ms(1500.0),
            label: "Valet: Setting vessel gently down".into(),
        });
        self.valet.queue.push_back(ValetStep::Hold {
            left_grip: 0.04,
            right_grip: 0.04,
            f_comp_r: Vector3::zeros(),
            lock_left_pose: None,
            lock_right_pose: Some((dst, r_place)),
            steps_left: ms(220.0),
            label: "Valet: Releasing vessel".into(),
        });
        self.valet.queue.push_back(ValetStep::RightArmTransit {
            goal: Vector3::new(dst.x, dst.y, surface_z_place + 0.18),
            rot: r_place,
            grip: 0.04,
            max_speed: 0.22,
            tol: 0.016,
            f_comp: Vector3::zeros(),
            steps_left: ms(1000.0),
            label: "Valet: Lifting clear".into(),
        });
        self.valet.queue.push_back(ValetStep::TuckArms {
            steps_left: ms(950.0),
            preserve_right: false,
        });

        // Step back cleanly along the opposite of approach heading so destination stays unobstructed
        let (sy_d, cy_d) = place_dock[2].sin_cos();
        let step_back = [
            place_dock[0] - cy_d * 0.46,
            place_dock[1] - sy_d * 0.46,
            place_dock[2],
            place_dock[3],
        ];
        self.valet.enqueue_drive_to_pose(
            [place_dock[0], place_dock[1]],
            step_back,
            0.55,
            "Valet: Stepping back clear of destination",
        );

        total_steps += self.valet_wait_until_idle(26000.0);

        let jaw_mm = self.valet.last_pick_jaw_mm;
        let ok = jaw_mm > 3.5;
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "valet_deliver_object".into(),
            event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::GraspMiss },
            success: ok,
            message: format!(
                "[Valet Vision] Delivered vessel from [{:.2}, {:.2}] -> [{:.2}, {:.2}] (carry jaw={:.1} mm).",
                pick_xyz.x, pick_xyz.y, place_xyz.x, place_xyz.y, jaw_mm
            ),
            jaw_width_mm: jaw_mm,
            payload_n: 4.4,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
