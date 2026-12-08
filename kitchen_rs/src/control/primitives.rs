//! Universal Parametric SE(3) Force-Motion Primitives running natively at 2,000+ Hz in Rust.
//!
//! Supports:
//! - `approach_and_grasp` (with guarded descent + local orthogonal-yaw retry)
//! - `guarded_transport_and_place` (with payload gravity comp, 2 N touchdown, and kinematically optimal 180-deg `invert`)
//! - `constrained_slide` (compliant drawer pulling/pushing with online axis refinement + JAM guard)
//! - `constrained_hinge` (rotary stove knob twisting AND hinged cabinet door swinging!)
//! - `pivot_and_pour` (SO(3) kettle/pitcher pouring over tea cup with live physical liquid transfer!)
//! - `release_and_clear` (safe open + camera-clear observation home)

use crate::control::impedance::{OperationalSpaceController, rot_axis_angle};
use crate::control::observer::{ForceEstimate, MomentumObserver};
use crate::physics::mujoco::{
    GeomSnapshot, MujocoSim, PANDA_OBSERVATION_Q, PANDA_Q_MAX, PANDA_Q_MIN, PANDA_TORQUE_LIMIT,
    ProprioState,
};
use crate::render::engine::VizOverlay;
use crate::scene::kitchen_mjcf::FullKitchenConfig;
use crate::scene::tea_thermodynamics::KitchenThermalState;
use glam::Vec3;
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimitiveEvent {
    Success,
    UnexpectedContact,
    Jam,
    GraspMiss,
    Slip,
    Timeout,
}

impl PrimitiveEvent {
    pub fn as_str(&self) -> &'static str {
        match self {
            PrimitiveEvent::Success => "SUCCESS",
            PrimitiveEvent::UnexpectedContact => "EVENT_UNEXPECTED_CONTACT",
            PrimitiveEvent::Jam => "EVENT_JAM",
            PrimitiveEvent::GraspMiss => "EVENT_GRASP_MISS",
            PrimitiveEvent::Slip => "EVENT_SLIP",
            PrimitiveEvent::Timeout => "EVENT_TIMEOUT",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GraspPose6D {
    pub position: Vector3<f64>,
    pub rotation: Matrix3<f64>,
    pub gripper_width_m: f64,
    pub affordance_type: String,
    pub object_top_z: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionResult {
    pub primitive: String,
    pub event: PrimitiveEvent,
    pub success: bool,
    pub message: String,
    pub jaw_width_mm: f64,
    pub payload_n: f64,
    pub peak_force_n: f64,
    pub steps_taken: usize,
}

/// Shared lock-free-friendly live snapshot read by the 60-120 FPS Metal render loop on the main thread.
#[derive(Clone)]
#[allow(dead_code)]
pub struct SharedRenderSnapshot {
    pub geoms: Vec<GeomSnapshot>,
    pub thermal: KitchenThermalState,
    pub viz: VizOverlay,
    pub status_text: String,
    pub sim_time_s: f64,
    pub physics_hz: f64,
}

impl Default for SharedRenderSnapshot {
    fn default() -> Self {
        Self {
            geoms: Vec::new(),
            thermal: KitchenThermalState::default(),
            viz: VizOverlay::default(),
            status_text: "Ready — type a kitchen task in terminal (e.g. 'make hot milk tea with sugar')".into(),
            sim_time_s: 0.0,
            physics_hz: 0.0,
        }
    }
}

pub struct UniversalPrimitives {
    pub sim: Arc<Mutex<MujocoSim>>,
    pub cfg: FullKitchenConfig,
    pub snapshot: Arc<RwLock<SharedRenderSnapshot>>,
    pub controller: OperationalSpaceController,
    pub observer: MomentumObserver,
    pub table_z: f64,
    pub realtime_pacing: bool,

    pub held_grip_half_m: f64,
    pub estimated_payload_n: f64,
    pub last_grasp_affordance: String,
    pub held_bottom_offset_m: f64,
    step_counter: usize,
    last_snap_time: Instant,
    last_step_pace: Instant,
}

impl UniversalPrimitives {
    pub fn new(
        sim: Arc<Mutex<MujocoSim>>,
        cfg: FullKitchenConfig,
        snapshot: Arc<RwLock<SharedRenderSnapshot>>,
        realtime_pacing: bool,
    ) -> Self {
        Self {
            sim,
            cfg,
            snapshot,
            controller: OperationalSpaceController::default(),
            observer: MomentumObserver::default(),
            table_z: 0.0,
            realtime_pacing,
            held_grip_half_m: 0.04,
            estimated_payload_n: 0.0,
            last_grasp_affordance: String::new(),
            held_bottom_offset_m: 0.0,
            step_counter: 0,
            last_snap_time: Instant::now(),
            last_step_pace: Instant::now(),
        }
    }

    pub fn dt(&self) -> f64 {
        self.sim.lock().unwrap().dt()
    }

    fn steps_for_ms(&self, ms: f64) -> usize {
        ((ms * 1e-3) / self.dt()).round().max(1.0) as usize
    }

    pub fn is_holding_object(&self, finger_width_m: f64) -> bool {
        if finger_width_m <= 0.003 {
            return false;
        }
        if finger_width_m < 0.072 {
            return true;
        }
        finger_width_m < 0.0788 && self.held_grip_half_m < 0.0385
    }

    pub fn set_status(&self, msg: impl Into<String>) {
        if let Ok(mut s) = self.snapshot.write() {
            s.status_text = msg.into();
        }
    }

    pub fn publish_snapshot(&mut self, ee_pos: Option<Vector3<f64>>) {
        let dt_wall = self.last_snap_time.elapsed().as_secs_f64();
        let (geoms, sim_t, thermal_dt) = {
            let sim = self.sim.lock().unwrap();
            let g = sim.snapshot_geoms();
            let t = sim.dt() as f32 * 8.0;
            (g, 0.0, t)
        };
        let _ = sim_t;
        if let Ok(mut snap) = self.snapshot.write() {
            {
                let sim = self.sim.lock().unwrap();
                snap.thermal.update(&sim, &self.cfg, thermal_dt);
            }
            snap.geoms = geoms;
            if let Some(ep) = ee_pos {
                let p3 = Vec3::new(ep.x as f32, ep.y as f32, ep.z as f32);
                if snap
                    .viz
                    .executed_trail
                    .last()
                    .map(|last| (*last - p3).length() > 0.008)
                    .unwrap_or(true)
                {
                    snap.viz.executed_trail.push(p3);
                    if snap.viz.executed_trail.len() > 80 {
                        snap.viz.executed_trail.remove(0);
                    }
                }
            }
            if dt_wall > 1e-4 {
                snap.physics_hz = 8.0 / dt_wall;
            }
        }
        self.last_snap_time = Instant::now();
    }

    pub fn step_physics(&mut self, tau: &SVector<f64, 7>, grip_half_m: f64) -> (ProprioState, ForceEstimate) {
        let dt = {
            let mut sim = self.sim.lock().unwrap();
            sim.step(tau, grip_half_m);
            sim.dt()
        };
        let st = self.sim.lock().unwrap().get_proprio();
        let est = self.observer.update(&st, tau, dt);
        self.step_counter += 1;

        // Publish live Metal render snapshot every ~16ms sim time (60 Hz)
        if self.step_counter % 8 == 0 {
            self.publish_snapshot(Some(st.ee_pos));
            if self.realtime_pacing {
                // Smooth 1.2x real-time visual pacing in interactive window mode
                let target = Duration::from_secs_f64((8.0 * dt) / 1.25);
                let elapsed = self.last_step_pace.elapsed();
                if elapsed < target {
                    std::thread::sleep(target - elapsed);
                }
                self.last_step_pace = Instant::now();
            }
        }
        (st, est)
    }

    pub fn compliant_hold(&mut self, ms: f64, grip_half_m: f64, f_comp: Vector3<f64>) -> (ProprioState, ForceEstimate) {
        let mut st = self.sim.lock().unwrap().get_proprio();
        let p_hold = st.ee_pos;
        let r_hold = st.ee_rot;
        let mut est = ForceEstimate {
            ee_force_raw: Vector3::zeros(),
            ee_force_sustained: Vector3::zeros(),
            ready: false,
        };
        let n = self.steps_for_ms(ms);
        for _ in 0..n {
            let v_des = (4.0 * (p_hold - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
            let tau = self.controller.compute_torque(
                &st,
                v_des,
                Vector3::new(75.0, 75.0, 85.0),
                &r_hold,
                f_comp,
                60.0,
            );
            let res = self.step_physics(&tau, grip_half_m);
            st = res.0;
            est = res.1;
        }
        (st, est)
    }

    /// Smooth linear Cartesian transit with planned cyan preview waypoints & contact guard.
    pub fn transit_to(
        &mut self,
        goal_pos: Vector3<f64>,
        r_des: &Matrix3<f64>,
        grip_half_m: f64,
        max_speed: f64,
        pos_tol: f64,
        max_ms: f64,
        f_comp: Vector3<f64>,
        kp_ori: f64,
        contact_abort_n: Option<f64>,
    ) -> (PrimitiveEvent, ProprioState, ForceEstimate, f64, usize) {
        let mut st = self.sim.lock().unwrap().get_proprio();
        let start = st.ee_pos;
        // Draw cyan planned path overlay in Metal window
        if let Ok(mut snap) = self.snapshot.write() {
            snap.viz.planned_path.clear();
            for k in 0..=16 {
                let a = (k as f64) / 16.0;
                let p = start * (1.0 - a) + goal_pos * a;
                snap.viz.planned_path.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
            }
            snap.viz.target_pos = Some(Vec3::new(goal_pos.x as f32, goal_pos.y as f32, goal_pos.z as f32));
        }

        let n_max = self.steps_for_ms(max_ms);
        let min_check = self.steps_for_ms(45.0);
        let mut peak_f = 0.0f64;
        let mut est = ForceEstimate {
            ee_force_raw: Vector3::zeros(),
            ee_force_sustained: Vector3::zeros(),
            ready: false,
        };
        let mut steps = 0usize;

        for step in 0..n_max {
            let err = goal_pos - st.ee_pos;
            let dist = err.norm();
            if dist <= pos_tol {
                return (PrimitiveEvent::Success, st, est, peak_f, steps);
            }
            let spd = (4.2 * dist).clamp(0.045, max_speed);
            let v_des = (err / dist.max(1e-9)) * spd;
            let tau = self.controller.compute_torque(
                &st,
                v_des,
                Vector3::new(145.0, 145.0, 155.0),
                r_des,
                f_comp,
                kp_ori,
            );
            let res = self.step_physics(&tau, grip_half_m);
            st = res.0;
            est = res.1;
            steps += 1;

            if est.ready && step > min_check {
                let f_net = (est.ee_force_sustained + f_comp).norm();
                peak_f = peak_f.max(f_net);
                if let Some(lim) = contact_abort_n {
                    if f_net >= lim {
                        return (PrimitiveEvent::UnexpectedContact, st, est, peak_f, steps);
                    }
                }
            }
        }
        let final_dist = (goal_pos - st.ee_pos).norm();
        let ev = if final_dist <= pos_tol * 2.2 {
            PrimitiveEvent::Success
        } else {
            PrimitiveEvent::Timeout
        };
        (ev, st, est, peak_f, steps)
    }

    /// Primitive 1: Collision-safe hover approach, guarded descent, and firm/adaptive pinch grasp.
    pub fn approach_and_grasp(&mut self, pose: &GraspPose6D, max_grip_force: f64) -> ExecutionResult {
        self.set_status(format!("Grasping ({}) at [{:.2}, {:.2}, {:.2}]", pose.affordance_type, pose.position.x, pose.position.y, pose.position.z));
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;

        let open_half = (0.5 * pose.gripper_width_m).clamp(0.018, 0.04);
        let hover_z = (pose.object_top_z + 0.13).clamp(self.table_z + 0.18, self.table_z + 0.36);

        // First lift clear from current posture so we never sweep laterally across tabletop objects
        let st0 = self.sim.lock().unwrap().get_proprio();
        if st0.ee_pos.z < hover_z - 0.04 {
            let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, hover_z);
            let (_, _, _, pf, ns) = self.transit_to(lift_pt, &st0.ee_rot, open_half, 0.28, 0.016, 1200.0, Vector3::zeros(), 55.0, None);
            peak_f = peak_f.max(pf);
            total_steps += ns;
        }

        // Try nominal yaw; if guarded descent hits early clutter, retry once rotated +90 deg in hover!
        let mut r_try = pose.rotation;
        let mut descent_ok = false;
        let mut st = self.sim.lock().unwrap().get_proprio();

        for attempt in 0..2 {
            let pre_pos = Vector3::new(pose.position.x, pose.position.y, hover_z);
            let (_, st_h, _, pf, ns) = self.transit_to(pre_pos, &r_try, open_half, 0.28, 0.012, 1800.0, Vector3::zeros(), 68.0, None);
            st = st_h;
            peak_f = peak_f.max(pf);
            total_steps += ns;

            // Guarded straight descent along approach axis
            let n_desc = self.steps_for_ms(2200.0);
            let min_chk = self.steps_for_ms(40.0);
            let mut blocked = false;
            for step in 0..n_desc {
                let err = pose.position - st.ee_pos;
                if err.norm() < 0.008 || err.z > -0.004 && err.xy().norm() < 0.012 {
                    descent_ok = true;
                    break;
                }
                let v_des = Vector3::new(
                    (5.0 * err.x).clamp(-0.09, 0.09),
                    (5.0 * err.y).clamp(-0.09, 0.09),
                    (4.5 * err.z).clamp(-0.14, 0.06),
                );
                let tau = self.controller.compute_torque(&st, v_des, Vector3::new(155.0, 155.0, 165.0), &r_try, Vector3::zeros(), 85.0);
                let res = self.step_physics(&tau, open_half);
                st = res.0;
                let est = res.1;
                total_steps += 1;

                if est.ready && step > min_chk {
                    let fz = est.ee_force_sustained.z;
                    peak_f = peak_f.max(est.ee_force_sustained.norm());
                    if fz > 16.0 && (st.ee_pos.z - pose.position.z) > 0.025 {
                        blocked = true;
                        break;
                    }
                    if fz > 10.0 && (st.ee_pos.z - pose.position.z) <= 0.022 {
                        descent_ok = true;
                        break;
                    }
                }
            }
            if !blocked && (st.ee_pos.z - pose.position.z).abs() < 0.030 {
                descent_ok = true;
                break;
            }
            if attempt == 0 {
                // Local hover backoff & +90 deg orthogonal jaw yaw retry!
                let back_pt = Vector3::new(pose.position.x, pose.position.y, hover_z);
                let (_, _, _, _, ns2) = self.transit_to(back_pt, &r_try, 0.04, 0.24, 0.015, 900.0, Vector3::zeros(), 60.0, None);
                total_steps += ns2;
                r_try = rot_axis_angle(Vector3::z(), 0.5 * PI) * pose.rotation;
            }
        }

        if !descent_ok {
            let back_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, hover_z);
            let (_, st_b, _, _, ns) = self.transit_to(back_pt, &r_try, 0.04, 0.24, 0.015, 900.0, Vector3::zeros(), 55.0, None);
            total_steps += ns;
            return ExecutionResult {
                primitive: "approach_and_grasp".into(),
                event: PrimitiveEvent::UnexpectedContact,
                success: false,
                message: format!("Guarded descent blocked above target (peak {:.1} N).", peak_f),
                jaw_width_mm: st_b.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        // Smooth firm jaw closure
        let p_hold = st.ee_pos;
        let firm = max_grip_force >= 28.0;
        let n_close = self.steps_for_ms(300.0);
        for _ in 0..n_close {
            let v_des = (3.5 * (p_hold - st.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(90.0, 90.0, 90.0), &r_try, Vector3::zeros(), 70.0);
            let g_cmd = if firm { 0.0 } else { (0.5 * st.finger_width_m - 0.004).max(0.0) };
            let res = self.step_physics(&tau, g_cmd);
            st = res.0;
            let _ = res.1;
            total_steps += 1;
        }

        if st.finger_width_m < 0.0028 {
            self.held_grip_half_m = 0.04;
            let back_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, hover_z);
            let (_, st_b, _, _, ns) = self.transit_to(back_pt, &r_try, 0.04, 0.24, 0.015, 900.0, Vector3::zeros(), 55.0, None);
            total_steps += ns;
            return ExecutionResult {
                primitive: "approach_and_grasp".into(),
                event: PrimitiveEvent::GraspMiss,
                success: false,
                message: format!(
                    "Jaws snapped shut ({:.1} mm) with no object between fingers.",
                    st.finger_width_m * 1000.0
                ),
                jaw_width_mm: st_b.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        self.held_grip_half_m = if firm { 0.0 } else { (0.5 * st.finger_width_m - 0.004).max(0.0) };
        self.last_grasp_affordance = pose.affordance_type.clone();
        self.held_bottom_offset_m = (st.ee_pos.z - self.table_z).clamp(0.012, 0.14);

        ExecutionResult {
            primitive: "approach_and_grasp".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("Grasped cleanly (jaw={:.1} mm).", st.finger_width_m * 1000.0),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }

    /// Choose optimal horizontal flip axis (+X/-X/+Y/-Y) strictly from URDF kinematics.
    fn pick_best_invert_flip_axis(
        &mut self,
        flip_pos: Vector3<f64>,
        desc_pos: Vector3<f64>,
        r_start: &Matrix3<f64>,
        q_seed: &SVector<f64, 7>,
    ) -> Vector3<f64> {
        let candidates = [
            Vector3::x(),
            -Vector3::x(),
            Vector3::y(),
            -Vector3::y(),
        ];
        let mut sim = self.sim.lock().unwrap();
        fn ik_step(
            sim: &mut MujocoSim,
            pos_t: Vector3<f64>,
            r_t: &Matrix3<f64>,
            q_in: SVector<f64, 7>,
            iters: usize,
        ) -> SVector<f64, 7> {
            let mut q = q_in;
            for _ in 0..iters {
                let (pc, rc, jp, jr, _) = sim.compute_arm_kinematics(&q);
                let ep = pos_t - pc;
                let eo = crate::control::impedance::so3_log_error(r_t, &rc);
                if ep.norm() < 0.002 && eo.norm() < 0.018 {
                    break;
                }
                let mut j = SMatrix::<f64, 6, 7>::zeros();
                j.fixed_view_mut::<3, 7>(0, 0).copy_from(&jp);
                j.fixed_view_mut::<3, 7>(3, 0).copy_from(&jr);
                let err = nalgebra::SVector::<f64, 6>::new(ep.x, ep.y, ep.z, 0.8 * eo.x, 0.8 * eo.y, 0.8 * eo.z);
                let a = j.transpose() * j + SMatrix::<f64, 7, 7>::identity() * 0.015;
                if let Some(inv) = a.try_inverse() {
                    let dq = inv * (j.transpose() * err);
                    for i in 0..7 {
                        q[i] = (q[i] + 0.45 * dq[i]).clamp(PANDA_Q_MIN[i] + 0.03, PANDA_Q_MAX[i] - 0.03);
                    }
                }
            }
            q
        }

        let mut best_score = -1e9f64;
        let mut best_ax = candidates[0];
        for ax in candidates {
            let mut q = *q_seed;
            for k in 1..=10 {
                let rk = rot_axis_angle(ax, PI * (k as f64 / 10.0)) * r_start;
                q = ik_step(&mut sim, flip_pos, &rk, q, 6);
            }
            let r_inv = rot_axis_angle(ax, PI) * r_start;
            let q_hi = ik_step(&mut sim, flip_pos, &r_inv, q, 18);
            let q_lo = ik_step(&mut sim, desc_pos, &r_inv, q_hi, 36);
            let (p_lo, r_lo, _, _, ls_lo) = sim.compute_arm_kinematics(&q_lo);
            let pos_err = (p_lo - desc_pos).norm();
            let inv_align = r_lo[(2, 2)];
            let hand_z = if ls_lo.len() > 8 { ls_lo[8].0.z } else { p_lo.z - 0.10 };
            let hand_pen = ((self.table_z + 0.016) - hand_z).max(0.0);
            let score = 2.0 * inv_align - 8.0 * pos_err - 10.0 * hand_pen;
            if score > best_score {
                best_score = score;
                best_ax = ax;
            }
        }
        best_ax
    }

    /// Primitive 2: Lift with payload measurement, collision-free transit, optional 180-deg `invert`, and 2 N touchdown release.
    pub fn guarded_transport_and_place(
        &mut self,
        target_pos: Vector3<f64>,
        upright_lock: bool,
        touchdown_force: f64,
        release_on_place: bool,
        invert: bool,
    ) -> ExecutionResult {
        self.set_status(format!(
            "{} to [{:.2}, {:.2}, {:.2}]",
            if invert { "Inverting & placing" } else { "Transporting & placing" },
            target_pos.x,
            target_pos.y,
            target_pos.z
        ));
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;
        let grip_cmd = self.held_grip_half_m;
        let st0 = self.sim.lock().unwrap().get_proprio();
        let mut r_carry = st0.ee_rot;

        // Phase 1: Lift vertically to unobstructed clearance & measure MIHC payload weight
        let hover_z = (target_pos.z + if invert { 0.27 } else { 0.20 })
            .clamp(self.table_z + if invert { 0.27 } else { 0.20 }, self.table_z + 0.38);
        let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, hover_z);
        let (_, _, _, pf, ns) = self.transit_to(lift_pt, &r_carry, grip_cmd, 0.24, 0.014, 1500.0, Vector3::new(0.0, 0.0, 2.5), 68.0, None);
        peak_f = peak_f.max(pf);
        total_steps += ns;

        // Measure suspended payload over 100 ms hover
        let mut fz_samples = Vec::with_capacity(60);
        let mut st = self.sim.lock().unwrap().get_proprio();
        let p_meas = st.ee_pos;
        let n_meas = self.steps_for_ms(100.0);
        for _ in 0..n_meas {
            let v_des = (4.0 * (p_meas - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(80.0, 80.0, 95.0), &r_carry, Vector3::new(0.0, 0.0, 2.5), 65.0);
            let (s_new, est) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;
            if est.ready {
                fz_samples.push(-est.ee_force_sustained.z);
            }
        }
        fz_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let payload_n = if fz_samples.is_empty() {
            2.5
        } else {
            fz_samples[fz_samples.len() / 2].clamp(0.0, 20.0)
        };
        self.estimated_payload_n = payload_n;
        let f_comp = Vector3::new(0.0, 0.0, payload_n);

        // Phase 2: Transit to hover above target
        let hover_goal = Vector3::new(target_pos.x, target_pos.y, hover_z);
        let (_, st_h, _, pf2, ns2) = self.transit_to(
            hover_goal,
            &r_carry,
            grip_cmd,
            0.26,
            0.014,
            2000.0,
            f_comp,
            if upright_lock { 72.0 } else { 52.0 },
            None,
        );
        st = st_h;
        peak_f = peak_f.max(pf2);
        total_steps += ns2;

        // Phase 2b: Optional 180-deg clear-air inversion around URDF-optimal horizontal axis
        if invert {
            let desc_pos = Vector3::new(target_pos.x, target_pos.y, (target_pos.z + 0.126).max(self.table_z + 0.126));
            let flip_axis = self.pick_best_invert_flip_axis(hover_goal, desc_pos, &st.ee_rot, &st.q);
            let r_start = st.ee_rot;
            let n_flip = self.steps_for_ms(850.0);
            for k in 0..n_flip {
                let th = PI * ((k + 1) as f64 / n_flip as f64).min(1.0);
                let rd = rot_axis_angle(flip_axis, th) * r_start;
                let v_des = (4.0 * (hover_goal - st.ee_pos)).map(|c| c.clamp(-0.09, 0.09));
                let tau = self.controller.compute_torque(&st, v_des, Vector3::new(95.0, 95.0, 95.0), &rd, f_comp, 145.0);
                let (s_new, _) = self.step_physics(&tau, grip_cmd);
                st = s_new;
                total_steps += 1;
            }
            let r_inv = rot_axis_angle(flip_axis, PI) * r_start;
            // 180 ms hold to kill orientation lag & post-flip observer spike!
            for _ in 0..self.steps_for_ms(180.0) {
                let v_des = (4.0 * (hover_goal - st.ee_pos)).map(|c| c.clamp(-0.05, 0.05));
                let tau = self.controller.compute_torque(&st, v_des, Vector3::new(95.0, 95.0, 95.0), &r_inv, f_comp, 145.0);
                let (s_new, _) = self.step_physics(&tau, grip_cmd);
                st = s_new;
                total_steps += 1;
            }
            r_carry = r_inv;
        }

        // Phase 3: Guarded descent with 2 N MIHC touchdown detection
        let desc_z = if invert {
            (target_pos.z + 0.125).max(self.table_z + 0.125)
        } else {
            (target_pos.z + 0.018).max(self.table_z + 0.018)
        };
        let desc_goal = Vector3::new(target_pos.x, target_pos.y, desc_z);
        let n_desc = self.steps_for_ms(2200.0);
        let min_chk = self.steps_for_ms(if invert { 60.0 } else { 40.0 });
        let mut touchdown = false;
        let mut td_n = 0.0f64;

        for step in 0..n_desc {
            let err = desc_goal - st.ee_pos;
            if err.z > -0.004 && err.xy().norm() < 0.015 {
                break;
            }
            let v_des = Vector3::new(
                (4.5 * err.x).clamp(-0.09, 0.09),
                (4.5 * err.y).clamp(-0.09, 0.09),
                if err.z < -0.004 { if invert { -0.10 } else { -0.095 } } else { (3.0 * err.z).clamp(-0.05, 0.05) },
            );
            let tau = self.controller.compute_torque(
                &st,
                v_des,
                Vector3::new(145.0, 145.0, 150.0),
                &r_carry,
                f_comp,
                if invert { 140.0 } else { 80.0 },
            );
            let (s_new, est) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;

            if est.ready && step > min_chk {
                let df_z = est.ee_force_sustained.z + payload_n;
                peak_f = peak_f.max(df_z.abs());
                if invert && st.ee_pos.z > target_pos.z + 0.155 {
                    continue;
                }
                if df_z >= touchdown_force {
                    touchdown = true;
                    td_n = df_z;
                    break;
                }
            }
        }

        // Phase 4: Smooth zero-velocity release & palm-clear retreat
        if release_on_place {
            let (s_h, _) = self.compliant_hold(45.0, grip_cmd, 0.35 * f_comp);
            st = s_h;
            self.held_grip_half_m = 0.04;
            self.estimated_payload_n = 0.0;
            self.last_grasp_affordance.clear();

            let n_open = self.steps_for_ms(140.0);
            let p_rel = st.ee_pos;
            for k in 0..n_open {
                let frac = ((k + 1) as f64 / n_open as f64).min(1.0);
                let g_open = grip_cmd + frac * (0.04 - grip_cmd);
                let v_des = (3.5 * (p_rel - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
                let tau = self.controller.compute_torque(&st, v_des, Vector3::new(50.0, 50.0, 55.0), &r_carry, Vector3::zeros(), if invert { 95.0 } else { 48.0 });
                let (s_new, _) = self.step_physics(&tau, g_open);
                st = s_new;
                total_steps += 1;
            }

            if invert {
                // Slide laterally along open jaw plane (+/- R_carry[:, 0]) so inverted palm clears cup before lifting!
                let mut lat = Vector3::new(r_carry[(0, 0)], r_carry[(1, 0)], 0.0);
                if lat.norm() < 1e-4 {
                    lat = Vector3::x();
                } else {
                    lat = lat.normalize();
                }
                let p_a = st.ee_pos + 0.11 * lat;
                let p_b = st.ee_pos - 0.11 * lat;
                let ctr = Vector3::new(0.45, 0.0, st.ee_pos.z);
                let ret_lat = if (p_a - ctr).xy().norm() <= (p_b - ctr).xy().norm() { p_a } else { p_b };
                let (_, st_l, _, _, ns_l) = self.transit_to(ret_lat, &r_carry, 0.04, 0.20, 0.016, 800.0, Vector3::zeros(), 80.0, None);
                total_steps += ns_l;
                let up_pt = Vector3::new(st_l.ee_pos.x, st_l.ee_pos.y, (st_l.ee_pos.z + 0.15).min(self.table_z + 0.38));
                let (_, st_u, _, _, ns_u) = self.transit_to(up_pt, &r_carry, 0.04, 0.24, 0.016, 800.0, Vector3::zeros(), 55.0, None);
                st = st_u;
                total_steps += ns_u;
            } else {
                let up_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, (st.ee_pos.z + 0.11).min(self.table_z + 0.38));
                let (_, st_u, _, _, ns_u) = self.transit_to(up_pt, &r_carry, 0.04, 0.22, 0.016, 800.0, Vector3::zeros(), 52.0, None);
                st = st_u;
                total_steps += ns_u;
            }
        }

        ExecutionResult {
            primitive: "guarded_transport_and_place".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("Placed object (payload={:.2} N, touchdown={} at {:.2} N).", payload_n, touchdown, td_n),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }

    /// Primitive 3: Compliant linear articulated slide (opening/closing wooden tea drawer!).
    pub fn constrained_slide(
        &mut self,
        dir_world: Vector3<f64>,
        distance_m: f64,
        max_force_n: f64,
        release_at_end: bool,
    ) -> ExecutionResult {
        self.set_status(format!("Sliding mechanism {:.1} cm", distance_m * 100.0));
        let mut st = self.sim.lock().unwrap().get_proprio();
        let start = st.ee_pos;
        let r_hold = st.ee_rot;
        let grip_cmd = self.held_grip_half_m;
        let mut d_hat = dir_world.normalize();
        let mut peak_f = 0.0f64;
        let mut total_steps = 0usize;
        let n_max = self.steps_for_ms(2600.0);

        for step in 0..n_max {
            let disp = st.ee_pos - start;
            let progress = disp.dot(&d_hat);
            if progress >= distance_m {
                if release_at_end {
                    let (s_o, _) = self.compliant_hold(110.0, 0.04, Vector3::zeros());
                    st = s_o;
                    self.held_grip_half_m = 0.04;
                }
                return ExecutionResult {
                    primitive: "constrained_slide".into(),
                    event: PrimitiveEvent::Success,
                    success: true,
                    message: format!("Slid {:.1} cm cleanly (peak {:.1} N).", progress * 100.0, peak_f),
                    jaw_width_mm: st.finger_width_m * 1000.0,
                    payload_n: 0.0,
                    peak_force_n: peak_f,
                    steps_taken: total_steps,
                };
            }
            // Refine slide axis online once 1 cm motion is observed!
            if disp.norm() > 0.012 && disp.dot(&d_hat) > 0.008 {
                let chord = disp.normalize();
                d_hat = (0.92 * d_hat + 0.08 * chord).normalize();
            }
            let v_des = d_hat * 0.095;
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(95.0, 95.0, 95.0), &r_hold, Vector3::zeros(), 65.0);
            let (s_new, est) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;

            if est.ready && step > self.steps_for_ms(60.0) {
                let f_opp = -est.ee_force_sustained.dot(&d_hat);
                peak_f = peak_f.max(f_opp.abs());
                if f_opp > max_force_n {
                    return ExecutionResult {
                        primitive: "constrained_slide".into(),
                        event: PrimitiveEvent::Jam,
                        success: false,
                        message: format!("Slide halted by EVENT_JAM at {:.1} cm ({:.1} N).", progress * 100.0, f_opp),
                        jaw_width_mm: st.finger_width_m * 1000.0,
                        payload_n: 0.0,
                        peak_force_n: peak_f,
                        steps_taken: total_steps,
                    };
                }
            }
        }
        let moved = (st.ee_pos - start).dot(&d_hat);
        if release_at_end {
            let (s_o, _) = self.compliant_hold(100.0, 0.04, Vector3::zeros());
            st = s_o;
            self.held_grip_half_m = 0.04;
        }
        ExecutionResult {
            primitive: "constrained_slide".into(),
            event: if moved >= 0.75 * distance_m { PrimitiveEvent::Success } else { PrimitiveEvent::Timeout },
            success: moved >= 0.75 * distance_m,
            message: format!("Slide finished at {:.1}/{:.1} cm.", moved * 100.0, distance_m * 100.0),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }

    /// Primitive 4: Compliant rotary knob twist (`radius <= 0.025`) OR hinged cabinet door arc (`radius > 0.025`).
    pub fn constrained_hinge(
        &mut self,
        hinge_axis: Vector3<f64>,
        tangent_hint: Option<Vector3<f64>>,
        sweep_angle_rad: f64,
        radius_hint_m: f64,
        max_force_n: f64,
        release_at_end: bool,
    ) -> ExecutionResult {
        let mut st = self.sim.lock().unwrap().get_proprio();
        let start = st.ee_pos;
        let r_start = st.ee_rot;
        let grip_cmd = self.held_grip_half_m;
        let ax = if hinge_axis.norm() > 1e-6 { hinge_axis.normalize() } else { Vector3::z() };
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;

        if radius_hint_m <= 0.025 {
            // Mode A: In-place rotary stove knob twist!
            self.set_status(format!("Twisting rotary knob {:.0} deg", sweep_angle_rad.to_degrees()));
            let n_steps = self.steps_for_ms((sweep_angle_rad.abs() / 1.1 * 1000.0).clamp(450.0, 1800.0));
            for k in 0..n_steps {
                let th = sweep_angle_rad * ((k + 1) as f64 / n_steps as f64);
                let rd = rot_axis_angle(ax, th) * r_start;
                let v_des = (4.0 * (start - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
                let tau = self.controller.compute_torque(&st, v_des, Vector3::new(135.0, 135.0, 135.0), &rd, Vector3::zeros(), 110.0);
                let (s_new, est) = self.step_physics(&tau, grip_cmd);
                st = s_new;
                total_steps += 1;
                if est.ready {
                    peak_f = peak_f.max(est.ee_force_sustained.norm());
                }
            }
            if release_at_end {
                let (s_o, _) = self.compliant_hold(110.0, 0.04, Vector3::zeros());
                st = s_o;
                self.held_grip_half_m = 0.04;
                let up = Vector3::new(st.ee_pos.x, st.ee_pos.y, st.ee_pos.z + 0.12);
                let (_, st_u, _, _, ns) = self.transit_to(up, &st.ee_rot, 0.04, 0.24, 0.015, 700.0, Vector3::zeros(), 50.0, None);
                st = st_u;
                total_steps += ns;
            }
            return ExecutionResult {
                primitive: "constrained_hinge".into(),
                event: PrimitiveEvent::Success,
                success: true,
                message: format!("Twisted rotary knob {:.0} deg cleanly.", sweep_angle_rad.to_degrees()),
                jaw_width_mm: st.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        // Mode B: Hinged cabinet door circular arc!
        self.set_status(format!("Swinging hinged door {:.0} deg", sweep_angle_rad.to_degrees()));
        let t_hat = tangent_hint.unwrap_or(-Vector3::y()).normalize();
        // Hinge pivot sits perpendicular to tangent_hint & hinge_axis at radius_hint_m
        let radial = ax.cross(&t_hat).normalize();
        let pivot = start - radial * radius_hint_m;
        let r0 = start - pivot;
        let n_steps = self.steps_for_ms((sweep_angle_rad.abs() / 0.75 * 1000.0).clamp(650.0, 2400.0));
        for k in 0..n_steps {
            let th = sweep_angle_rad * ((k + 1) as f64 / n_steps as f64);
            let rot_k = rot_axis_angle(ax, th);
            let p_des = pivot + rot_k * r0;
            let r_des = rot_k * r_start;
            let err = p_des - st.ee_pos;
            let v_des = (4.5 * err).map(|c| c.clamp(-0.12, 0.12));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(82.0, 82.0, 85.0), &r_des, Vector3::zeros(), 68.0);
            let (s_new, est) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;
            if est.ready && k > self.steps_for_ms(60.0) {
                let f_mag = est.ee_force_sustained.norm();
                peak_f = peak_f.max(f_mag);
                if f_mag > max_force_n {
                    return ExecutionResult {
                        primitive: "constrained_hinge".into(),
                        event: PrimitiveEvent::Jam,
                        success: false,
                        message: format!("Door swing halted by EVENT_JAM ({:.1} N).", f_mag),
                        jaw_width_mm: st.finger_width_m * 1000.0,
                        payload_n: 0.0,
                        peak_force_n: peak_f,
                        steps_taken: total_steps,
                    };
                }
            }
        }
        if release_at_end {
            let (s_o, _) = self.compliant_hold(110.0, 0.04, Vector3::zeros());
            st = s_o;
            self.held_grip_half_m = 0.04;
        }
        ExecutionResult {
            primitive: "constrained_hinge".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("Swung hinged door {:.0} deg cleanly.", sweep_angle_rad.to_degrees()),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }

    /// Primitive 5: Transport held kettle/pitcher above receiving tea cup and smoothly pour in SO(3)!
    pub fn pivot_and_pour(&mut self, cup_pos: Vector3<f64>, angle_rad: f64) -> ExecutionResult {
        self.set_status(format!("Pouring into cup at [{:.2}, {:.2}]", cup_pos.x, cup_pos.y));
        let mut total_steps = 0usize;
        let grip_cmd = self.held_grip_half_m;
        let st0 = self.sim.lock().unwrap().get_proprio();
        let r_up = st0.ee_rot;
        let f_comp = Vector3::new(0.0, 0.0, self.estimated_payload_n.max(2.6));

        // Smooth low-jerk lift first (prevents vessel slip!), then position rim behind cup center for ballistic pour!
        let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, self.table_z + 0.24);
        let (_, _, _, _, ns1) = self.transit_to(lift_pt, &r_up, grip_cmd, 0.13, 0.015, 1800.0, f_comp, 82.0, None);
        total_steps += ns1;

        // Pour direction perpendicular to gripper jaw axis Y
        let mut pour_dir = Vector3::new(r_up[(0, 0)], r_up[(1, 0)], 0.0);
        if pour_dir.norm() < 1e-4 {
            pour_dir = Vector3::x();
        } else {
            pour_dir = pour_dir.normalize();
        }
        // Pivot axis = Z x pour_dir so +angle_rad tilts top of vessel toward +pour_dir!
        let tilt_axis = Vector3::z().cross(&pour_dir).normalize();
        // Account for vessel rim lever + gentle ballistic pour arc -> drizzle beads dead-center into mug!
        let pour_pos = Vector3::new(
            cup_pos.x - 0.066 * pour_dir.x,
            cup_pos.y - 0.066 * pour_dir.y,
            (cup_pos.z + 0.062).max(self.table_z + 0.130),
        );
        let (_, mut st, _, _, ns2) = self.transit_to(pour_pos, &r_up, grip_cmd, 0.16, 0.014, 2000.0, f_comp, 84.0, None);
        total_steps += ns2;

        // Smooth gentle SO(3) pour tilt (0 -> angle_rad over 1.65 s so beads drizzle softly straight into cup!)
        let tilt_target = angle_rad.clamp(1.6, 2.38);
        let n_pour = self.steps_for_ms(1650.0);
        for k in 0..n_pour {
            let th = tilt_target * ((k + 1) as f64 / n_pour as f64);
            let rd = rot_axis_angle(tilt_axis, th) * r_up;
            let v_des = (4.5 * (pour_pos - st.ee_pos)).map(|c| c.clamp(-0.07, 0.07));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(145.0, 145.0, 150.0), &rd, f_comp, 135.0);
            let (s_new, _) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }
        // Hold tilted 850 ms with gentle barista micro-shake so every water & milk bead pours cleanly!
        let r_tilted = rot_axis_angle(tilt_axis, tilt_target) * r_up;
        let n_hold = self.steps_for_ms(850.0);
        for k in 0..n_hold {
            let phase = (k as f64 / n_hold as f64) * 4.0 * PI;
            let p_shake = pour_pos + Vector3::new(0.0, 0.0, 0.008 * phase.sin());
            let v_des = (4.5 * (p_shake - st.ee_pos)).map(|c| c.clamp(-0.06, 0.06));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(145.0, 145.0, 150.0), &r_tilted, f_comp, 135.0);
            let (s_new, _) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }
        // Tilt smoothly back upright
        let n_back = self.steps_for_ms(750.0);
        for k in 0..n_back {
            let frac = 1.0 - ((k + 1) as f64 / n_back as f64);
            let rd = rot_axis_angle(tilt_axis, tilt_target * frac) * r_up;
            let v_des = (4.0 * (pour_pos - st.ee_pos)).map(|c| c.clamp(-0.07, 0.07));
            let tau = self.controller.compute_torque(&st, v_des, Vector3::new(90.0, 90.0, 95.0), &rd, 0.5 * f_comp, 100.0);
            let (s_new, _) = self.step_physics(&tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }

        ExecutionResult {
            primitive: "pivot_and_pour".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("Poured cleanly ({:.0} deg tilt).", tilt_target.to_degrees()),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: self.estimated_payload_n,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Primitive 6: Open gripper and smoothly return to camera-clear observation posture.
    pub fn release_and_clear(&mut self) -> ExecutionResult {
        self.set_status("Returning arm to observation posture");
        self.held_grip_half_m = 0.04;
        self.estimated_payload_n = 0.0;
        self.last_grasp_affordance.clear();

        let (mut st, _) = self.compliant_hold(90.0, 0.04, Vector3::zeros());
        let lift_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, (st.ee_pos.z + 0.12).max(self.table_z + 0.32).min(self.table_z + 0.42));
        let (_, st_l, _, _, mut total_steps) = self.transit_to(lift_pt, &st.ee_rot, 0.04, 0.28, 0.018, 900.0, Vector3::zeros(), 50.0, None);
        st = st_l;

        let q_clear = SVector::<f64, 7>::from_column_slice(&PANDA_OBSERVATION_Q);
        let n_ret = self.steps_for_ms(900.0);
        for _ in 0..n_ret {
            if (q_clear - st.q).norm() < 0.04 && st.qdot.norm() < 0.06 {
                break;
            }
            let mut tau = st.h_bias + 75.0 * (q_clear - st.q) - 15.0 * st.qdot;
            for i in 0..7 {
                tau[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
            }
            let (s_new, _) = self.step_physics(&tau, 0.04);
            st = s_new;
            total_steps += 1;
        }
        if let Ok(mut snap) = self.snapshot.write() {
            snap.viz.planned_path.clear();
            snap.viz.target_pos = None;
        }
        ExecutionResult {
            primitive: "release_and_clear".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: "Released gripper and cleared camera view.".into(),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
