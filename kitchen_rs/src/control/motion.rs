//! Dual-Arm Physics Stepping, Idle-Arm Posture Hold, Snapshot Streaming & Core Transit Motion.

use crate::control::impedance::OperationalSpaceController;
use crate::control::observer::{ForceEstimate, MomentumObserver};
use crate::control::types::{ArmGraspState, ExecutionResult, PrimitiveEvent, SharedRenderSnapshot};
use crate::control::valet::ValetRuntime;
use crate::deformable::world::DeformableWorld;
use crate::physics::mujoco::MujocoSim;
use crate::physics::types::{ArmId, DualArmProprio, PANDA_TORQUE_LIMIT, ProprioState};
use crate::scene::config::KitchenConfig;
use glam::Vec3;
use nalgebra::{Matrix3, SVector, Vector3};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Cartesian transit goal for one arm during simultaneous dual-arm motion (`transit_both_arms`).
#[derive(Clone, Debug)]
pub struct ArmTransitTarget {
    pub goal_pos: Vector3<f64>,
    pub r_des: Matrix3<f64>,
    pub grip_half_m: f64,
    pub max_speed: f64,
    pub pos_tol: f64,
    pub f_comp: Vector3<f64>,
    pub kp_ori: f64,
}

/// Synchronized dual-arm step telemetry emitted to optional VLA dataset recorders.
#[derive(Clone, Debug)]
pub struct StepTelemetry {
    pub step_idx: usize,
    pub sim_time_s: f64,
    pub dual_proprio: DualArmProprio,
    pub action_grip: [f64; 2],
    pub active_arm: ArmId,
    pub status: String,
}

pub struct DualArmController {
    pub sim: Arc<Mutex<MujocoSim>>,
    pub cfg: KitchenConfig,
    pub snapshot: Arc<RwLock<SharedRenderSnapshot>>,
    pub deformables: DeformableWorld,
    pub valet: ValetRuntime,
    pub controllers: [OperationalSpaceController; 2],
    pub observers: [MomentumObserver; 2],
    pub arm_states: [ArmGraspState; 2],
    pub hold_q: [SVector<f64, 7>; 2],
    pub table_z: f64,
    pub realtime_pacing: bool,
    pub telemetry_log: Option<Vec<StepTelemetry>>,

    step_counter: usize,
    last_snap_time: Instant,
    last_step_pace: Instant,
}

impl DualArmController {
    pub fn new(
        sim: Arc<Mutex<MujocoSim>>,
        cfg: KitchenConfig,
        snapshot: Arc<RwLock<SharedRenderSnapshot>>,
        realtime_pacing: bool,
    ) -> Self {
        let hold_l = SVector::<f64, 7>::from_column_slice(&ArmId::Left.observation_q());
        let hold_r = SVector::<f64, 7>::from_column_slice(&ArmId::Right.observation_q());
        let deformables = DeformableWorld::new(&cfg).expect("load embedded NeDO deformable weights");
        Self {
            sim,
            cfg,
            snapshot,
            deformables,
            valet: ValetRuntime::new(),
            controllers: [
                OperationalSpaceController::for_arm(ArmId::Left),
                OperationalSpaceController::for_arm(ArmId::Right),
            ],
            observers: [MomentumObserver::default(), MomentumObserver::default()],
            arm_states: [ArmGraspState::default(), ArmGraspState::default()],
            hold_q: [hold_l, hold_r],
            table_z: 0.0,
            realtime_pacing,
            telemetry_log: None,
            step_counter: 0,
            last_snap_time: Instant::now(),
            last_step_pace: Instant::now(),
        }
    }

    pub fn dt(&self) -> f64 {
        self.sim.lock().unwrap().dt()
    }

    pub fn steps_for_ms(&self, ms: f64) -> usize {
        ((ms * 1e-3) / self.dt()).round().max(1.0) as usize
    }

    pub fn arm_state(&self, arm: ArmId) -> &ArmGraspState {
        &self.arm_states[arm.index()]
    }

    pub fn arm_state_mut(&mut self, arm: ArmId) -> &mut ArmGraspState {
        &mut self.arm_states[arm.index()]
    }

    pub fn is_holding_object(&self, arm: ArmId, finger_width_m: f64) -> bool {
        if finger_width_m <= 0.003 {
            return false;
        }
        if finger_width_m < 0.072 {
            return true;
        }
        finger_width_m < 0.0788 && self.arm_states[arm.index()].held_grip_half_m < 0.0385
    }

    pub fn set_status(&self, msg: impl Into<String>) {
        if let Ok(mut s) = self.snapshot.write() {
            s.status_text = msg.into();
        }
    }

    pub fn sync_hold_postures(&mut self) {
        let dual = self.sim.lock().unwrap().get_dual_proprio();
        self.hold_q[0] = dual.left.q;
        self.hold_q[1] = dual.right.q;
    }

    pub fn publish_snapshot(&mut self, dual: Option<&DualArmProprio>) {
        let dt_wall = self.last_snap_time.elapsed().as_secs_f64();
        let (geoms, thermal_dt, sim_t) = {
            let sim = self.sim.lock().unwrap();
            let g = sim.snapshot_geoms();
            let t = sim.dt() as f32 * 8.0;
            let st_t = dual.map(|d| d.left.timestamp_s).unwrap_or(0.0);
            (g, t, st_t)
        };
        if let Ok(mut snap) = self.snapshot.write() {
            {
                let sim = self.sim.lock().unwrap();
                snap.thermal.update(&sim, &self.cfg, thermal_dt);
            }
            snap.geoms = geoms;
            snap.deformables = self.deformables.snapshot_render_meshes();
            snap.viz.valet_path = self.valet.active_path_3d.clone();
            snap.viz.valet_base_xy = [self.valet.cmd_base[0] as f32, self.valet.cmd_base[1] as f32];
            snap.sim_time_s = sim_t;
            if let Some(d) = dual {
                let viz = &mut snap.viz;
                for (ep, trail) in [
                    (d.left.ee_pos, &mut viz.left.executed_trail),
                    (d.right.ee_pos, &mut viz.right.executed_trail),
                ] {
                    let p3 = Vec3::new(ep.x as f32, ep.y as f32, ep.z as f32);
                    if trail.last().map(|last| (*last - p3).length() > 0.008).unwrap_or(true) {
                        trail.push(p3);
                        if trail.len() > 72 {
                            trail.remove(0);
                        }
                    }
                }
            }
            if dt_wall > 1e-4 {
                snap.physics_hz = 8.0 / dt_wall;
            }
        }
        self.last_snap_time = Instant::now();
    }

    /// Steps physics for BOTH Chef kitchen arms AND Mobile Valet (4 arms + holonomic base)
    /// concurrently in a single 500 Hz MuJoCo step, updating momentum observers, NeDO deformables,
    /// live Metal render snapshots, and VLA telemetry!
    pub fn step_both_arms(
        &mut self,
        tau_left: &SVector<f64, 7>,
        grip_left: f64,
        tau_right: &SVector<f64, 7>,
        grip_right: f64,
        primary_arm: ArmId,
    ) -> (DualArmProprio, ForceEstimate, ForceEstimate) {
        let (dt, hh_pre) = {
            let mut sim = self.sim.lock().unwrap();
            let dt = sim.dt();
            let hh = sim.get_household_proprio();
            (dt, hh)
        };

        // Tick Mobile Valet concurrently in the exact same 500 Hz loop!
        let (tau_ml, g_ml, tau_mr, g_mr, base_cmd) =
            self.valet.compute_step(&hh_pre, &mut self.deformables, dt);

        let hh_post = {
            let mut sim = self.sim.lock().unwrap();
            sim.step_household(
                tau_left,
                grip_left,
                tau_right,
                grip_right,
                &tau_ml,
                g_ml,
                &tau_mr,
                g_mr,
                base_cmd,
            );
            sim.get_household_proprio()
        };
        let dual_post = hh_post.chef.clone();

        let est_l = self.observers[0].update(&dual_post.left, tau_left, dt);
        let est_r = self.observers[1].update(&dual_post.right, tau_right, dt);
        self.hold_q[0] = dual_post.left.q;
        self.hold_q[1] = dual_post.right.q;
        self.step_counter += 1;

        // Couple pretrained 113K NeDO deformable physics across BOTH Kitchen & Bedroom at 62.5 Hz!
        if self.step_counter % 8 == 0 {
            self.deformables.step_with_household(&hh_post, (8.0 * dt) as f32);
        }

        if self.step_counter % 8 == 0 {
            self.publish_snapshot(Some(&dual_post));
            if self.realtime_pacing {
                let target = Duration::from_secs_f64((8.0 * dt) / 1.25);
                let elapsed = self.last_step_pace.elapsed();
                if elapsed < target {
                    std::thread::sleep(target - elapsed);
                }
                self.last_step_pace = Instant::now();
            }
        }
        // Record compact VLA telemetry at 20 Hz (every 25 steps at 500 Hz physics) when enabled
        if let Some(log) = &mut self.telemetry_log {
            if self.step_counter % 25 == 0 {
                let status = self
                    .snapshot
                    .read()
                    .map(|s| s.status_text.clone())
                    .unwrap_or_default();
                log.push(StepTelemetry {
                    step_idx: self.step_counter,
                    sim_time_s: dual_post.left.timestamp_s,
                    dual_proprio: dual_post.clone(),
                    action_grip: [grip_left, grip_right],
                    active_arm: primary_arm,
                    status,
                });
            }
        }

        (dual_post, est_l, est_r)
    }

    /// Steps physics for ONE active arm while the sibling arm smoothly holds its locked posture & grip!
    pub fn step_active_arm(
        &mut self,
        arm: ArmId,
        tau_active: &SVector<f64, 7>,
        grip_active: f64,
    ) -> (ProprioState, ForceEstimate, DualArmProprio) {
        let other = arm.other();
        let dual_pre = self.sim.lock().unwrap().get_dual_proprio();
        let saved_other_q = self.hold_q[other.index()];
        let tau_other = self.controllers[other.index()]
            .compute_joint_hold(dual_pre.arm(other), &saved_other_q);
        let grip_other = self.arm_states[other.index()].held_grip_half_m;

        let (tau_l, g_l, tau_r, g_r) = match arm {
            ArmId::Left => (*tau_active, grip_active, tau_other, grip_other),
            ArmId::Right => (tau_other, grip_other, *tau_active, grip_active),
        };

        let (dual_post, est_l, est_r) = self.step_both_arms(&tau_l, g_l, &tau_r, g_r, arm);
        // Preserve idle arm's locked hold target without drift
        self.hold_q[other.index()] = saved_other_q;

        let (st_a, est_a) = match arm {
            ArmId::Left => (dual_post.left.clone(), est_l),
            ArmId::Right => (dual_post.right.clone(), est_r),
        };
        (st_a, est_a, dual_post)
    }

    /// Simultaneous collision-aware Cartesian transit for BOTH arms in the same 500 Hz loop.
    pub fn transit_both_arms(
        &mut self,
        left: &ArmTransitTarget,
        right: &ArmTransitTarget,
        max_ms: f64,
        enable_repulsion: bool,
    ) -> (bool, bool, DualArmProprio, usize) {
        let mut dual = self.sim.lock().unwrap().get_dual_proprio();
        let start_l = dual.left.ee_pos;
        let start_r = dual.right.ee_pos;

        if let Ok(mut snap) = self.snapshot.write() {
            let viz = &mut snap.viz;
            for (av, start, goal) in [
                (&mut viz.left, start_l, left.goal_pos),
                (&mut viz.right, start_r, right.goal_pos),
            ] {
                av.planned_path.clear();
                for k in 0..=16 {
                    let a = (k as f64) / 16.0;
                    let p = start * (1.0 - a) + goal * a;
                    av.planned_path.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
                }
                av.target_pos = Some(Vec3::new(goal.x as f32, goal.y as f32, goal.z as f32));
            }
        }

        let n_max = self.steps_for_ms(max_ms);
        let mut steps = 0usize;

        for _ in 0..n_max {
            let err_l = left.goal_pos - dual.left.ee_pos;
            let err_r = right.goal_pos - dual.right.ee_pos;
            let dist_l = err_l.norm();
            let dist_r = err_r.norm();
            if dist_l <= left.pos_tol && dist_r <= right.pos_tol {
                return (true, true, dual, steps);
            }

            let v_l = if dist_l <= left.pos_tol {
                (4.0 * err_l).map(|c| c.clamp(-0.04, 0.04))
            } else {
                let spd = (4.2 * dist_l).clamp(0.045, left.max_speed);
                (err_l / dist_l.max(1e-9)) * spd
            };
            let v_r = if dist_r <= right.pos_tol {
                (4.0 * err_r).map(|c| c.clamp(-0.04, 0.04))
            } else {
                let spd = (4.2 * dist_r).clamp(0.045, right.max_speed);
                (err_r / dist_r.max(1e-9)) * spd
            };

            let sp_for_l = if enable_repulsion { Some(dual.right.link_spheres.as_slice()) } else { None };
            let sp_for_r = if enable_repulsion { Some(dual.left.link_spheres.as_slice()) } else { None };

            let tau_l = self.controllers[0].compute_torque(
                &dual.left,
                v_l,
                Vector3::new(145.0, 145.0, 155.0),
                &left.r_des,
                left.f_comp,
                left.kp_ori,
                sp_for_l,
            );
            let tau_r = self.controllers[1].compute_torque(
                &dual.right,
                v_r,
                Vector3::new(145.0, 145.0, 155.0),
                &right.r_des,
                right.f_comp,
                right.kp_ori,
                sp_for_r,
            );
            let (d_post, _, _) =
                self.step_both_arms(&tau_l, left.grip_half_m, &tau_r, right.grip_half_m, ArmId::Right);
            dual = d_post;
            steps += 1;
        }

        let ok_l = (left.goal_pos - dual.left.ee_pos).norm() <= left.pos_tol * 2.2;
        let ok_r = (right.goal_pos - dual.right.ee_pos).norm() <= right.pos_tol * 2.2;
        (ok_l, ok_r, dual, steps)
    }

    /// Simultaneously returns BOTH arms to their camera-clear side observation postures.
    pub fn release_and_clear_both(&mut self) -> ExecutionResult {
        self.set_status("[Dual] Returning BOTH arms to observation postures");
        self.arm_states = [ArmGraspState::default(), ArmGraspState::default()];

        let mut dual = self.sim.lock().unwrap().get_dual_proprio();
        let lift_l = ArmTransitTarget {
            goal_pos: Vector3::new(dual.left.ee_pos.x, dual.left.ee_pos.y, (dual.left.ee_pos.z + 0.12).clamp(self.table_z + 0.28, self.table_z + 0.42)),
            r_des: dual.left.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.28,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 55.0,
        };
        let lift_r = ArmTransitTarget {
            goal_pos: Vector3::new(dual.right.ee_pos.x, dual.right.ee_pos.y, (dual.right.ee_pos.z + 0.12).clamp(self.table_z + 0.28, self.table_z + 0.42)),
            r_des: dual.right.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.28,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 55.0,
        };
        let (_, _, d_lift, mut total_steps) = self.transit_both_arms(&lift_l, &lift_r, 850.0, true);
        dual = d_lift;

        let q_l_clr = SVector::<f64, 7>::from_column_slice(&ArmId::Left.observation_q());
        let q_r_clr = SVector::<f64, 7>::from_column_slice(&ArmId::Right.observation_q());
        for _ in 0..self.steps_for_ms(950.0) {
            let dl = (q_l_clr - dual.left.q).norm();
            let dr = (q_r_clr - dual.right.q).norm();
            if dl < 0.045 && dr < 0.045 && dual.left.qdot.norm() < 0.07 && dual.right.qdot.norm() < 0.07 {
                break;
            }
            let mut tau_l = dual.left.h_bias + 78.0 * (q_l_clr - dual.left.q) - 16.0 * dual.left.qdot;
            let mut tau_r = dual.right.h_bias + 78.0 * (q_r_clr - dual.right.q) - 16.0 * dual.right.qdot;
            for i in 0..7 {
                tau_l[i] = tau_l[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
                tau_r[i] = tau_r[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
            }
            let (d_post, _, _) = self.step_both_arms(&tau_l, 0.04, &tau_r, 0.04, ArmId::Right);
            dual = d_post;
            total_steps += 1;
        }
        if let Ok(mut snap) = self.snapshot.write() {
            snap.viz.left.planned_path.clear();
            snap.viz.left.target_pos = None;
            snap.viz.right.planned_path.clear();
            snap.viz.right.target_pos = None;
        }
        ExecutionResult {
            arm: ArmId::Right,
            primitive: "release_and_clear_both".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: "[Dual] Released both grippers and cleared camera view simultaneously.".into(),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    pub fn compliant_hold(
        &mut self,
        arm: ArmId,
        ms: f64,
        grip_half_m: f64,
        f_comp: Vector3<f64>,
    ) -> (ProprioState, ForceEstimate) {
        let mut dual = self.sim.lock().unwrap().get_dual_proprio();
        let mut st = dual.arm(arm).clone();
        let p_hold = st.ee_pos;
        let r_hold = st.ee_rot;
        let mut est = ForceEstimate::zero();
        for _ in 0..self.steps_for_ms(ms) {
            let v_des = (4.0 * (p_hold - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(95.0, 95.0, 105.0),
                &r_hold,
                f_comp,
                68.0,
                None,
            );
            let res = self.step_active_arm(arm, &tau, grip_half_m);
            st = res.0;
            est = res.1;
            dual = res.2;
            let _ = &dual;
        }
        (st, est)
    }

    /// Collision-aware smooth Cartesian transit for `arm` with live 3D planned-path overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn transit_to(
        &mut self,
        arm: ArmId,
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
        let mut dual = self.sim.lock().unwrap().get_dual_proprio();
        let mut st = dual.arm(arm).clone();
        let start = st.ee_pos;

        if let Ok(mut snap) = self.snapshot.write() {
            let av = match arm {
                ArmId::Left => &mut snap.viz.left,
                ArmId::Right => &mut snap.viz.right,
            };
            av.planned_path.clear();
            for k in 0..=16 {
                let a = (k as f64) / 16.0;
                let p = start * (1.0 - a) + goal_pos * a;
                av.planned_path.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
            }
            av.target_pos = Some(Vec3::new(goal_pos.x as f32, goal_pos.y as f32, goal_pos.z as f32));
        }

        let n_max = self.steps_for_ms(max_ms);
        let min_check = self.steps_for_ms(45.0);
        let mut peak_f = 0.0f64;
        let mut est = ForceEstimate::zero();
        let mut steps = 0usize;

        for step in 0..n_max {
            let err = goal_pos - st.ee_pos;
            let dist = err.norm();
            if dist <= pos_tol {
                return (PrimitiveEvent::Success, st, est, peak_f, steps);
            }
            let spd = (4.2 * dist).clamp(0.045, max_speed);
            let v_des = (err / dist.max(1e-9)) * spd;
            let other_sp = &dual.arm(arm.other()).link_spheres;
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(145.0, 145.0, 155.0),
                r_des,
                f_comp,
                kp_ori,
                Some(other_sp),
            );
            let res = self.step_active_arm(arm, &tau, grip_half_m);
            st = res.0;
            est = res.1;
            dual = res.2;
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

    /// Open `arm` gripper and smoothly retract it to its camera-clear side observation posture.
    pub fn release_and_clear(&mut self, arm: ArmId) -> ExecutionResult {
        self.set_status(format!("[{}] Returning to observation posture", arm.as_str()));
        self.arm_states[arm.index()] = ArmGraspState::default();

        let (mut st, _) = self.compliant_hold(arm, 90.0, 0.04, Vector3::zeros());
        let lift_pt = Vector3::new(
            st.ee_pos.x,
            st.ee_pos.y,
            (st.ee_pos.z + 0.12).max(self.table_z + 0.30).min(self.table_z + 0.42),
        );
        let (_, st_l, _, _, mut total_steps) =
            self.transit_to(arm, lift_pt, &st.ee_rot, 0.04, 0.28, 0.018, 900.0, Vector3::zeros(), 55.0, None);
        st = st_l;

        let q_clear = SVector::<f64, 7>::from_column_slice(&arm.observation_q());
        for _ in 0..self.steps_for_ms(950.0) {
            if (q_clear - st.q).norm() < 0.04 && st.qdot.norm() < 0.06 {
                break;
            }
            let mut tau = st.h_bias + 78.0 * (q_clear - st.q) - 16.0 * st.qdot;
            for i in 0..7 {
                tau[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
            }
            let (s_new, _, _) = self.step_active_arm(arm, &tau, 0.04);
            st = s_new;
            total_steps += 1;
        }
        self.hold_q[arm.index()] = st.q;

        if let Ok(mut snap) = self.snapshot.write() {
            let av = match arm {
                ArmId::Left => &mut snap.viz.left,
                ArmId::Right => &mut snap.viz.right,
            };
            av.planned_path.clear();
            av.target_pos = None;
        }

        ExecutionResult {
            arm,
            primitive: "release_and_clear".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("[{}] Released gripper and cleared camera view.", arm.as_str()),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
