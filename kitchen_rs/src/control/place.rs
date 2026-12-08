//! Primitive 2: `guarded_transport_and_place` with Level Re-Aligning Stove/Counter Touchdown
//! and URDF-Optimal 180-Degree Cup Inversion.

use crate::control::impedance::{level_upright_frame, rot_axis_angle, so3_log_error};
use crate::control::motion::DualArmController;
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::physics::mujoco::MujocoSim;
use crate::physics::types::{ArmId, PANDA_Q_MAX, PANDA_Q_MIN};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use std::f64::consts::PI;

impl DualArmController {
    fn pick_best_invert_flip_axis(
        &mut self,
        arm: ArmId,
        flip_pos: Vector3<f64>,
        desc_pos: Vector3<f64>,
        r_start: &Matrix3<f64>,
        q_seed: &SVector<f64, 7>,
    ) -> Vector3<f64> {
        let candidates = [Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y()];
        let mut sim = self.sim.lock().unwrap();
        fn ik_step(
            sim: &mut MujocoSim,
            arm: ArmId,
            pos_t: Vector3<f64>,
            r_t: &Matrix3<f64>,
            q_in: SVector<f64, 7>,
            iters: usize,
        ) -> SVector<f64, 7> {
            let mut q = q_in;
            for _ in 0..iters {
                let (pc, rc, jp, jr, _) = sim.compute_arm_kinematics(arm, &q);
                let ep = pos_t - pc;
                let eo = so3_log_error(r_t, &rc);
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
                q = ik_step(&mut sim, arm, flip_pos, &rk, q, 6);
            }
            let r_inv = rot_axis_angle(ax, PI) * r_start;
            let q_hi = ik_step(&mut sim, arm, flip_pos, &r_inv, q, 18);
            let q_lo = ik_step(&mut sim, arm, desc_pos, &r_inv, q_hi, 36);
            let (p_lo, r_lo, _, _, ls_lo) = sim.compute_arm_kinematics(arm, &q_lo);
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

    pub fn guarded_transport_and_place(
        &mut self,
        arm: ArmId,
        target_pos: Vector3<f64>,
        upright_lock: bool,
        touchdown_force: f64,
        release_on_place: bool,
        invert: bool,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[{}] {} to [{:.2}, {:.2}, {:.2}]",
            arm.as_str(),
            if invert { "Inverting & placing" } else { "Transporting & placing" },
            target_pos.x,
            target_pos.y,
            target_pos.z
        ));
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;
        let grip_cmd = self.arm_state(arm).held_grip_half_m;
        let bottom_off = self.arm_state(arm).held_bottom_offset_m;
        let st0 = self.sim.lock().unwrap().get_arm_proprio(arm);

        // Always re-level the wrist vertically when upright_lock is requested so kettles & pitchers
        // land 100% flat and upright back onto the induction stove or countertop!
        let mut r_carry = if upright_lock && !invert {
            level_upright_frame(&st0.ee_rot)
        } else {
            st0.ee_rot
        };

        // Phase 1: Lift vertically to safe clearance & measure suspended MIHC payload weight
        let hover_z = (target_pos.z + bottom_off + if invert { 0.24 } else { 0.16 })
            .clamp(self.table_z + if invert { 0.27 } else { 0.22 }, self.table_z + 0.40);
        let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, hover_z);
        let (_, _, _, pf, ns) = self.transit_to(
            arm,
            lift_pt,
            &r_carry,
            grip_cmd,
            0.18,
            0.015,
            1600.0,
            Vector3::new(0.0, 0.0, 2.2),
            84.0,
            None,
        );
        peak_f = peak_f.max(pf);
        total_steps += ns;

        let mut fz_samples = Vec::with_capacity(60);
        let mut st = self.sim.lock().unwrap().get_arm_proprio(arm);
        let p_meas = st.ee_pos;
        for _ in 0..self.steps_for_ms(100.0) {
            let v_des = (4.0 * (p_meas - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(105.0, 105.0, 115.0),
                &r_carry,
                Vector3::new(0.0, 0.0, 2.2),
                82.0,
                None,
            );
            let (s_new, est, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;
            if est.ready {
                fz_samples.push(-est.ee_force_sustained.z);
            }
        }
        fz_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let payload_n = if fz_samples.is_empty() {
            2.2
        } else {
            fz_samples[fz_samples.len() / 2].clamp(0.0, 20.0)
        };
        self.arm_state_mut(arm).estimated_payload_n = payload_n;
        let f_comp = Vector3::new(0.0, 0.0, payload_n);

        // Phase 2: Transit smoothly to hover directly above target
        let hover_goal = Vector3::new(target_pos.x, target_pos.y, hover_z);
        let (_, st_h, _, pf2, ns2) = self.transit_to(
            arm,
            hover_goal,
            &r_carry,
            grip_cmd,
            0.22,
            0.012,
            2200.0,
            f_comp,
            if upright_lock { 92.0 } else { 58.0 },
            None,
        );
        st = st_h;
        peak_f = peak_f.max(pf2);
        total_steps += ns2;

        // Phase 2b: Optional clear-air 180-deg inversion
        if invert {
            let desc_pos = Vector3::new(target_pos.x, target_pos.y, (target_pos.z + 0.126).max(self.table_z + 0.126));
            let flip_axis = self.pick_best_invert_flip_axis(arm, hover_goal, desc_pos, &st.ee_rot, &st.q);
            let r_start = st.ee_rot;
            let n_flip = self.steps_for_ms(850.0);
            for k in 0..n_flip {
                let th = PI * ((k + 1) as f64 / n_flip as f64).min(1.0);
                let rd = rot_axis_angle(flip_axis, th) * r_start;
                let v_des = (4.0 * (hover_goal - st.ee_pos)).map(|c| c.clamp(-0.09, 0.09));
                let tau = self.controllers[arm.index()].compute_torque(&st, v_des, Vector3::new(125.0, 125.0, 125.0), &rd, f_comp, 145.0, None);
                let (s_new, _, _) = self.step_active_arm(arm, &tau, grip_cmd);
                st = s_new;
                total_steps += 1;
            }
            let r_inv = rot_axis_angle(flip_axis, PI) * r_start;
            for _ in 0..self.steps_for_ms(180.0) {
                let v_des = (4.0 * (hover_goal - st.ee_pos)).map(|c| c.clamp(-0.05, 0.05));
                let tau = self.controllers[arm.index()].compute_torque(&st, v_des, Vector3::new(125.0, 125.0, 125.0), &r_inv, f_comp, 145.0, None);
                let (s_new, _, _) = self.step_active_arm(arm, &tau, grip_cmd);
                st = s_new;
                total_steps += 1;
            }
            r_carry = r_inv;
        }

        // Phase 3: Guarded vertical descent respecting exact `held_bottom_offset_m`!
        let desc_z = if invert {
            (target_pos.z + 0.125).max(self.table_z + 0.125)
        } else if target_pos.z > self.table_z + 0.06 {
            // High drop target (e.g. dropping tea bag/sugar above mug opening)
            target_pos.z + 0.015
        } else {
            // Placing vessel/object gently flat onto counter or induction stove!
            (target_pos.z + bottom_off - 0.006).max(self.table_z + 0.018)
        };
        let desc_goal = Vector3::new(target_pos.x, target_pos.y, desc_z);
        let n_desc = self.steps_for_ms(2400.0);
        let min_chk = self.steps_for_ms(if invert { 60.0 } else { 45.0 });
        let mut touchdown = false;
        let mut td_n = 0.0f64;

        for step in 0..n_desc {
            let err = desc_goal - st.ee_pos;
            if err.z > -0.004 && err.xy().norm() < 0.014 {
                break;
            }
            let v_des = Vector3::new(
                (4.8 * err.x).clamp(-0.08, 0.08),
                (4.8 * err.y).clamp(-0.08, 0.08),
                if err.z < -0.004 { if invert { -0.095 } else { -0.075 } } else { (3.0 * err.z).clamp(-0.04, 0.04) },
            );
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(145.0, 145.0, 150.0),
                &r_carry,
                f_comp,
                if invert { 140.0 } else { 96.0 },
                None,
            );
            let (s_new, est, _) = self.step_active_arm(arm, &tau, grip_cmd);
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

        // Phase 4: Zero-velocity settle + gentle open + vertical clear lift (zero vessel knock-over!)
        if release_on_place {
            let (s_h, _) = self.compliant_hold(arm, 85.0, grip_cmd, 0.25 * f_comp);
            st = s_h;
            {
                let a = self.arm_state_mut(arm);
                a.held_grip_half_m = 0.04;
                a.estimated_payload_n = 0.0;
                a.last_grasp_affordance.clear();
                a.is_holding = false;
            }

            let n_open = self.steps_for_ms(160.0);
            let p_rel = st.ee_pos;
            for k in 0..n_open {
                let frac = ((k + 1) as f64 / n_open as f64).min(1.0);
                let g_open = grip_cmd + frac * (0.04 - grip_cmd);
                let v_des = (4.0 * (p_rel - st.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
                let tau = self.controllers[arm.index()].compute_torque(
                    &st,
                    v_des,
                    Vector3::new(75.0, 75.0, 80.0),
                    &r_carry,
                    Vector3::zeros(),
                    if invert { 95.0 } else { 75.0 },
                    None,
                );
                let (s_new, _, _) = self.step_active_arm(arm, &tau, g_open);
                st = s_new;
                total_steps += 1;
            }

            if invert {
                let mut lat = Vector3::new(r_carry[(0, 0)], r_carry[(1, 0)], 0.0);
                lat = if lat.norm() < 1e-4 { Vector3::x() } else { lat.normalize() };
                let p_a = st.ee_pos + 0.11 * lat;
                let p_b = st.ee_pos - 0.11 * lat;
                let ctr = Vector3::new(0.45, 0.0, st.ee_pos.z);
                let ret_lat = if (p_a - ctr).xy().norm() <= (p_b - ctr).xy().norm() { p_a } else { p_b };
                let (_, st_l, _, _, ns_l) = self.transit_to(arm, ret_lat, &r_carry, 0.04, 0.20, 0.016, 800.0, Vector3::zeros(), 80.0, None);
                total_steps += ns_l;
                let up_pt = Vector3::new(st_l.ee_pos.x, st_l.ee_pos.y, (st_l.ee_pos.z + 0.15).min(self.table_z + 0.38));
                let (_, st_u, _, _, ns_u) = self.transit_to(arm, up_pt, &r_carry, 0.04, 0.24, 0.016, 800.0, Vector3::zeros(), 55.0, None);
                st = st_u;
                total_steps += ns_u;
            } else {
                let up_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, (st.ee_pos.z + 0.13).min(self.table_z + 0.38));
                let (_, st_u, _, _, ns_u) = self.transit_to(arm, up_pt, &r_carry, 0.04, 0.22, 0.016, 850.0, Vector3::zeros(), 68.0, None);
                st = st_u;
                total_steps += ns_u;
            }
        }

        ExecutionResult {
            arm,
            primitive: "guarded_transport_and_place".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!(
                "[{}] {} object (payload={:.2} N, touchdown={} at {:.2} N).",
                arm.as_str(),
                if invert { "Inverted & placed" } else { "Placed" },
                payload_n,
                touchdown,
                td_n
            ),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }
}
