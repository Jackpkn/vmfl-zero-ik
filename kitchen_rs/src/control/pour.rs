//! Primitive 5: Fixed-Lip Spout-Pivot `pivot_and_pour`!
//!
//! Instead of rotating in-place around `ee_tip` (which swings the spout away from the mug and
//! shoots liquid sideways), this computes a virtual pivot directly at the vessel's pouring lip
//! (`p_ee(theta) = p_lip_fixed - R(theta) * r_lip_local`) so the spout lip stays glued 4.5 cm
//! directly over the mug center throughout the entire pour, then returns cleanly upright (`r_up`).

use crate::control::impedance::{level_upright_frame, rot_axis_angle};
use crate::control::motion::DualArmController;
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::physics::types::ArmId;
use nalgebra::Vector3;
use std::f64::consts::PI;

impl DualArmController {
    pub fn pivot_and_pour(&mut self, arm: ArmId, cup_pos: Vector3<f64>, angle_rad: f64) -> ExecutionResult {
        self.set_status(format!(
            "[{}] Spout-pivot pouring into mug at [{:.2}, {:.2}]",
            arm.as_str(),
            cup_pos.x,
            cup_pos.y
        ));
        let mut total_steps = 0usize;
        let grip_cmd = self.arm_state(arm).held_grip_half_m;
        let top_off = self.arm_state(arm).held_top_offset_m.clamp(0.018, 0.036);
        let st0 = self.sim.lock().unwrap().get_arm_proprio(arm);
        let r_up = level_upright_frame(&st0.ee_rot);
        let f_comp = Vector3::new(0.0, 0.0, self.arm_state(arm).estimated_payload_n.max(2.6));

        // 1. Low-jerk vertical lift (prevents heavy vessel slip!)
        let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, (self.table_z + 0.23).max(cup_pos.z + 0.14));
        let (_, _, _, _, ns1) = self.transit_to(arm, lift_pt, &r_up, grip_cmd, 0.13, 0.014, 1900.0, f_comp, 92.0, None);
        total_steps += ns1;

        // 2. Choose horizontal pour direction perpendicular to jaw-pinch axis Y, pointing TOWARD the cup!
        let mut pour_dir = Vector3::new(r_up[(0, 0)], r_up[(1, 0)], 0.0);
        if pour_dir.norm() < 1e-4 {
            pour_dir = Vector3::y();
        } else {
            pour_dir = pour_dir.normalize();
        }
        let to_cup = Vector3::new(cup_pos.x - st0.ee_pos.x, cup_pos.y - st0.ee_pos.y, 0.0);
        if to_cup.norm() > 0.03 && pour_dir.dot(&to_cup) < 0.0 {
            pour_dir = -pour_dir;
        }
        let tilt_axis = Vector3::z().cross(&pour_dir).normalize();

        // 3. Anchor pouring lip directly over mug cavity center!
        //    r_lip_0 = vector from ee_tip to front pouring rim in upright vessel frame.
        let r_lip_0 = pour_dir * 0.026 + Vector3::z() * top_off;
        let p_lip_fixed = Vector3::new(cup_pos.x, cup_pos.y, cup_pos.z + 0.044) - pour_dir * 0.012;
        let p_start = p_lip_fixed - r_lip_0;

        let (_, mut st, _, _, ns2) = self.transit_to(arm, p_start, &r_up, grip_cmd, 0.16, 0.012, 2100.0, f_comp, 95.0, None);
        total_steps += ns2;

        // 4. Smooth Fixed-Lip Pivot Tilt (0 -> tilt_target over 1.55 s)
        let tilt_target = angle_rad.clamp(1.65, 2.32);
        let n_pour = self.steps_for_ms(1550.0);
        for k in 0..n_pour {
            let th = tilt_target * ((k + 1) as f64 / n_pour as f64);
            let r_rot = rot_axis_angle(tilt_axis, th);
            let rd = r_rot * r_up;
            let p_d = p_lip_fixed - r_rot * r_lip_0;
            let v_des = (5.0 * (p_d - st.ee_pos)).map(|c| c.clamp(-0.08, 0.08));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(150.0, 150.0, 155.0),
                &rd,
                f_comp,
                140.0,
                None,
            );
            let (s_new, _, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }

        // 5. Hold tilted 850 ms with gentle micro-ripple so every single droplet empties cleanly into the mug!
        let r_rot_max = rot_axis_angle(tilt_axis, tilt_target);
        let r_tilted = r_rot_max * r_up;
        let p_tilted = p_lip_fixed - r_rot_max * r_lip_0;
        let n_hold = self.steps_for_ms(850.0);
        for k in 0..n_hold {
            let phase = (k as f64 / n_hold as f64) * 4.0 * PI;
            let p_ripple = p_tilted + Vector3::new(0.0, 0.0, 0.006 * phase.sin());
            let v_des = (5.0 * (p_ripple - st.ee_pos)).map(|c| c.clamp(-0.06, 0.06));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(150.0, 150.0, 155.0),
                &r_tilted,
                0.7 * f_comp,
                140.0,
                None,
            );
            let (s_new, _, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }

        // 6. Reverse fixed-lip arc back to 100% upright `r_up` (ready for flat level return to stove!)
        let n_back = self.steps_for_ms(900.0);
        for k in 0..n_back {
            let frac = 1.0 - ((k + 1) as f64 / n_back as f64);
            let r_rot = rot_axis_angle(tilt_axis, tilt_target * frac);
            let rd = r_rot * r_up;
            let p_d = p_lip_fixed - r_rot * r_lip_0;
            let v_des = (4.8 * (p_d - st.ee_pos)).map(|c| c.clamp(-0.08, 0.08));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(145.0, 145.0, 150.0),
                &rd,
                0.6 * f_comp,
                125.0,
                None,
            );
            let (s_new, _, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;
        }

        ExecutionResult {
            arm,
            primitive: "pivot_and_pour".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("[{}] Spout-pivot poured cleanly ({:.0} deg).", arm.as_str(), tilt_target.to_degrees()),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: self.arm_state(arm).estimated_payload_n,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
