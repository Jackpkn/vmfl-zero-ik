//! Primitives 3 & 4: Articulated Kitchen Mechanisms —
//! `constrained_slide` (drawers) and `constrained_hinge` (rotary stove knobs, faucet valves,
//! fridge/microwave/cabinet doors).

use crate::control::impedance::rot_axis_angle;
use crate::control::motion::DualArmController;
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::physics::types::ArmId;
use nalgebra::Vector3;

impl DualArmController {
    /// Primitive 3: Compliant linear slide (drawers) with lateral compliance and JAM guard.
    pub fn constrained_slide(
        &mut self,
        arm: ArmId,
        direction: Vector3<f64>,
        distance_m: f64,
        max_force_n: f64,
        release_at_end: bool,
    ) -> ExecutionResult {
        self.set_status(format!("[{}] Sliding drawer {:.0} cm", arm.as_str(), distance_m * 100.0));
        let d_hat = if direction.norm() > 1e-6 { direction.normalize() } else { -Vector3::y() };
        let mut st = self.sim.lock().unwrap().get_arm_proprio(arm);
        let start = st.ee_pos;
        let r_hold = st.ee_rot;
        let grip_cmd = self.arm_state(arm).held_grip_half_m;
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;

        let n_max = self.steps_for_ms((distance_m / 0.055 * 1000.0).clamp(1100.0, 3200.0));
        let min_chk = self.steps_for_ms(60.0);
        let mut jam_cnt = 0usize;

        for step in 0..n_max {
            let moved = (st.ee_pos - start).dot(&d_hat);
            if moved >= distance_m - 0.006 {
                break;
            }
            let lat_err = (st.ee_pos - start) - moved * d_hat;
            let v_des = d_hat * 0.085 - 2.0 * lat_err;
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(110.0, 110.0, 115.0),
                &r_hold,
                Vector3::zeros(),
                70.0,
                None,
            );
            let (s_new, est, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;

            if est.ready && step > min_chk {
                let f_resist = -est.ee_force_sustained.dot(&d_hat);
                peak_f = peak_f.max(f_resist.abs());
                if f_resist > max_force_n {
                    jam_cnt += 1;
                    if jam_cnt >= 14 {
                        return ExecutionResult {
                            arm,
                            primitive: "constrained_slide".into(),
                            event: PrimitiveEvent::Jam,
                            success: false,
                            message: format!(
                                "[{}] EVENT_JAM at {:.1} cm (resist {:.1} N).",
                                arm.as_str(),
                                moved * 100.0,
                                f_resist
                            ),
                            jaw_width_mm: st.finger_width_m * 1000.0,
                            payload_n: 0.0,
                            peak_force_n: peak_f,
                            steps_taken: total_steps,
                        };
                    }
                } else {
                    jam_cnt = 0;
                }
            }
        }

        let moved = (st.ee_pos - start).dot(&d_hat);
        if release_at_end {
            let (s_o, _) = self.compliant_hold(arm, 100.0, 0.04, Vector3::zeros());
            st = s_o;
            self.arm_state_mut(arm).held_grip_half_m = 0.04;
            self.arm_state_mut(arm).is_holding = false;
        }
        ExecutionResult {
            arm,
            primitive: "constrained_slide".into(),
            event: if moved >= 0.72 * distance_m { PrimitiveEvent::Success } else { PrimitiveEvent::Timeout },
            success: moved >= 0.72 * distance_m,
            message: format!("[{}] Slide finished at {:.1}/{:.1} cm.", arm.as_str(), moved * 100.0, distance_m * 100.0),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }

    /// Primitive 4: Compliant rotary knob/valve twist (`radius <= 0.025`) OR hinged door swing (`radius > 0.025`).
    pub fn constrained_hinge(
        &mut self,
        arm: ArmId,
        hinge_axis: Vector3<f64>,
        tangent_hint: Option<Vector3<f64>>,
        sweep_angle_rad: f64,
        radius_hint_m: f64,
        max_force_n: f64,
        release_at_end: bool,
    ) -> ExecutionResult {
        let mut st = self.sim.lock().unwrap().get_arm_proprio(arm);
        let start = st.ee_pos;
        let r_start = st.ee_rot;
        let grip_cmd = self.arm_state(arm).held_grip_half_m;
        let ax = if hinge_axis.norm() > 1e-6 { hinge_axis.normalize() } else { Vector3::z() };
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;

        if radius_hint_m <= 0.025 {
            self.set_status(format!("[{}] Twisting rotary dial {:.0} deg", arm.as_str(), sweep_angle_rad.to_degrees()));
            let n_steps = self.steps_for_ms((sweep_angle_rad.abs() / 1.1 * 1000.0).clamp(450.0, 1800.0));
            for k in 0..n_steps {
                let th = sweep_angle_rad * ((k + 1) as f64 / n_steps as f64);
                let rd = rot_axis_angle(ax, th) * r_start;
                let v_des = (4.5 * (start - st.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
                let tau = self.controllers[arm.index()].compute_torque(
                    &st,
                    v_des,
                    Vector3::new(135.0, 135.0, 135.0),
                    &rd,
                    Vector3::zeros(),
                    115.0,
                    None,
                );
                let (s_new, est, _) = self.step_active_arm(arm, &tau, grip_cmd);
                st = s_new;
                total_steps += 1;
                if est.ready {
                    peak_f = peak_f.max(est.ee_force_sustained.norm());
                }
            }
            if release_at_end {
                let (s_o, _) = self.compliant_hold(arm, 110.0, 0.04, Vector3::zeros());
                st = s_o;
                self.arm_state_mut(arm).held_grip_half_m = 0.04;
                self.arm_state_mut(arm).is_holding = false;
                let up = Vector3::new(st.ee_pos.x, st.ee_pos.y, st.ee_pos.z + 0.12);
                let (_, st_u, _, _, ns) = self.transit_to(arm, up, &st.ee_rot, 0.04, 0.24, 0.015, 700.0, Vector3::zeros(), 55.0, None);
                st = st_u;
                total_steps += ns;
            }
            return ExecutionResult {
                arm,
                primitive: "constrained_hinge".into(),
                event: PrimitiveEvent::Success,
                success: true,
                message: format!("[{}] Twisted rotary dial {:.0} deg cleanly.", arm.as_str(), sweep_angle_rad.to_degrees()),
                jaw_width_mm: st.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        // Hinged door arc (fridge, microwave, spice cabinet)
        self.set_status(format!("[{}] Swinging hinged door {:.0} deg", arm.as_str(), sweep_angle_rad.to_degrees()));
        let t_hat = tangent_hint.unwrap_or(-Vector3::y()).normalize();
        let radial = ax.cross(&t_hat).normalize();
        let pivot = start - radial * radius_hint_m;
        let r0 = start - pivot;
        let n_steps = self.steps_for_ms((sweep_angle_rad.abs() / 0.72 * 1000.0).clamp(700.0, 2400.0));
        for k in 0..n_steps {
            let th = sweep_angle_rad * ((k + 1) as f64 / n_steps as f64);
            let rot_k = rot_axis_angle(ax, th);
            let p_des = pivot + rot_k * r0;
            let r_des = rot_k * r_start;
            let v_des = (4.5 * (p_des - st.ee_pos)).map(|c| c.clamp(-0.11, 0.11));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(125.0, 125.0, 125.0),
                &r_des,
                Vector3::zeros(),
                84.0,
                None,
            );
            let (s_new, est, _) = self.step_active_arm(arm, &tau, grip_cmd);
            st = s_new;
            total_steps += 1;
            if est.ready && k > self.steps_for_ms(60.0) {
                let f_mag = est.ee_force_sustained.norm();
                peak_f = peak_f.max(f_mag);
                if f_mag > max_force_n {
                    return ExecutionResult {
                        arm,
                        primitive: "constrained_hinge".into(),
                        event: PrimitiveEvent::Jam,
                        success: false,
                        message: format!("[{}] Door swing halted by EVENT_JAM ({:.1} N).", arm.as_str(), f_mag),
                        jaw_width_mm: st.finger_width_m * 1000.0,
                        payload_n: 0.0,
                        peak_force_n: peak_f,
                        steps_taken: total_steps,
                    };
                }
            }
        }
        if release_at_end {
            let (s_o, _) = self.compliant_hold(arm, 110.0, 0.04, Vector3::zeros());
            st = s_o;
            self.arm_state_mut(arm).held_grip_half_m = 0.04;
            self.arm_state_mut(arm).is_holding = false;
        }
        ExecutionResult {
            arm,
            primitive: "constrained_hinge".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("[{}] Swung hinged door {:.0} deg cleanly.", arm.as_str(), sweep_angle_rad.to_degrees()),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }
}
