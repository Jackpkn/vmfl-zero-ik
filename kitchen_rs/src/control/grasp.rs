//! Primitive 1: Dual-Arm Collision-Safe `approach_and_grasp` with Orthogonal Yaw Retry.

use crate::control::impedance::rot_axis_angle;
use crate::control::motion::DualArmController;
use crate::control::types::{ExecutionResult, GraspPose6D, PrimitiveEvent};
use crate::physics::types::ArmId;
use nalgebra::Vector3;
use std::f64::consts::PI;

impl DualArmController {
    pub fn approach_and_grasp(
        &mut self,
        arm: ArmId,
        pose: &GraspPose6D,
        max_grip_force: f64,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[{}] Grasping ({}) at [{:.2}, {:.2}, {:.2}]",
            arm.as_str(),
            pose.affordance_type,
            pose.position.x,
            pose.position.y,
            pose.position.z
        ));
        let mut total_steps = 0usize;
        let mut peak_f = 0.0f64;

        let open_half = (0.5 * pose.gripper_width_m).clamp(0.018, 0.04);
        let hover_z = (pose.object_top_z + 0.13).clamp(self.table_z + 0.18, self.table_z + 0.38);

        let st0 = self.sim.lock().unwrap().get_arm_proprio(arm);
        if st0.ee_pos.z < hover_z - 0.04 {
            let lift_pt = Vector3::new(st0.ee_pos.x, st0.ee_pos.y, hover_z);
            let (_, _, _, pf, ns) = self.transit_to(
                arm,
                lift_pt,
                &st0.ee_rot,
                open_half,
                0.28,
                0.016,
                1200.0,
                Vector3::zeros(),
                58.0,
                None,
            );
            peak_f = peak_f.max(pf);
            total_steps += ns;
        }

        let mut r_try = pose.rotation;
        let mut descent_ok = false;
        let mut st = self.sim.lock().unwrap().get_arm_proprio(arm);

        for attempt in 0..2 {
            let pre_pos = Vector3::new(pose.position.x, pose.position.y, hover_z);
            let (_, st_h, _, pf, ns) = self.transit_to(
                arm,
                pre_pos,
                &r_try,
                open_half,
                0.28,
                0.012,
                1800.0,
                Vector3::zeros(),
                74.0,
                None,
            );
            st = st_h;
            peak_f = peak_f.max(pf);
            total_steps += ns;

            let n_desc = self.steps_for_ms(2200.0);
            let min_chk = self.steps_for_ms(40.0);
            let mut blocked = false;
            for step in 0..n_desc {
                let err = pose.position - st.ee_pos;
                if err.norm() < 0.008 || (err.z > -0.004 && err.xy().norm() < 0.012) {
                    descent_ok = true;
                    break;
                }
                let v_des = Vector3::new(
                    (5.0 * err.x).clamp(-0.09, 0.09),
                    (5.0 * err.y).clamp(-0.09, 0.09),
                    (4.5 * err.z).clamp(-0.14, 0.06),
                );
                let tau = self.controllers[arm.index()].compute_torque(
                    &st,
                    v_des,
                    Vector3::new(155.0, 155.0, 165.0),
                    &r_try,
                    Vector3::zeros(),
                    86.0,
                    None,
                );
                let (s_new, est, _) = self.step_active_arm(arm, &tau, open_half);
                st = s_new;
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
            if !blocked && (st.ee_pos.z - pose.position.z).abs() < 0.032 {
                descent_ok = true;
                break;
            }
            if attempt == 0 {
                let back_pt = Vector3::new(pose.position.x, pose.position.y, hover_z);
                let (_, _, _, _, ns2) = self.transit_to(
                    arm,
                    back_pt,
                    &r_try,
                    0.04,
                    0.24,
                    0.015,
                    900.0,
                    Vector3::zeros(),
                    62.0,
                    None,
                );
                total_steps += ns2;
                r_try = rot_axis_angle(Vector3::z(), 0.5 * PI) * pose.rotation;
            }
        }

        if !descent_ok {
            let back_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, hover_z);
            let (_, st_b, _, _, ns) = self.transit_to(
                arm,
                back_pt,
                &r_try,
                0.04,
                0.24,
                0.015,
                900.0,
                Vector3::zeros(),
                58.0,
                None,
            );
            total_steps += ns;
            return ExecutionResult {
                arm,
                primitive: "approach_and_grasp".into(),
                event: PrimitiveEvent::UnexpectedContact,
                success: false,
                message: format!("[{}] Guarded descent blocked above target (peak {:.1} N).", arm.as_str(), peak_f),
                jaw_width_mm: st_b.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        // Smooth firm jaw closure (with steady XY hold)
        let p_hold = st.ee_pos;
        let firm = max_grip_force >= 28.0;
        for _ in 0..self.steps_for_ms(320.0) {
            let v_des = (4.0 * (p_hold - st.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let tau = self.controllers[arm.index()].compute_torque(
                &st,
                v_des,
                Vector3::new(115.0, 115.0, 115.0),
                &r_try,
                Vector3::zeros(),
                78.0,
                None,
            );
            let g_cmd = if firm { 0.0 } else { (0.5 * st.finger_width_m - 0.004).max(0.0) };
            let (s_new, _, _) = self.step_active_arm(arm, &tau, g_cmd);
            st = s_new;
            total_steps += 1;
        }

        if st.finger_width_m < 0.0028 {
            self.arm_state_mut(arm).held_grip_half_m = 0.04;
            self.arm_state_mut(arm).is_holding = false;
            let back_pt = Vector3::new(st.ee_pos.x, st.ee_pos.y, hover_z);
            let (_, st_b, _, _, ns) = self.transit_to(
                arm,
                back_pt,
                &r_try,
                0.04,
                0.24,
                0.015,
                900.0,
                Vector3::zeros(),
                58.0,
                None,
            );
            total_steps += ns;
            return ExecutionResult {
                arm,
                primitive: "approach_and_grasp".into(),
                event: PrimitiveEvent::GraspMiss,
                success: false,
                message: format!(
                    "[{}] Jaws closed ({:.1} mm) with no object between fingers.",
                    arm.as_str(),
                    st.finger_width_m * 1000.0
                ),
                jaw_width_mm: st_b.finger_width_m * 1000.0,
                payload_n: 0.0,
                peak_force_n: peak_f,
                steps_taken: total_steps,
            };
        }

        let grip_cmd = if firm { 0.0 } else { (0.5 * st.finger_width_m - 0.004).max(0.0) };
        let bottom_off = (st.ee_pos.z - pose.object_bottom_z).clamp(0.012, 0.14);
        let top_off = (pose.object_top_z - st.ee_pos.z).clamp(0.014, 0.055);
        {
            let a = self.arm_state_mut(arm);
            a.held_grip_half_m = grip_cmd;
            a.last_grasp_affordance = pose.affordance_type.clone();
            a.held_bottom_offset_m = bottom_off;
            a.held_top_offset_m = top_off;
            a.is_holding = true;
        }

        ExecutionResult {
            arm,
            primitive: "approach_and_grasp".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!("[{}] Grasped cleanly (jaw={:.1} mm).", arm.as_str(), st.finger_width_m * 1000.0),
            jaw_width_mm: st.finger_width_m * 1000.0,
            payload_n: 0.0,
            peak_force_n: peak_f,
            steps_taken: total_steps,
        }
    }
}
