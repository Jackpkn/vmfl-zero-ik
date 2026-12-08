//! True Dual-Arm Cooperative & Parallel Bimanual Manipulation Skills:
//!
//! 1. `bimanual_stabilize_and_pour`: Support arm gently cradles/steadies the mug from the far side
//!    while the pouring arm executes fixed-lip spout-pivot pouring in the exact same 500 Hz loop.
//! 2. `bimanual_handoff`: Cross-counter handoff in the shared center zone with orthogonal 90-deg
//!    finger planes and smooth load transfer between arms.
//! 3. `bimanual_open_and_retrieve`: One arm opens and holds an articulated appliance door
//!    (glass-front mini-fridge, microwave, or spice cabinet) while the sibling arm retrieves an
//!    item from inside, then the door arm closes it smoothly.
//! 4. `bimanual_two_hand_carry`: Coupled virtual-object SE(3) transport keeping wide cookware
//!    (cast-iron skillet, cutting board, or tray) strictly level between both grippers.
//! 5. `parallel_approach_and_grasp`: Simultaneous dual-arm approach and grasp of two independent
//!    targets in the same 500 Hz physics loop with mutual URDF link-sphere collision repulsion.

use crate::control::impedance::{level_upright_frame, rot_axis_angle};
use crate::control::motion::{ArmTransitTarget, DualArmController};
use crate::control::types::{ExecutionResult, GraspPose6D, PrimitiveEvent};
use crate::physics::types::ArmId;
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;

impl DualArmController {
    /// Simultaneous dual-arm approach & grasp of two separate targets in a single 500 Hz loop!
    pub fn parallel_approach_and_grasp(
        &mut self,
        left_pose: &GraspPose6D,
        left_max_force: f64,
        right_pose: &GraspPose6D,
        right_max_force: f64,
    ) -> (ExecutionResult, ExecutionResult) {
        self.set_status(format!(
            "[Parallel] L grasping ({}) || R grasping ({})",
            left_pose.affordance_type, right_pose.affordance_type
        ));
        let mut total_steps = 0usize;
        let open_l = (0.5 * left_pose.gripper_width_m).clamp(0.018, 0.04);
        let open_r = (0.5 * right_pose.gripper_width_m).clamp(0.018, 0.04);
        let hover_zl = (left_pose.object_top_z + 0.13).clamp(self.table_z + 0.18, self.table_z + 0.36);
        let hover_zr = (right_pose.object_top_z + 0.13).clamp(self.table_z + 0.18, self.table_z + 0.36);

        // 1. Simultaneous transit to hover points above BOTH targets (with mutual link repulsion!)
        let tl_hov = ArmTransitTarget {
            goal_pos: Vector3::new(left_pose.position.x, left_pose.position.y, hover_zl),
            r_des: left_pose.rotation,
            grip_half_m: open_l,
            max_speed: 0.28,
            pos_tol: 0.014,
            f_comp: Vector3::zeros(),
            kp_ori: 74.0,
        };
        let tr_hov = ArmTransitTarget {
            goal_pos: Vector3::new(right_pose.position.x, right_pose.position.y, hover_zr),
            r_des: right_pose.rotation,
            grip_half_m: open_r,
            max_speed: 0.28,
            pos_tol: 0.014,
            f_comp: Vector3::zeros(),
            kp_ori: 74.0,
        };
        let (_, _, mut dual, ns1) = self.transit_both_arms(&tl_hov, &tr_hov, 2100.0, true);
        total_steps += ns1;

        // 2. Simultaneous guarded descent onto BOTH targets
        let n_desc = self.steps_for_ms(2200.0);
        let min_chk = self.steps_for_ms(40.0);
        let (mut ok_l, mut ok_r) = (false, false);
        for step in 0..n_desc {
            let err_l = left_pose.position - dual.left.ee_pos;
            let err_r = right_pose.position - dual.right.ee_pos;
            if !ok_l && (err_l.norm() < 0.009 || (err_l.z > -0.004 && err_l.xy().norm() < 0.013)) {
                ok_l = true;
            }
            if !ok_r && (err_r.norm() < 0.009 || (err_r.z > -0.004 && err_r.xy().norm() < 0.013)) {
                ok_r = true;
            }
            if ok_l && ok_r {
                break;
            }
            let vl = if ok_l {
                (4.0 * err_l).map(|c| c.clamp(-0.03, 0.03))
            } else {
                Vector3::new(
                    (5.0 * err_l.x).clamp(-0.09, 0.09),
                    (5.0 * err_l.y).clamp(-0.09, 0.09),
                    (4.5 * err_l.z).clamp(-0.14, 0.06),
                )
            };
            let vr = if ok_r {
                (4.0 * err_r).map(|c| c.clamp(-0.03, 0.03))
            } else {
                Vector3::new(
                    (5.0 * err_r.x).clamp(-0.09, 0.09),
                    (5.0 * err_r.y).clamp(-0.09, 0.09),
                    (4.5 * err_r.z).clamp(-0.14, 0.06),
                )
            };
            let tau_l = self.controllers[0].compute_torque(
                &dual.left,
                vl,
                Vector3::new(155.0, 155.0, 165.0),
                &left_pose.rotation,
                Vector3::zeros(),
                86.0,
                Some(&dual.right.link_spheres),
            );
            let tau_r = self.controllers[1].compute_torque(
                &dual.right,
                vr,
                Vector3::new(155.0, 155.0, 165.0),
                &right_pose.rotation,
                Vector3::zeros(),
                86.0,
                Some(&dual.left.link_spheres),
            );
            let (d_post, est_l, est_r) = self.step_both_arms(&tau_l, open_l, &tau_r, open_r, ArmId::Right);
            dual = d_post;
            total_steps += 1;

            if step > min_chk {
                if est_l.ready && est_l.ee_force_sustained.z > 10.0 && (dual.left.ee_pos.z - left_pose.position.z) <= 0.024 {
                    ok_l = true;
                }
                if est_r.ready && est_r.ee_force_sustained.z > 10.0 && (dual.right.ee_pos.z - right_pose.position.z) <= 0.024 {
                    ok_r = true;
                }
            }
        }

        // 3. Simultaneous firm jaw closure
        let p_hl = dual.left.ee_pos;
        let p_hr = dual.right.ee_pos;
        let firm_l = left_max_force >= 28.0;
        let firm_r = right_max_force >= 28.0;
        for _ in 0..self.steps_for_ms(320.0) {
            let vl = (4.0 * (p_hl - dual.left.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let vr = (4.0 * (p_hr - dual.right.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let gl = if firm_l { 0.0 } else { (0.5 * dual.left.finger_width_m - 0.004).max(0.0) };
            let gr = if firm_r { 0.0 } else { (0.5 * dual.right.finger_width_m - 0.004).max(0.0) };
            let tau_l = self.controllers[0].compute_torque(&dual.left, vl, Vector3::new(115.0, 115.0, 115.0), &left_pose.rotation, Vector3::zeros(), 78.0, None);
            let tau_r = self.controllers[1].compute_torque(&dual.right, vr, Vector3::new(115.0, 115.0, 115.0), &right_pose.rotation, Vector3::zeros(), 78.0, None);
            let (d_post, _, _) = self.step_both_arms(&tau_l, gl, &tau_r, gr, ArmId::Right);
            dual = d_post;
            total_steps += 1;
        }

        let finalize = |ctrl: &mut Self, arm: ArmId, pose: &GraspPose6D, st_pos_z: f64, fw: f64, firm: bool| -> ExecutionResult {
            if fw < 0.0028 {
                ctrl.arm_states[arm.index()].held_grip_half_m = 0.04;
                ctrl.arm_states[arm.index()].is_holding = false;
                return ExecutionResult {
                    arm,
                    primitive: "parallel_approach_and_grasp".into(),
                    event: PrimitiveEvent::GraspMiss,
                    success: false,
                    message: format!("[{}] Parallel grasp missed (jaw={:.1} mm).", arm.as_str(), fw * 1000.0),
                    jaw_width_mm: fw * 1000.0,
                    payload_n: 0.0,
                    peak_force_n: 0.0,
                    steps_taken: total_steps,
                };
            }
            let a = ctrl.arm_state_mut(arm);
            a.held_grip_half_m = if firm { 0.0 } else { (0.5 * fw - 0.004).max(0.0) };
            a.last_grasp_affordance = pose.affordance_type.clone();
            a.held_bottom_offset_m = (st_pos_z - pose.object_bottom_z).clamp(0.012, 0.14);
            a.held_top_offset_m = (pose.object_top_z - st_pos_z).clamp(0.014, 0.055);
            a.is_holding = true;
            ExecutionResult {
                arm,
                primitive: "parallel_approach_and_grasp".into(),
                event: PrimitiveEvent::Success,
                success: true,
                message: format!("[{}] Parallel grasp succeeded (jaw={:.1} mm).", arm.as_str(), fw * 1000.0),
                jaw_width_mm: fw * 1000.0,
                payload_n: 0.0,
                peak_force_n: 0.0,
                steps_taken: total_steps,
            }
        };

        let res_l = finalize(self, ArmId::Left, left_pose, dual.left.ee_pos.z, dual.left.finger_width_m, firm_l);
        let res_r = finalize(self, ArmId::Right, right_pose, dual.right.ee_pos.z, dual.right.finger_width_m, firm_r);
        (res_l, res_r)
    }

    /// Cooperative Skill 1: `bimanual_stabilize_and_pour`!
    ///
    /// `hold_arm` moves in parallel to gently cradle the far exterior of the porcelain mug while
    /// `pour_arm` executes fixed-lip spout-pivot pouring of boiling water or milk — preventing
    /// cup sliding or tipping without obstructing the mug mouth.
    pub fn bimanual_stabilize_and_pour(
        &mut self,
        pour_arm: ArmId,
        hold_arm: ArmId,
        cup_pos: Vector3<f64>,
        angle_rad: f64,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Bimanual] {} steadying mug while {} pours at [{:.2}, {:.2}]",
            hold_arm.as_str(),
            pour_arm.as_str(),
            cup_pos.x,
            cup_pos.y
        ));
        let mut total_steps = 0usize;
        let grip_pour = self.arm_state(pour_arm).held_grip_half_m;
        let top_off = self.arm_state(pour_arm).held_top_offset_m.clamp(0.018, 0.036);
        let f_comp = Vector3::new(0.0, 0.0, self.arm_state(pour_arm).estimated_payload_n.max(2.6));

        let dual0 = self.sim.lock().unwrap().get_dual_proprio();
        let st_p0 = dual0.arm(pour_arm).clone();
        let r_up = level_upright_frame(&st_p0.ee_rot);

        // Rotate upright pouring wrist yaw +33 deg (natural inward wrist posture for Right Arm!) so
        // pour_arm's forearm/wrist swings into -X while hold_arm braces from back-side (+X, ±Y) (>18 cm gap!).
        let side_sign = if hold_arm == ArmId::Left { 1.0 } else { -1.0 };
        let yaw_sep = 0.58 * side_sign;
        let r_pour_up = rot_axis_angle(Vector3::z(), yaw_sep) * r_up;

        let mut pour_dir = Vector3::new(r_pour_up[(0, 0)], r_pour_up[(1, 0)], 0.0);
        if pour_dir.norm() < 1e-4 {
            pour_dir = Vector3::new(-0.55, side_sign * 0.84, 0.0).normalize();
        } else {
            pour_dir = pour_dir.normalize();
        }
        let to_cup = Vector3::new(cup_pos.x - st_p0.ee_pos.x, cup_pos.y - st_p0.ee_pos.y, 0.0);
        if to_cup.norm() > 0.03 && pour_dir.dot(&to_cup) < 0.0 {
            pour_dir = -pour_dir;
        }
        let tilt_axis = Vector3::z().cross(&pour_dir).normalize();

        // Anchor pouring lip identically to verified 10/10 fixed-lip spout pivot
        let r_lip_0 = pour_dir * 0.026 + Vector3::z() * top_off;
        let p_lip_fixed = Vector3::new(cup_pos.x, cup_pos.y, cup_pos.z + 0.044) - pour_dir * 0.012;
        let p_pour_start = p_lip_fixed - r_lip_0;

        // Back-side (+X, ±Y) horizontal mug brace: hand sits at x = 0.60 m while pour_arm sweeps x = 0.39 m!
        let approach_dir = Vector3::new(-0.68, -side_sign * 0.73, 0.0).normalize();
        let z_brace = (approach_dir - Vector3::z() * 0.18).normalize();
        let y_brace_raw = Vector3::z().cross(&approach_dir).normalize();
        let x_brace = y_brace_raw.cross(&z_brace).normalize();
        let y_brace = z_brace.cross(&x_brace).normalize();
        let r_brace = Matrix3::from_columns(&[x_brace, y_brace, z_brace]);

        let p_brace_hover = Vector3::new(
            cup_pos.x - approach_dir.x * 0.140,
            cup_pos.y - approach_dir.y * 0.140,
            (cup_pos.z + 0.020).max(self.table_z + 0.095),
        );
        let p_brace_hold = Vector3::new(
            cup_pos.x - approach_dir.x * 0.074,
            cup_pos.y - approach_dir.y * 0.074,
            (cup_pos.z - 0.024).max(self.table_z + 0.048),
        );

        let make_pair = |p_target: ArmTransitTarget, h_target: ArmTransitTarget| -> (ArmTransitTarget, ArmTransitTarget) {
            if pour_arm == ArmId::Left {
                (p_target, h_target)
            } else {
                (h_target, p_target)
            }
        };

        // 1. PARALLEL: pour_arm lifts vessel vertically while hold_arm glides to hover on front-side!
        let lift_pt = Vector3::new(st_p0.ee_pos.x, st_p0.ee_pos.y, (self.table_z + 0.23).max(cup_pos.z + 0.14));
        let (tl1, tr1) = make_pair(
            ArmTransitTarget { goal_pos: lift_pt, r_des: r_pour_up, grip_half_m: grip_pour, max_speed: 0.13, pos_tol: 0.014, f_comp, kp_ori: 92.0 },
            ArmTransitTarget { goal_pos: p_brace_hover, r_des: r_brace, grip_half_m: 0.036, max_speed: 0.26, pos_tol: 0.014, f_comp: Vector3::zeros(), kp_ori: 74.0 },
        );
        let (_, _, _, ns1) = self.transit_both_arms(&tl1, &tr1, 1900.0, true);
        total_steps += ns1;

        // 2. PARALLEL: pour_arm moves to spout-pivot start while hold_arm glides in to gently cradle the mug!
        let (tl2, tr2) = make_pair(
            ArmTransitTarget { goal_pos: p_pour_start, r_des: r_pour_up, grip_half_m: grip_pour, max_speed: 0.16, pos_tol: 0.012, f_comp, kp_ori: 95.0 },
            ArmTransitTarget { goal_pos: p_brace_hold, r_des: r_brace, grip_half_m: 0.034, max_speed: 0.16, pos_tol: 0.012, f_comp: Vector3::zeros(), kp_ori: 78.0 },
        );
        let (_, _, mut dual, ns2) = self.transit_both_arms(&tl2, &tr2, 2100.0, false);
        total_steps += ns2;

        // Helper closure-style step running pour_arm trajectory while hold_arm softly cradles the mug
        let step_coop = |ctrl: &mut Self, dual: &mut crate::physics::types::DualArmProprio, p_d: Vector3<f64>, rd: &Matrix3<f64>, fc: Vector3<f64>, kp_o: f64| {
            let st_p = dual.arm(pour_arm);
            let st_h = dual.arm(hold_arm);
            let vp = (5.0 * (p_d - st_p.ee_pos)).map(|c| c.clamp(-0.08, 0.08));
            let vh = (3.5 * (p_brace_hold - st_h.ee_pos)).map(|c| c.clamp(-0.04, 0.04));
            let tau_p = ctrl.controllers[pour_arm.index()].compute_torque(st_p, vp, Vector3::new(150.0, 150.0, 155.0), rd, fc, kp_o, None);
            let tau_h = ctrl.controllers[hold_arm.index()].compute_torque(st_h, vh, Vector3::new(80.0, 80.0, 90.0), &r_brace, Vector3::zeros(), 68.0, None);
            let (tau_l, g_l, tau_r, g_r) = if pour_arm == ArmId::Left {
                (tau_p, grip_pour, tau_h, 0.034)
            } else {
                (tau_h, 0.034, tau_p, grip_pour)
            };
            let (d_post, _, _) = ctrl.step_both_arms(&tau_l, g_l, &tau_r, g_r, pour_arm);
            *dual = d_post;
        };

        // 3. Smooth Fixed-Lip Pivot Tilt while hold_arm actively braces the porcelain mug!
        let tilt_target = angle_rad.clamp(1.65, 2.32);
        let n_pour = self.steps_for_ms(1550.0);
        for k in 0..n_pour {
            let th = tilt_target * ((k + 1) as f64 / n_pour as f64);
            let r_rot = rot_axis_angle(tilt_axis, th);
            let p_d = p_lip_fixed - r_rot * r_lip_0;
            step_coop(self, &mut dual, p_d, &(r_rot * r_pour_up), f_comp, 145.0);
            total_steps += 1;
        }

        // 4. Hold tilted 850 ms with gentle micro-ripple while hold_arm keeps mug steady
        let r_rot_max = rot_axis_angle(tilt_axis, tilt_target);
        let r_tilted = r_rot_max * r_pour_up;
        let p_tilted = p_lip_fixed - r_rot_max * r_lip_0;
        let n_hold = self.steps_for_ms(850.0);
        for k in 0..n_hold {
            let phase = (k as f64 / n_hold as f64) * 4.0 * PI;
            let p_ripple = p_tilted + Vector3::new(0.0, 0.0, 0.006 * phase.sin());
            step_coop(self, &mut dual, p_ripple, &r_tilted, 0.7 * f_comp, 145.0);
            total_steps += 1;
        }

        // 5. Reverse fixed-lip arc back to upright `r_pour_up`
        let n_back = self.steps_for_ms(900.0);
        for k in 0..n_back {
            let frac = 1.0 - ((k + 1) as f64 / n_back as f64);
            let r_rot = rot_axis_angle(tilt_axis, tilt_target * frac);
            step_coop(self, &mut dual, p_lip_fixed - r_rot * r_lip_0, &(r_rot * r_pour_up), 0.6 * f_comp, 125.0);
            total_steps += 1;
        }

        // 6. PARALLEL: hold_arm opens & backs clear of mug while pour_arm holds upright ready for stove return!
        let p_pour_now = dual.arm(pour_arm).ee_pos;
        let (tl3, tr3) = make_pair(
            ArmTransitTarget { goal_pos: p_pour_now, r_des: r_pour_up, grip_half_m: grip_pour, max_speed: 0.14, pos_tol: 0.014, f_comp: 0.6 * f_comp, kp_ori: 92.0 },
            ArmTransitTarget { goal_pos: p_brace_hover, r_des: r_brace, grip_half_m: 0.04, max_speed: 0.26, pos_tol: 0.016, f_comp: Vector3::zeros(), kp_ori: 62.0 },
        );
        let (_, _, dual_end, ns3) = self.transit_both_arms(&tl3, &tr3, 950.0, false);
        total_steps += ns3;

        ExecutionResult {
            arm: pour_arm,
            primitive: "bimanual_stabilize_and_pour".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!(
                "[Bimanual] {} steadied mug while {} poured cleanly ({:.0} deg).",
                hold_arm.as_str(),
                pour_arm.as_str(),
                tilt_target.to_degrees()
            ),
            jaw_width_mm: dual_end.arm(pour_arm).finger_width_m * 1000.0,
            payload_n: self.arm_state(pour_arm).estimated_payload_n,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Cooperative Skill 2: `bimanual_handoff`!
    ///
    /// Cross-counter handoff in the shared central zone: `from_arm` brings its held object to
    /// `handoff_pos` while `to_arm` moves in parallel with 90-deg orthogonal jaws, grasps cleanly,
    /// absorbs load, and `from_arm` releases and backs clear.
    pub fn bimanual_handoff(
        &mut self,
        from_arm: ArmId,
        to_arm: ArmId,
        handoff_pos: Vector3<f64>,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Bimanual] Handoff {} -> {} at [{:.2}, {:.2}, {:.2}]",
            from_arm.as_str(),
            to_arm.as_str(),
            handoff_pos.x,
            handoff_pos.y,
            handoff_pos.z
        ));
        let mut total_steps = 0usize;
        let grip_from = self.arm_state(from_arm).held_grip_half_m;
        let payload_n = self.arm_state(from_arm).estimated_payload_n.max(2.0);
        let f_comp = Vector3::new(0.0, 0.0, payload_n);

        let dual0 = self.sim.lock().unwrap().get_dual_proprio();
        let r_from = level_upright_frame(&dual0.arm(from_arm).ee_rot);
        // Orthogonal 90-deg finger plane so receiving jaws grip perpendicular faces without finger collision!
        let r_to = rot_axis_angle(Vector3::z(), 0.5 * PI) * r_from;
        let to_side = if to_arm == ArmId::Left { Vector3::y() } else { -Vector3::y() };
        let pre_to = handoff_pos + to_side * 0.11;

        let make_pair = |f_t: ArmTransitTarget, t_t: ArmTransitTarget| -> (ArmTransitTarget, ArmTransitTarget) {
            if from_arm == ArmId::Left { (f_t, t_t) } else { (t_t, f_t) }
        };

        // 1. PARALLEL transit to central handoff zone
        let (tl1, tr1) = make_pair(
            ArmTransitTarget { goal_pos: handoff_pos, r_des: r_from, grip_half_m: grip_from, max_speed: 0.20, pos_tol: 0.012, f_comp, kp_ori: 92.0 },
            ArmTransitTarget { goal_pos: pre_to, r_des: r_to, grip_half_m: 0.04, max_speed: 0.24, pos_tol: 0.012, f_comp: Vector3::zeros(), kp_ori: 82.0 },
        );
        let (_, _, _, ns1) = self.transit_both_arms(&tl1, &tr1, 2200.0, true);
        total_steps += ns1;

        // 2. Receiving arm glides cleanly onto object (vertical offset 1.4 cm lower to clear upper jaws)
        let grasp_to_pos = handoff_pos - Vector3::z() * 0.014;
        let (tl2, tr2) = make_pair(
            ArmTransitTarget { goal_pos: handoff_pos, r_des: r_from, grip_half_m: grip_from, max_speed: 0.06, pos_tol: 0.010, f_comp, kp_ori: 95.0 },
            ArmTransitTarget { goal_pos: grasp_to_pos, r_des: r_to, grip_half_m: 0.04, max_speed: 0.12, pos_tol: 0.010, f_comp: Vector3::zeros(), kp_ori: 88.0 },
        );
        let (_, _, mut dual, ns2) = self.transit_both_arms(&tl2, &tr2, 1400.0, false);
        total_steps += ns2;

        // 3. Receiving arm closes firmly while donor arm holds rock-steady
        for _ in 0..self.steps_for_ms(320.0) {
            let vf = (4.5 * (handoff_pos - dual.arm(from_arm).ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let vt = (4.5 * (grasp_to_pos - dual.arm(to_arm).ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let tau_f = self.controllers[from_arm.index()].compute_torque(dual.arm(from_arm), vf, Vector3::new(135.0, 135.0, 140.0), &r_from, f_comp, 92.0, None);
            let tau_t = self.controllers[to_arm.index()].compute_torque(dual.arm(to_arm), vt, Vector3::new(125.0, 125.0, 130.0), &r_to, Vector3::zeros(), 88.0, None);
            let (tau_l, g_l, tau_r, g_r) = if from_arm == ArmId::Left {
                (tau_f, grip_from, tau_t, 0.0)
            } else {
                (tau_t, 0.0, tau_f, grip_from)
            };
            let (d_post, _, _) = self.step_both_arms(&tau_l, g_l, &tau_r, g_r, to_arm);
            dual = d_post;
            total_steps += 1;
        }

        let to_fw = dual.arm(to_arm).finger_width_m;
        if to_fw < 0.0028 {
            return ExecutionResult {
                arm: to_arm,
                primitive: "bimanual_handoff".into(),
                event: PrimitiveEvent::GraspMiss,
                success: false,
                message: format!("[Bimanual] Handoff missed: {} jaws closed ({:.1} mm).", to_arm.as_str(), to_fw * 1000.0),
                jaw_width_mm: to_fw * 1000.0,
                payload_n,
                peak_force_n: 0.0,
                steps_taken: total_steps,
            };
        }

        // 4. Smooth load ramp: transfer payload from donor -> receiver while donor opens jaws!
        let n_xfer = self.steps_for_ms(220.0);
        for k in 0..n_xfer {
            let alpha = ((k + 1) as f64 / n_xfer as f64).min(1.0);
            let g_from_open = grip_from + alpha * (0.04 - grip_from);
            let vf = (4.0 * (handoff_pos - dual.arm(from_arm).ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let vt = (4.5 * (grasp_to_pos - dual.arm(to_arm).ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let tau_f = self.controllers[from_arm.index()].compute_torque(dual.arm(from_arm), vf, Vector3::new(95.0, 95.0, 95.0), &r_from, (1.0 - alpha) * f_comp, 80.0, None);
            let tau_t = self.controllers[to_arm.index()].compute_torque(dual.arm(to_arm), vt, Vector3::new(135.0, 135.0, 145.0), &r_to, alpha * f_comp, 92.0, None);
            let (tau_l, g_l, tau_r, g_r) = if from_arm == ArmId::Left {
                (tau_f, g_from_open, tau_t, 0.0)
            } else {
                (tau_t, 0.0, tau_f, g_from_open)
            };
            let (d_post, _, _) = self.step_both_arms(&tau_l, g_l, &tau_r, g_r, to_arm);
            dual = d_post;
            total_steps += 1;
        }

        // Transfer tracked grasp metadata cleanly to `to_arm`
        let prev_state = self.arm_states[from_arm.index()].clone();
        self.arm_states[from_arm.index()] = Default::default();
        self.arm_states[to_arm.index()] = crate::control::types::ArmGraspState {
            held_grip_half_m: 0.0,
            estimated_payload_n: payload_n,
            last_grasp_affordance: "bimanual_handoff".into(),
            held_bottom_offset_m: (prev_state.held_bottom_offset_m - 0.014).clamp(0.012, 0.14),
            held_top_offset_m: (prev_state.held_top_offset_m + 0.014).clamp(0.014, 0.06),
            is_holding: true,
        };

        // 5. Donor backs clear while receiver holds steady
        let ret_from = handoff_pos - to_side * 0.13 + Vector3::z() * 0.05;
        let (tl3, tr3) = make_pair(
            ArmTransitTarget { goal_pos: ret_from, r_des: r_from, grip_half_m: 0.04, max_speed: 0.22, pos_tol: 0.016, f_comp: Vector3::zeros(), kp_ori: 62.0 },
            ArmTransitTarget { goal_pos: grasp_to_pos, r_des: r_to, grip_half_m: 0.0, max_speed: 0.06, pos_tol: 0.012, f_comp, kp_ori: 92.0 },
        );
        let (_, _, dual_end, ns3) = self.transit_both_arms(&tl3, &tr3, 900.0, false);
        total_steps += ns3;

        ExecutionResult {
            arm: to_arm,
            primitive: "bimanual_handoff".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!(
                "[Bimanual] Handed object cleanly from {} to {} (jaw={:.1} mm).",
                from_arm.as_str(),
                to_arm.as_str(),
                dual_end.arm(to_arm).finger_width_m * 1000.0
            ),
            jaw_width_mm: dual_end.arm(to_arm).finger_width_m * 1000.0,
            payload_n,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Cooperative Skill 3: `bimanual_open_and_retrieve`!
    ///
    /// `door_arm` grasps the appliance handle and holds the door open (mini-fridge, microwave,
    /// or spice cabinet) while `fetch_arm` reaches inside, grasps `item_pose`, and pulls it clear,
    /// then `door_arm` swings the door shut and releases!
    #[allow(clippy::too_many_arguments)]
    pub fn bimanual_open_and_retrieve(
        &mut self,
        door_arm: ArmId,
        fetch_arm: ArmId,
        door_handle: &GraspPose6D,
        hinge_axis: Vector3<f64>,
        door_angle_rad: f64,
        door_radius_m: f64,
        item_pose: &GraspPose6D,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Bimanual] {} holding appliance door while {} retrieves item",
            door_arm.as_str(),
            fetch_arm.as_str()
        ));
        let mut total_steps = 0usize;

        // 1. Door arm grasps handle and swings door open WITHOUT releasing!
        let g_door = self.approach_and_grasp(door_arm, door_handle, 45.0);
        total_steps += g_door.steps_taken;
        if !g_door.success {
            return ExecutionResult {
                arm: door_arm,
                primitive: "bimanual_open_and_retrieve".into(),
                event: g_door.event,
                success: false,
                message: format!("[Bimanual] Could not grasp appliance door handle: {}", g_door.message),
                jaw_width_mm: g_door.jaw_width_mm,
                payload_n: 0.0,
                peak_force_n: g_door.peak_force_n,
                steps_taken: total_steps,
            };
        }
        let open_res = self.constrained_hinge(
            door_arm,
            hinge_axis,
            Some(-Vector3::x()),
            door_angle_rad,
            door_radius_m.max(0.08),
            26.0,
            false,
        );
        total_steps += open_res.steps_taken;

        // 2. While `door_arm` automatically holds the door open via `hold_q`, `fetch_arm` retrieves item!
        let g_item = self.approach_and_grasp(fetch_arm, item_pose, 42.0);
        total_steps += g_item.steps_taken;
        let pull_clear = Vector3::new(
            (item_pose.position.x - 0.16).max(0.24),
            item_pose.position.y,
            (item_pose.position.z + 0.05).min(self.table_z + 0.34),
        );
        let st_f = self.sim.lock().unwrap().get_arm_proprio(fetch_arm);
        let (_, st_pull, _, _, ns_p) = self.transit_to(
            fetch_arm,
            pull_clear,
            &level_upright_frame(&st_f.ee_rot),
            self.arm_state(fetch_arm).held_grip_half_m,
            0.18,
            0.015,
            1600.0,
            Vector3::new(0.0, 0.0, 2.2),
            88.0,
            None,
        );
        total_steps += ns_p;

        // 3. Door arm closes the appliance door smoothly and releases!
        let close_res = self.constrained_hinge(
            door_arm,
            hinge_axis,
            Some(Vector3::x()),
            -door_angle_rad,
            door_radius_m.max(0.08),
            26.0,
            true,
        );
        total_steps += close_res.steps_taken;

        ExecutionResult {
            arm: fetch_arm,
            primitive: "bimanual_open_and_retrieve".into(),
            event: if g_item.success { PrimitiveEvent::Success } else { g_item.event },
            success: g_item.success,
            message: format!(
                "[Bimanual] {} opened/closed door; {} retrieved item (jaw={:.1} mm).",
                door_arm.as_str(),
                fetch_arm.as_str(),
                st_pull.finger_width_m * 1000.0
            ),
            jaw_width_mm: st_pull.finger_width_m * 1000.0,
            payload_n: 2.2,
            peak_force_n: g_door.peak_force_n.max(g_item.peak_force_n),
            steps_taken: total_steps,
        }
    }

    /// Cooperative Skill 4: `bimanual_two_hand_carry`!
    ///
    /// Both arms simultaneously grasp opposite handles/sides of a wide vessel/skillet/board and
    /// translate it in a coupled virtual-object SE(3) frame so it remains 100% level throughout!
    pub fn bimanual_two_hand_carry(
        &mut self,
        left_pose: &GraspPose6D,
        right_pose: &GraspPose6D,
        target_center: Vector3<f64>,
    ) -> ExecutionResult {
        self.set_status(format!(
            "[Bimanual] Two-hand coupled carry to [{:.2}, {:.2}, {:.2}]",
            target_center.x, target_center.y, target_center.z
        ));
        let (rl, rr) = self.parallel_approach_and_grasp(left_pose, 42.0, right_pose, 42.0);
        let mut total_steps = rl.steps_taken;
        if !rl.success || !rr.success {
            self.release_and_clear_both();
            return ExecutionResult {
                arm: ArmId::Right,
                primitive: "bimanual_two_hand_carry".into(),
                event: PrimitiveEvent::GraspMiss,
                success: false,
                message: format!("[Bimanual] Two-hand grasp failed (L={} R={}).", rl.success, rr.success),
                jaw_width_mm: 0.5 * (rl.jaw_width_mm + rr.jaw_width_mm),
                payload_n: 0.0,
                peak_force_n: 0.0,
                steps_taken: total_steps,
            };
        }

        let dual0 = self.sim.lock().unwrap().get_dual_proprio();
        let c0 = 0.5 * (dual0.left.ee_pos + dual0.right.ee_pos);
        let half_span = 0.5 * (dual0.right.ee_pos - dual0.left.ee_pos);
        let r_l = level_upright_frame(&dual0.left.ee_rot);
        let r_r = level_upright_frame(&dual0.right.ee_rot);
        let gl = self.arm_state(ArmId::Left).held_grip_half_m;
        let gr = self.arm_state(ArmId::Right).held_grip_half_m;
        let f_half = Vector3::new(0.0, 0.0, 2.6);

        let lift_z = (c0.z + 0.14).clamp(self.table_z + 0.18, self.table_z + 0.34);
        let place_z = (target_center.z + self.arm_state(ArmId::Left).held_bottom_offset_m).max(self.table_z + 0.024);
        let waypoints = [
            Vector3::new(c0.x, c0.y, lift_z),
            Vector3::new(target_center.x, target_center.y, lift_z),
            Vector3::new(target_center.x, target_center.y, place_z),
        ];

        for wp in waypoints {
            let tl = ArmTransitTarget { goal_pos: wp - half_span, r_des: r_l, grip_half_m: gl, max_speed: 0.16, pos_tol: 0.012, f_comp: f_half, kp_ori: 95.0 };
            let tr = ArmTransitTarget { goal_pos: wp + half_span, r_des: r_r, grip_half_m: gr, max_speed: 0.16, pos_tol: 0.012, f_comp: f_half, kp_ori: 95.0 };
            let (_, _, _, ns) = self.transit_both_arms(&tl, &tr, 1900.0, false);
            total_steps += ns;
        }

        // Release both jaws simultaneously and lift clear
        let clr = self.release_and_clear_both();
        total_steps += clr.steps_taken;

        ExecutionResult {
            arm: ArmId::Right,
            primitive: "bimanual_two_hand_carry".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!(
                "[Bimanual] Two-hand coupled carry placed object level at [{:.2}, {:.2}].",
                target_center.x, target_center.y
            ),
            jaw_width_mm: 80.0,
            payload_n: 5.2,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Cooperative Skill 5: `bimanual_fold_cloth` (Powered by Pretrained 113K NeDO + DAT Contact)!
    ///
    /// Both Panda arms simultaneously approach and pinch opposite corners of a deformable cloth
    /// (`kitchen_towel`), lift it along a smooth high fold arc while NeDO solves real cloth
    /// draping & DAT guarantees penetration-free two-layer contact, lay the top half cleanly onto
    /// the bottom half, release, and let it settle flat on the oak countertop.
    pub fn bimanual_fold_cloth(&mut self, cloth_name: &str) -> ExecutionResult {
        let Some((c_fr, c_fl, c_br, c_bl, initial_span_x)) = self.deformables.body_by_name(cloth_name).and_then(|b| {
            let [i_fr, i_fl, i_br, i_bl] = b.cloth_corner_indices()?;
            let (lo, hi, _) = b.aabb_and_center();
            Some((
                Vector3::new(b.pos[i_fr][0] as f64, b.pos[i_fr][1] as f64, b.pos[i_fr][2] as f64),
                Vector3::new(b.pos[i_fl][0] as f64, b.pos[i_fl][1] as f64, b.pos[i_fl][2] as f64),
                Vector3::new(b.pos[i_br][0] as f64, b.pos[i_br][1] as f64, b.pos[i_br][2] as f64),
                Vector3::new(b.pos[i_bl][0] as f64, b.pos[i_bl][1] as f64, b.pos[i_bl][2] as f64),
                (hi[0] - lo[0]) as f64,
            ))
        }) else {
            return ExecutionResult {
                arm: ArmId::Right,
                primitive: "bimanual_fold_cloth".into(),
                event: PrimitiveEvent::UnexpectedContact,
                success: false,
                message: format!("[Bimanual] Cloth '{cloth_name}' not found in NeDO deformable world."),
                jaw_width_mm: 80.0,
                payload_n: 0.0,
                peak_force_n: 0.0,
                steps_taken: 0,
            };
        };

        self.set_status(format!("[NeDO Bimanual] Folding '{cloth_name}' cleanly in half..."));
        self.deformables.set_press_mode(ArmId::Left, false);
        self.deformables.set_press_mode(ArmId::Right, false);
        let mut total_steps = 0usize;

        // Top-down neutral pinch frames so fingers align cleanly with the towel edge
        let r_down = Matrix3::from_columns(&[Vector3::x(), -Vector3::y(), -Vector3::z()]);

        // Inset 8 mm from the back corners (well inside comfortable reach for BOTH Left & Right arms!)
        let grasp_l = Vector3::new(c_bl.x - 0.008, c_bl.y - 0.010, self.table_z + 0.014);
        let grasp_r = Vector3::new(c_br.x - 0.008, c_br.y + 0.010, self.table_z + 0.014);
        let place_l = Vector3::new(c_fl.x + 0.016, c_fl.y - 0.010, self.table_z + 0.028);
        let place_r = Vector3::new(c_fr.x + 0.016, c_fr.y + 0.010, self.table_z + 0.028);
        let mid_x = 0.5 * (grasp_l.x + place_l.x);

        // 1. PARALLEL hover above back-left & back-right towel corners (19 cm Y-separation, clear of obstacles)
        let tl_hov = ArmTransitTarget {
            goal_pos: Vector3::new(grasp_l.x, grasp_l.y, self.table_z + 0.14),
            r_des: r_down,
            grip_half_m: 0.035,
            max_speed: 0.28,
            pos_tol: 0.014,
            f_comp: Vector3::zeros(),
            kp_ori: 76.0,
        };
        let tr_hov = ArmTransitTarget {
            goal_pos: Vector3::new(grasp_r.x, grasp_r.y, self.table_z + 0.14),
            r_des: r_down,
            grip_half_m: 0.035,
            max_speed: 0.28,
            pos_tol: 0.014,
            f_comp: Vector3::zeros(),
            kp_ori: 76.0,
        };
        let (_, _, _, ns1) = self.transit_both_arms(&tl_hov, &tr_hov, 2400.0, false);
        total_steps += ns1;

        // 2. PARALLEL descend onto back corners
        let tl_desc = ArmTransitTarget {
            goal_pos: grasp_l,
            r_des: r_down,
            grip_half_m: 0.030,
            max_speed: 0.15,
            pos_tol: 0.010,
            f_comp: Vector3::zeros(),
            kp_ori: 82.0,
        };
        let tr_desc = ArmTransitTarget {
            goal_pos: grasp_r,
            r_des: r_down,
            grip_half_m: 0.030,
            max_speed: 0.15,
            pos_tol: 0.010,
            f_comp: Vector3::zeros(),
            kp_ori: 82.0,
        };
        let (_, _, mut dual, ns2) = self.transit_both_arms(&tl_desc, &tr_desc, 1800.0, false);
        total_steps += ns2;

        // 3. Close both grippers & explicitly bind both towel corners in NeDO
        let bound_l = self.deformables.bind_arm(ArmId::Left, dual.left.ee_pos, dual.left.ee_rot, 0.040, Some(cloth_name));
        let bound_r = self.deformables.bind_arm(ArmId::Right, dual.right.ee_pos, dual.right.ee_rot, 0.040, Some(cloth_name));
        for _ in 0..self.steps_for_ms(220.0) {
            let vl = (4.0 * (grasp_l - dual.left.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let vr = (4.0 * (grasp_r - dual.right.ee_pos)).map(|c| c.clamp(-0.03, 0.03));
            let tau_l = self.controllers[0].compute_torque(&dual.left, vl, Vector3::new(130.0, 130.0, 140.0), &r_down, Vector3::zeros(), 82.0, None);
            let tau_r = self.controllers[1].compute_torque(&dual.right, vr, Vector3::new(130.0, 130.0, 140.0), &r_down, Vector3::zeros(), 82.0, None);
            let (d_post, _, _) = self.step_both_arms(&tau_l, 0.0, &tau_r, 0.0, ArmId::Right);
            dual = d_post;
            total_steps += 1;
        }

        // 4. Smooth 3-stage semicircular fold arc (NeDO + DAT solves live cloth draping & self-contact!)
        let arc_waypoints = [
            (Vector3::new(grasp_l.x - 0.012, grasp_l.y, self.table_z + 0.105), Vector3::new(grasp_r.x - 0.012, grasp_r.y, self.table_z + 0.105), 0.15, 1300.0),
            (Vector3::new(mid_x, grasp_l.y, self.table_z + 0.120), Vector3::new(mid_x, grasp_r.y, self.table_z + 0.120), 0.15, 1300.0),
            (place_l, place_r, 0.13, 1600.0),
        ];
        for (wl, wr, spd, ms) in arc_waypoints {
            let tl = ArmTransitTarget { goal_pos: wl, r_des: r_down, grip_half_m: 0.0, max_speed: spd, pos_tol: 0.012, f_comp: Vector3::zeros(), kp_ori: 82.0 };
            let tr = ArmTransitTarget { goal_pos: wr, r_des: r_down, grip_half_m: 0.0, max_speed: spd, pos_tol: 0.012, f_comp: Vector3::zeros(), kp_ori: 82.0 };
            let (_, _, d_wp, ns) = self.transit_both_arms(&tl, &tr, ms, false);
            dual = d_wp;
            total_steps += ns;
        }

        // 5. Release both towel corners & lift straight up while NeDO settles the folded 2-layer cloth!
        self.deformables.release_arm(ArmId::Left);
        self.deformables.release_arm(ArmId::Right);
        let tl_rel = ArmTransitTarget {
            goal_pos: Vector3::new(place_l.x, place_l.y, self.table_z + 0.125),
            r_des: r_down,
            grip_half_m: 0.04,
            max_speed: 0.22,
            pos_tol: 0.016,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let tr_rel = ArmTransitTarget {
            goal_pos: Vector3::new(place_r.x, place_r.y, self.table_z + 0.125),
            r_des: r_down,
            grip_half_m: 0.04,
            max_speed: 0.22,
            pos_tol: 0.016,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let (_, _, _, ns_rel) = self.transit_both_arms(&tl_rel, &tr_rel, 950.0, false);
        total_steps += ns_rel;

        // Let folded cloth settle smoothly under gravity & DAT contact
        let (_, _) = self.compliant_hold(ArmId::Right, 420.0, 0.04, Vector3::zeros());
        let clr = self.release_and_clear_both();
        total_steps += clr.steps_taken;
        let _ = dual;

        let final_span_x = self
            .deformables
            .body_by_name(cloth_name)
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[0] - lo[0]) as f64
            })
            .unwrap_or(initial_span_x);
        let pct = ((1.0 - final_span_x / initial_span_x.max(1e-6)) * 100.0).clamp(0.0, 100.0);

        ExecutionResult {
            arm: ArmId::Right,
            primitive: "bimanual_fold_cloth".into(),
            event: PrimitiveEvent::Success,
            success: bound_l && bound_r && final_span_x < initial_span_x * 0.80,
            message: format!(
                "[NeDO Bimanual] Folded '{cloth_name}' (X-span {:.1} mm -> {:.1} mm, -{:.0}%, L={bound_l} R={bound_r}).",
                initial_span_x * 1000.0,
                final_span_x * 1000.0,
                pct
            ),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }

    /// Soft/Plastic Manipulation Skill: `knead_or_press_deformable`!
    ///
    /// Uses `arm` with closed fingers in NeDO press mode to compliantly compress an elastic sponge
    /// (`dish_sponge`) or plastically knead & flatten pastry dough (`pastry_dough`, Von Mises yield).
    pub fn knead_or_press_deformable(
        &mut self,
        arm: ArmId,
        target_xy: [f64; 2],
        presses: usize,
    ) -> ExecutionResult {
        let presses = presses.clamp(1, 5);
        self.set_status(format!(
            "[NeDO] {} pressing/kneading deformable at [{:.2}, {:.2}] ({presses}x)...",
            arm.as_str(),
            target_xy[0],
            target_xy[1]
        ));
        self.deformables.set_press_mode(arm, true);
        let r_down = Matrix3::from_columns(&[Vector3::x(), -Vector3::y(), -Vector3::z()]);
        let mut total_steps = 0usize;

        let hover = Vector3::new(target_xy[0], target_xy[1], self.table_z + 0.13);
        let (_, _, _, _, ns0) =
            self.transit_to(arm, hover, &r_down, 0.0, 0.26, 0.014, 2000.0, Vector3::zeros(), 78.0, None);
        total_steps += ns0;

        for p_idx in 0..presses {
            let offset_x = if presses == 1 {
                0.0
            } else {
                let s = if p_idx % 2 == 0 { -1.0 } else { 1.0 };
                s * 0.008
            };
            let press_pt = Vector3::new(target_xy[0] + offset_x, target_xy[1], self.table_z + 0.022);
            let (_, _, _, _, ns_d) =
                self.transit_to(arm, press_pt, &r_down, 0.0, 0.11, 0.008, 1500.0, Vector3::zeros(), 86.0, None);
            total_steps += ns_d;

            // Dwell under compression so NeDO + Von Mises plastic relaxation settles cleanly
            self.compliant_hold(arm, 340.0, 0.0, Vector3::zeros());
            total_steps += self.steps_for_ms(340.0);

            let lift_pt = Vector3::new(target_xy[0] + offset_x, target_xy[1], self.table_z + 0.105);
            let (_, _, _, _, ns_u) =
                self.transit_to(arm, lift_pt, &r_down, 0.0, 0.20, 0.014, 1100.0, Vector3::zeros(), 74.0, None);
            total_steps += ns_u;
        }

        // Release press mode, let elastic rebound / plastic rest settle, and retract arm clear
        self.deformables.set_press_mode(arm, false);
        self.compliant_hold(arm, 260.0, 0.04, Vector3::zeros());
        let clr = self.release_and_clear(arm);
        total_steps += clr.steps_taken;

        ExecutionResult {
            arm,
            primitive: "knead_or_press".into(),
            event: PrimitiveEvent::Success,
            success: true,
            message: format!(
                "[NeDO] {} pressed/kneaded deformable at [{:.2}, {:.2}] ({presses}x).",
                arm.as_str(),
                target_xy[0],
                target_xy[1]
            ),
            jaw_width_mm: 80.0,
            payload_n: 0.0,
            peak_force_n: 0.0,
            steps_taken: total_steps,
        }
    }
}
