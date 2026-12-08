//! Closed-Loop Dual-Arm VLM Agent + Optional LeRobot VLA Episode Recorder Integration.

use crate::agent::vlm::{VlmDecision, VlmProvider};
use crate::control::motion::DualArmController;
use crate::control::types::{ExecutionResult, PrimitiveEvent};
use crate::dataset::recorder::EpisodeRecorder;
use crate::perception::affordance::{find_free_placement_slot, parse_direction_hint, synthesize_pose_from_box};
use crate::perception::projection::estimate_table_z;
use crate::perception::som::{SoMDetection, encode_annotated_png, extract_som_detections};
use crate::physics::types::{ArmId, DualArmProprio};
use crate::render::engine::{KitchenRenderer, RgbdFrame};
use anyhow::Result;
use nalgebra::Vector3;
use std::time::Instant;

pub struct ClosedLoopKitchenAgent {
    pub ctrl: DualArmController,
    pub offscreen_gpu: KitchenRenderer,
    pub recorder: Option<EpisodeRecorder>,
}

impl ClosedLoopKitchenAgent {
    pub fn new(
        ctrl: DualArmController,
        offscreen_gpu: KitchenRenderer,
        recorder: Option<EpisodeRecorder>,
    ) -> Self {
        Self {
            ctrl,
            offscreen_gpu,
            recorder,
        }
    }

    pub fn capture_camera_rgbd(&mut self, cam_name: &str) -> Result<RgbdFrame> {
        let (cam, geoms) = {
            let sim = self.ctrl.sim.lock().unwrap();
            let c = sim
                .get_camera(cam_name)
                .ok_or_else(|| anyhow::anyhow!("Camera '{cam_name}' not found"))?;
            (c, sim.snapshot_geoms())
        };
        let thermal = self.ctrl.snapshot.read().unwrap().thermal.clone();
        self.offscreen_gpu.capture_rgbd(&cam, 640, 480, &geoms, &thermal, false)
    }

    pub fn begin_episode_recording(&mut self) {
        if self.recorder.is_some() {
            self.ctrl.telemetry_log = Some(Vec::with_capacity(1024));
        }
    }

    pub fn finish_episode_recording(&mut self, task: &str) {
        if let (Some(rec), Some(steps)) = (&mut self.recorder, self.ctrl.telemetry_log.take()) {
            let thermal = self.ctrl.snapshot.read().unwrap().thermal.clone();
            let sim = self.ctrl.sim.lock().unwrap();
            match rec.save_episode(task, &steps, &sim, &mut self.offscreen_gpu, &thermal) {
                Ok(dir) => println!("  [RECORDER] Saved LeRobot VLA episode ({} steps) -> {}", steps.len(), dir.display()),
                Err(e) => eprintln!("  [RECORDER] Failed to save episode: {e}"),
            }
        }
    }

    /// Execute ANY open-ended natural-language dual-arm kitchen task via live VLM closed-loop control.
    pub fn run_vlm_task(&mut self, provider: &VlmProvider, task: &str, max_turns: usize) -> Result<String> {
        let t0 = Instant::now();
        let mut history: Vec<String> = Vec::new();
        println!("\n[TASK] \"{task}\" | Backend: {}", provider.display_name());
        self.ctrl.set_status(format!("Task: {task}"));
        self.begin_episode_recording();

        let mut outcome = "MAX_TURNS".to_string();
        for turn in 0..max_turns {
            let dual = self.ctrl.sim.lock().unwrap().get_dual_proprio();
            let all_spheres = dual.all_link_spheres();
            let rgbd_over = self.capture_camera_rgbd("overhead_cam")?;
            let rgbd_front = self.capture_camera_rgbd("front_cam")?;
            let table_z = estimate_table_z(&rgbd_over, &all_spheres);
            self.ctrl.table_z = table_z;

            let dets = extract_som_detections(&rgbd_over, &all_spheres, table_z);
            let over_png = encode_annotated_png(&rgbd_over.rgb, rgbd_over.width, rgbd_over.height, Some(&dets))?;
            let front_png = encode_annotated_png(&rgbd_front.rgb, rgbd_front.width, rgbd_front.height, None)?;

            let thermal_str = self.ctrl.snapshot.read().unwrap().thermal.summary_line();
            let hold_l = self.ctrl.is_holding_object(ArmId::Left, dual.left.finger_width_m);
            let hold_r = self.ctrl.is_holding_object(ArmId::Right, dual.right.finger_width_m);
            let proprio_str = format!(
                "LEFT: ee=[{:.3},{:.3},{:.3}] jaw={:.1}mm holding={} | RIGHT: ee=[{:.3},{:.3},{:.3}] jaw={:.1}mm holding={}",
                dual.left.ee_pos.x, dual.left.ee_pos.y, dual.left.ee_pos.z, dual.left.finger_width_m * 1000.0, hold_l,
                dual.right.ee_pos.x, dual.right.ee_pos.y, dual.right.ee_pos.z, dual.right.finger_width_m * 1000.0, hold_r
            );

            self.ctrl.set_status(format!("[T{turn}] Querying {}...", provider.display_name()));
            println!("[T{turn}] THINKING  | {} ({} SoM objects)...", provider.display_name(), dets.len());
            let dec = provider.decide_next_action(
                &over_png,
                &front_png,
                task,
                &thermal_str,
                &proprio_str,
                &dets,
                &history,
            )?;

            println!(
                "[T{turn}] PLAN      | arm={} prim={} id={:?} aff={:?} dir={:?} params={:?}",
                dec.arm.as_deref().unwrap_or("auto"),
                dec.primitive,
                dec.target_id,
                dec.affordance_type,
                dec.direction,
                dec.params
            );
            println!("     REASONING | {}", dec.reasoning);

            if dec.primitive == "DONE" || dec.primitive == "FAIL" {
                println!(
                    "--- Finished: {} | turns={} | wall={:.1}s | {} ---",
                    dec.primitive,
                    turn + 1,
                    t0.elapsed().as_secs_f64(),
                    thermal_str
                );
                self.ctrl.set_status(format!("{}: {}", dec.primitive, dec.reasoning));
                outcome = dec.primitive;
                break;
            }

            let res = self.execute_decision(&dec, &rgbd_over, &dets, &dual, table_z);
            println!(
                "[T{turn}] RESULT    | [{}] {} -> {}: {}",
                res.arm.as_str(),
                res.primitive,
                res.event.as_str(),
                res.message
            );
            history.push(format!(
                "T{turn}: [{}] {} id={:?} -> {} ({})",
                res.arm.as_str(),
                dec.primitive,
                dec.target_id,
                res.event.as_str(),
                res.message
            ));
        }

        self.finish_episode_recording(task);
        Ok(outcome)
    }

    fn resolve_arm(&self, dec: &VlmDecision, target_y_hint: Option<f64>, dual: &DualArmProprio) -> ArmId {
        match dec.arm.as_deref().map(|s| s.trim().to_lowercase()).as_deref() {
            Some("left") | Some("l") => return ArmId::Left,
            Some("right") | Some("r") => return ArmId::Right,
            _ => {}
        }
        // For primitives acting on a currently held object, pick the arm that is holding something!
        if matches!(
            dec.primitive.as_str(),
            "guarded_transport_and_place" | "pivot_and_pour" | "constrained_slide" | "constrained_hinge"
        ) {
            let hl = self.ctrl.is_holding_object(ArmId::Left, dual.left.finger_width_m);
            let hr = self.ctrl.is_holding_object(ArmId::Right, dual.right.finger_width_m);
            if hl && !hr {
                return ArmId::Left;
            }
            if hr && !hl {
                return ArmId::Right;
            }
        }
        if let Some(y) = target_y_hint {
            return ArmId::nearest_for_y(y);
        }
        ArmId::Right
    }

    fn execute_decision(
        &mut self,
        dec: &VlmDecision,
        rgbd: &RgbdFrame,
        dets: &[SoMDetection],
        dual: &DualArmProprio,
        table_z: f64,
    ) -> ExecutionResult {
        let all_spheres = dual.all_link_spheres();
        let resolve_box = || -> Option<([f64; 4], Option<f64>)> {
            if let Some(tid) = dec.target_id {
                if let Some(d) = dets.iter().find(|x| x.id == tid) {
                    return Some((d.box_yxyx, Some(d.center_xyz_m[1])));
                }
            }
            dec.box_yxyx.map(|b| (b, None))
        };

        let p_f64 = |k: &str, default: f64| -> f64 {
            dec.params.get(k).and_then(|v| v.as_f64()).unwrap_or(default)
        };
        let p_bool = |k: &str, default: bool| -> bool {
            dec.params.get(k).and_then(|v| v.as_bool()).unwrap_or(default)
        };

        match dec.primitive.as_str() {
            "release_and_clear" => {
                let arm = self.resolve_arm(dec, None, dual);
                self.ctrl.release_and_clear(arm)
            }
            "approach_and_grasp" => {
                let Some((bx, y_hint)) = resolve_box() else {
                    return invalid_res(ArmId::Right, "approach_and_grasp requires target_id or box_yxyx");
                };
                let aff = dec.affordance_type.as_deref().unwrap_or("body_pinch");
                let arm_pre = self.resolve_arm(dec, y_hint, dual);
                let pose = match synthesize_pose_from_box(
                    rgbd,
                    bx,
                    aff,
                    &all_spheres,
                    table_z,
                    dec.direction.as_deref(),
                    Some(&dual.arm(arm_pre).ee_rot),
                ) {
                    Ok(p) => p,
                    Err(e) => return invalid_res(arm_pre, &format!("RGB-D grasp synthesis failed: {e}")),
                };
                let arm = self.resolve_arm(dec, Some(pose.position.y), dual);
                self.ctrl.approach_and_grasp(arm, &pose, p_f64("max_grip_force", 45.0))
            }
            "guarded_transport_and_place" => {
                let arm = self.resolve_arm(dec, None, dual);
                let use_free = p_bool("use_free_slot", false);
                let target_pos = if use_free {
                    find_free_placement_slot(rgbd, &all_spheres, table_z)
                } else if let Some((bx, _)) = resolve_box() {
                    match synthesize_pose_from_box(
                        rgbd,
                        bx,
                        "flat_surface",
                        &all_spheres,
                        table_z,
                        None,
                        Some(&dual.arm(arm).ee_rot),
                    ) {
                        Ok(p) => p.position,
                        Err(e) => return invalid_res(arm, &format!("RGB-D placement synthesis failed: {e}")),
                    }
                } else {
                    find_free_placement_slot(rgbd, &all_spheres, table_z)
                };
                self.ctrl.guarded_transport_and_place(
                    arm,
                    target_pos,
                    p_bool("upright_lock", true),
                    p_f64("touchdown_force", 2.0),
                    p_bool("release_on_place", true),
                    p_bool("invert", false),
                )
            }
            "constrained_slide" => {
                let arm = self.resolve_arm(dec, None, dual);
                let dir = parse_direction_hint(dec.direction.as_deref()).unwrap_or(-Vector3::y());
                self.ctrl.constrained_slide(
                    arm,
                    dir,
                    p_f64("distance", 0.13),
                    p_f64("max_force", 20.0),
                    p_bool("release_at_end", true),
                )
            }
            "constrained_hinge" => {
                let arm = self.resolve_arm(dec, None, dual);
                let ax = parse_direction_hint(dec.params.get("hinge_axis").and_then(|v| v.as_str()))
                    .unwrap_or(Vector3::z());
                let tang = parse_direction_hint(dec.direction.as_deref());
                self.ctrl.constrained_hinge(
                    arm,
                    ax,
                    tang,
                    p_f64("sweep_angle_rad", 1.55),
                    p_f64("radius_hint_m", 0.0),
                    p_f64("max_force", 20.0),
                    p_bool("release_at_end", true),
                )
            }
            "pivot_and_pour" => {
                let arm = self.resolve_arm(dec, None, dual);
                let Some((bx, _)) = resolve_box() else {
                    return invalid_res(arm, "pivot_and_pour requires target_id or box_yxyx of receiving cup");
                };
                let cup_pose = match synthesize_pose_from_box(
                    rgbd,
                    bx,
                    "flat_surface",
                    &all_spheres,
                    table_z,
                    None,
                    Some(&dual.arm(arm).ee_rot),
                ) {
                    Ok(p) => p,
                    Err(e) => return invalid_res(arm, &format!("Cup pose synthesis failed: {e}")),
                };
                let rim_pos = Vector3::new(cup_pose.position.x, cup_pose.position.y, table_z + 0.073);
                self.ctrl.pivot_and_pour(arm, rim_pos, p_f64("angle_rad", 2.22))
            }
            other => invalid_res(ArmId::Right, &format!("Unknown primitive: {other}")),
        }
    }
}

fn invalid_res(arm: ArmId, msg: &str) -> ExecutionResult {
    ExecutionResult {
        arm,
        primitive: "INVALID".into(),
        event: PrimitiveEvent::UnexpectedContact,
        success: false,
        message: msg.to_string(),
        jaw_width_mm: 0.0,
        payload_n: 0.0,
        peak_force_n: 0.0,
        steps_taken: 0,
    }
}
