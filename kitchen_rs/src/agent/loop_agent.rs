//! Closed-Loop Dual-Arm VLM Agent (Single-Arm, Parallel Dual-Arm, & Cooperative Bimanual Skills)
//! + Active Wrist Camera Inspection + Optional LeRobot VLA Episode Recorder Integration.

use crate::agent::vlm::{VlmDecision, VlmProvider};
use crate::control::motion::DualArmController;
use crate::control::navigation::RoomZone;
use crate::control::types::{ExecutionResult, GraspPose6D, PrimitiveEvent};
use crate::dataset::recorder::EpisodeRecorder;
use crate::perception::affordance::{find_free_placement_slot, parse_direction_hint, synthesize_pose_from_box};
use crate::perception::projection::estimate_table_z;
use crate::perception::som::{SoMDetection, encode_annotated_png, extract_som_detections};
use crate::physics::types::{ArmId, DualArmProprio};
use crate::render::engine::{KitchenRenderer, RgbdFrame};
use anyhow::Result;
use nalgebra::Vector3;
use serde_json::Value;
use std::time::Instant;

pub struct ClosedLoopKitchenAgent {
    pub ctrl: DualArmController,
    pub offscreen_gpu: KitchenRenderer,
    pub recorder: Option<EpisodeRecorder>,
    last_active_arm: ArmId,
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
            last_active_arm: ArmId::Right,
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
        let deformables = self.ctrl.deformables.snapshot_render_meshes();
        self.offscreen_gpu.capture_rgbd(&cam, 640, 480, &geoms, &deformables, &thermal, false)
    }

    pub fn begin_episode_recording(&mut self) {
        if self.recorder.is_some() {
            self.ctrl.telemetry_log = Some(Vec::with_capacity(1024));
        }
    }

    pub fn finish_episode_recording(&mut self, task: &str) {
        if let (Some(rec), Some(steps)) = (&mut self.recorder, self.ctrl.telemetry_log.take()) {
            let thermal = self.ctrl.snapshot.read().unwrap().thermal.clone();
            let deformables = self.ctrl.deformables.snapshot_render_meshes();
            let sim = self.ctrl.sim.lock().unwrap();
            match rec.save_episode(task, &steps, &sim, &mut self.offscreen_gpu, &deformables, &thermal) {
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
            let rgbd_room = self.capture_camera_rgbd("room_cam").ok();
            let hold_l = self.ctrl.is_holding_object(ArmId::Left, dual.left.finger_width_m);
            let hold_r = self.ctrl.is_holding_object(ArmId::Right, dual.right.finger_width_m);

            // Pick active wrist camera (prefer holding arm or last active arm) for close-up inspection!
            let wrist_arm = if hold_l && !hold_r {
                ArmId::Left
            } else if hold_r && !hold_l {
                ArmId::Right
            } else {
                self.last_active_arm
            };
            let wrist_cam_name = wrist_arm.wrist_cam_name();
            let rgbd_wrist = self.capture_camera_rgbd(wrist_cam_name)?;

            let table_z = estimate_table_z(&rgbd_over, &all_spheres);
            self.ctrl.table_z = table_z;

            let dets = extract_som_detections(&rgbd_over, &all_spheres, table_z);
            let over_png = encode_annotated_png(&rgbd_over.rgb, rgbd_over.width, rgbd_over.height, Some(&dets))?;
            let front_png = encode_annotated_png(&rgbd_front.rgb, rgbd_front.width, rgbd_front.height, None)?;
            let room_png = match &rgbd_room {
                Some(r) => Some(encode_annotated_png(&r.rgb, r.width, r.height, None)?),
                None => None,
            };
            let wrist_png = encode_annotated_png(&rgbd_wrist.rgb, rgbd_wrist.width, rgbd_wrist.height, None)?;

            let towel_mm = self.ctrl.deformables.body_by_name("kitchen_towel").map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[0] - lo[0]) * 1000.0
            }).unwrap_or(0.0);
            let shirt_mm = self.ctrl.deformables.body_by_name("bed_shirt").map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[1] - lo[1]) * 1000.0
            }).unwrap_or(0.0);
            let dough_mm = self.ctrl.deformables.body_by_name("pastry_dough").map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                (hi[2] - lo[2]) * 1000.0
            }).unwrap_or(0.0);
            let thermal_str = format!(
                "{} | Deformables: kitchen_towel={:.0}mm bed_shirt={:.0}mm pastry_dough_h={:.0}mm",
                self.ctrl.snapshot.read().unwrap().thermal.summary_line(),
                towel_mm,
                shirt_mm,
                dough_mm
            );
            let vb = self.ctrl.valet.cmd_base;
            let proprio_str = format!(
                "CHEF_L: ee=[{:.3},{:.3},{:.3}] jaw={:.1}mm holding={} | CHEF_R: ee=[{:.3},{:.3},{:.3}] jaw={:.1}mm holding={} | VALET_MOBILE: pos=[{:.2},{:.2}] yaw={:.0}deg lift={:.2}m idle={} ({})",
                dual.left.ee_pos.x, dual.left.ee_pos.y, dual.left.ee_pos.z, dual.left.finger_width_m * 1000.0, hold_l,
                dual.right.ee_pos.x, dual.right.ee_pos.y, dual.right.ee_pos.z, dual.right.finger_width_m * 1000.0, hold_r,
                vb[0], vb[1], vb[2].to_degrees(), vb[3], self.ctrl.valet.is_idle(), self.ctrl.valet.status
            );

            self.ctrl.set_status(format!("[T{turn}] Querying {}...", provider.display_name()));
            println!(
                "[T{turn}] THINKING  | {} ({} SoM objects, 4 views: overhead+front+room+{wrist_cam_name})...",
                provider.display_name(),
                dets.len()
            );
            let dec = provider.decide_next_action(
                &over_png,
                &front_png,
                room_png.as_deref(),
                Some((&wrist_png, wrist_cam_name)),
                task,
                &thermal_str,
                &proprio_str,
                &dets,
                &history,
            )?;

            println!(
                "[T{turn}] PLAN      | mode={} arm={} prim={} id={:?} aff={:?} dir={:?}",
                dec.mode.as_deref().unwrap_or("single"),
                dec.arm.as_deref().unwrap_or("auto"),
                dec.primitive,
                dec.target_id,
                dec.affordance_type,
                dec.direction,
            );
            println!("     REASONING | {}", dec.reasoning);

            if dec.primitive == "DONE" || dec.primitive == "FAIL" {
                if dec.primitive == "DONE" && !self.ctrl.valet.is_idle() {
                    println!("     [SYNC] Waiting for Mobile Valet to complete in-flight room task...");
                    self.ctrl.valet_wait_until_idle(14000.0);
                }
                let bed_mm_end = self.ctrl.deformables.body_by_name("bed_shirt").map(|b| {
                    let (lo, hi, _) = b.aabb_and_center();
                    (hi[1] - lo[1]) * 1000.0
                }).unwrap_or(0.0);
                let towel_mm_end = self.ctrl.deformables.body_by_name("kitchen_towel").map(|b| {
                    let (lo, hi, _) = b.aabb_and_center();
                    (hi[0] - lo[0]) * 1000.0
                }).unwrap_or(0.0);
                let dough_mm_end = self.ctrl.deformables.body_by_name("pastry_dough").map(|b| {
                    let (lo, hi, _) = b.aabb_and_center();
                    (hi[2] - lo[2]) * 1000.0
                }).unwrap_or(0.0);
                println!(
                    "--- Finished: {} | turns={} | wall={:.1}s | kitchen_towel={:.0}mm bed_shirt={:.0}mm dough_h={:.0}mm | {} ---",
                    dec.primitive,
                    turn + 1,
                    t0.elapsed().as_secs_f64(),
                    towel_mm_end,
                    bed_mm_end,
                    dough_mm_end,
                    self.ctrl.snapshot.read().unwrap().thermal.summary_line()
                );
                self.ctrl.set_status(format!("{}: {}", dec.primitive, dec.reasoning));
                outcome = dec.primitive;
                break;
            }

            let res = self.execute_decision(&dec, &rgbd_over, &dets, &dual, table_z);
            self.last_active_arm = res.arm;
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
                if dec.primitive.is_empty() { dec.mode.as_deref().unwrap_or("parallel") } else { &dec.primitive },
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
        if matches!(
            dec.primitive.as_str(),
            "guarded_transport_and_place"
                | "pivot_and_pour"
                | "bimanual_stabilize_and_pour"
                | "constrained_slide"
                | "constrained_hinge"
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

    fn synthesize_grasp_for_decision(
        &self,
        dec: &VlmDecision,
        arm: ArmId,
        rgbd: &RgbdFrame,
        dets: &[SoMDetection],
        dual: &DualArmProprio,
        table_z: f64,
        fallback_aff: &str,
    ) -> Result<GraspPose6D> {
        let bx = resolve_box_from_ids(dec.target_id, dec.box_yxyx, dets)
            .ok_or_else(|| anyhow::anyhow!("Requires target_id or box_yxyx"))?
            .0;
        let aff = dec.affordance_type.as_deref().unwrap_or(fallback_aff);
        synthesize_pose_from_box(
            rgbd,
            bx,
            aff,
            &dual.all_link_spheres(),
            table_z,
            dec.direction.as_deref(),
            Some(&dual.arm(arm).ee_rot),
        )
    }

    fn execute_decision(
        &mut self,
        dec: &VlmDecision,
        rgbd: &RgbdFrame,
        dets: &[SoMDetection],
        dual: &DualArmProprio,
        table_z: f64,
    ) -> ExecutionResult {
        // 1. Check for Parallel Dual-Arm Execution ("mode": "parallel")
        if dec.mode.as_deref() == Some("parallel") && (dec.left_action.is_some() || dec.right_action.is_some()) {
            return self.execute_parallel_decision(dec, rgbd, dets, dual, table_z);
        }

        let all_spheres = dual.all_link_spheres();
        let resolve_box = || resolve_box_from_ids(dec.target_id, dec.box_yxyx, dets);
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
            "release_and_clear_both" => self.ctrl.release_and_clear_both(),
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
            "pivot_and_pour" | "bimanual_stabilize_and_pour" => {
                let arm = self.resolve_arm(dec, None, dual);
                let Some((bx, _)) = resolve_box() else {
                    return invalid_res(arm, "pour requires target_id or box_yxyx of receiving cup");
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
                let angle = p_f64("angle_rad", 2.22);
                if dec.primitive == "bimanual_stabilize_and_pour" || dec.mode.as_deref() == Some("bimanual") {
                    self.ctrl.bimanual_stabilize_and_pour(arm, arm.other(), rim_pos, angle)
                } else {
                    self.ctrl.pivot_and_pour(arm, rim_pos, angle)
                }
            }
            "bimanual_handoff" => {
                let from_arm = parse_arm_str(dec.params.get("from_arm").and_then(|v| v.as_str()))
                    .unwrap_or_else(|| {
                        if self.ctrl.is_holding_object(ArmId::Left, dual.left.finger_width_m) {
                            ArmId::Left
                        } else {
                            ArmId::Right
                        }
                    });
                let to_arm = parse_arm_str(dec.params.get("to_arm").and_then(|v| v.as_str()))
                    .unwrap_or_else(|| from_arm.other());
                let handoff_pos = parse_vec3_opt(dec.params.get("handoff_xyz"))
                    .unwrap_or_else(|| Vector3::new(0.44, 0.0, table_z + 0.28));
                self.ctrl.bimanual_handoff(from_arm, to_arm, handoff_pos)
            }
            "bimanual_open_and_retrieve" => {
                let Some((door_bx, y_hint)) = resolve_box() else {
                    return invalid_res(ArmId::Left, "bimanual_open_and_retrieve requires target_id/box_yxyx of door handle");
                };
                let door_arm = self.resolve_arm(dec, y_hint, dual);
                let fetch_arm = door_arm.other();
                let door_pose = match synthesize_pose_from_box(
                    rgbd,
                    door_bx,
                    "handle_pull",
                    &all_spheres,
                    table_z,
                    dec.direction.as_deref(),
                    Some(&dual.arm(door_arm).ee_rot),
                ) {
                    Ok(p) => p,
                    Err(e) => return invalid_res(door_arm, &format!("Door handle synthesis failed: {e}")),
                };
                let item_id = dec.params.get("item_target_id").and_then(|v| v.as_u64()).map(|n| n as usize);
                let item_box = parse_box4_opt(dec.params.get("item_box_yxyx"));
                let Some((ibx, _)) = resolve_box_from_ids(item_id, item_box, dets) else {
                    return invalid_res(fetch_arm, "bimanual_open_and_retrieve requires params.item_target_id or params.item_box_yxyx");
                };
                let item_pose = match synthesize_pose_from_box(
                    rgbd,
                    ibx,
                    "body_pinch",
                    &all_spheres,
                    table_z,
                    None,
                    Some(&dual.arm(fetch_arm).ee_rot),
                ) {
                    Ok(p) => p,
                    Err(e) => return invalid_res(fetch_arm, &format!("Interior item synthesis failed: {e}")),
                };
                let ax = parse_direction_hint(dec.params.get("hinge_axis").and_then(|v| v.as_str()))
                    .unwrap_or(-Vector3::z());
                self.ctrl.bimanual_open_and_retrieve(
                    door_arm,
                    fetch_arm,
                    &door_pose,
                    ax,
                    p_f64("door_angle_rad", 1.35),
                    p_f64("door_radius_m", 0.13),
                    &item_pose,
                )
            }
            "bimanual_two_hand_carry" => {
                let l_id = dec.params.get("left_target_id").and_then(|v| v.as_u64()).map(|n| n as usize);
                let r_id = dec.params.get("right_target_id").and_then(|v| v.as_u64()).map(|n| n as usize);
                let l_bx = parse_box4_opt(dec.params.get("left_box_yxyx"));
                let r_bx = parse_box4_opt(dec.params.get("right_box_yxyx"));
                let (Some((lb, _)), Some((rb, _))) = (
                    resolve_box_from_ids(l_id, l_bx, dets),
                    resolve_box_from_ids(r_id, r_bx, dets),
                ) else {
                    return invalid_res(ArmId::Right, "bimanual_two_hand_carry requires left/right target_id or box_yxyx");
                };
                let Ok(l_pose) = synthesize_pose_from_box(rgbd, lb, "body_pinch", &all_spheres, table_z, None, Some(&dual.left.ee_rot)) else {
                    return invalid_res(ArmId::Left, "Left grasp synthesis failed for two-hand carry");
                };
                let Ok(r_pose) = synthesize_pose_from_box(rgbd, rb, "body_pinch", &all_spheres, table_z, None, Some(&dual.right.ee_rot)) else {
                    return invalid_res(ArmId::Right, "Right grasp synthesis failed for two-hand carry");
                };
                let target_center = if let Some((dst_bx, _)) = resolve_box() {
                    synthesize_pose_from_box(rgbd, dst_bx, "flat_surface", &all_spheres, table_z, None, Some(&dual.right.ee_rot))
                        .map(|p| p.position)
                        .unwrap_or_else(|_| find_free_placement_slot(rgbd, &all_spheres, table_z))
                } else {
                    find_free_placement_slot(rgbd, &all_spheres, table_z)
                };
                self.ctrl.bimanual_two_hand_carry(&l_pose, &r_pose, target_center)
            }
            "bimanual_fold_cloth" => {
                let name = dec
                    .params
                    .get("cloth_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("kitchen_towel");
                self.ctrl.bimanual_fold_cloth(name)
            }
            "knead_or_press" => {
                let presses = dec
                    .params
                    .get("presses")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2) as usize;
                let target_xy = if let Some(tname) = dec.params.get("target_name").and_then(|v| v.as_str()) {
                    self.ctrl
                        .deformables
                        .body_by_name(tname)
                        .map(|b| {
                            let (_, _, c) = b.aabb_and_center();
                            [c[0] as f64, c[1] as f64]
                        })
                        .unwrap_or([0.25, -0.17])
                } else if let Some((bx, _)) = resolve_box() {
                    match synthesize_pose_from_box(rgbd, bx, "flat_surface", &all_spheres, table_z, None, None) {
                        Ok(p) => [p.position.x, p.position.y],
                        Err(_) => [0.25, -0.17],
                    }
                } else {
                    [0.25, -0.17]
                };
                let arm = self.resolve_arm(dec, Some(target_xy[1]), dual);
                self.ctrl.knead_or_press_deformable(arm, target_xy, presses)
            }
            "valet_navigate" => {
                let z_str = dec.params.get("zone").and_then(|v| v.as_str()).unwrap_or("center");
                let zone = RoomZone::parse(z_str).unwrap_or(RoomZone::CenterLounge);
                self.ctrl.valet_navigate_to_zone(zone)
            }
            "valet_fold_cloth" => {
                let cname = dec
                    .params
                    .get("cloth_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("bed_shirt");
                let concurrent = p_bool("concurrent", false);
                let dock_after = p_bool("dock_after", false);
                if concurrent {
                    let ok = self.ctrl.valet_enqueue_fold_bed_and_dock(cname, dock_after);
                    ExecutionResult {
                        arm: ArmId::Right,
                        primitive: "valet_fold_cloth".into(),
                        event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::UnexpectedContact },
                        success: ok,
                        message: format!("[Valet] Dispatched concurrent bed fold of '{cname}' in background (Chef free to cook!)."),
                        jaw_width_mm: 80.0,
                        payload_n: 0.0,
                        peak_force_n: 0.0,
                        steps_taken: 0,
                    }
                } else {
                    self.ctrl.valet_fold_bed_cloth(cname)
                }
            }
            "valet_deliver_tea_to_nightstand" => {
                let _ = self.ctrl.chef_move_mug_to_serve_coaster();
                self.ctrl.valet_deliver_tea_to_nightstand()
            }
            other => invalid_res(ArmId::Right, &format!("Unknown primitive: {other}")),
        }
    }

    fn execute_parallel_decision(
        &mut self,
        dec: &VlmDecision,
        rgbd: &RgbdFrame,
        dets: &[SoMDetection],
        dual: &DualArmProprio,
        table_z: f64,
    ) -> ExecutionResult {
        match (dec.left_action.as_deref(), dec.right_action.as_deref()) {
            (Some(la), Some(ra)) if la.primitive == "approach_and_grasp" && ra.primitive == "approach_and_grasp" => {
                let lp = match self.synthesize_grasp_for_decision(la, ArmId::Left, rgbd, dets, dual, table_z, "body_pinch") {
                    Ok(p) => p,
                    Err(e) => return invalid_res(ArmId::Left, &format!("Parallel left grasp synthesis failed: {e}")),
                };
                let rp = match self.synthesize_grasp_for_decision(ra, ArmId::Right, rgbd, dets, dual, table_z, "body_pinch") {
                    Ok(p) => p,
                    Err(e) => return invalid_res(ArmId::Right, &format!("Parallel right grasp synthesis failed: {e}")),
                };
                let lf = la.params.get("max_grip_force").and_then(|v| v.as_f64()).unwrap_or(45.0);
                let rf = ra.params.get("max_grip_force").and_then(|v| v.as_f64()).unwrap_or(45.0);
                let (rl, rr) = self.ctrl.parallel_approach_and_grasp(&lp, lf, &rp, rf);
                ExecutionResult {
                    arm: ArmId::Right,
                    primitive: "parallel_approach_and_grasp".into(),
                    event: if rl.success && rr.success { PrimitiveEvent::Success } else { PrimitiveEvent::GraspMiss },
                    success: rl.success && rr.success,
                    message: format!("L: {} | R: {}", rl.message, rr.message),
                    jaw_width_mm: 0.5 * (rl.jaw_width_mm + rr.jaw_width_mm),
                    payload_n: 0.0,
                    peak_force_n: rl.peak_force_n.max(rr.peak_force_n),
                    steps_taken: rl.steps_taken,
                }
            }
            (Some(la), Some(ra)) if la.primitive == "release_and_clear" && ra.primitive == "release_and_clear" => {
                self.ctrl.release_and_clear_both()
            }
            (left_opt, right_opt) => {
                let mut msgs = Vec::new();
                let mut ok = true;
                let mut steps = 0usize;
                if let Some(la) = left_opt {
                    let mut l_clone = la.clone();
                    l_clone.arm = Some("left".into());
                    let r = self.execute_decision(&l_clone, rgbd, dets, dual, table_z);
                    ok &= r.success;
                    steps += r.steps_taken;
                    msgs.push(format!("L:{}", r.message));
                }
                if let Some(ra) = right_opt {
                    let mut r_clone = ra.clone();
                    r_clone.arm = Some("right".into());
                    let dual_mid = self.ctrl.sim.lock().unwrap().get_dual_proprio();
                    let r = self.execute_decision(&r_clone, rgbd, dets, &dual_mid, table_z);
                    ok &= r.success;
                    steps += r.steps_taken;
                    msgs.push(format!("R:{}", r.message));
                }
                ExecutionResult {
                    arm: ArmId::Right,
                    primitive: "parallel_dual_actions".into(),
                    event: if ok { PrimitiveEvent::Success } else { PrimitiveEvent::UnexpectedContact },
                    success: ok,
                    message: msgs.join(" | "),
                    jaw_width_mm: 0.0,
                    payload_n: 0.0,
                    peak_force_n: 0.0,
                    steps_taken: steps,
                }
            }
        }
    }
}

fn resolve_box_from_ids(
    target_id: Option<usize>,
    box_yxyx: Option<[f64; 4]>,
    dets: &[SoMDetection],
) -> Option<([f64; 4], Option<f64>)> {
    if let Some(tid) = target_id {
        if let Some(d) = dets.iter().find(|x| x.id == tid) {
            return Some((d.box_yxyx, Some(d.center_xyz_m[1])));
        }
    }
    box_yxyx.map(|b| (b, None))
}

fn parse_arm_str(s: Option<&str>) -> Option<ArmId> {
    match s?.trim().to_lowercase().as_str() {
        "left" | "l" => Some(ArmId::Left),
        "right" | "r" => Some(ArmId::Right),
        _ => None,
    }
}

fn parse_vec3_opt(v: Option<&Value>) -> Option<Vector3<f64>> {
    let arr = v?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some(Vector3::new(arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?))
}

fn parse_box4_opt(v: Option<&Value>) -> Option<[f64; 4]> {
    let arr = v?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?, arr[3].as_f64()?])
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
