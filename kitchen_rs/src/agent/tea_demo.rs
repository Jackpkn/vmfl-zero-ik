//! Cooperative & Parallel Bimanual Full-Kitchen Tea-Making Demo (Pure RGB-D + Dual Panda).
//!
//! Showcases true dual-arm coordination across the sculpted 1.48 m kitchen:
//! 1. PARALLEL START (`parallel_approach_and_grasp`): Right Arm grasps Induction Stove Knob 1
//!    at the EXACT SAME TIME Left Arm grasps the Crimson Tea Bag from live Metal RGB-D!
//! 2. Right Arm twists the stove ON (glowing cherry-orange coil -> 100 C boiling gooseneck kettle!)
//!    while Left Arm drops the tea bag & sugar cube into the sculpted terracotta porcelain mug.
//! 3. COOPERATIVE STABILIZED POUR (`bimanual_stabilize_and_pour`): Left Arm gently cradles &
//!    steadies the terracotta mug while Right Arm executes fixed-lip spout-pivot pouring of
//!    boiling water and chilled porcelain-carafe milk, then returns BOTH vessels flat & upright!
//! 4. PARALLEL CLEAR (`release_and_clear_both`): Both arms retract cleanly together.

use crate::agent::loop_agent::ClosedLoopKitchenAgent;
use crate::control::types::GraspPose6D;
use crate::perception::affordance::synthesize_pose_from_box;
use crate::perception::projection::{estimate_table_z, project_disk_to_box_yxyx};
use crate::physics::types::ArmId;
use anyhow::Result;
use nalgebra::Vector3;

impl ClosedLoopKitchenAgent {
    pub fn run_autonomous_make_tea_demo(&mut self) -> Result<()> {
        println!("\n=== Cooperative Dual-Arm Sculpted Kitchen Tea-Making Demo (Pure RGB-D + Metal PBR) ===");
        let cfg = self.ctrl.cfg.clone();
        self.begin_episode_recording();

        let synth_at_zone = |agent: &mut Self, arm: ArmId, xy: [f64; 2], r_m: f64, aff: &str, dir: Option<&str>, label: &str| -> Result<GraspPose6D> {
            let dual = agent.ctrl.sim.lock().unwrap().get_dual_proprio();
            let all_sp = dual.all_link_spheres();
            let rgbd = agent.capture_camera_rgbd("overhead_cam")?;
            let tz = estimate_table_z(&rgbd, &all_sp);
            agent.ctrl.table_z = tz;
            let bx = project_disk_to_box_yxyx(&rgbd, [xy[0], xy[1], tz + 0.03], r_m)
                .ok_or_else(|| anyhow::anyhow!("Could not project {label} into overhead camera"))?;
            synthesize_pose_from_box(&rgbd, bx, aff, &all_sp, tz, dir, Some(&dual.arm(arm).ee_rot))
        };

        let pick_at_zone = |agent: &mut Self, arm: ArmId, xy: [f64; 2], r_m: f64, aff: &str, dir: Option<&str>, label: &str| -> Result<bool> {
            agent.ctrl.set_status(format!("[{}] Grasping {label} from live RGB-D...", arm.as_str()));
            let pose = synth_at_zone(agent, arm, xy, r_m, aff, dir, label)?;
            let res = agent.ctrl.approach_and_grasp(arm, &pose, 45.0);
            println!("  [GRASP {label}] {} ({})", res.event.as_str(), res.message);
            Ok(res.success)
        };

        // 1. TRUE PARALLEL DUAL-ARM GRASP: Left grasps Crimson Tea Bag || Right grasps Stove Knob 1!
        self.ctrl.set_status("[Parallel] Left grasping tea bag || Right grasping stove knob...");
        let tea_pose = synth_at_zone(self, ArmId::Left, cfg.tea_bag_xy, 0.040, "body_pinch", None, "crimson tea bag")?;
        let knob_pose = synth_at_zone(self, ArmId::Right, cfg.knob1_xy, 0.042, "handle_pull", None, "induction stove knob")?;
        let (gl_res, gr_res) = self.ctrl.parallel_approach_and_grasp(&tea_pose, 45.0, &knob_pose, 45.0);
        println!("  [PARALLEL GRASP] L={} ({}) | R={} ({})", gl_res.event.as_str(), gl_res.message, gr_res.event.as_str(), gr_res.message);

        // Right twists stove ON -> glowing induction coil starts boiling the sculpted gooseneck kettle!
        if gr_res.success {
            let r = self.ctrl.constrained_hinge(ArmId::Right, Vector3::z(), None, 1.65, 0.0, 20.0, true);
            println!("  [STOVE ON] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Right);
        }

        // Left drops already-grasped crimson tea bag cleanly into the sculpted terracotta mug!
        if gl_res.success {
            let cup_drop = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.105);
            let r = self.ctrl.guarded_transport_and_place(ArmId::Left, cup_drop, true, 2.0, true, false);
            println!("  [DROP TEA BAG] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Left);
        } else if pick_at_zone(self, ArmId::Left, cfg.tea_bag_xy, 0.040, "body_pinch", None, "crimson tea bag")? {
            let cup_drop = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.105);
            let r = self.ctrl.guarded_transport_and_place(ArmId::Left, cup_drop, true, 2.0, true, false);
            println!("  [DROP TEA BAG] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Left);
        }

        // 2. LEFT ARM: Pick White Sugar Cube & drop gently into central Porcelain Tea Mug
        if pick_at_zone(self, ArmId::Left, cfg.sugar_xy, 0.038, "body_pinch", None, "sugar cube")? {
            let cup_drop = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.105);
            let r = self.ctrl.guarded_transport_and_place(ArmId::Left, cup_drop, true, 2.0, true, false);
            println!("  [DROP SUGAR] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Left);
        }

        // Simmer kettle to full 100 C boiling with live Metal steam!
        self.ctrl.set_status("Boiling brushed-steel gooseneck kettle to 100 C...");
        self.ctrl.compliant_hold(ArmId::Right, 550.0, 0.04, Vector3::zeros());
        println!("  [THERMAL] {}", self.ctrl.snapshot.read().unwrap().thermal.summary_line());

        // 3. COOPERATIVE BIMANUAL POUR (HOT WATER):
        //    Right grasps boiling gooseneck kettle -> Left steadies terracotta mug while Right pours -> Flat stove return!
        if pick_at_zone(self, ArmId::Right, cfg.kettle_xy, 0.048, "body_pinch", Some("+x"), "boiling gooseneck kettle")? {
            let cup_rim = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.073);
            let rp = self.ctrl.bimanual_stabilize_and_pour(ArmId::Right, ArmId::Left, cup_rim, 2.22);
            println!("  [COOP POUR WATER] {} ({})", rp.event.as_str(), rp.message);
            let stove_p = Vector3::new(cfg.kettle_xy[0], cfg.kettle_xy[1], self.ctrl.table_z + 0.0085);
            let rset = self.ctrl.guarded_transport_and_place(ArmId::Right, stove_p, true, 2.0, true, false);
            println!("  [RETURN KETTLE] {} ({})", rset.event.as_str(), rset.message);
            self.ctrl.release_and_clear_both();
        }

        // 4. COOPERATIVE BIMANUAL POUR (CREAMY MILK):
        //    Right grasps sculpted porcelain milk carafe -> Left steadies mug while Right pours -> Flat counter return!
        if pick_at_zone(self, ArmId::Right, cfg.milk_xy, 0.045, "body_pinch", Some("+x"), "porcelain milk carafe")? {
            let cup_rim = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.073);
            let rp = self.ctrl.bimanual_stabilize_and_pour(ArmId::Right, ArmId::Left, cup_rim, 2.22);
            println!("  [COOP POUR MILK] {} ({})", rp.event.as_str(), rp.message);
            let milk_home = Vector3::new(cfg.milk_xy[0], cfg.milk_xy[1], self.ctrl.table_z + 0.002);
            let rset = self.ctrl.guarded_transport_and_place(ArmId::Right, milk_home, true, 2.0, true, false);
            println!("  [RETURN MILK] {} ({})", rset.event.as_str(), rset.message);
            self.ctrl.release_and_clear_both();
        }

        // 5. Final steep & print physical tea status + save recorded VLA episode if enabled
        self.ctrl.compliant_hold(ArmId::Right, 450.0, 0.04, Vector3::zeros());
        let summary = self.ctrl.snapshot.read().unwrap().thermal.summary_line();
        self.ctrl.set_status(format!("TEA READY! {summary}"));
        println!("=== TEA READY! {summary} ===");
        self.finish_episode_recording("make hot milk tea with sugar using cooperative dual arms");
        Ok(())
    }

    /// Autonomous NeDO Deformable Demo:
    /// 1. Cooperative Bimanual Cloth Folding (`bimanual_fold_cloth`): Both 7-DoF Panda arms pinch
    ///    the woven linen kitchen towel corners simultaneously and fold it cleanly in half using
    ///    the pretrained 113K NeDO neural solver + Divide-and-Truncate (DAT) self-contact.
    /// 2. Soft Plastic Dough Kneading (`knead_or_press_deformable`): Right arm compliantly presses
    ///    and permanently flattens the Von Mises plastic pastry dough mound!
    pub fn run_autonomous_fold_and_knead_demo(&mut self) -> Result<()> {
        println!("\n=== NeDO 113K Neural Deformable Demo — Bimanual Cloth Folding + Plastic Dough Kneading ===");
        self.begin_episode_recording();

        let towel_span_0 = self
            .ctrl
            .deformables
            .body_by_name("kitchen_towel")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[0] - lo[0]
            })
            .unwrap_or(0.0);
        let dough_h_0 = self
            .ctrl
            .deformables
            .body_by_name("pastry_dough")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[2] - lo[2]
            })
            .unwrap_or(0.0);
        let dough_xy = self
            .ctrl
            .deformables
            .body_by_name("pastry_dough")
            .map(|b| {
                let (_, _, c) = b.aabb_and_center();
                [c[0] as f64, c[1] as f64]
            })
            .unwrap_or([0.25, -0.17]);

        // 1. Both Panda arms fold the woven linen kitchen towel in half (NeDO + DAT)!
        let fold_res = self.ctrl.bimanual_fold_cloth("kitchen_towel");
        println!("  [FOLD CLOTH] {} ({})", fold_res.event.as_str(), fold_res.message);

        // 2. Right Panda arm kneads & permanently flattens the pastry dough (Stable Neo-Hookean + Von Mises)!
        let knead_res = self.ctrl.knead_or_press_deformable(ArmId::Right, dough_xy, 2);
        println!("  [KNEAD DOUGH] {} ({})", knead_res.event.as_str(), knead_res.message);

        let towel_span_1 = self
            .ctrl
            .deformables
            .body_by_name("kitchen_towel")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[0] - lo[0]
            })
            .unwrap_or(0.0);
        let dough_h_1 = self
            .ctrl
            .deformables
            .body_by_name("pastry_dough")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[2] - lo[2]
            })
            .unwrap_or(0.0);

        let msg = format!(
            "NeDO COMPLETE | Towel X-span: {:.1}mm -> {:.1}mm (-{:.0}%) | Pastry Dough height: {:.1}mm -> {:.1}mm (-{:.0}%)",
            towel_span_0 * 1000.0,
            towel_span_1 * 1000.0,
            ((1.0 - towel_span_1 / towel_span_0.max(1e-6)) * 100.0).clamp(0.0, 100.0),
            dough_h_0 * 1000.0,
            dough_h_1 * 1000.0,
            ((1.0 - dough_h_1 / dough_h_0.max(1e-6)) * 100.0).clamp(0.0, 100.0),
        );
        self.ctrl.set_status(&msg);
        println!("=== {msg} ===");
        self.finish_episode_recording("fold the linen kitchen towel in half and knead the pastry dough");
        Ok(())
    }

    /// Flagship Full-Apartment Concurrent Multi-Robot Household Demo ("Think Like Humans"!):
    ///
    /// - PHASE 1 (SIMULTANEOUS CONCURRENT EXECUTION IN THE SAME 500 HZ LOOP):
    ///   * Robot 2 (Mobile Valet): Navigates via A* to the Bed -> bimanually folds `bed_shirt`
    ///     in half using pretrained NeDO 113K + DAT cloth physics -> drives to Kitchen Delivery Dock!
    ///   * Robot 1 (Kitchen Chef): AT THE EXACT SAME TIME turns stove ON, drops tea bag & sugar,
    ///     boils kettle to 100 C, and executes cooperative `bimanual_stabilize_and_pour` of hot
    ///     water (10/10) + creamy milk (8/8) into the terracotta mug!
    /// - PHASE 2 (COOPERATIVE CROSS-ROOM HUMAN-STYLE HANDOFF & BEDSIDE TEA SERVICE):
    ///   * Chef moves the freshly brewed hot terracotta mug to the front kitchen serving coaster.
    ///   * Mobile Valet grasps the mug smoothly at counter height, navigates across the open
    ///     studio corridor keeping it level, and serves hot tea onto the bedside nightstand!
    pub fn run_autonomous_household_demo(&mut self) -> Result<()> {
        println!("\n=== FULL STUDIO APARTMENT MULTI-ROBOT DEMO (Chef Brewing Tea || Mobile Valet Folding Bed Shirt + Delivery) ===");
        let shirt_span_0 = self
            .ctrl
            .deformables
            .body_by_name("bed_shirt")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[1] - lo[1]
            })
            .unwrap_or(0.0);

        // 1. Dispatch Mobile Valet CONCURRENTLY to the bed ('bed_shirt') while Chef brews hot milk tea!
        //    Valet stays in the bedroom zone while Chef pours so overhead RGB-D stays 100% unobstructed.
        self.ctrl.valet_enqueue_fold_bed_and_dock("bed_shirt", false);
        println!("  [CONCURRENT LAUNCH] Mobile Valet dispatched to bed ('bed_shirt') while Chef brews hot milk tea!");

        // 2. Chef runs the ENTIRE cooperative tea brew AT THE EXACT SAME TIME Valet folds bed clothes!
        self.run_autonomous_make_tea_demo()?;

        // Wait cleanly if Valet is still finishing its bed cloth fold
        self.ctrl.valet_wait_until_idle(12000.0);
        let shirt_span_1 = self
            .ctrl
            .deformables
            .body_by_name("bed_shirt")
            .map(|b| {
                let (lo, hi, _) = b.aabb_and_center();
                hi[1] - lo[1]
            })
            .unwrap_or(shirt_span_0);
        println!(
            "  [VALET BED FOLD] 'bed_shirt' Y-span {:.1} mm -> {:.1} mm (-{:.0}%, L={} R={})",
            shirt_span_0 * 1000.0,
            shirt_span_1 * 1000.0,
            ((1.0 - shirt_span_1 / shirt_span_0.max(1e-6)) * 100.0).clamp(0.0, 100.0),
            self.ctrl.valet.last_bound_ok[0],
            self.ctrl.valet.last_bound_ok[1],
        );

        // 3. Synchronized Cross-Robot Handoff: Valet drives to Kitchen Dock WHILE Chef places mug on serve coaster!
        let v_start = [self.ctrl.valet.cmd_base[0], self.ctrl.valet.cmd_base[1]];
        self.ctrl.valet.enqueue_drive_to_pose(
            v_start,
            crate::scene::apartment::VALET_KITCHEN_DOCK_POSE,
            0.78,
            "Valet: Driving from bed to kitchen serve dock for hot tea pickup",
        );
        let mv = self.ctrl.chef_move_mug_to_serve_coaster();
        println!("  [CHEF SERVE] {} ({})", mv.event.as_str(), mv.message);

        let dlv = self.ctrl.valet_deliver_tea_to_nightstand();
        println!("  [VALET BEDSIDE DELIVERY] {} ({})", dlv.event.as_str(), dlv.message);

        let thermal_line = self.ctrl.snapshot.read().unwrap().thermal.summary_line();
        let msg = format!(
            "HOUSEHOLD COMPLETE | Bed Shirt: {:.0}mm->{:.0}mm (-{:.0}%) | {} | {}",
            shirt_span_0 * 1000.0,
            shirt_span_1 * 1000.0,
            ((1.0 - shirt_span_1 / shirt_span_0.max(1e-6)) * 100.0).clamp(0.0, 100.0),
            dlv.message,
            thermal_line
        );
        self.ctrl.set_status(&msg);
        println!("=== {msg} ===");
        Ok(())
    }
}
