//! Bimanual Autonomous Full-Kitchen Tea-Making Demo (Pure RGB-D + Dual-Arm MuJoCo Physics).
//!
//! Coordinates BOTH 7-DoF Franka Panda arms cleanly across the 1.48 m kitchen:
//! - Right Arm: turns induction stove knob ON (glowing coil -> 100 C boiling kettle!),
//! - Left Arm:  drops crimson tea bag & white sugar cube into the central terracotta stoneware mug,
//! - Right Arm: executes fixed-lip spout-pivot pour of boiling water & creamy milk into the mug,
//!              and returns both kettle and milk pitcher flat & upright onto the stove & counter!

use crate::agent::loop_agent::ClosedLoopKitchenAgent;
use crate::perception::affordance::synthesize_pose_from_box;
use crate::perception::projection::{estimate_table_z, project_disk_to_box_yxyx};
use crate::physics::types::ArmId;
use anyhow::Result;
use nalgebra::Vector3;

impl ClosedLoopKitchenAgent {
    pub fn run_autonomous_make_tea_demo(&mut self) -> Result<()> {
        println!("\n=== Bimanual Autonomous Full-Kitchen Tea-Making Demo (Pure RGB-D + Dual Panda) ===");
        let cfg = self.ctrl.cfg.clone();
        self.begin_episode_recording();

        let pick_at_zone = |agent: &mut Self, arm: ArmId, xy: [f64; 2], r_m: f64, aff: &str, dir: Option<&str>, label: &str| -> Result<bool> {
            agent.ctrl.set_status(format!("[{}] Grasping {label} from live RGB-D...", arm.as_str()));
            let dual = agent.ctrl.sim.lock().unwrap().get_dual_proprio();
            let all_sp = dual.all_link_spheres();
            let rgbd = agent.capture_camera_rgbd("overhead_cam")?;
            let tz = estimate_table_z(&rgbd, &all_sp);
            agent.ctrl.table_z = tz;
            let bx = project_disk_to_box_yxyx(&rgbd, [xy[0], xy[1], tz + 0.03], r_m)
                .ok_or_else(|| anyhow::anyhow!("Could not project {label} into overhead camera"))?;
            let pose = synthesize_pose_from_box(&rgbd, bx, aff, &all_sp, tz, dir, Some(&dual.arm(arm).ee_rot))?;
            let res = agent.ctrl.approach_and_grasp(arm, &pose, 45.0);
            println!("  [GRASP {label}] {} ({})", res.event.as_str(), res.message);
            Ok(res.success)
        };

        // 1. RIGHT ARM: Twist Induction Stove Knob 1 ON -> burner glows cherry-orange & boils kettle!
        if pick_at_zone(self, ArmId::Right, cfg.knob1_xy, 0.042, "handle_pull", None, "induction stove knob")? {
            let r = self.ctrl.constrained_hinge(ArmId::Right, Vector3::z(), None, 1.65, 0.0, 20.0, true);
            println!("  [STOVE ON] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Right);
        }

        // 2. LEFT ARM: Pick Crimson Tea Bag & drop gently into central Ceramic Tea Mug
        if pick_at_zone(self, ArmId::Left, cfg.tea_bag_xy, 0.040, "body_pinch", None, "crimson tea bag")? {
            let cup_drop = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.105);
            let r = self.ctrl.guarded_transport_and_place(ArmId::Left, cup_drop, true, 2.0, true, false);
            println!("  [DROP TEA BAG] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Left);
        }

        // 3. LEFT ARM: Pick White Sugar Cube & drop gently into central Ceramic Tea Mug
        if pick_at_zone(self, ArmId::Left, cfg.sugar_xy, 0.038, "body_pinch", None, "sugar cube")? {
            let cup_drop = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.105);
            let r = self.ctrl.guarded_transport_and_place(ArmId::Left, cup_drop, true, 2.0, true, false);
            println!("  [DROP SUGAR] {} ({})", r.event.as_str(), r.message);
            self.ctrl.release_and_clear(ArmId::Left);
        }

        // Simmer kettle to full 100 C boiling with live Metal steam!
        self.ctrl.set_status("Boiling stainless kettle to 100 C...");
        self.ctrl.compliant_hold(ArmId::Right, 550.0, 0.04, Vector3::zeros());
        println!("  [THERMAL] {}", self.ctrl.snapshot.read().unwrap().thermal.summary_line());

        // 4. RIGHT ARM: Grasp Boiling Kettle -> Spout-Pivot Pour Hot Water -> Level Return onto Stove!
        if pick_at_zone(self, ArmId::Right, cfg.kettle_xy, 0.048, "body_pinch", Some("+x"), "boiling kettle")? {
            let cup_rim = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.073);
            let rp = self.ctrl.pivot_and_pour(ArmId::Right, cup_rim, 2.22);
            println!("  [POUR HOT WATER] {} ({})", rp.event.as_str(), rp.message);
            let stove_p = Vector3::new(cfg.kettle_xy[0], cfg.kettle_xy[1], self.ctrl.table_z + 0.0085);
            let rset = self.ctrl.guarded_transport_and_place(ArmId::Right, stove_p, true, 2.0, true, false);
            println!("  [RETURN KETTLE] {} ({})", rset.event.as_str(), rset.message);
            self.ctrl.release_and_clear(ArmId::Right);
        }

        // 5. RIGHT ARM: Grasp Porcelain Milk Pitcher -> Spout-Pivot Pour Creamy Milk -> Level Return!
        if pick_at_zone(self, ArmId::Right, cfg.milk_xy, 0.045, "body_pinch", Some("+x"), "milk pitcher")? {
            let cup_rim = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], self.ctrl.table_z + 0.073);
            let rp = self.ctrl.pivot_and_pour(ArmId::Right, cup_rim, 2.22);
            println!("  [POUR MILK] {} ({})", rp.event.as_str(), rp.message);
            let milk_home = Vector3::new(cfg.milk_xy[0], cfg.milk_xy[1], self.ctrl.table_z + 0.002);
            let rset = self.ctrl.guarded_transport_and_place(ArmId::Right, milk_home, true, 2.0, true, false);
            println!("  [RETURN MILK] {} ({})", rset.event.as_str(), rset.message);
            self.ctrl.release_and_clear(ArmId::Right);
        }

        // 6. Final steep & print physical tea status + save recorded VLA episode if enabled
        self.ctrl.compliant_hold(ArmId::Right, 450.0, 0.04, Vector3::zeros());
        let summary = self.ctrl.snapshot.read().unwrap().thermal.summary_line();
        self.ctrl.set_status(format!("TEA READY! {summary}"));
        println!("=== TEA READY! {summary} ===");
        self.finish_episode_recording("make hot milk tea with sugar using both arms");
        Ok(())
    }
}
