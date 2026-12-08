//! Real-time Kitchen Thermodynamics & Tea Brewing Physics State.
//!
//! Reads strictly physical MuJoCo joint & body states (stove knob angle, kettle position on
//! induction burner, water/milk beads inside kettle vs. tea cup, tea bag & sugar inside cup)
//! to drive burner emissive glow, water temperature (`22 C -> 100 C`), live Metal steam particles,
//! and dynamic tea infusion color (clear -> amber brewed tea -> creamy milk chai!).

use crate::physics::mujoco::MujocoSim;
use crate::scene::kitchen_mjcf::FullKitchenConfig;
use glam::Vec3;

#[derive(Clone, Debug)]
pub struct KitchenThermalState {
    pub stove_knob_rad: f32,
    pub burner_power: f32,       // 0.0 (off) .. 1.0 (high)
    pub kettle_on_burner: bool,
    pub kettle_pos: Vec3,
    pub water_temp_c: f32,       // 22.0 .. 100.0 C
    pub steam_intensity: f32,    // 0.0 .. 1.0 (emits rising steam particles above kettle)
    pub cup_pos: Vec3,
    pub water_in_cup: usize,
    pub milk_in_cup: usize,
    pub tea_bag_in_cup: bool,
    pub sugar_in_cup: bool,
    pub brew_progress: f32,      // 0.0 .. 1.0 (steeping progress when hot water + tea bag in cup)
    pub cup_liquid_rgba: [f32; 4],
    pub cup_liquid_level: f32,   // 0.0 .. 1.0 fill fraction
    pub drawer_open_m: f32,
    pub cabinet_open_rad: f32,
}

impl Default for KitchenThermalState {
    fn default() -> Self {
        Self {
            stove_knob_rad: 0.0,
            burner_power: 0.0,
            kettle_on_burner: true,
            kettle_pos: Vec3::new(0.45, -0.24, 0.01),
            water_temp_c: 22.0,
            steam_intensity: 0.0,
            cup_pos: Vec3::new(0.54, 0.04, 0.0),
            water_in_cup: 0,
            milk_in_cup: 0,
            tea_bag_in_cup: false,
            sugar_in_cup: false,
            brew_progress: 0.0,
            cup_liquid_rgba: [0.0, 0.0, 0.0, 0.0],
            cup_liquid_level: 0.0,
            drawer_open_m: 0.0,
            cabinet_open_rad: 0.0,
        }
    }
}

impl KitchenThermalState {
    pub fn update(&mut self, sim: &MujocoSim, cfg: &FullKitchenConfig, dt_s: f32) {
        let knob = sim.get_joint_qpos("stove_knob_joint").unwrap_or(0.0) as f32;
        self.stove_knob_rad = knob;
        self.burner_power = ((knob - 0.25) / 1.35).clamp(0.0, 1.0);

        self.drawer_open_m = sim.get_joint_qpos("drawer_slide").unwrap_or(0.0) as f32;
        self.cabinet_open_rad = sim.get_joint_qpos("cabinet_hinge").unwrap_or(0.0) as f32;

        if let Some((kp, _)) = sim.get_body_pose("kettle") {
            self.kettle_pos = Vec3::new(kp.x as f32, kp.y as f32, kp.z as f32);
            let dx = kp.x - cfg.stove_xy[0];
            let dy = kp.y - cfg.stove_xy[1];
            self.kettle_on_burner = (dx * dx + dy * dy).sqrt() < 0.085 && kp.z < 0.055;
        }

        // Thermal ramp: heats swiftly to 100 C when burner is ON and kettle is on burner
        if self.kettle_on_burner && self.burner_power > 0.15 {
            let heat_rate = 24.0 * self.burner_power; // ~3.2s sim time to full boil!
            self.water_temp_c = (self.water_temp_c + heat_rate * dt_s).min(100.0);
        } else {
            // Gentle ambient cooling toward 22 C
            self.water_temp_c = (self.water_temp_c - 1.5 * dt_s).max(22.0);
        }
        self.steam_intensity = ((self.water_temp_c - 72.0) / 28.0).clamp(0.0, 1.0);

        // Count ingredients physically inside the ceramic tea cup cavity
        if let Some((cp, _)) = sim.get_body_pose("tea_cup") {
            self.cup_pos = Vec3::new(cp.x as f32, cp.y as f32, cp.z as f32);
            let in_cup = |p: nalgebra::Vector3<f64>| -> bool {
                let r = ((p.x - cp.x).powi(2) + (p.y - cp.y).powi(2)).sqrt();
                let dz = p.z - cp.z;
                r < 0.040 && dz > -0.005 && dz < 0.082
            };

            let mut w_cnt = 0usize;
            for k in 0..cfg.n_water_beads {
                if let Some((wp, _)) = sim.get_body_pose(&format!("water_{k}")) {
                    if in_cup(wp) {
                        w_cnt += 1;
                    }
                }
            }
            let mut m_cnt = 0usize;
            for k in 0..cfg.n_milk_beads {
                if let Some((mp, _)) = sim.get_body_pose(&format!("milk_{k}")) {
                    if in_cup(mp) {
                        m_cnt += 1;
                    }
                }
            }
            self.water_in_cup = w_cnt;
            self.milk_in_cup = m_cnt;
            self.tea_bag_in_cup = sim
                .get_body_pose("tea_bag")
                .map(|(p, _)| in_cup(p))
                .unwrap_or(false);
            self.sugar_in_cup = sim
                .get_body_pose("sugar_cube")
                .map(|(p, _)| in_cup(p))
                .unwrap_or(false);

            // Tea steeping progression when water + tea bag sit together in the cup
            if self.water_in_cup >= 1 && self.tea_bag_in_cup {
                let temp_factor = ((self.water_temp_c - 40.0) / 60.0).clamp(0.25, 1.0);
                self.brew_progress = (self.brew_progress + 0.35 * temp_factor * dt_s).min(1.0);
            }

            let total_liq = self.water_in_cup + self.milk_in_cup;
            self.cup_liquid_level = (total_liq as f32 / 10.0).clamp(0.0, 1.0);
            if total_liq == 0 {
                self.cup_liquid_rgba = [0.0, 0.0, 0.0, 0.0];
            } else {
                // Blend clear water -> rich amber black tea -> creamy chai milk tea
                let water_col = [0.30f32, 0.68, 0.90];
                let amber_col = [0.58f32, 0.24, 0.06];
                let milk_col = [0.96f32, 0.93, 0.85];
                let milk_frac = (self.milk_in_cup as f32 / total_liq as f32).clamp(0.0, 0.75);
                let mut base = [0.0f32; 3];
                for i in 0..3 {
                    let tea_c = water_col[i] * (1.0 - self.brew_progress) + amber_col[i] * self.brew_progress;
                    base[i] = tea_c * (1.0 - milk_frac) + milk_col[i] * milk_frac;
                }
                self.cup_liquid_rgba = [base[0], base[1], base[2], 0.95];
            }
        }
    }

    pub fn summary_line(&self) -> String {
        let stove_str = if self.burner_power > 0.2 {
            format!("ON ({:.0}%)", self.burner_power * 100.0)
        } else {
            "OFF".to_string()
        };
        format!(
            "Stove: {stove_str} | Kettle: {:.0}C{} | Cup: water={} milk={} teabag={} sugar={} brew={:.0}% | Drawer: {:.1}cm | Cab: {:.0}deg",
            self.water_temp_c,
            if self.steam_intensity > 0.35 { " [BOILING]" } else { "" },
            self.water_in_cup,
            self.milk_in_cup,
            if self.tea_bag_in_cup { "YES" } else { "no" },
            if self.sugar_in_cup { "YES" } else { "no" },
            self.brew_progress * 100.0,
            self.drawer_open_m * 100.0,
            self.cabinet_open_rad.to_degrees(),
        )
    }
}
