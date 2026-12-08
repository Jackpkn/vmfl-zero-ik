//! Coupled Real-Time Kitchen Thermodynamics & Fluid State Model.
//!
//! Reads strictly physical MuJoCo joint & body poses to drive:
//! - Dual induction burner power & kettle heating (`22 C -> 100 C`) + boiling steam plumes,
//! - Cup thermal mixing (hot poured water temp + chilled milk temp + ambient mug cooling),
//! - Temperature-dependent tea steeping (`brew_progress`) + sugar dissolving + brewed liquid color,
//! - Running sink faucet water stream (`faucet_valve_joint`),
//! - Articulated drawer, spice cabinet, fridge, and microwave door states.

use crate::physics::mujoco::MujocoSim;
use crate::scene::config::KitchenConfig;
use glam::Vec3;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct KitchenThermalState {
    pub stove_knob_rad: f32,
    pub stove_knob2_rad: f32,
    pub burner_power: f32,
    pub burner2_power: f32,
    pub burner1_pos: [f32; 3],
    pub burner2_pos: [f32; 3],

    pub kettle_on_burner: bool,
    pub kettle_pos: [f32; 3],
    pub water_temp_c: f32,
    pub steam_intensity: f32,

    pub cup_pos: [f32; 3],
    pub cup_temp_c: f32,
    pub cup_steam_intensity: f32,
    pub water_in_cup: usize,
    pub milk_in_cup: usize,
    pub tea_bag_in_cup: bool,
    pub sugar_in_cup: bool,
    pub brew_progress: f32,
    pub sugar_dissolved: f32,
    pub cup_liquid_rgba: [f32; 4],
    pub cup_liquid_level: f32,

    pub faucet_flow: f32,
    pub faucet_spout_pos: [f32; 3],
    pub drawer_open_m: f32,
    pub cabinet_open_rad: f32,
    pub fridge_open_rad: f32,
    pub microwave_open_rad: f32,
    pub microwave_glow: f32,
}

impl Default for KitchenThermalState {
    fn default() -> Self {
        let cfg = KitchenConfig::default();
        Self {
            stove_knob_rad: 0.0,
            stove_knob2_rad: 0.0,
            burner_power: 0.0,
            burner2_power: 0.0,
            burner1_pos: [cfg.burner1_xy[0] as f32, cfg.burner1_xy[1] as f32, 0.012],
            burner2_pos: [cfg.burner2_xy[0] as f32, cfg.burner2_xy[1] as f32, 0.012],
            kettle_on_burner: true,
            kettle_pos: [cfg.kettle_xy[0] as f32, cfg.kettle_xy[1] as f32, 0.01],
            water_temp_c: 22.0,
            steam_intensity: 0.0,
            cup_pos: [cfg.cup_xy[0] as f32, cfg.cup_xy[1] as f32, 0.0],
            cup_temp_c: 22.0,
            cup_steam_intensity: 0.0,
            water_in_cup: 0,
            milk_in_cup: 0,
            tea_bag_in_cup: false,
            sugar_in_cup: false,
            brew_progress: 0.0,
            sugar_dissolved: 0.0,
            cup_liquid_rgba: [0.0, 0.0, 0.0, 0.0],
            cup_liquid_level: 0.0,
            faucet_flow: 0.0,
            faucet_spout_pos: [cfg.sink_xy[0] as f32, cfg.sink_xy[1] as f32, 0.160],
            drawer_open_m: 0.0,
            cabinet_open_rad: 0.0,
            fridge_open_rad: 0.0,
            microwave_open_rad: 0.0,
            microwave_glow: 0.15,
        }
    }
}

impl KitchenThermalState {
    pub fn kettle_vec3(&self) -> Vec3 {
        Vec3::from_array(self.kettle_pos)
    }

    pub fn cup_vec3(&self) -> Vec3 {
        Vec3::from_array(self.cup_pos)
    }

    pub fn update(&mut self, sim: &MujocoSim, cfg: &KitchenConfig, dt_s: f32) {
        self.burner1_pos = [cfg.burner1_xy[0] as f32, cfg.burner1_xy[1] as f32, 0.012];
        self.burner2_pos = [cfg.burner2_xy[0] as f32, cfg.burner2_xy[1] as f32, 0.012];
        self.faucet_spout_pos = [cfg.sink_xy[0] as f32, cfg.sink_xy[1] as f32, 0.160];

        self.stove_knob_rad = sim.get_joint_qpos("stove_knob_joint").unwrap_or(0.0) as f32;
        self.stove_knob2_rad = sim.get_joint_qpos("stove_knob2_joint").unwrap_or(0.0) as f32;
        self.burner_power = ((self.stove_knob_rad - 0.25) / 1.35).clamp(0.0, 1.0);
        self.burner2_power = ((self.stove_knob2_rad - 0.25) / 1.35).clamp(0.0, 1.0);

        let faucet_q = sim.get_joint_qpos("faucet_valve_joint").unwrap_or(0.0) as f32;
        self.faucet_flow = ((faucet_q - 0.20) / 1.10).clamp(0.0, 1.0);

        self.drawer_open_m = sim.get_joint_qpos("drawer_slide").unwrap_or(0.0) as f32;
        self.cabinet_open_rad = sim.get_joint_qpos("cabinet_hinge").unwrap_or(0.0) as f32;
        self.fridge_open_rad = sim.get_joint_qpos("fridge_door_joint").unwrap_or(0.0) as f32;
        self.microwave_open_rad = sim.get_joint_qpos("microwave_door_joint").unwrap_or(0.0) as f32;
        self.microwave_glow = if self.microwave_open_rad > 0.18 { 0.85 } else { 0.15 };

        if let Some((kp, _)) = sim.get_body_pose("kettle") {
            self.kettle_pos = [kp.x as f32, kp.y as f32, kp.z as f32];
            let d1 = ((kp.x - cfg.burner1_xy[0]).powi(2) + (kp.y - cfg.burner1_xy[1]).powi(2)).sqrt();
            let d2 = ((kp.x - cfg.burner2_xy[0]).powi(2) + (kp.y - cfg.burner2_xy[1]).powi(2)).sqrt();
            let active_p = if d1 < 0.085 && kp.z < 0.055 {
                self.burner_power
            } else if d2 < 0.080 && kp.z < 0.055 {
                self.burner2_power
            } else {
                0.0
            };
            self.kettle_on_burner = active_p > 0.15;
            if self.kettle_on_burner {
                self.water_temp_c = (self.water_temp_c + 26.0 * active_p * dt_s).min(100.0);
            } else {
                self.water_temp_c = (self.water_temp_c - 1.4 * dt_s).max(22.0);
            }
        }
        self.steam_intensity = ((self.water_temp_c - 72.0) / 28.0).clamp(0.0, 1.0);

        // Count ingredients physically inside the ceramic tea mug cavity
        let prev_w = self.water_in_cup;
        let prev_m = self.milk_in_cup;
        if let Some((cp, _)) = sim.get_body_pose("tea_cup") {
            self.cup_pos = [cp.x as f32, cp.y as f32, cp.z as f32];
            let in_cup = |p: nalgebra::Vector3<f64>| -> bool {
                let r = ((p.x - cp.x).powi(2) + (p.y - cp.y).powi(2)).sqrt();
                let dz = p.z - cp.z;
                r < 0.042 && dz > -0.005 && dz < 0.082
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

            // Coupled thermal energy mixing in the tea cup!
            let total_liq = (w_cnt + m_cnt) as f32;
            if w_cnt > prev_w && total_liq > 0.0 {
                let added = (w_cnt - prev_w) as f32;
                let prev_tot = (prev_w + prev_m) as f32;
                let numer = prev_tot * self.cup_temp_c + added * self.water_temp_c;
                self.cup_temp_c = (numer / (prev_tot + added)).clamp(22.0, 100.0);
            }
            if m_cnt > prev_m && total_liq > 0.0 {
                // Chilled milk (~10 C) cools hot tea smoothly like real chai!
                let added = (m_cnt - prev_m) as f32;
                let prev_tot = (prev_w + prev_m) as f32;
                let numer = prev_tot * self.cup_temp_c + added * 10.0;
                self.cup_temp_c = (numer / (prev_tot + added)).clamp(10.0, 100.0);
            }
            if total_liq > 0.0 {
                // Gentle mug heat loss to ambient 22 C
                self.cup_temp_c += (22.0 - self.cup_temp_c) * 0.015 * dt_s;
            } else {
                self.cup_temp_c = 22.0;
            }
            self.cup_steam_intensity = if total_liq > 0.0 {
                ((self.cup_temp_c - 64.0) / 30.0).clamp(0.0, 0.85)
            } else {
                0.0
            };

            // Temperature-driven tea steeping & sugar dissolving
            if w_cnt >= 1 && self.tea_bag_in_cup {
                let temp_factor = ((self.cup_temp_c - 35.0) / 60.0).clamp(0.20, 1.0);
                self.brew_progress = (self.brew_progress + 0.40 * temp_factor * dt_s).min(1.0);
            }
            if w_cnt >= 1 && self.sugar_in_cup {
                let temp_factor = ((self.cup_temp_c - 25.0) / 70.0).clamp(0.20, 1.0);
                self.sugar_dissolved = (self.sugar_dissolved + 0.50 * temp_factor * dt_s).min(1.0);
            }

            self.cup_liquid_level = (total_liq / 12.0).clamp(0.0, 1.0);
            if w_cnt + m_cnt == 0 {
                self.cup_liquid_rgba = [0.0, 0.0, 0.0, 0.0];
            } else {
                let water_col = [0.30f32, 0.68, 0.90];
                let amber_col = [0.56f32, 0.22, 0.05];
                let milk_col = [0.96f32, 0.93, 0.85];
                let milk_frac = (m_cnt as f32 / total_liq).clamp(0.0, 0.72);
                let mut base = [0.0f32; 3];
                for i in 0..3 {
                    let tea_c = water_col[i] * (1.0 - self.brew_progress) + amber_col[i] * self.brew_progress;
                    base[i] = tea_c * (1.0 - milk_frac) + milk_col[i] * milk_frac;
                }
                self.cup_liquid_rgba = [base[0], base[1], base[2], 0.96];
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
            "Stove: {stove_str} | Kettle: {:.0}C{} | Cup: {:.0}C water={} milk={} teabag={} sugar={} brew={:.0}% | Tap:{:.0}% | Drawer:{:.1}cm",
            self.water_temp_c,
            if self.steam_intensity > 0.35 { " [BOIL]" } else { "" },
            self.cup_temp_c,
            self.water_in_cup,
            self.milk_in_cup,
            if self.tea_bag_in_cup { "YES" } else { "no" },
            if self.sugar_in_cup { "YES" } else { "no" },
            self.brew_progress * 100.0,
            self.faucet_flow * 100.0,
            self.drawer_open_m * 100.0,
        )
    }
}
