//! Structured Configuration & Workspace Layout for the Dual-Arm Full Kitchen.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Reachable countertop bounds [m] for the 1.48 m dual-arm kitchen workspace.
pub const COUNTER_X_MIN: f64 = 0.16;
pub const COUNTER_X_MAX: f64 = 0.84;
pub const COUNTER_Y_MIN: f64 = -0.68;
pub const COUNTER_Y_MAX: f64 = 0.68;

/// Dual 7-DoF Franka Panda shoulder-spaced mounting pedestals along front edge `x = 0`.
pub const LEFT_ARM_BASE: [f64; 3] = [0.0, 0.34, 0.0];
pub const RIGHT_ARM_BASE: [f64; 3] = [0.0, -0.34, 0.0];

#[derive(Clone, Debug)]
pub struct KitchenConfig {
    // Cooking zone (Right Arm primary, y < 0)
    pub stove_xy: [f64; 2],
    pub burner1_xy: [f64; 2],
    pub burner2_xy: [f64; 2],
    pub knob1_xy: [f64; 2],
    pub knob2_xy: [f64; 2],
    pub kettle_xy: [f64; 2],
    pub skillet_xy: [f64; 2],
    pub milk_xy: [f64; 2],
    pub canister_xy: [f64; 2],
    pub knife_block_xy: [f64; 2],
    pub microwave_xy: [f64; 2],

    // Shared central brewing & prep zone (reachable by BOTH Left & Right arms!)
    pub cup_xy: [f64; 2],
    pub tea_bag_xy: [f64; 2],
    pub sugar_xy: [f64; 2],
    pub bowl_xy: [f64; 2],
    pub cutting_board_xy: [f64; 2],
    pub apple_xy: [f64; 2],
    pub butter_xy: [f64; 2],

    // Left storage, cold & wet zone (Left Arm primary, y > 0)
    pub drawer_xy: [f64; 2],
    pub drawer_yaw_deg: f64,
    pub cabinet_xy: [f64; 2],
    pub fridge_xy: [f64; 2],
    pub sink_xy: [f64; 2],

    // Physics fidelity
    pub n_water_beads: usize,
    pub n_milk_beads: usize,
    pub timestep: f64,
}

impl Default for KitchenConfig {
    fn default() -> Self {
        Self {
            // Right Cooking Zone
            stove_xy: [0.48, -0.38],
            burner1_xy: [0.43, -0.31],
            burner2_xy: [0.54, -0.46],
            knob1_xy: [0.30, -0.34],
            knob2_xy: [0.30, -0.44],
            kettle_xy: [0.43, -0.31],
            skillet_xy: [0.54, -0.46],
            milk_xy: [0.46, -0.17],
            canister_xy: [0.58, -0.14],
            knife_block_xy: [0.77, -0.16],
            microwave_xy: [0.73, -0.58],

            // Central Shared Bimanual Zone (both arms reach cleanly!)
            cup_xy: [0.48, 0.02],
            tea_bag_xy: [0.38, 0.16],
            sugar_xy: [0.45, 0.25],
            bowl_xy: [0.55, 0.27],
            cutting_board_xy: [0.36, -0.05],
            apple_xy: [0.34, -0.08],
            butter_xy: [0.40, -0.02],

            // Left Prep, Storage, Cold & Wet Zone
            drawer_xy: [0.38, 0.44],
            drawer_yaw_deg: 0.0,
            cabinet_xy: [0.60, 0.44],
            fridge_xy: [0.70, 0.62],
            sink_xy: [0.74, 0.18],

            n_water_beads: 10,
            n_milk_beads: 8,
            timestep: 0.002,
        }
    }
}

impl KitchenConfig {
    /// Randomizes manipulable object poses safely within their workspace zones.
    pub fn randomized(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut cfg = Self::default();
        cfg.cup_xy = [
            0.48 + rng.random_range(-0.030..0.030),
            0.02 + rng.random_range(-0.030..0.030),
        ];
        cfg.tea_bag_xy = [
            0.38 + rng.random_range(-0.025..0.025),
            0.16 + rng.random_range(-0.025..0.025),
        ];
        cfg.sugar_xy = [
            0.45 + rng.random_range(-0.025..0.025),
            0.25 + rng.random_range(-0.025..0.025),
        ];
        cfg.milk_xy = [
            0.46 + rng.random_range(-0.020..0.020),
            -0.17 + rng.random_range(-0.020..0.020),
        ];
        cfg.apple_xy = [
            0.34 + rng.random_range(-0.018..0.018),
            -0.08 + rng.random_range(-0.018..0.018),
        ];
        cfg.drawer_yaw_deg = rng.random_range(-8.0..8.0);
        cfg
    }
}
