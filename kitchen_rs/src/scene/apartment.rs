//! Full Modern Studio Apartment Architecture (Bedroom, Bed, Nightstand, Living Lounge & Walls).
//!
//! Expands the 1.48 m sculpted kitchen into an open 4.4 m x 4.2 m sunlit residential studio
//! apartment (floor at `z = -0.82 m`, kitchen counter at `z = 0.00 m`, bed mattress at `z = -0.26 m`,
//! nightstand top at `z = -0.22 m`, coffee table at `z = -0.34 m`) with wide unobstructed
//! navigation corridors for the mobile bimanual Valet robot.

pub const FLOOR_Z: f64 = -0.82;
pub const BED_TOP_Z: f64 = -0.26;
pub const NIGHTSTAND_TOP_Z: f64 = -0.22;
#[allow(dead_code)]
pub const COFFEE_TABLE_TOP_Z: f64 = -0.34;

/// Exact ergonomic dock poses `(x, y, yaw_rad, lift_m)` for Valet across the apartment.
pub const VALET_HOME_POSE: [f64; 4] = [-0.95, -0.18, 0.0, 0.08];
pub const VALET_BED_FOLD_POSE: [f64; 4] = [-1.88, 0.16, std::f64::consts::FRAC_PI_2, 0.0];
/// Offset +0.24 m in Y so Valet's `mob_right` arm (local y = -0.26) aligns DEAD CENTER (y = -0.02)
/// down the 68 cm corridor between Chef's Left (+0.34) and Right (-0.34) pedestals!
pub const VALET_KITCHEN_DOCK_POSE: [f64; 4] = [-0.50, 0.26, 0.0, 0.26];
pub const VALET_NIGHTSTAND_POSE: [f64; 4] = [-1.06, 1.12, std::f64::consts::FRAC_PI_2, 0.04];
pub const VALET_COFFEE_TABLE_POSE: [f64; 4] = [-1.14, -0.92, std::f64::consts::PI, 0.0];

/// Reference countertop handoff coaster & bedside nightstand coaster coordinates (used in unit tests).
#[allow(dead_code)]
pub const KITCHEN_SERVE_XY: [f64; 2] = [0.14, 0.015];
#[allow(dead_code)]
pub const NIGHTSTAND_COASTER_XYZ: [f64; 3] = [-1.06, 1.70, NIGHTSTAND_TOP_Z];

pub fn studio_apartment_xml() -> &'static str {
    r#"    <!-- =================== FULL STUDIO APARTMENT CAMERAS =================== -->
    <camera name="room_cam" pos="-3.45 -1.85 1.85" mode="fixed" fovy="46" xyaxes="0.58 -0.81 0.0 0.42 0.30 0.86"/>
    <camera name="bedroom_cam" pos="-1.88 -0.55 0.95" mode="fixed" fovy="48" xyaxes="-1 0 0 0 0.62 0.78"/>
    <!-- Calibrated straight top-down Bedroom + Bed + Nightstand RGB-D Camera (+X right, +Y up) -->
    <camera name="bedroom_overhead_cam" pos="-1.82 1.28 1.56" mode="fixed" fovy="54" xyaxes="1 0 0 0 1 0"/>
    <!-- Dual Opposing Low-Angle Floor-Level RGB-D Cameras scanning entire studio floor & corridors -->
    <camera name="floor_cam_corridor" pos="-2.95 -1.30 -0.26" mode="fixed" fovy="56" xyaxes="0.6422 -0.7665 0.0 0.1495 0.1253 0.9808"/>
    <camera name="floor_cam_kitchen" pos="-0.28 1.88 -0.26" mode="fixed" fovy="56" xyaxes="-0.8589 0.5121 0.0 -0.0973 -0.1632 0.9818"/>

    <!-- =================== STUDIO APARTMENT FLOOR, RUGS & WALLS =================== -->
    <!-- Infinite studio floor contact plane at z = -0.82 m -->
    <geom name="apartment_floor_col" type="plane" pos="-1.0 0.0 -0.82" size="6.0 6.0 0.05"
          rgba="0.58 0.46 0.34 1" friction="0.65 0.03 0.01" condim="4" contype="1" conaffinity="1" group="3"/>
    <!-- Warm Oak Hardwood Parquet Flooring across Living & Bedroom zones (x in [-3.35, -0.10]) -->
    <geom name="apartment_wood_floor" type="box" pos="-1.72 0.10 -0.835" size="1.64 2.15 0.015"
          rgba="0.64 0.50 0.36 1" contype="0" conaffinity="0" group="2"/>
    <!-- Ceramic Tile Kitchen Floor Strip (x in [-0.10, 1.05]) -->
    <geom name="kitchen_floor" type="box" pos="0.46 0.10 -0.834" size="0.58 2.15 0.015"
          rgba="0.44 0.44 0.43 1" contype="0" conaffinity="0" group="2"/>

    <!-- Full-Width North Wall behind Kitchen & Studio (x = 0.98) -->
    <geom name="apt_wall_north_l" type="box" pos="0.98 1.48 0.34" size="0.03 0.72 1.18"
          rgba="0.91 0.90 0.87 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_wall_north_r" type="box" pos="0.98 -1.36 0.34" size="0.03 0.62 1.18"
          rgba="0.91 0.90 0.87 1" contype="0" conaffinity="0" group="2"/>
    <!-- East Bedroom Wall (y = +2.18) with Recessed Sunlit Apartment Window -->
    <geom name="apt_wall_east_low" type="box" pos="-1.16 2.18 -0.34" size="2.18 0.03 0.48"
          rgba="0.90 0.89 0.85 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_wall_east_top" type="box" pos="-1.16 2.18 1.24" size="2.18 0.03 0.28"
          rgba="0.90 0.89 0.85 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_wall_east_a" type="box" pos="0.44 2.18 0.55" size="0.56 0.03 0.42"
          rgba="0.90 0.89 0.85 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_wall_east_b" type="box" pos="-2.70 2.18 0.55" size="0.64 0.03 0.42"
          rgba="0.90 0.89 0.85 1" contype="0" conaffinity="0" group="2"/>
    <!-- Sunlit Window Frame + Mullions + Glowing Daylight Glass Pane -->
    <geom name="apt_window_sky" type="box" pos="-1.09 2.20 0.55" size="0.97 0.008 0.40"
          rgba="0.88 0.94 1.00 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_window_mullion_v" type="box" pos="-1.09 2.17 0.55" size="0.018 0.018 0.41"
          rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_window_mullion_h" type="box" pos="-1.09 2.17 0.55" size="0.98 0.018 0.016"
          rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_window_sill" type="box" pos="-1.09 2.13 0.14" size="1.00 0.055 0.016"
          rgba="0.60 0.44 0.28 1" contype="0" conaffinity="0" group="2"/>
    <!-- West Living-Room Wall (y = -1.96) + Modern Framed Wall Art -->
    <geom name="apt_wall_west" type="box" pos="-1.16 -1.96 0.34" size="2.18 0.03 1.18"
          rgba="0.89 0.88 0.84 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_art_frame_1" type="box" pos="-1.85 -1.92 0.46" size="0.34 0.012 0.24"
          rgba="0.24 0.20 0.16 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_art_canvas_1" type="box" pos="-1.85 -1.906 0.46" size="0.30 0.006 0.20"
          rgba="0.84 0.52 0.34 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_art_frame_2" type="box" pos="-1.02 -1.92 0.46" size="0.24 0.012 0.24"
          rgba="0.24 0.20 0.16 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_art_canvas_2" type="box" pos="-1.02 -1.906 0.46" size="0.20 0.006 0.20"
          rgba="0.32 0.52 0.48 1" contype="0" conaffinity="0" group="2"/>
    <!-- Baseboard trim strips -->
    <geom name="apt_baseboard_e" type="box" pos="-1.16 2.14 -0.77" size="2.15 0.012 0.05"
          rgba="0.95 0.94 0.91 1" contype="0" conaffinity="0" group="2"/>
    <geom name="apt_baseboard_w" type="box" pos="-1.16 -1.92 -0.77" size="2.15 0.012 0.05"
          rgba="0.95 0.94 0.91 1" contype="0" conaffinity="0" group="2"/>

    <!-- =================== ZONE B: BEDROOM & LAUNDRY FOLDING STATION =================== -->
    <!-- Woven Sage-Terracotta Bedroom Area Rug -->
    <geom name="bedroom_rug" type="box" pos="-1.94 1.18 -0.814" size="0.96 0.92 0.006"
          rgba="0.72 0.68 0.60 1" contype="0" conaffinity="0" group="2"/>

    <!-- Modern Oak Platform Bed (x in [-2.58, -1.42], y in [0.52, 2.08], Mattress top z = -0.26 m!) -->
    <geom name="bed_frame_oak" type="box" pos="-2.00 1.30 -0.58" size="0.60 0.80 0.09"
          rgba="0.58 0.40 0.24 1" contype="1" conaffinity="1" group="1"/>
    <geom name="bed_leg_1" type="cylinder" pos="-2.52 0.58 -0.74" size="0.028 0.08"
          rgba="0.46 0.30 0.17 1" contype="0" conaffinity="0" group="2"/>
    <geom name="bed_leg_2" type="cylinder" pos="-1.48 0.58 -0.74" size="0.028 0.08"
          rgba="0.46 0.30 0.17 1" contype="0" conaffinity="0" group="2"/>
    <geom name="bed_leg_3" type="cylinder" pos="-2.52 2.02 -0.74" size="0.028 0.08"
          rgba="0.46 0.30 0.17 1" contype="0" conaffinity="0" group="2"/>
    <geom name="bed_leg_4" type="cylinder" pos="-1.48 2.02 -0.74" size="0.028 0.08"
          rgba="0.46 0.30 0.17 1" contype="0" conaffinity="0" group="2"/>
    <!-- Quilted Cream Mattress (exact top at z = -0.26 m for NeDO cloth folding!) -->
    <geom name="bed_mattress" type="box" pos="-2.00 1.29 -0.375" size="0.58 0.77 0.115"
          rgba="0.94 0.93 0.90 1" friction="0.80 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    <!-- Upholstered Slate-Linen Headboard against East Wall -->
    <geom name="bed_headboard" type="box" pos="-2.00 2.07 -0.04" size="0.62 0.05 0.46"
          rgba="0.34 0.38 0.42 1" contype="1" conaffinity="1" group="1"/>
    <!-- Plush Pillows -->
    <geom name="bed_pillow_1" type="box" pos="-2.28 1.84 -0.195" size="0.22 0.14 0.065"
          rgba="0.97 0.96 0.94 1" contype="0" conaffinity="0" group="2"/>
    <geom name="bed_pillow_2" type="box" pos="-1.72 1.84 -0.195" size="0.22 0.14 0.065"
          rgba="0.95 0.94 0.91 1" contype="0" conaffinity="0" group="2"/>

    <!-- Oak Bedside Nightstand (center [-1.06, 1.82], top at z = -0.22 m!) -->
    <geom name="nightstand_body" type="box" pos="-1.06 1.82 -0.52" size="0.25 0.25 0.30"
          rgba="0.54 0.37 0.22 1" friction="0.72 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    <geom name="nightstand_drawer_face" type="box" pos="-1.06 1.565 -0.38" size="0.21 0.012 0.10"
          rgba="0.48 0.32 0.18 1" contype="0" conaffinity="0" group="2"/>
    <geom name="nightstand_knob" type="sphere" pos="-1.06 1.545 -0.38" size="0.014"
          rgba="0.86 0.68 0.26 1" contype="0" conaffinity="0" group="2"/>
    <!-- Ceramic Tea Coaster on Nightstand front-center [-1.06, 1.70, -0.22] -->
    <geom name="nightstand_coaster" type="cylinder" pos="-1.06 1.70 -0.217" size="0.052 0.003"
          rgba="0.24 0.42 0.40 1" contype="0" conaffinity="0" group="2"/>
    <!-- Warm Glowing Bedside Table Lamp (tucked at back-right [-0.90, 1.94]) -->
    <geom name="nightstand_lamp_base" type="cylinder" pos="-0.90 1.94 -0.16" size="0.048 0.06"
          rgba="0.24 0.26 0.30 1" contype="0" conaffinity="0" group="2"/>
    <geom name="nightstand_lamp_stem" type="cylinder" pos="-0.90 1.94 -0.05" size="0.012 0.06"
          rgba="0.84 0.68 0.28 1" contype="0" conaffinity="0" group="2"/>
    <geom name="nightstand_lamp_shade" type="cylinder" pos="-0.90 1.94 0.08" size="0.085 0.09"
          rgba="1.00 0.92 0.76 1" contype="0" conaffinity="0" group="2"/>

    <!-- Woven Oak Laundry Hamper beside Foot of Bed -->
    <geom name="laundry_hamper" type="cylinder" pos="-2.82 0.86 -0.58" size="0.16 0.24"
          rgba="0.68 0.56 0.42 1" contype="1" conaffinity="1" group="1"/>
    <geom name="laundry_hamper_rim" type="cylinder" pos="-2.82 0.86 -0.335" size="0.168 0.014"
          rgba="0.52 0.36 0.22 1" contype="0" conaffinity="0" group="2"/>

    <!-- =================== ZONE C: LIVING LOUNGE & COFFEE TABLE =================== -->
    <!-- Modern Scandinavian Lounge Sofa against West Wall (y = -1.62) -->
    <geom name="sofa_base" type="box" pos="-1.88 -1.58 -0.60" size="0.68 0.32 0.14"
          rgba="0.34 0.42 0.46 1" contype="1" conaffinity="1" group="1"/>
    <geom name="sofa_back" type="box" pos="-1.88 -1.82 -0.32" size="0.68 0.10 0.26"
          rgba="0.32 0.40 0.44 1" contype="1" conaffinity="1" group="1"/>
    <geom name="sofa_arm_l" type="box" pos="-1.24 -1.58 -0.44" size="0.08 0.32 0.18"
          rgba="0.32 0.40 0.44 1" contype="0" conaffinity="0" group="2"/>
    <geom name="sofa_arm_r" type="box" pos="-2.52 -1.58 -0.44" size="0.08 0.32 0.18"
          rgba="0.32 0.40 0.44 1" contype="0" conaffinity="0" group="2"/>
    <geom name="sofa_cushion_throw" type="box" pos="-1.42 -1.64 -0.38" size="0.12 0.06 0.12"
          rgba="0.86 0.50 0.30 1" contype="0" conaffinity="0" group="2"/>
    <!-- Lounge Area Rug -->
    <geom name="lounge_rug" type="box" pos="-1.82 -1.04 -0.814" size="0.86 0.68 0.006"
          rgba="0.78 0.75 0.70 1" contype="0" conaffinity="0" group="2"/>
    <!-- Round Oak Coffee Table (center [-1.82, -0.92], top at z = -0.34 m!) -->
    <geom name="coffee_table_top" type="cylinder" pos="-1.82 -0.92 -0.355" size="0.34 0.015"
          rgba="0.62 0.45 0.28 1" friction="0.70 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    <geom name="coffee_table_pedestal" type="cylinder" pos="-1.82 -0.92 -0.59" size="0.06 0.22"
          rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0" group="2"/>
    <geom name="coffee_table_foot" type="cylinder" pos="-1.82 -0.92 -0.805" size="0.20 0.015"
          rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0" group="2"/>
    <geom name="coffee_table_book" type="box" pos="-1.94 -0.96 -0.328" size="0.08 0.06 0.012"
          rgba="0.20 0.36 0.46 1" contype="0" conaffinity="0" group="2"/>

    <!-- Kitchen Front Delivery Coaster [0.14, 0.015, 0.00] (Dead-Center Handoff Zone between Chef & Valet!) -->
    <geom name="kitchen_serve_coaster" type="cylinder" pos="0.14 0.015 0.002" size="0.042 0.002"
          rgba="0.24 0.44 0.42 1" contype="0" conaffinity="0" group="2"/>

    <!-- =================== FLOOR-LEVEL PHYSICAL OBJECTS (Detected Live via Floor RGB-D!) =================== -->
    <!-- Movable Coral Storage Basket on bedroom-lounge floor (clear of navigation lanes, detected dynamically!) -->
    <body name="floor_storage_bin" pos="-2.38 -0.18 -0.73">
      <freejoint name="floor_storage_bin_free"/>
      <geom name="floor_storage_bin_geom" type="box" size="0.095 0.095 0.090" mass="0.65"
            rgba="0.86 0.42 0.28 1" friction="0.80 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    </body>
    <!-- Movable Mint-Teal Floor Yoga Block / Parcel on south living-room hardwood floor -->
    <body name="floor_yoga_block" pos="-0.72 -1.28 -0.765">
      <freejoint name="floor_yoga_block_free"/>
      <geom name="floor_yoga_block_geom" type="box" size="0.090 0.065 0.055" mass="0.40"
            rgba="0.18 0.66 0.58 1" friction="0.80 0.04 0.01" condim="4" contype="1" conaffinity="1" group="1"/>
    </body>"#
}
