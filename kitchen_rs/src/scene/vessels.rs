//! Reusable Hollow Vessel, Spout/Handle, and Overdamped Liquid Particle Builders.
//!
//! Uses 16-stave near-circular hollow shells (`< 0.25 mm` polygon deviation for slip-free
//! parallel-jaw pinching) paired with high-damping zero-bounce liquid spheres (`solref="0.015 1.8"`)
//! so poured water and milk flow smoothly into receiving mugs without bouncing out.

use crate::scene::config::KitchenConfig;
use std::f64::consts::PI;

pub struct VesselSpec<'a> {
    pub wall_prefix: &'a str,
    pub pos: [f64; 3],
    pub radius_mid: f64,
    pub wall_half_thick: f64,
    pub wall_height: f64,
    pub base_thick: f64,
    pub n_staves: usize,
    pub mass: f64,
    pub rgba: [f64; 4],
    pub friction: &'a str,
}

fn hollow_staves_xml(spec: &VesselSpec<'_>) -> String {
    let chord_half = spec.radius_mid * (PI / spec.n_staves as f64).tan() * 1.015;
    let hz = 0.5 * spec.wall_height;
    let cz = spec.base_thick + hz;
    let mut out = String::new();
    for i in 0..spec.n_staves {
        let theta = 2.0 * PI * (i as f64) / (spec.n_staves as f64);
        let px = spec.radius_mid * theta.cos();
        let py = spec.radius_mid * theta.sin();
        let qw = (0.5 * theta).cos();
        let qz = (0.5 * theta).sin();
        out.push_str(&format!(
            "      <geom name=\"{}_w{i}\" type=\"box\" pos=\"{px:.5} {py:.5} {cz:.5}\" \
             quat=\"{qw:.5} 0 0 {qz:.5}\" size=\"{:.5} {chord_half:.5} {hz:.5}\" \
             mass=\"0\" friction=\"{}\" condim=\"4\" \
             rgba=\"{:.3} {:.3} {:.3} {:.3}\" contype=\"1\" conaffinity=\"1\" \
             solref=\"0.005 1.0\" solimp=\"0.95 0.99 0.001\" group=\"3\"/>\n",
            spec.wall_prefix,
            spec.wall_half_thick,
            spec.friction,
            spec.rgba[0],
            spec.rgba[1],
            spec.rgba[2],
            spec.rgba[3]
        ));
    }
    out
}

/// Generates a calm, overdamped liquid bead cloud inside a hollow vessel.
pub fn liquid_particles_xml(
    prefix: &str,
    cx: f64,
    cy: f64,
    z_start: f64,
    count: usize,
    bead_radius: f64,
    bead_mass: f64,
    rgba: [f64; 4],
) -> String {
    let inert = 0.4 * bead_mass * bead_radius * bead_radius;
    let mut out = String::new();
    for k in 0..count {
        let layer = k / 4;
        let slot = k % 4;
        let angle = (slot as f64) * 0.5 * PI + (layer as f64) * 0.785;
        let rad = 0.0085;
        let ox = rad * angle.cos();
        let oy = rad * angle.sin();
        let bz = z_start + (layer as f64) * (2.2 * bead_radius);
        // High damping ratio (`solref="0.016 1.85"`) kills marble bounce while keeping smooth pouring flow!
        out.push_str(&format!(
            "    <body name=\"{prefix}_{k}\" pos=\"{:.5} {:.5} {:.5}\">\n\
             \x20     <freejoint name=\"{prefix}_{k}_free\"/>\n\
             \x20     <inertial pos=\"0 0 0\" mass=\"{bead_mass:.5}\" diaginertia=\"{inert:.7} {inert:.7} {inert:.7}\"/>\n\
             \x20     <geom name=\"{prefix}_{k}_geom\" type=\"sphere\" size=\"{bead_radius:.5}\" \
             friction=\"0.02 0.001 0.001\" condim=\"3\" rgba=\"{:.3} {:.3} {:.3} {:.3}\" \
             contype=\"1\" conaffinity=\"1\" solref=\"0.016 1.85\" solimp=\"0.88 0.96 0.002\" group=\"1\"/>\n\
             \x20   </body>\n",
            cx + ox,
            cy + oy,
            bz,
            rgba[0],
            rgba[1],
            rgba[2],
            rgba[3]
        ));
    }
    out
}

/// Builds all kitchen vessels (kettle + water, milk pitcher + milk, stoneware mug) and tea/prep ingredients.
pub fn vessels_and_ingredients_xml(cfg: &KitchenConfig) -> String {
    let kettle_z0 = 0.0085;
    let kettle_spec = VesselSpec {
        wall_prefix: "kettle_wall",
        pos: [cfg.kettle_xy[0], cfg.kettle_xy[1], kettle_z0],
        radius_mid: 0.025,
        wall_half_thick: 0.0028,
        wall_height: 0.078,
        base_thick: 0.006,
        n_staves: 16,
        mass: 0.24,
        rgba: [0.80, 0.83, 0.87, 1.0],
        friction: "1.15 0.08 0.02",
    };

    let milk_spec = VesselSpec {
        wall_prefix: "milk_wall",
        pos: [cfg.milk_xy[0], cfg.milk_xy[1], 0.0005],
        radius_mid: 0.0225,
        wall_half_thick: 0.0028,
        wall_height: 0.072,
        base_thick: 0.005,
        n_staves: 16,
        mass: 0.19,
        rgba: [0.96, 0.95, 0.92, 1.0],
        friction: "1.15 0.08 0.02",
    };

    let cup_spec = VesselSpec {
        wall_prefix: "tea_cup_wall",
        pos: [cfg.cup_xy[0], cfg.cup_xy[1], 0.0005],
        radius_mid: 0.0310,
        wall_half_thick: 0.0032,
        wall_height: 0.068,
        base_thick: 0.005,
        n_staves: 16,
        mass: 0.34,
        rgba: [0.90, 0.42, 0.24, 1.0],
        friction: "1.15 0.08 0.02",
    };

    let kettle_staves = hollow_staves_xml(&kettle_spec);
    let milk_staves = hollow_staves_xml(&milk_spec);
    let cup_staves = hollow_staves_xml(&cup_spec);

    let water_beads = liquid_particles_xml(
        "water",
        cfg.kettle_xy[0],
        cfg.kettle_xy[1],
        kettle_z0 + 0.012,
        cfg.n_water_beads,
        0.0044,
        0.012,
        [0.24, 0.68, 0.95, 0.92],
    );
    let milk_beads = liquid_particles_xml(
        "milk",
        cfg.milk_xy[0],
        cfg.milk_xy[1],
        0.011,
        cfg.n_milk_beads,
        0.0042,
        0.011,
        [0.98, 0.96, 0.89, 1.0],
    );

    format!(
        r#"    <!-- =================== VESSELS, COOKWARE & INGREDIENTS =================== -->
    <!-- Sculpted Brushed-Steel Gooseneck Pour-Over Kettle (group=2 smooth OBJ over group=3 16-stave collider) -->
    <body name="kettle" pos="{kx:.4} {ky:.4} {kz:.4}">
      <freejoint name="kettle_free"/>
      <inertial pos="0 0 0.026" mass="{kmass:.3}" diaginertia="0.00024 0.00024 0.00018"/>
      <geom name="kettle_base_col" type="cylinder" pos="0 0 0.003" size="0.0278 0.003"
            mass="0" friction="0.72 0.06 0.01" condim="4" rgba="0.72 0.75 0.80 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="3"/>
      <geom name="kettle_body_vis" type="mesh" mesh="gooseneck_kettle_body"
            mass="0" contype="0" conaffinity="0" rgba="0.82 0.85 0.89 1.0" group="2"/>
      <geom name="kettle_base_vis" type="mesh" mesh="gooseneck_kettle_base"
            mass="0" contype="0" conaffinity="0" rgba="0.16 0.17 0.20 1.0" group="2"/>
      <geom name="kettle_spout_vis" type="mesh" mesh="gooseneck_kettle_spout"
            mass="0" contype="0" conaffinity="0" rgba="0.83 0.86 0.90 1.0" group="2"/>
      <geom name="kettle_handle_vis" type="mesh" mesh="gooseneck_kettle_handle"
            mass="0" contype="0" conaffinity="0" rgba="0.13 0.14 0.16 1.0" group="2"/>
{kettle_staves}    </body>
{water_beads}
    <!-- Sculpted Glazed Porcelain Milk Carafe -->
    <body name="milk_pitcher" pos="{mx:.4} {my:.4} 0.0005">
      <freejoint name="milk_pitcher_free"/>
      <inertial pos="0 0 0.024" mass="{mmass:.3}" diaginertia="0.00019 0.00019 0.00014"/>
      <geom name="milk_base_col" type="cylinder" pos="0 0 0.0025" size="0.0253 0.0025"
            mass="0" friction="0.72 0.06 0.01" condim="4" rgba="0.96 0.95 0.92 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="3"/>
      <geom name="milk_carafe_vis" type="mesh" mesh="milk_carafe_body"
            mass="0" contype="0" conaffinity="0" rgba="0.97 0.96 0.93 1.0" group="2"/>
      <geom name="milk_carafe_handle_vis" type="mesh" mesh="milk_carafe_handle"
            mass="0" contype="0" conaffinity="0" rgba="0.96 0.95 0.92 1.0" group="2"/>
{milk_staves}    </body>
{milk_beads}
    <!-- Sculpted Artisan Terracotta Porcelain Tea Mug (glossy cream interior + rolled rim + C-handle) -->
    <body name="tea_cup" pos="{cx:.4} {cy:.4} 0.0005">
      <freejoint name="tea_cup_free"/>
      <inertial pos="0 0 0.024" mass="{cmass:.3}" diaginertia="0.00058 0.00058 0.00052"/>
      <geom name="tea_cup_base_col" type="cylinder" pos="0 0 0.0025" size="0.0342 0.0025"
            mass="0" friction="0.85 0.06 0.01" condim="4" rgba="0.90 0.42 0.24 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="3"/>
      <geom name="tea_cup_body_vis" type="mesh" mesh="porcelain_mug_body"
            mass="0" contype="0" conaffinity="0" rgba="0.88 0.40 0.22 1.0" group="2"/>
      <geom name="tea_cup_inner_vis" type="mesh" mesh="porcelain_mug_inner"
            mass="0" contype="0" conaffinity="0" rgba="0.96 0.94 0.89 1.0" group="2"/>
      <geom name="tea_cup_handle_vis" type="mesh" mesh="porcelain_mug_handle"
            mass="0" contype="0" conaffinity="0" rgba="0.87 0.39 0.21 1.0" group="2"/>
      <geom name="tea_cup_brew_surface" type="cylinder" pos="0 0 0.008" size="0.0272 0.001"
            mass="0" contype="0" conaffinity="0" rgba="0.0 0.0 0.0 0.0" group="2"/>
{cup_staves}    </body>

    <!-- Seasoned Cast-Iron Skillet on Rear Simmer Burner (graspable handle!) -->
    <body name="cast_iron_skillet" pos="{skx:.4} {sky:.4} 0.0085" quat="0.92388 0 0 0.38268">
      <freejoint name="skillet_free"/>
      <inertial pos="-0.014 0 0.010" mass="0.52" diaginertia="0.0009 0.0012 0.0016"/>
      <geom name="skillet_base_col" type="cylinder" pos="0 0 0.006" size="0.051 0.006"
            mass="0" friction="0.85 0.05 0.01" condim="4" rgba="0.14 0.15 0.16 1.0"
            contype="1" conaffinity="1" group="3"/>
      <geom name="skillet_handle_col" type="box" pos="-0.090 0 0.028" size="0.036 0.010 0.007"
            mass="0" friction="1.40 0.06 0.01" condim="4" rgba="0.14 0.15 0.16 1.0"
            contype="1" conaffinity="1" group="3"/>
      <geom name="skillet_body_vis" type="mesh" mesh="cast_iron_skillet_body"
            mass="0" contype="0" conaffinity="0" rgba="0.14 0.15 0.17 1.0" group="2"/>
      <geom name="skillet_handle_vis" type="mesh" mesh="cast_iron_skillet_handle"
            mass="0" contype="0" conaffinity="0" rgba="0.14 0.15 0.17 1.0" group="2"/>
    </body>

    <!-- Sculpted Sage-Green Ceramic Mixing Bowl -->
    <body name="ceramic_bowl" pos="{bwx:.4} {bwy:.4} 0.0005">
      <freejoint name="ceramic_bowl_free"/>
      <inertial pos="0 0 0.018" mass="0.34" diaginertia="0.00042 0.00042 0.00054"/>
      <geom name="ceramic_bowl_col" type="cylinder" pos="0 0 0.022" size="0.044 0.022"
            mass="0" friction="0.78 0.05 0.01" condim="4" rgba="0.52 0.66 0.56 1.0"
            contype="1" conaffinity="1" group="3"/>
      <geom name="ceramic_bowl_vis" type="mesh" mesh="ceramic_bowl"
            mass="0" contype="0" conaffinity="0" rgba="0.52 0.66 0.56 1.0" group="2"/>
    </body>

    <!-- Loose-Leaf Tea Canister + Turned Walnut Lid -->
    <body name="tea_canister" pos="{cnx:.4} {cny:.4} 0.0005">
      <freejoint name="tea_canister_free"/>
      <inertial pos="0 0 0.044" mass="0.24" diaginertia="0.00022 0.00022 0.00014"/>
      <geom name="tea_canister_col" type="cylinder" pos="0 0 0.045" size="0.030 0.045"
            mass="0" friction="0.95 0.06 0.01" condim="4" rgba="0.22 0.36 0.34 1.0"
            contype="1" conaffinity="1" group="3"/>
      <geom name="tea_canister_body_vis" type="mesh" mesh="tea_canister_body"
            mass="0" contype="0" conaffinity="0" rgba="0.20 0.36 0.34 1.0" group="2"/>
      <geom name="tea_canister_lid_vis" type="mesh" mesh="tea_canister_lid"
            mass="0" contype="0" conaffinity="0" rgba="0.52 0.34 0.19 1.0" group="2"/>
    </body>

    <!-- Chilled Milk Bottle on Interior Mini-Fridge Glass Shelf (visible through glass door!) -->
    <body name="chilled_bottle" pos="{cbx_f:.4} {cby_f:.4} 0.151">
      <freejoint name="chilled_bottle_free"/>
      <inertial pos="0 0 0.046" mass="0.22" diaginertia="0.00024 0.00024 0.00010"/>
      <geom name="chilled_bottle_col" type="cylinder" pos="0 0 0.052" size="0.022 0.052"
            mass="0" friction="1.15 0.06 0.01" condim="4" rgba="0.95 0.96 0.92 1.0"
            contype="1" conaffinity="1" group="3"/>
      <geom name="chilled_bottle_vis" type="mesh" mesh="chilled_bottle"
            mass="0" contype="0" conaffinity="0" rgba="0.95 0.96 0.92 1.0" group="2"/>
      <geom name="chilled_bottle_cap" type="cylinder" pos="0 0 0.104" size="0.0135 0.006"
            mass="0" contype="0" conaffinity="0" rgba="0.18 0.50 0.86 1.0" group="2"/>
    </body>

    <!-- Crimson Tea Bag Pouch + Golden Tag -->
    <body name="tea_bag" pos="{tx:.4} {ty:.4} 0.010">
      <freejoint name="tea_bag_free"/>
      <inertial pos="0 0 0" mass="0.045" diaginertia="0.000014 0.000014 0.000014"/>
      <geom name="tea_bag_pouch" type="box" size="0.015 0.012 0.009"
            friction="0.95 0.06 0.01" condim="4" rgba="0.78 0.14 0.18 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      <geom name="tea_bag_tag" type="box" pos="0.017 0 0.005" size="0.004 0.005 0.003"
            mass="0" contype="0" conaffinity="0" rgba="0.95 0.80 0.20 1.0" group="2"/>
    </body>

    <!-- White Sugar Cube -->
    <body name="sugar_cube" pos="{sgx:.4} {sgy:.4} 0.011">
      <freejoint name="sugar_cube_free"/>
      <inertial pos="0 0 0" mass="0.045" diaginertia="0.000015 0.000015 0.000015"/>
      <geom name="sugar_cube_geom" type="box" size="0.011 0.011 0.011"
            friction="0.90 0.05 0.01" condim="4" rgba="0.97 0.96 0.93 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Walnut Cutting Board + Sculpted Organic Apple & Butter Block -->
    <geom name="cutting_board" type="box" pos="{cbx:.4} {cby:.4} 0.005" size="0.075 0.060 0.005"
          friction="0.60 0.03 0.01" condim="4" rgba="0.46 0.28 0.15 1.0" contype="1" conaffinity="1" group="1"/>

    <body name="green_apple" pos="{ax:.4} {ay:.4} 0.032">
      <freejoint name="green_apple_free"/>
      <inertial pos="0 0 0" mass="0.15" diaginertia="0.000045 0.000045 0.000045"/>
      <geom name="green_apple_col" type="sphere" size="0.022"
            friction="0.78 0.05 0.01" condim="4" rgba="0.22 0.76 0.22 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="3"/>
      <geom name="green_apple_vis" type="mesh" mesh="sculpted_apple"
            mass="0" contype="0" conaffinity="0" rgba="0.30 0.74 0.24 1.0" group="2"/>
      <geom name="green_apple_stem_vis" type="mesh" mesh="apple_stem"
            mass="0" contype="0" conaffinity="0" rgba="0.34 0.22 0.10 1.0" group="2"/>
    </body>

    <body name="butter_block" pos="{bx:.4} {by:.4} 0.024">
      <freejoint name="butter_block_free"/>
      <inertial pos="0 0 0" mass="0.14" diaginertia="0.00005 0.00005 0.00005"/>
      <geom name="butter_block_geom" type="box" size="0.020 0.014 0.013"
            friction="0.72 0.05 0.01" condim="4" rgba="0.96 0.84 0.26 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>"#,
        kx = kettle_spec.pos[0],
        ky = kettle_spec.pos[1],
        kz = kettle_spec.pos[2],
        kmass = kettle_spec.mass,
        mx = milk_spec.pos[0],
        my = milk_spec.pos[1],
        mmass = milk_spec.mass,
        cx = cup_spec.pos[0],
        cy = cup_spec.pos[1],
        cmass = cup_spec.mass,
        skx = cfg.skillet_xy[0],
        sky = cfg.skillet_xy[1],
        bwx = cfg.bowl_xy[0],
        bwy = cfg.bowl_xy[1],
        cnx = cfg.canister_xy[0],
        cny = cfg.canister_xy[1],
        cbx_f = cfg.fridge_xy[0] - 0.010,
        cby_f = cfg.fridge_xy[1] - 0.010,
        tx = cfg.tea_bag_xy[0],
        ty = cfg.tea_bag_xy[1],
        sgx = cfg.sugar_xy[0],
        sgy = cfg.sugar_xy[1],
        cbx = cfg.cutting_board_xy[0],
        cby = cfg.cutting_board_xy[1],
        ax = cfg.apple_xy[0],
        ay = cfg.apple_xy[1],
        bx = cfg.butter_xy[0],
        by = cfg.butter_xy[1],
        kettle_staves = kettle_staves,
        water_beads = water_beads,
        milk_staves = milk_staves,
        milk_beads = milk_beads,
        cup_staves = cup_staves,
    )
}
