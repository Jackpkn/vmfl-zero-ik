//! Procedural Full-Kitchen MJCF Generator with 7-DoF Franka Panda, Induction Stove,
//! Pourable Kettle + Physical Water Beads, Milk Pitcher + Milk Beads, Ceramic Tea Cup,
//! Tea Bag, Sugar Cube, Sliding Tea Drawer, Hinged Spice Cabinet, Sink, and Kitchen Backdrop.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct FullKitchenConfig {
    pub kettle_xy: [f64; 2],
    pub cup_xy: [f64; 2],
    pub milk_xy: [f64; 2],
    pub tea_bag_xy: [f64; 2],
    pub sugar_xy: [f64; 2],
    pub stove_xy: [f64; 2],
    pub knob_xy: [f64; 2],
    pub drawer_xy: [f64; 2],
    pub drawer_yaw_deg: f64,
    pub cabinet_xy: [f64; 2],
    pub apple_xy: [f64; 2],
    pub butter_xy: [f64; 2],
    pub n_water_beads: usize,
    pub n_milk_beads: usize,
    pub timestep: f64,
}

impl Default for FullKitchenConfig {
    fn default() -> Self {
        Self {
            stove_xy: [0.45, -0.24],
            knob_xy: [0.32, -0.30],
            kettle_xy: [0.45, -0.24],
            milk_xy: [0.54, -0.12],
            cup_xy: [0.54, 0.04],
            tea_bag_xy: [0.40, 0.04],
            sugar_xy: [0.47, 0.16],
            drawer_xy: [0.33, 0.28],
            drawer_yaw_deg: 0.0,
            cabinet_xy: [0.59, 0.27],
            apple_xy: [0.35, -0.09],
            butter_xy: [0.44, -0.06],
            n_water_beads: 10,
            n_milk_beads: 6,
            timestep: 0.002,
        }
    }
}

impl FullKitchenConfig {
    pub fn randomized(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut cfg = Self::default();
        cfg.cup_xy = [
            0.54 + rng.random_range(-0.035..0.035),
            0.04 + rng.random_range(-0.035..0.035),
        ];
        cfg.tea_bag_xy = [
            0.40 + rng.random_range(-0.025..0.025),
            0.05 + rng.random_range(-0.030..0.030),
        ];
        cfg.sugar_xy = [
            0.47 + rng.random_range(-0.025..0.025),
            0.16 + rng.random_range(-0.025..0.025),
        ];
        cfg.milk_xy = [
            0.58 + rng.random_range(-0.020..0.020),
            -0.13 + rng.random_range(-0.025..0.025),
        ];
        cfg.apple_xy = [
            0.35 + rng.random_range(-0.020..0.020),
            -0.09 + rng.random_range(-0.020..0.020),
        ];
        cfg.drawer_yaw_deg = rng.random_range(-10.0..10.0);
        cfg
    }
}

fn hollow_cylinder_staves_xml(
    prefix: &str,
    radius_mid: f64,
    wall_half_thick: f64,
    wall_height: f64,
    z_base: f64,
    n_staves: usize,
    rgba: [f64; 4],
    friction: &str,
) -> String {
    let chord_half = radius_mid * (PI / n_staves as f64).tan() * 1.02;
    let hz = 0.5 * wall_height;
    let cz = z_base + hz;
    let mut out = String::new();
    for i in 0..n_staves {
        let theta = 2.0 * PI * (i as f64) / (n_staves as f64);
        let px = radius_mid * theta.cos();
        let py = radius_mid * theta.sin();
        let qw = (0.5 * theta).cos();
        let qz = (0.5 * theta).sin();
        out.push_str(&format!(
            "      <geom name=\"{prefix}_w{i}\" type=\"box\" pos=\"{px:.5} {py:.5} {cz:.5}\" \
             quat=\"{qw:.5} 0 0 {qz:.5}\" size=\"{wall_half_thick:.5} {chord_half:.5} {hz:.5}\" \
             mass=\"0\" friction=\"{friction}\" condim=\"4\" \
             rgba=\"{:.3} {:.3} {:.3} {:.3}\" contype=\"1\" conaffinity=\"1\" \
             solref=\"0.005 1.0\" solimp=\"0.95 0.99 0.001\" group=\"1\"/>\n",
            rgba[0], rgba[1], rgba[2], rgba[3]
        ));
    }
    out
}

fn liquid_beads_xml(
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
        let rad = 0.0088;
        let ox = rad * angle.cos();
        let oy = rad * angle.sin();
        let bz = z_start + (layer as f64) * (2.15 * bead_radius);
        out.push_str(&format!(
            "    <body name=\"{prefix}_{k}\" pos=\"{:.5} {:.5} {:.5}\">\n\
             \x20     <freejoint name=\"{prefix}_{k}_free\"/>\n\
             \x20     <inertial pos=\"0 0 0\" mass=\"{bead_mass:.5}\" diaginertia=\"{inert:.7} {inert:.7} {inert:.7}\"/>\n\
             \x20     <geom name=\"{prefix}_{k}_geom\" type=\"sphere\" size=\"{bead_radius:.5}\" \
             friction=\"0.05 0.004 0.001\" condim=\"3\" rgba=\"{:.3} {:.3} {:.3} {:.3}\" \
             contype=\"1\" conaffinity=\"1\" solref=\"0.006 1.0\" solimp=\"0.93 0.98 0.001\" group=\"1\"/>\n\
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

/// Generate complete MuJoCo XML for the interactive full kitchen with 7-DoF Franka Panda.
pub fn generate_full_kitchen_xml(cfg: &FullKitchenConfig, panda_mesh_dir: &Path) -> String {
    let meshdir = panda_mesh_dir.to_string_lossy();

    // 1. Hollow Brushed Stainless-Steel Tea Kettle (OD 56mm -> fits 80mm jaws cleanly, holds 10 water beads!)
    let kettle_staves = hollow_cylinder_staves_xml(
        "kettle_wall",
        0.025,
        0.003,
        0.078,
        0.006,
        12,
        [0.78, 0.81, 0.85, 1.0],
        "0.85 0.06 0.01",
    );
    // Start water slightly above kettle floor (kettle sits on 8mm induction cooktop -> z0 = 0.0085)
    let kettle_z0 = 0.0085;
    let water_beads = liquid_beads_xml(
        "water",
        cfg.kettle_xy[0],
        cfg.kettle_xy[1],
        kettle_z0 + 0.012,
        cfg.n_water_beads,
        0.0044,
        0.015,
        [0.24, 0.68, 0.94, 0.92],
    );

    // 2. Hollow White Ceramic Milk Pitcher (OD 50mm, 38mm smooth-pouring cavity holding 6 physical milk beads!)
    let milk_staves = hollow_cylinder_staves_xml(
        "milk_wall",
        0.022,
        0.003,
        0.074,
        0.005,
        12,
        [0.95, 0.94, 0.90, 1.0],
        "0.92 0.06 0.01",
    );
    let milk_beads = liquid_beads_xml(
        "milk",
        cfg.milk_xy[0],
        cfg.milk_xy[1],
        0.011,
        cfg.n_milk_beads,
        0.0042,
        0.014,
        [0.98, 0.96, 0.88, 1.0],
    );

    // 3. Hollow Terracotta-Rim Ceramic Tea Cup (OD 79mm, deep 65mm cavity catches tea bag + sugar + water + milk!)
    let cup_staves = hollow_cylinder_staves_xml(
        "tea_cup_wall",
        0.036,
        0.0035,
        0.068,
        0.005,
        14,
        [0.93, 0.44, 0.24, 1.0],
        "0.62 0.05 0.01",
    );

    // 4. Sliding Wooden Tea Drawer (rotatable by unknown yaw!)
    let dyaw = cfg.drawer_yaw_deg.to_radians();
    let dqw = (0.5 * dyaw).cos();
    let dqz = (0.5 * dyaw).sin();
    let gem_lx = 0.0;
    let gem_ly = 0.006;
    let gem_wx = cfg.drawer_xy[0] + dyaw.cos() * gem_lx - dyaw.sin() * gem_ly;
    let gem_wy = cfg.drawer_xy[1] + dyaw.sin() * gem_lx + dyaw.cos() * gem_ly;

    format!(
        r#"<mujoco model="full_rust_tea_kitchen">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{dt:.6}" gravity="0 0 -9.81" integrator="implicitfast" impratio="10" iterations="35" noslip_iterations="0"/>

  <default>
    <default class="panda">
      <material specular="0.4" shininess="0.25"/>
      <joint armature="0.02" damping="0.0" axis="0 0 1" range="-2.8973 2.8973"/>
      <default class="panda/visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="panda/collision">
        <geom type="mesh" contype="2" conaffinity="2" group="3"/>
      </default>
      <default class="finger">
        <joint axis="0 1 0" type="slide" range="0 0.04" armature="0.01" damping="1.5"
               solreflimit="0.003 1" solimplimit="0.95 0.99 0.001"/>
      </default>
    </default>
  </default>

  <asset>
    <material class="panda" name="white" rgba="0.96 0.96 0.97 1"/>
    <material class="panda" name="off_white" rgba="0.88 0.90 0.92 1"/>
    <material class="panda" name="black" rgba="0.20 0.21 0.24 1"/>
    <material class="panda" name="green" rgba="0.10 0.85 0.20 1"/>
    <material class="panda" name="light_blue" rgba="0.04 0.54 0.78 1"/>

    <mesh name="link0_c" file="link0.stl"/>
    <mesh name="link1_c" file="link1.stl"/>
    <mesh name="link2_c" file="link2.stl"/>
    <mesh name="link3_c" file="link3.stl"/>
    <mesh name="link4_c" file="link4.stl"/>
    <mesh name="link5_c0" file="link5_collision_0.obj"/>
    <mesh name="link5_c1" file="link5_collision_1.obj"/>
    <mesh name="link5_c2" file="link5_collision_2.obj"/>
    <mesh name="link6_c" file="link6.stl"/>
    <mesh name="link7_c" file="link7.stl"/>
    <mesh name="hand_c" file="hand.stl"/>

    <mesh file="link0_0.obj"/><mesh file="link0_1.obj"/><mesh file="link0_2.obj"/>
    <mesh file="link0_3.obj"/><mesh file="link0_4.obj"/><mesh file="link0_5.obj"/>
    <mesh file="link0_7.obj"/><mesh file="link0_8.obj"/><mesh file="link0_9.obj"/>
    <mesh file="link0_10.obj"/><mesh file="link0_11.obj"/>
    <mesh file="link1.obj"/><mesh file="link2.obj"/>
    <mesh file="link3_0.obj"/><mesh file="link3_1.obj"/><mesh file="link3_2.obj"/><mesh file="link3_3.obj"/>
    <mesh file="link4_0.obj"/><mesh file="link4_1.obj"/><mesh file="link4_2.obj"/><mesh file="link4_3.obj"/>
    <mesh file="link5_0.obj"/><mesh file="link5_1.obj"/><mesh file="link5_2.obj"/>
    <mesh file="link6_0.obj"/><mesh file="link6_1.obj"/><mesh file="link6_2.obj"/><mesh file="link6_3.obj"/>
    <mesh file="link6_4.obj"/><mesh file="link6_5.obj"/><mesh file="link6_6.obj"/><mesh file="link6_7.obj"/>
    <mesh file="link6_8.obj"/><mesh file="link6_9.obj"/><mesh file="link6_10.obj"/><mesh file="link6_11.obj"/>
    <mesh file="link6_12.obj"/><mesh file="link6_13.obj"/><mesh file="link6_14.obj"/><mesh file="link6_15.obj"/>
    <mesh file="link6_16.obj"/>
    <mesh file="link7_0.obj"/><mesh file="link7_1.obj"/><mesh file="link7_2.obj"/><mesh file="link7_3.obj"/>
    <mesh file="link7_4.obj"/><mesh file="link7_5.obj"/><mesh file="link7_6.obj"/><mesh file="link7_7.obj"/>
    <mesh file="hand_0.obj"/><mesh file="hand_1.obj"/><mesh file="hand_2.obj"/><mesh file="hand_3.obj"/>
    <mesh file="hand_4.obj"/>
    <mesh file="finger_0.obj"/><mesh file="finger_1.obj"/>
  </asset>

  <worldbody>
    <!-- Calibrated Cameras (rendered natively on Apple M4 Metal!) -->
    <camera name="overhead_cam" pos="0.62 0.00 1.18" mode="fixed" fovy="46" xyaxes="0 1 0 -0.990 0 0.141"/>
    <camera name="front_cam" pos="1.08 -0.42 0.50" mode="fixed" fovy="44" xyaxes="0.54 0.84 0.0 -0.36 0.23 0.90"/>

    <!-- =================== FULL REALISTIC KITCHEN ARCHITECTURE =================== -->
    <!-- Physics contact plane at z=0 (rendered as warm butcher-block oak countertop slab below) -->
    <geom name="table_top" type="plane" pos="0.45 0.0 0.0" size="1.8 1.8 0.05"
          rgba="0.72 0.56 0.39 1" friction="0.58 0.03 0.01" condim="4" contype="1" conaffinity="1" group="0"/>

    <!-- Thick Butcher-Block Countertop Slab & Lower Kitchen Cabinetry (visual backdrop) -->
    <geom name="kitchen_counter_slab" type="box" pos="0.40 0.0 -0.025" size="0.52 0.68 0.024"
          rgba="0.68 0.50 0.33 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_lower_cab" type="box" pos="0.42 0.0 -0.44" size="0.48 0.66 0.39"
          rgba="0.22 0.25 0.29 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_floor" type="box" pos="0.30 0.0 -0.84" size="2.4 2.4 0.02"
          rgba="0.32 0.31 0.30 1" contype="0" conaffinity="0" group="2"/>

    <!-- Kitchen Subway-Tile Backsplash Wall + Floating Shelf + Range Hood -->
    <geom name="kitchen_backsplash" type="box" pos="0.90 0.0 0.42" size="0.02 0.72 0.46"
          rgba="0.91 0.90 0.86 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_side_wall" type="box" pos="0.42 0.70 0.42" size="0.50 0.02 0.46"
          rgba="0.86 0.85 0.81 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_shelf_wood" type="box" pos="0.81 0.14 0.44" size="0.085 0.42 0.014"
          rgba="0.60 0.42 0.25 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_hood_canopy" type="box" pos="0.78 -0.26 0.62" size="0.14 0.22 0.05"
          rgba="0.76 0.79 0.82 1" contype="0" conaffinity="0" group="2"/>
    <geom name="kitchen_hood_chimney" type="box" pos="0.84 -0.26 0.82" size="0.06 0.09 0.16"
          rgba="0.74 0.77 0.80 1" contype="0" conaffinity="0" group="2"/>
    <!-- Decorative spice jars on floating wall shelf -->
    <geom name="decor_jar_1" type="cylinder" pos="0.80 0.02 0.495" size="0.022 0.040"
          rgba="0.76 0.42 0.16 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_jar_2" type="cylinder" pos="0.80 0.10 0.490" size="0.020 0.036"
          rgba="0.28 0.56 0.32 1" contype="0" conaffinity="0" group="2"/>
    <geom name="decor_jar_3" type="cylinder" pos="0.80 0.18 0.500" size="0.024 0.044"
          rgba="0.84 0.66 0.22 1" contype="0" conaffinity="0" group="2"/>

    <!-- Stainless Steel Kitchen Sink & Gooseneck Faucet (back-left) -->
    <geom name="sink_rim" type="box" pos="0.73 0.44 0.004" size="0.11 0.14 0.004"
          rgba="0.78 0.81 0.84 1" contype="0" conaffinity="0" group="2"/>
    <geom name="sink_basin_dark" type="box" pos="0.73 0.44 0.006" size="0.088 0.116 0.003"
          rgba="0.28 0.32 0.36 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_stem" type="cylinder" pos="0.81 0.44 0.085" size="0.010 0.085"
          rgba="0.84 0.86 0.89 1" contype="0" conaffinity="0" group="2"/>
    <geom name="faucet_neck" type="capsule" fromto="0.81 0.44 0.165 0.73 0.44 0.145" size="0.008"
          rgba="0.84 0.86 0.89 1" contype="0" conaffinity="0" group="2"/>

    <!-- =================== 7-DOF FRANKA EMIKA PANDA ROBOT =================== -->
    <body name="link0" pos="0 0 0" childclass="panda">
      <inertial mass="0.629769" pos="-0.041018 -0.00014 0.049974"
                fullinertia="0.00315 0.00388 0.004285 8.2904e-7 0.00015 8.2299e-6"/>
      <geom mesh="link0_0" material="off_white" class="panda/visual"/>
      <geom mesh="link0_1" material="black" class="panda/visual"/>
      <geom mesh="link0_2" material="off_white" class="panda/visual"/>
      <geom mesh="link0_3" material="black" class="panda/visual"/>
      <geom mesh="link0_4" material="off_white" class="panda/visual"/>
      <geom mesh="link0_5" material="black" class="panda/visual"/>
      <geom mesh="link0_7" material="white" class="panda/visual"/>
      <geom mesh="link0_8" material="white" class="panda/visual"/>
      <geom mesh="link0_9" material="black" class="panda/visual"/>
      <geom mesh="link0_10" material="off_white" class="panda/visual"/>
      <geom mesh="link0_11" material="white" class="panda/visual"/>
      <geom mesh="link0_c" class="panda/collision"/>
      <body name="link1" pos="0 0 0.333">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762"
                  fullinertia="0.70337 0.70661 0.009117 -0.000139 0.006772 0.019169"/>
        <joint name="joint1"/>
        <geom material="white" mesh="link1" class="panda/visual"/>
        <geom mesh="link1_c" class="panda/collision"/>
        <body name="link2" quat="1 -1 0 0">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495"
                    fullinertia="0.007962 0.02811 0.025995 -0.003925 0.010254 0.000704"/>
          <joint name="joint2" range="-1.7628 1.7628"/>
          <geom material="white" mesh="link2" class="panda/visual"/>
          <geom mesh="link2_c" class="panda/collision"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
            <joint name="joint3"/>
            <inertial mass="3.228604" pos="0.027518 0.039252 -0.066502"
                      fullinertia="0.037242 0.036155 0.01083 -0.004761 -0.011396 -0.012805"/>
            <geom mesh="link3_0" material="white" class="panda/visual"/>
            <geom mesh="link3_1" material="white" class="panda/visual"/>
            <geom mesh="link3_2" material="white" class="panda/visual"/>
            <geom mesh="link3_3" material="black" class="panda/visual"/>
            <geom mesh="link3_c" class="panda/collision"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="3.587895" pos="-0.05317 0.104419 0.027454"
                        fullinertia="0.025853 0.019552 0.028323 0.007796 -0.001332 0.008641"/>
              <joint name="joint4" range="-3.0718 -0.0698"/>
              <geom mesh="link4_0" material="white" class="panda/visual"/>
              <geom mesh="link4_1" material="white" class="panda/visual"/>
              <geom mesh="link4_2" material="black" class="panda/visual"/>
              <geom mesh="link4_3" material="white" class="panda/visual"/>
              <geom mesh="link4_c" class="panda/collision"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.225946" pos="-0.011953 0.041065 -0.038437"
                          fullinertia="0.035549 0.029474 0.008627 -0.002117 -0.004037 0.000229"/>
                <joint name="joint5"/>
                <geom mesh="link5_0" material="black" class="panda/visual"/>
                <geom mesh="link5_1" material="white" class="panda/visual"/>
                <geom mesh="link5_2" material="white" class="panda/visual"/>
                <geom mesh="link5_c0" class="panda/collision"/>
                <geom mesh="link5_c1" class="panda/collision"/>
                <geom mesh="link5_c2" class="panda/collision"/>
                <body name="link6" quat="1 1 0 0">
                  <inertial mass="1.666555" pos="0.060149 -0.014117 -0.010517"
                            fullinertia="0.001964 0.004354 0.005433 0.000109 -0.001158 0.000341"/>
                  <joint name="joint6" range="-0.0175 3.7525"/>
                  <geom mesh="link6_0" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_1" material="white" class="panda/visual"/>
                  <geom mesh="link6_2" material="black" class="panda/visual"/>
                  <geom mesh="link6_3" material="white" class="panda/visual"/>
                  <geom mesh="link6_4" material="white" class="panda/visual"/>
                  <geom mesh="link6_5" material="white" class="panda/visual"/>
                  <geom mesh="link6_6" material="white" class="panda/visual"/>
                  <geom mesh="link6_7" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_8" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_9" material="black" class="panda/visual"/>
                  <geom mesh="link6_10" material="black" class="panda/visual"/>
                  <geom mesh="link6_11" material="white" class="panda/visual"/>
                  <geom mesh="link6_12" material="green" class="panda/visual"/>
                  <geom mesh="link6_13" material="white" class="panda/visual"/>
                  <geom mesh="link6_14" material="black" class="panda/visual"/>
                  <geom mesh="link6_15" material="black" class="panda/visual"/>
                  <geom mesh="link6_16" material="white" class="panda/visual"/>
                  <geom mesh="link6_c" class="panda/collision"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="0.735522" pos="0.010517 -0.004252 0.061597"
                              fullinertia="0.012516 0.010027 0.004815 -0.000428 -0.001196 -0.000741"/>
                    <joint name="joint7"/>
                    <geom mesh="link7_0" material="white" class="panda/visual"/>
                    <geom mesh="link7_1" material="black" class="panda/visual"/>
                    <geom mesh="link7_2" material="black" class="panda/visual"/>
                    <geom mesh="link7_3" material="black" class="panda/visual"/>
                    <geom mesh="link7_4" material="black" class="panda/visual"/>
                    <geom mesh="link7_5" material="black" class="panda/visual"/>
                    <geom mesh="link7_6" material="black" class="panda/visual"/>
                    <geom mesh="link7_7" material="white" class="panda/visual"/>
                    <geom mesh="link7_c" class="panda/collision"/>
                    <body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">
                      <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                      <geom mesh="hand_0" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_1" material="black" class="panda/visual"/>
                      <geom mesh="hand_2" material="black" class="panda/visual"/>
                      <geom mesh="hand_3" material="white" class="panda/visual"/>
                      <geom mesh="hand_4" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_c" class="panda/collision"/>
                      <site name="ee_tip" pos="0 0 0.103" size="0.005" rgba="0.2 0.8 1 0.35"/>
                      <camera name="wrist_cam" pos="0.048 0 0.020" mode="fixed" fovy="58" xyaxes="0 1 0 0.96 0 -0.28"/>
                      <body name="left_finger" pos="0 0 0.0584">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint1" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="left_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.8 0.06 0.01" rgba="0.22 0.24 0.28 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                      <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint2" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="right_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.8 0.06 0.01" rgba="0.22 0.24 0.28 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- =================== INDUCTION STOVE & ROTARY BURNER KNOB =================== -->
    <body name="induction_stove" pos="{sx:.4} {sy:.4} 0.0">
      <geom name="stove_glass_plate" type="box" pos="0 0 0.004" size="0.115 0.115 0.004"
            friction="0.60 0.03 0.01" condim="4" rgba="0.08 0.09 0.11 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="stove_burner_coil" type="cylinder" pos="0 0 0.0082" size="0.058 0.0005"
            rgba="0.24 0.12 0.12 1.0" contype="0" conaffinity="0" group="2"/>
      <geom name="stove_burner_inner" type="cylinder" pos="0 0 0.0084" size="0.034 0.0005"
            rgba="0.12 0.12 0.14 1.0" contype="0" conaffinity="0" group="2"/>
    </body>

    <!-- Real Articulated Rotary Stove Knob (twist >= 45 deg to ignite induction burner!) -->
    <body name="stove_knob_base" pos="{kx:.4} {ky:.4} 0.0">
      <geom name="stove_knob_housing" type="cylinder" pos="0 0 0.012" size="0.026 0.012"
            rgba="0.18 0.19 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <body name="stove_knob" pos="0 0 0.024">
        <joint name="stove_knob_joint" type="hinge" axis="0 0 1" range="0.0 2.40"
               damping="0.45" frictionloss="0.08" armature="0.008"/>
        <inertial pos="0 0 0.014" mass="0.12" diaginertia="0.00008 0.00008 0.00010"/>
        <geom name="stove_knob_dial" type="cylinder" pos="0 0 0.009" size="0.020 0.009"
              rgba="0.82 0.84 0.88 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="stove_knob_fin" type="box" pos="0 0 0.030" size="0.024 0.007 0.014"
              friction="2.4 0.06 0.01" condim="4" rgba="0.92 0.26 0.18 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== TEA-MAKING VESSELS & INGREDIENTS =================== -->
    <!-- Hollow Brushed Stainless-Steel Tea Kettle (on Induction Stove, holding 10 physical water beads) -->
    <body name="kettle" pos="{ketx:.4} {kety:.4} {ketz:.4}">
      <freejoint name="kettle_free"/>
      <inertial pos="0 0 0.034" mass="0.24" diaginertia="0.00024 0.00024 0.00018"/>
      <geom name="kettle_base" type="cylinder" pos="0 0 0.003" size="0.028 0.003"
            mass="0" friction="0.58 0.06 0.01" condim="4" rgba="0.72 0.75 0.80 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      <geom name="kettle_handle_bar" type="box" pos="0.037 0 0.048" size="0.004 0.006 0.024"
            mass="0" contype="0" conaffinity="0" rgba="0.14 0.15 0.18 1.0" group="2"/>
      <geom name="kettle_handle_top" type="box" pos="0.031 0 0.070" size="0.007 0.006 0.004"
            mass="0" contype="0" conaffinity="0" rgba="0.14 0.15 0.18 1.0" group="2"/>
      <geom name="kettle_handle_bot" type="box" pos="0.031 0 0.026" size="0.007 0.006 0.004"
            mass="0" contype="0" conaffinity="0" rgba="0.14 0.15 0.18 1.0" group="2"/>
      <geom name="kettle_spout" type="capsule" fromto="-0.025 0 0.058 -0.038 0 0.080" size="0.005"
            mass="0" contype="0" conaffinity="0" rgba="0.78 0.81 0.85 1.0" group="2"/>
{kettle_staves}
    </body>
{water_beads}

    <!-- Hollow Ceramic Milk Pitcher (holding 6 physical milk beads) -->
    <body name="milk_pitcher" pos="{mx:.4} {my:.4} 0.0005">
      <freejoint name="milk_pitcher_free"/>
      <inertial pos="0 0 0.030" mass="0.20" diaginertia="0.00020 0.00020 0.00014"/>
      <geom name="milk_base" type="cylinder" pos="0 0 0.0025" size="0.025 0.0025"
            mass="0" friction="0.58 0.06 0.01" condim="4" rgba="0.95 0.94 0.90 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
{milk_staves}
    </body>
{milk_beads}

    <!-- Ceramic Tea Cup (terracotta orange-red exterior, deep hollow interior catches water + tea + sugar + milk!) -->
    <body name="tea_cup" pos="{cx:.4} {cy:.4} 0.0005">
      <freejoint name="tea_cup_free"/>
      <inertial pos="0 0 0.026" mass="0.45" diaginertia="0.00054 0.00054 0.00048"/>
      <geom name="tea_cup_base" type="cylinder" pos="0 0 0.0025" size="0.0395 0.0025"
            mass="0" friction="0.65 0.05 0.01" condim="4" rgba="0.93 0.44 0.24 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      <!-- Dynamic brewed liquid meniscus disk rendered inside cup when water/milk enters -->
      <geom name="tea_cup_brew_surface" type="cylinder" pos="0 0 0.008" size="0.0315 0.001"
            mass="0" contype="0" conaffinity="0" rgba="0.0 0.0 0.0 0.0" group="2"/>
{cup_staves}
    </body>

    <!-- Crimson Tea Bag Pouch (ready to drop into tea cup!) -->
    <body name="tea_bag" pos="{tx:.4} {ty:.4} 0.010">
      <freejoint name="tea_bag_free"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.000015 0.000015 0.000015"/>
      <geom name="tea_bag_pouch" type="box" size="0.015 0.012 0.009"
            friction="0.90 0.06 0.01" condim="4" rgba="0.78 0.14 0.18 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      <geom name="tea_bag_tag" type="box" pos="0.017 0 0.005" size="0.004 0.005 0.003"
            mass="0" contype="0" conaffinity="0" rgba="0.95 0.80 0.20 1.0" group="2"/>
    </body>

    <!-- White Sugar Cube -->
    <body name="sugar_cube" pos="{sgx:.4} {sgy:.4} 0.011">
      <freejoint name="sugar_cube_free"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.000016 0.000016 0.000016"/>
      <geom name="sugar_cube_geom" type="box" size="0.011 0.011 0.011"
            friction="0.85 0.05 0.01" condim="4" rgba="0.97 0.96 0.93 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- =================== ARTICULATED KITCHEN DRAWER & SPICE CABINET =================== -->
    <body name="drawer_cabinet" pos="{dx:.4} {dy:.4} 0.0" quat="{dqw:.5} 0 0 {dqz:.5}">
      <geom name="cab_back" type="box" pos="0 0.070 0.048" size="0.078 0.006 0.048"
            rgba="0.46 0.31 0.19 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_left" type="box" pos="-0.074 0.006 0.048" size="0.006 0.064 0.048"
            rgba="0.46 0.31 0.19 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_right" type="box" pos="0.074 0.006 0.048" size="0.006 0.064 0.048"
            rgba="0.46 0.31 0.19 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_top" type="box" pos="0 0.010 0.094" size="0.080 0.064 0.005"
            rgba="0.42 0.28 0.17 1.0" contype="1" conaffinity="1" group="1"/>

      <body name="drawer_box" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0 0.155"
               damping="3.5" frictionloss="2.0" armature="0.02"/>
        <inertial pos="0 -0.01 0.032" mass="0.42" diaginertia="0.0012 0.0012 0.0018"/>
        <geom name="drawer_bottom" type="box" pos="0 0.002 0.006" size="0.062 0.056 0.004"
              rgba="0.68 0.52 0.36 1.0" friction="0.5 0.02 0.01" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_front" type="box" pos="0 -0.056 0.044" size="0.066 0.005 0.042"
              rgba="0.62 0.44 0.28 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_back" type="box" pos="0 0.056 0.030" size="0.062 0.004 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_left" type="box" pos="-0.061 0.0 0.030" size="0.004 0.056 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_right" type="box" pos="0.061 0.0 0.030" size="0.004 0.056 0.026"
              rgba="0.68 0.52 0.36 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle_post_l" type="box" pos="-0.022 -0.074 0.056" size="0.004 0.016 0.005"
              rgba="0.86 0.68 0.24 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle_post_r" type="box" pos="0.022 -0.074 0.056" size="0.004 0.016 0.005"
              rgba="0.86 0.68 0.24 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle" type="box" pos="0 -0.092 0.056" size="0.028 0.009 0.010"
              friction="2.6 0.08 0.01" condim="4" rgba="0.90 0.72 0.26 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- Green Matcha Block hiding inside the closed Tea Drawer! -->
    <body name="matcha_block" pos="{gx:.4} {gy:.4} 0.032">
      <freejoint name="matcha_block_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.00008 0.00008 0.00008"/>
      <geom name="matcha_block_geom" type="box" size="0.020 0.020 0.020"
            friction="0.60 0.04 0.01" condim="4" rgba="0.18 0.76 0.28 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Hinged Spice Cabinet (door swings open around Z hinge!) -->
    <body name="spice_cabinet" pos="{cabx:.4} {caby:.4} 0.0">
      <geom name="scab_back" type="box" pos="0 0.068 0.068" size="0.072 0.006 0.068"
            rgba="0.28 0.34 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_left" type="box" pos="-0.068 0.004 0.068" size="0.006 0.064 0.068"
            rgba="0.28 0.34 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_right" type="box" pos="0.068 0.004 0.068" size="0.006 0.064 0.068"
            rgba="0.28 0.34 0.38 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="scab_top" type="box" pos="0 0.004 0.132" size="0.072 0.068 0.006"
            rgba="0.26 0.31 0.35 1.0" contype="1" conaffinity="1" group="1"/>
      <body name="spice_door" pos="-0.064 -0.062 0.0">
        <joint name="cabinet_hinge" type="hinge" axis="0 0 -1" range="0.0 1.75"
               damping="0.6" frictionloss="0.15" armature="0.01"/>
        <inertial pos="0.064 0 0.066" mass="0.28" diaginertia="0.0008 0.0008 0.0010"/>
        <geom name="spice_door_leaf" type="box" pos="0.064 0 0.066" size="0.062 0.006 0.060"
              rgba="0.34 0.42 0.48 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="spice_door_handle" type="box" pos="0.106 -0.022 0.066" size="0.008 0.016 0.024"
              friction="2.4 0.06 0.01" condim="4" rgba="0.90 0.72 0.26 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
      </body>
    </body>

    <!-- =================== EVERYDAY RANDOM-TASK KITCHEN ITEMS =================== -->
    <!-- Walnut Cutting Board -->
    <geom name="cutting_board" type="box" pos="0.39 -0.08 0.005" size="0.085 0.065 0.005"
          friction="0.60 0.03 0.01" condim="4" rgba="0.48 0.30 0.16 1.0" contype="1" conaffinity="1" group="1"/>

    <!-- Fresh Green Apple (graspable sphere on cutting board) -->
    <body name="green_apple" pos="{ax:.4} {ay:.4} 0.034">
      <freejoint name="green_apple_free"/>
      <inertial pos="0 0 0" mass="0.16" diaginertia="0.00005 0.00005 0.00005"/>
      <geom name="green_apple_geom" type="sphere" size="0.024"
            friction="0.72 0.05 0.01" condim="4" rgba="0.24 0.78 0.22 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Yellow Butter Block (on cutting board) -->
    <body name="butter_block" pos="{bx:.4} {by:.4} 0.026">
      <freejoint name="butter_block_free"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.00006 0.00006 0.00006"/>
      <geom name="butter_block_geom" type="box" size="0.022 0.016 0.015"
            friction="0.68 0.05 0.01" condim="4" rgba="0.96 0.84 0.24 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>
  </worldbody>

  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>

  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>
  </equality>

  <actuator>
    <motor name="tau1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrlrange="-12 12"/>
    <position name="gripper_act" tendon="split" kp="2400" kv="60" ctrlrange="0 0.04" forcerange="-140 140"/>
  </actuator>

  <contact>
    <exclude body1="link0" body2="link1"/>
    <exclude body1="hand" body2="left_finger"/>
    <exclude body1="hand" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
    <exclude body1="drawer_cabinet" body2="drawer_box"/>
    <exclude body1="spice_cabinet" body2="spice_door"/>
    <exclude body1="stove_knob_base" body2="stove_knob"/>
  </contact>
</mujoco>
"#,
        meshdir = meshdir,
        dt = cfg.timestep,
        sx = cfg.stove_xy[0],
        sy = cfg.stove_xy[1],
        kx = cfg.knob_xy[0],
        ky = cfg.knob_xy[1],
        ketx = cfg.kettle_xy[0],
        kety = cfg.kettle_xy[1],
        ketz = kettle_z0,
        kettle_staves = kettle_staves,
        water_beads = water_beads,
        mx = cfg.milk_xy[0],
        my = cfg.milk_xy[1],
        milk_staves = milk_staves,
        milk_beads = milk_beads,
        cx = cfg.cup_xy[0],
        cy = cfg.cup_xy[1],
        cup_staves = cup_staves,
        tx = cfg.tea_bag_xy[0],
        ty = cfg.tea_bag_xy[1],
        sgx = cfg.sugar_xy[0],
        sgy = cfg.sugar_xy[1],
        dx = cfg.drawer_xy[0],
        dy = cfg.drawer_xy[1],
        dqw = dqw,
        dqz = dqz,
        gx = gem_wx,
        gy = gem_wy,
        cabx = cfg.cabinet_xy[0],
        caby = cfg.cabinet_xy[1],
        ax = cfg.apple_xy[0],
        ay = cfg.apple_xy[1],
        bx = cfg.butter_xy[0],
        by = cfg.butter_xy[1],
    )
}
