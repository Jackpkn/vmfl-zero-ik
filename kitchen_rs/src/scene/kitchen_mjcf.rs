//! Clean Top-Level MJCF Composer for the Dual-Arm Full Kitchen Simulator.
//!
//! Assembles:
//! 1. Left & Right 7-DoF Franka Panda arms (`robot_builder`) — placed FIRST so joint ordering is clean,
//! 2. Realistic 1.48 m full kitchen room & camera rig (`architecture`),
//! 3. Articulated stove, microwave, fridge, drawer, cabinet & sink faucet (`appliances`),
//! 4. 16-stave round vessels, calm overdamped water/milk beads & tea/prep ingredients (`vessels`).

use crate::scene::appliances::{appliance_contacts_xml, appliances_xml};
use crate::scene::architecture::kitchen_architecture_xml;
use crate::scene::config::{KitchenConfig, LEFT_ARM_BASE, RIGHT_ARM_BASE};
use crate::scene::mesh_gen::KitchenMeshAssets;
use crate::scene::robot_builder::{
    panda_arm_actuators_xml, panda_arm_body_xml, panda_arm_contacts_xml, panda_arm_equality_xml,
    panda_arm_tendon_xml, panda_defaults_xml, panda_shared_assets_xml,
};
use crate::scene::vessels::vessels_and_ingredients_xml;
use std::path::Path;

pub fn generate_full_kitchen_xml(
    cfg: &KitchenConfig,
    panda_mesh_dir: &Path,
    custom_meshes: &KitchenMeshAssets,
) -> String {
    let meshdir = panda_mesh_dir.to_string_lossy();
    let left_arm = panda_arm_body_xml("left_", LEFT_ARM_BASE);
    let right_arm = panda_arm_body_xml("right_", RIGHT_ARM_BASE);
    let architecture = kitchen_architecture_xml();
    let appliances = appliances_xml(cfg);
    let vessels = vessels_and_ingredients_xml(cfg);
    let sculpted_assets = custom_meshes.mujoco_assets_xml();

    format!(
        r#"<mujoco model="bimanual_rust_metal_kitchen">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{dt:.6}" gravity="0 0 -9.81" integrator="implicitfast" impratio="10" iterations="35" noslip_iterations="0"/>

  <default>
{panda_defaults}
  </default>

  <asset>
{panda_assets}
{sculpted_assets}
  </asset>

  <worldbody>
{architecture}

{left_arm}

{right_arm}

{appliances}

{vessels}
  </worldbody>

  <tendon>
{left_tendon}
{right_tendon}
  </tendon>

  <equality>
{left_eq}
{right_eq}
  </equality>

  <actuator>
{left_act}
{right_act}
  </actuator>

  <contact>
{left_contacts}
{right_contacts}
{appliance_contacts}
  </contact>
</mujoco>
"#,
        meshdir = meshdir,
        dt = cfg.timestep,
        panda_defaults = panda_defaults_xml(),
        panda_assets = panda_shared_assets_xml(),
        sculpted_assets = sculpted_assets,
        architecture = architecture,
        left_arm = left_arm,
        right_arm = right_arm,
        appliances = appliances,
        vessels = vessels,
        left_tendon = panda_arm_tendon_xml("left_"),
        right_tendon = panda_arm_tendon_xml("right_"),
        left_eq = panda_arm_equality_xml("left_"),
        right_eq = panda_arm_equality_xml("right_"),
        left_act = panda_arm_actuators_xml("left_"),
        right_act = panda_arm_actuators_xml("right_"),
        left_contacts = panda_arm_contacts_xml("left_"),
        right_contacts = panda_arm_contacts_xml("right_"),
        appliance_contacts = appliance_contacts_xml(),
    )
}
