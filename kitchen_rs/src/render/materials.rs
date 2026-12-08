//! Physically-Based Kitchen Material Classifier (Metallic, Roughness, Emissive & Procedural Style).

use crate::physics::types::{GeomSnapshot, GeomType};
use crate::scene::thermodynamics::KitchenThermalState;
use glam::Vec3;

pub struct ResolvedMaterial {
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: f32,
    pub style: f32,
    pub pos: Vec3,
    pub scale: Vec3,
    pub visible: bool,
}

pub fn resolve_geom_material(
    g: &GeomSnapshot,
    base_scale: Vec3,
    thermal: &KitchenThermalState,
) -> ResolvedMaterial {
    let mut color = g.rgba;
    let mut metallic = 0.05f32;
    let mut roughness = 0.48f32;
    let mut emissive = 0.0f32;
    let mut style = 0.0f32;
    let mut pos = g.pos;
    let mut scale = base_scale;
    let mut visible = true;

    let nm = g.name.as_str();
    if nm == "table_top" || nm == "kitchen_counter_slab" || nm == "apartment_wood_floor" {
        style = 1.0; // Butcher-block oak grain / warm hardwood oak parquet
        roughness = if nm == "apartment_wood_floor" { 0.42 } else { 0.44 };
    } else if nm == "kitchen_backsplash" {
        style = 2.0; // Warm glazed ceramic subway tiles
        roughness = 0.24;
    } else if nm == "kitchen_floor" {
        style = 3.0; // Ceramic floor tiles
        roughness = 0.55;
    } else if nm == "apartment_floor_col" {
        visible = false; // Physics-only floor plane (visualized by wood parquet & kitchen tile boxes)
    } else if nm == "cutting_board"
        || nm == "kitchen_shelf_wood"
        || nm == "knife_block_wood"
        || nm == "tea_canister_lid_vis"
        || nm == "bed_frame_oak"
        || nm.starts_with("bed_leg_")
        || nm == "nightstand_body"
        || nm == "nightstand_drawer_face"
        || nm == "coffee_table_top"
        || nm.starts_with("laundry_hamper")
        || nm == "apt_window_sill"
        || nm.starts_with("drawer_")
        || nm.starts_with("cab_")
    {
        style = 4.0; // Rich dark walnut / warm oak furniture grain
        roughness = 0.42;
    } else if nm == "bed_mattress"
        || nm.starts_with("bed_pillow_")
        || nm == "bed_headboard"
        || nm.starts_with("sofa_")
        || nm == "bedroom_rug"
        || nm == "lounge_rug"
    {
        style = 9.0; // Woven upholstery / quilted linen fabric
        roughness = 0.88;
        metallic = 0.01;
    } else if nm == "nightstand_lamp_shade" {
        emissive = 1.65;
        roughness = 0.55;
    } else if nm == "apt_window_sky" {
        emissive = 1.30;
        roughness = 0.12;
    } else if nm == "valet_led_ring" || nm == "valet_eye_led" {
        emissive = 2.35;
        roughness = 0.18;
    } else if nm == "valet_visor" {
        metallic = 0.24;
        roughness = 0.06;
    } else if nm.starts_with("valet_") {
        metallic = if nm.contains("wheel") { 0.08 } else { 0.48 };
        roughness = if nm.contains("wheel") { 0.78 } else { 0.28 };
    } else if nm == "nightstand_coaster" || nm == "kitchen_serve_coaster" {
        style = 7.0;
        roughness = 0.22;
    } else if nm == "fridge_door_glass"
        || nm == "fridge_shelf_glass"
        || nm == "mw_door_glass"
        || nm == "mw_turntable_glass"
    {
        style = 6.0; // Fresnel translucent glass
        metallic = 0.04;
        roughness = 0.06;
    } else if nm == "fridge_interior_light" {
        emissive = 1.85;
        roughness = 0.20;
    } else if nm.starts_with("skillet_") {
        style = 8.0; // Seasoned cast-iron speckle
        metallic = 0.62;
        roughness = 0.36;
    } else if (nm.starts_with("kettle_") && !nm.contains("handle") && !nm.contains("base"))
        || nm.starts_with("sink_")
        || nm.starts_with("faucet_")
        || nm.starts_with("kitchen_hood")
        || nm.starts_with("fridge_")
        || nm == "stove_trim_frame"
        || nm.ends_with("_dial")
    {
        if nm == "kitchen_hood_light" {
            emissive = 2.4;
            roughness = 0.20;
        } else if nm.contains("handle") {
            metallic = 0.85;
            roughness = 0.24;
        } else if nm.contains("hot_lever") || nm.contains("cold_lever") || nm.contains("valve_lever") {
            metallic = 0.35;
            roughness = 0.24;
        } else {
            style = 5.0; // Brushed stainless steel
            metallic = 0.86;
            roughness = 0.22;
        }
    } else if nm == "kettle_handle_vis" || nm == "kettle_base_vis" || nm.starts_with("knife_handle_") {
        metallic = 0.14;
        roughness = 0.42;
    } else if nm == "stove_glass_plate" {
        metallic = 0.14;
        roughness = 0.08;
    } else if nm == "stove_burner_coil" {
        let p = thermal.burner_power;
        color = [0.22 + 0.78 * p, 0.05 + 0.13 * p, 0.03 * (1.0 - p), 1.0];
        emissive = 2.6 * p;
        roughness = 0.25;
    } else if nm == "stove_burner2_coil" {
        let p = thermal.burner2_power;
        color = [0.20 + 0.80 * p, 0.05 + 0.13 * p, 0.03 * (1.0 - p), 1.0];
        emissive = 2.6 * p;
        roughness = 0.25;
    } else if nm == "mw_cavity_light" {
        emissive = 1.6 * thermal.microwave_glow.max(0.35);
        roughness = 0.3;
    } else if nm == "mw_display_led" {
        emissive = 1.8;
        roughness = 0.2;
    } else if nm.starts_with("tea_cup_")
        || nm.starts_with("milk_")
        || nm.starts_with("ceramic_bowl")
        || nm.starts_with("decor_plate")
        || nm == "tea_canister_body_vis"
        || nm == "chilled_bottle_vis"
    {
        style = 7.0; // Artisan glazed ceramic / porcelain clearcoat
        roughness = 0.16;
        if nm == "tea_cup_brew_surface" {
            style = 0.0;
            if thermal.cup_liquid_level <= 0.01 {
                visible = false;
            } else {
                color = thermal.cup_liquid_rgba;
                roughness = 0.07;
                pos.z += 0.006 + thermal.cup_liquid_level * 0.044;
                scale.z = 0.002 + thermal.cup_liquid_level * 0.012;
            }
        }
    } else if nm == "green_apple_vis" {
        style = 7.0; // Fresh waxy apple sheen
        roughness = 0.22;
    } else if nm.starts_with("water_") {
        if thermal.brew_progress > 0.05
            && (g.pos - thermal.cup_vec3()).truncate().length() < 0.044
        {
            color = thermal.cup_liquid_rgba;
        }
        roughness = 0.06;
    } else if nm.contains("handle") && !nm.starts_with("kettle_") && !nm.starts_with("milk_") && !nm.starts_with("skillet_") {
        metallic = 0.82;
        roughness = 0.24;
    } else if g.geom_type == GeomType::Mesh {
        // Franka Panda satin industrial finish
        metallic = if color[0] < 0.35 { 0.45 } else { 0.12 };
        roughness = if color[0] < 0.35 { 0.36 } else { 0.26 };
    }

    ResolvedMaterial {
        color,
        metallic,
        roughness,
        emissive,
        style,
        pos,
        scale,
        visible,
    }
}
