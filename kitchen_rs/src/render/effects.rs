//! Dynamic Kitchen Visual FX: Boiling Kettle Steam, Steaming Mug Vapor, Running Faucet Water,
//! and Color-Coded Dual-Arm 3D Trajectory Overlays.

use crate::render::pipelines::{DrawItem, MeshKey, ObjectUniforms};
use crate::scene::thermodynamics::KitchenThermalState;
use glam::{Mat4, Vec3};

#[derive(Clone, Debug, Default)]
pub struct ArmVizOverlay {
    pub planned_path: Vec<Vec3>,
    pub executed_trail: Vec<Vec3>,
    pub target_pos: Option<Vec3>,
}

#[derive(Clone, Debug, Default)]
pub struct VizOverlay {
    pub left: ArmVizOverlay,
    pub right: ArmVizOverlay,
    pub valet_path: Vec<Vec3>,
    pub valet_base_xy: [f32; 2],
}

fn push_steam_plume(
    items: &mut Vec<DrawItem>,
    origin: Vec3,
    z_start: f32,
    height_m: f32,
    intensity: f32,
    t: f32,
    n_puffs: usize,
) {
    for i in 0..n_puffs {
        let phase = (t * 0.65 + (i as f32) / (n_puffs as f32)).fract();
        let angle = (i as f32) * 2.39996 + t * 0.8;
        let drift = 0.016 * phase;
        let p = origin
            + Vec3::new(
                drift * angle.cos(),
                drift * angle.sin(),
                z_start + phase * height_m,
            );
        let rad = 0.010 + 0.020 * phase;
        let alpha = (1.0 - phase) * (phase * 4.0).min(1.0) * 0.48 * intensity;
        let model = Mat4::from_translation(p) * Mat4::from_scale(Vec3::splat(rad));
        items.push(DrawItem {
            mesh_key: MeshKey::Sphere,
            uniforms: ObjectUniforms {
                model: model.to_cols_array_2d(),
                normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: [0.96, 0.98, 1.0, alpha],
                pbr_params: [0.0, 0.95, 0.32 * intensity, 0.0],
            },
            world_pos: p.to_array(),
            cast_shadow: false,
            include_in_depth: false,
            is_transparent: true,
        });
    }
}

fn push_faucet_stream(items: &mut Vec<DrawItem>, thermal: &KitchenThermalState, t: f32) {
    if thermal.faucet_flow <= 0.05 {
        return;
    }
    let spout = Vec3::from_array(thermal.faucet_spout_pos);
    let n_drops = 12usize;
    for i in 0..n_drops {
        let phase = (t * 2.4 + (i as f32) / (n_drops as f32)).fract();
        let z_drop = phase * phase * 0.145;
        let p = Vec3::new(spout.x, spout.y, (spout.z - z_drop).max(0.012));
        let rad = 0.0045 + 0.0025 * thermal.faucet_flow;
        let model = Mat4::from_translation(p) * Mat4::from_scale(Vec3::new(rad, rad, rad * 1.9));
        items.push(DrawItem {
            mesh_key: MeshKey::Sphere,
            uniforms: ObjectUniforms {
                model: model.to_cols_array_2d(),
                normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: [0.34, 0.78, 0.98, 0.78 * thermal.faucet_flow],
                pbr_params: [0.05, 0.08, 0.18, 0.0],
            },
            world_pos: p.to_array(),
            cast_shadow: false,
            include_in_depth: false,
            is_transparent: true,
        });
    }
}

fn push_arm_ribbon(
    items: &mut Vec<DrawItem>,
    arm_viz: &ArmVizOverlay,
    plan_rgba: [f32; 4],
    trail_rgba: [f32; 4],
) {
    for pt in arm_viz.planned_path.iter().take(36) {
        let model = Mat4::from_translation(*pt) * Mat4::from_scale(Vec3::splat(0.0045));
        items.push(DrawItem {
            mesh_key: MeshKey::Sphere,
            uniforms: ObjectUniforms {
                model: model.to_cols_array_2d(),
                normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: plan_rgba,
                pbr_params: [0.0, 0.3, 0.85, 0.0],
            },
            world_pos: pt.to_array(),
            cast_shadow: false,
            include_in_depth: false,
            is_transparent: true,
        });
    }
    for pt in arm_viz.executed_trail.iter().rev().take(44) {
        let model = Mat4::from_translation(*pt) * Mat4::from_scale(Vec3::splat(0.0034));
        items.push(DrawItem {
            mesh_key: MeshKey::Sphere,
            uniforms: ObjectUniforms {
                model: model.to_cols_array_2d(),
                normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                base_color: trail_rgba,
                pbr_params: [0.0, 0.3, 0.65, 0.0],
            },
            world_pos: pt.to_array(),
            cast_shadow: false,
            include_in_depth: false,
            is_transparent: true,
        });
    }
}

pub fn append_dynamic_effects(
    items: &mut Vec<DrawItem>,
    thermal: &KitchenThermalState,
    viz: Option<&VizOverlay>,
    t: f32,
) {
    if thermal.steam_intensity > 0.08 {
        push_steam_plume(items, thermal.kettle_vec3(), 0.088, 0.19, thermal.steam_intensity, t, 10);
    }
    if thermal.cup_steam_intensity > 0.08 {
        push_steam_plume(items, thermal.cup_vec3(), 0.078, 0.13, thermal.cup_steam_intensity, t + 0.37, 6);
    }
    push_faucet_stream(items, thermal, t);

    if let Some(v) = viz {
        // Left Arm: cyan planned / mint executed; Right Arm: amber planned / gold executed
        push_arm_ribbon(items, &v.left, [0.08, 0.88, 1.0, 0.86], [0.22, 0.96, 0.56, 0.78]);
        push_arm_ribbon(items, &v.right, [1.0, 0.62, 0.12, 0.86], [1.0, 0.86, 0.24, 0.78]);
        // Mobile Valet A* studio floor navigation ribbon
        for seg in v.valet_path.windows(2) {
            let a = seg[0];
            let b = seg[1];
            let steps = (((b - a).length() / 0.10).ceil() as usize).clamp(1, 20);
            for k in 0..=steps {
                let p = a.lerp(b, (k as f32) / (steps as f32));
                let model = Mat4::from_translation(p) * Mat4::from_scale(Vec3::new(0.022, 0.022, 0.006));
                items.push(DrawItem {
                    mesh_key: MeshKey::Cylinder,
                    uniforms: ObjectUniforms {
                        model: model.to_cols_array_2d(),
                        normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                        base_color: [0.10, 0.92, 0.84, 0.76],
                        pbr_params: [0.0, 0.3, 1.15, 0.0],
                    },
                    world_pos: p.to_array(),
                    cast_shadow: false,
                    include_in_depth: false,
                    is_transparent: true,
                });
            }
        }
    }
}
