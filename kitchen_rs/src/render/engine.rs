//! Native Apple Metal PBR Renderer (`wgpu`) with 2048x2048 Soft PCF Shadows,
//! Dynamic Induction Glow, Animated Boiling Steam Particles, 3D Trajectory Ribbons,
//! and Sub-2ms Offscreen GPU RGB-D Camera Readback.

use crate::physics::mujoco::{CameraPose, GeomSnapshot, GeomType, RawMeshData};
use crate::render::camera::mujoco_camera_view_proj;
use crate::render::mesh::{
    GpuMesh, Vertex, unit_box_vertices, unit_cylinder_vertices, unit_plane_vertices,
    unit_sphere_vertices,
};
use crate::scene::tea_thermodynamics::KitchenThermalState;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3, Vec4};

const SHADOW_MAP_SIZE: u32 = 2048;
const MAX_DRAW_OBJECTS: usize = 512;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    key_light_dir: [f32; 4],
    burner_pos_power: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectUniforms {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    pbr_params: [f32; 4],
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct RgbdFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,              // H * W * 3 sRGB
    pub depth_m: Vec<f32>,         // H * W linear camera optical depth (m)
    pub points_world: Vec<[f64; 3]>,
    pub valid_mask: Vec<bool>,
    pub cam: CameraPose,
}

#[derive(Clone, Debug)]
pub struct VizOverlay {
    pub planned_path: Vec<Vec3>,
    pub executed_trail: Vec<Vec3>,
    pub target_pos: Option<Vec3>,
}

impl Default for VizOverlay {
    fn default() -> Self {
        Self {
            planned_path: Vec::new(),
            executed_trail: Vec::new(),
            target_pos: None,
        }
    }
}

struct DrawItem {
    mesh_key: MeshKey,
    uniforms: ObjectUniforms,
    cast_shadow: bool,
    include_in_depth: bool,
}

#[derive(Clone, Copy)]
enum MeshKey {
    Box,
    Cylinder,
    Sphere,
    Plane,
    Compiled(usize),
}

pub struct KitchenRenderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface_format: wgpu::TextureFormat,

    scene_buf: wgpu::Buffer,
    obj_buf: wgpu::Buffer,
    obj_stride: u64,

    scene_bg: wgpu::BindGroup,
    shadow_scene_bg: wgpu::BindGroup,
    obj_bg: wgpu::BindGroup,

    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    depth_pipeline: wgpu::RenderPipeline,

    box_mesh: GpuMesh,
    cyl_mesh: GpuMesh,
    sph_mesh: GpuMesh,
    plane_mesh: GpuMesh,
    compiled_meshes: Vec<GpuMesh>,

    window_depth_tex: Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
    offscreen_cache: Option<OffscreenTargets>,
    steam_time_s: f32,
}

struct OffscreenTargets {
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_z_tex: wgpu::Texture,
    depth_z_view: wgpu::TextureView,
    linear_depth_tex: wgpu::Texture,
    linear_depth_view: wgpu::TextureView,
    color_readback: wgpu::Buffer,
    depth_readback: wgpu::Buffer,
    color_bytes_per_row: u32,
    depth_bytes_per_row: u32,
}

impl KitchenRenderer {
    pub fn new_headless(raw_meshes: &[RawMeshData]) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("KitchenMetalDevice"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            default_queue: wgpu::QueueDescriptor::default(),
        }))?;
        Self::from_device(device, queue, wgpu::TextureFormat::Rgba8Unorm, raw_meshes)
    }

    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        raw_meshes: &[RawMeshData],
    ) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("KitchenPBRShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pbr.wgsl").into()),
        });

        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let raw_obj_sz = std::mem::size_of::<ObjectUniforms>() as u64;
        let obj_stride = ((raw_obj_sz + align - 1) / align) * align;

        let scene_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SceneUniforms"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let obj_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ObjectUniformsDynamic"),
            size: obj_stride * (MAX_DRAW_OBJECTS as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ShadowMap2048"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ShadowPCF"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SceneBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let shadow_scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowSceneBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let obj_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ObjBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(raw_obj_sz),
                },
                count: None,
            }],
        });

        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SceneBG"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let shadow_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ShadowSceneBG"),
            layout: &shadow_scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_buf.as_entire_binding(),
            }],
        });

        let obj_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ObjBG"),
            layout: &obj_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &obj_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(raw_obj_sz),
                }),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("KitchenPipelineLayout"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&obj_bgl)],
            immediate_size: 0,
        });

        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowPipelineLayout"),
            bind_group_layouts: &[Some(&shadow_scene_bgl), Some(&obj_bgl)],
            immediate_size: 0,
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ShadowPipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(Vertex::desc())],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front), // Front-face culling cuts shadow acne
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MainPBRPipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(Vertex::desc())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("LinearDepthPipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(Vertex::desc())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_depth"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let box_mesh = GpuMesh::from_vertices(&device, "UnitBox", &unit_box_vertices());
        let cyl_mesh = GpuMesh::from_vertices(&device, "UnitCyl", &unit_cylinder_vertices(24));
        let sph_mesh = GpuMesh::from_vertices(&device, "UnitSph", &unit_sphere_vertices(12, 20));
        let plane_mesh = GpuMesh::from_vertices(&device, "UnitPlane", &unit_plane_vertices());
        let compiled_meshes = raw_meshes
            .iter()
            .enumerate()
            .map(|(i, rm)| GpuMesh::from_raw_p3_n3(&device, &format!("MjMesh_{i}"), &rm.vertices_p3_n3))
            .collect();

        Ok(Self {
            device,
            queue,
            surface_format,
            scene_buf,
            obj_buf,
            obj_stride,
            scene_bg,
            shadow_scene_bg,
            obj_bg,
            _shadow_tex: shadow_tex,
            shadow_view,
            shadow_pipeline,
            main_pipeline,
            depth_pipeline,
            box_mesh,
            cyl_mesh,
            sph_mesh,
            plane_mesh,
            compiled_meshes,
            window_depth_tex: None,
            offscreen_cache: None,
            steam_time_s: 0.0,
        })
    }

    fn build_draw_list(
        &mut self,
        geoms: &[GeomSnapshot],
        thermal: &KitchenThermalState,
        viz: Option<&VizOverlay>,
        dt_vis: f32,
        include_steam_and_viz: bool,
    ) -> Vec<DrawItem> {
        self.steam_time_s += dt_vis;
        let mut items = Vec::with_capacity(geoms.len() + 48);

        for g in geoms {
            // Skip Panda collision hulls (group 3) so only crisp high-res OBJ visuals render!
            if g.group == 3 {
                continue;
            }
            // Hide physics plane in visual pass (we render the thick oak countertop slab instead)
            if g.geom_type == GeomType::Plane {
                // Keep in depth for exact table z=0, draw subtly flush
            }
            let (mesh_key, scale) = match g.geom_type {
                GeomType::Box => (MeshKey::Box, g.size),
                GeomType::Cylinder => (MeshKey::Cylinder, Vec3::new(g.size.x, g.size.x, g.size.y)),
                GeomType::Sphere => (MeshKey::Sphere, Vec3::splat(g.size.x)),
                GeomType::Capsule => (
                    MeshKey::Cylinder,
                    Vec3::new(g.size.x, g.size.x, g.size.y + g.size.x * 0.6),
                ),
                GeomType::Plane => (MeshKey::Plane, Vec3::new(0.52, 0.68, 1.0)),
                GeomType::Mesh => {
                    if g.dataid >= 0 && (g.dataid as usize) < self.compiled_meshes.len() {
                        (MeshKey::Compiled(g.dataid as usize), Vec3::ONE)
                    } else {
                        continue;
                    }
                }
                GeomType::Other => continue,
            };

            let mut color = g.rgba;
            let mut metallic = 0.05f32;
            let mut roughness = 0.48f32;
            let mut emissive = 0.0f32;
            let mut style = 0.0f32;
            let mut pos = g.pos;
            let mut scale_eff = scale;

            let nm = g.name.as_str();
            if nm == "table_top" || nm == "kitchen_counter_slab" || nm == "cutting_board" {
                style = 1.0; // Butcher-block oak grain!
                roughness = 0.44;
                if nm == "table_top" {
                    pos = Vec3::new(0.40, 0.0, 0.0);
                }
            } else if nm == "kitchen_backsplash" {
                style = 2.0; // Subway ceramic tiles!
                roughness = 0.28;
            } else if nm == "kitchen_floor" {
                style = 3.0;
                roughness = 0.55;
            } else if (nm.starts_with("kettle_") && !nm.contains("handle"))
                || nm.starts_with("sink_")
                || nm.starts_with("faucet_")
                || nm.starts_with("kitchen_hood")
                || nm == "stove_knob_dial"
            {
                metallic = 0.86;
                roughness = 0.22;
            } else if nm == "stove_glass_plate" {
                metallic = 0.12;
                roughness = 0.10;
            } else if nm == "stove_burner_coil" {
                let p = thermal.burner_power;
                color = [
                    0.24 + 0.76 * p,
                    0.05 + 0.14 * p,
                    0.03 * (1.0 - p),
                    1.0,
                ];
                emissive = 2.6 * p;
                roughness = 0.25;
            } else if nm.starts_with("tea_cup_") || nm.starts_with("milk_") {
                roughness = 0.16;
                if nm == "tea_cup_brew_surface" {
                    if thermal.cup_liquid_level <= 0.01 {
                        continue;
                    }
                    color = thermal.cup_liquid_rgba;
                    roughness = 0.08;
                    pos.z += 0.004 + thermal.cup_liquid_level * 0.036;
                    scale_eff.z = 0.002 + thermal.cup_liquid_level * 0.012;
                }
            } else if nm.starts_with("water_") {
                if thermal.brew_progress > 0.05
                    && (g.pos - thermal.cup_pos).truncate().length() < 0.042
                {
                    color = thermal.cup_liquid_rgba;
                }
                roughness = 0.08;
            } else if nm.contains("handle") && !nm.starts_with("kettle_") {
                metallic = 0.78;
                roughness = 0.26;
            } else if g.geom_type == GeomType::Mesh {
                // Franka Panda satin industrial finish
                metallic = if color[0] < 0.35 { 0.45 } else { 0.12 };
                roughness = if color[0] < 0.35 { 0.36 } else { 0.28 };
            }

            let rot4 = Mat4::from_mat3(g.rot);
            let model = Mat4::from_translation(pos) * rot4 * Mat4::from_scale(scale_eff);
            let normal_m3 = Mat3::from_mat4(model).inverse().transpose();
            let normal_mat = Mat4::from_mat3(normal_m3);

            items.push(DrawItem {
                mesh_key,
                uniforms: ObjectUniforms {
                    model: model.to_cols_array_2d(),
                    normal_mat: normal_mat.to_cols_array_2d(),
                    base_color: color,
                    pbr_params: [metallic, roughness, emissive, style],
                },
                cast_shadow: g.geom_type != GeomType::Plane && nm != "kitchen_floor",
                include_in_depth: nm != "kitchen_counter_slab",
            });
        }

        // Animated translucent boiling steam plumes rising from kettle & hot tea cup!
        if include_steam_and_viz && thermal.steam_intensity > 0.08 {
            let t = self.steam_time_s;
            let n_puffs = 10usize;
            for i in 0..n_puffs {
                let phase = (t * 0.65 + (i as f32) / (n_puffs as f32)).fract();
                let angle = (i as f32) * 2.39996 + t * 0.8;
                let drift = 0.016 * phase;
                let p = thermal.kettle_pos
                    + Vec3::new(
                        drift * angle.cos(),
                        drift * angle.sin(),
                        0.088 + phase * 0.19,
                    );
                let rad = 0.011 + 0.022 * phase;
                let alpha = (1.0 - phase) * (phase * 4.0).min(1.0) * 0.52 * thermal.steam_intensity;
                let model = Mat4::from_translation(p) * Mat4::from_scale(Vec3::splat(rad));
                items.push(DrawItem {
                    mesh_key: MeshKey::Sphere,
                    uniforms: ObjectUniforms {
                        model: model.to_cols_array_2d(),
                        normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                        base_color: [0.96, 0.98, 1.0, alpha],
                        pbr_params: [0.0, 0.95, 0.35 * thermal.steam_intensity, 0.0],
                    },
                    cast_shadow: false,
                    include_in_depth: false,
                });
            }
        }

        // Live 3D Trajectory Overlays (cyan planned path, mint executed trail)
        if include_steam_and_viz {
            if let Some(v) = viz {
                for pt in v.planned_path.iter().take(40) {
                    let model = Mat4::from_translation(*pt) * Mat4::from_scale(Vec3::splat(0.0045));
                    items.push(DrawItem {
                        mesh_key: MeshKey::Sphere,
                        uniforms: ObjectUniforms {
                            model: model.to_cols_array_2d(),
                            normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                            base_color: [0.08, 0.88, 1.0, 0.88],
                            pbr_params: [0.0, 0.3, 0.9, 0.0],
                        },
                        cast_shadow: false,
                        include_in_depth: false,
                    });
                }
                for pt in v.executed_trail.iter().rev().take(48) {
                    let model = Mat4::from_translation(*pt) * Mat4::from_scale(Vec3::splat(0.0036));
                    items.push(DrawItem {
                        mesh_key: MeshKey::Sphere,
                        uniforms: ObjectUniforms {
                            model: model.to_cols_array_2d(),
                            normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                            base_color: [0.22, 0.96, 0.56, 0.80],
                            pbr_params: [0.0, 0.3, 0.7, 0.0],
                        },
                        cast_shadow: false,
                        include_in_depth: false,
                    });
                }
                if let Some(tp) = v.target_pos {
                    let model = Mat4::from_translation(tp) * Mat4::from_scale(Vec3::splat(0.009));
                    items.push(DrawItem {
                        mesh_key: MeshKey::Sphere,
                        uniforms: ObjectUniforms {
                            model: model.to_cols_array_2d(),
                            normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                            base_color: [1.0, 0.78, 0.12, 0.92],
                            pbr_params: [0.0, 0.2, 1.2, 0.0],
                        },
                        cast_shadow: false,
                        include_in_depth: false,
                    });
                }
            }
        }

        items.truncate(MAX_DRAW_OBJECTS);
        items
    }

    fn upload_uniforms(
        &self,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        thermal: &KitchenThermalState,
        items: &[DrawItem],
    ) {
        let light_pos = Vec3::new(0.18, -0.58, 1.55);
        let light_target = Vec3::new(0.46, 0.0, 0.04);
        let light_dir = (light_pos - light_target).normalize();
        let light_view = crate::render::camera::look_at_rh(light_pos, light_target, Vec3::Z);
        let light_proj = crate::render::camera::orthographic_rh(-1.15, 1.15, -1.15, 1.15, 0.20, 3.6);
        let light_vp = light_proj * light_view;

        let scene_u = SceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            cam_pos: Vec4::from((cam_pos, 1.0)).to_array(),
            cam_fwd: Vec4::from((cam_fwd, 0.0)).to_array(),
            key_light_dir: Vec4::from((light_dir, 0.0)).to_array(),
            burner_pos_power: [0.45, -0.24, 0.012, thermal.burner_power],
        };
        self.queue.write_buffer(&self.scene_buf, 0, bytemuck::bytes_of(&scene_u));

        let mut staging = vec![0u8; (self.obj_stride as usize) * items.len().max(1)];
        let obj_sz = std::mem::size_of::<ObjectUniforms>();
        for (i, item) in items.iter().enumerate() {
            let off = i * (self.obj_stride as usize);
            staging[off..off + obj_sz].copy_from_slice(bytemuck::bytes_of(&item.uniforms));
        }
        if !items.is_empty() {
            self.queue.write_buffer(&self.obj_buf, 0, &staging);
        }
    }

    fn mesh_for(&self, key: MeshKey) -> &GpuMesh {
        match key {
            MeshKey::Box => &self.box_mesh,
            MeshKey::Cylinder => &self.cyl_mesh,
            MeshKey::Sphere => &self.sph_mesh,
            MeshKey::Plane => &self.plane_mesh,
            MeshKey::Compiled(id) => &self.compiled_meshes[id],
        }
    }

    fn encode_shadow_pass(&self, encoder: &mut wgpu::CommandEncoder, items: &[DrawItem]) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ShadowPass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, &self.shadow_scene_bg, &[]);
        for (i, item) in items.iter().enumerate() {
            if !item.cast_shadow {
                continue;
            }
            let mesh = self.mesh_for(item.mesh_key);
            if mesh.vertex_count == 0 {
                continue;
            }
            let offset = (i as u32) * (self.obj_stride as u32);
            pass.set_bind_group(1, &self.obj_bg, &[offset]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.draw(0..mesh.vertex_count, 0..1);
        }
    }

    fn encode_color_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        items: &[DrawItem],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("MainPBRPass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.11,
                        g: 0.13,
                        b: 0.16,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, &self.scene_bg, &[]);
        for (i, item) in items.iter().enumerate() {
            let mesh = self.mesh_for(item.mesh_key);
            if mesh.vertex_count == 0 {
                continue;
            }
            let offset = (i as u32) * (self.obj_stride as u32);
            pass.set_bind_group(1, &self.obj_bg, &[offset]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.draw(0..mesh.vertex_count, 0..1);
        }
    }

    fn encode_linear_depth_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        linear_depth_view: &wgpu::TextureView,
        depth_z_view: &wgpu::TextureView,
        items: &[DrawItem],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("LinearDepthPass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: linear_depth_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_z_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.depth_pipeline);
        pass.set_bind_group(0, &self.scene_bg, &[]);
        for (i, item) in items.iter().enumerate() {
            if !item.include_in_depth {
                continue;
            }
            let mesh = self.mesh_for(item.mesh_key);
            if mesh.vertex_count == 0 {
                continue;
            }
            let offset = (i as u32) * (self.obj_stride as u32);
            pass.set_bind_group(1, &self.obj_bg, &[offset]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.draw(0..mesh.vertex_count, 0..1);
        }
    }

    /// Render a live frame into a window swapchain view (60-120 FPS on Apple M4 Metal!).
    pub fn render_to_view(
        &mut self,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        geoms: &[GeomSnapshot],
        thermal: &KitchenThermalState,
        viz: Option<&VizOverlay>,
        dt_vis: f32,
    ) {
        let need_depth = match &self.window_depth_tex {
            Some((w, h, _, _)) => *w != width || *h != height,
            None => true,
        };
        if need_depth {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("WindowDepth"),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.window_depth_tex = Some((width, height, tex, view));
        }

        let items = self.build_draw_list(geoms, thermal, viz, dt_vis, true);
        self.upload_uniforms(view_proj, cam_pos, cam_fwd, thermal, &items);

        let depth_view = &self.window_depth_tex.as_ref().unwrap().3;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("WindowFrameEncoder"),
        });
        self.encode_shadow_pass(&mut encoder, &items);
        self.encode_color_pass(&mut encoder, target_view, depth_view, &items);
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn ensure_offscreen_targets(&mut self, width: u32, height: u32) {
        let reuse = self
            .offscreen_cache
            .as_ref()
            .is_some_and(|t| t.width == width && t.height == height);
        if reuse {
            return;
        }
        let align256 = |bytes: u32| -> u32 { ((bytes + 255) / 256) * 256 };
        let color_bpr = align256(width * 4);
        let depth_bpr = align256(width * 4);
        let ext = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("OffscreenRGB"),
            size: ext,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());
        let depth_z_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("OffscreenDepthZ"),
            size: ext,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let depth_z_view = depth_z_tex.create_view(&Default::default());
        let linear_depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("OffscreenLinearDepth"),
            size: ext,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let linear_depth_view = linear_depth_tex.create_view(&Default::default());
        let color_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ColorReadback"),
            size: (color_bpr * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let depth_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DepthReadback"),
            size: (depth_bpr * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.offscreen_cache = Some(OffscreenTargets {
            width,
            height,
            color_tex,
            color_view,
            _depth_z_tex: depth_z_tex,
            depth_z_view,
            linear_depth_tex,
            linear_depth_view,
            color_readback,
            depth_readback,
            color_bytes_per_row: color_bpr,
            depth_bytes_per_row: depth_bpr,
        });
    }

    /// Capture calibrated PBR RGB + exact linear metric depth + world 3D point cloud on Metal GPU (~1-2 ms!).
    pub fn capture_rgbd(
        &mut self,
        cam: &CameraPose,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        thermal: &KitchenThermalState,
        include_steam: bool,
    ) -> Result<RgbdFrame> {
        let aspect = (width as f32) / (height.max(1) as f32);
        let (vp, eye, fwd) = mujoco_camera_view_proj(cam, aspect);
        self.capture_rgbd_raw(vp, eye, fwd, cam.clone(), width, height, geoms, thermal, include_steam)
    }

    /// Capture arbitrary orbit camera RGB image (e.g. for preview PNGs / demo video frames).
    pub fn capture_rgb_from_view(
        &mut self,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        thermal: &KitchenThermalState,
    ) -> Result<Vec<u8>> {
        let dummy_cam = CameraPose {
            pos: cam_pos,
            rot: Mat3::IDENTITY,
            fovy_deg: 44.0,
        };
        let frame = self.capture_rgbd_raw(
            view_proj,
            cam_pos,
            cam_fwd,
            dummy_cam,
            width,
            height,
            geoms,
            thermal,
            true,
        )?;
        Ok(frame.rgb)
    }

    fn capture_rgbd_raw(
        &mut self,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam: CameraPose,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        thermal: &KitchenThermalState,
        include_steam: bool,
    ) -> Result<RgbdFrame> {
        self.ensure_offscreen_targets(width, height);
        let items = self.build_draw_list(geoms, thermal, None, 0.0, include_steam);
        self.upload_uniforms(view_proj, cam_pos, cam_fwd, thermal, &items);

        let targets = self.offscreen_cache.as_ref().unwrap();
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("OffscreenRGBDEncoder"),
        });
        self.encode_shadow_pass(&mut encoder, &items);
        self.encode_color_pass(&mut encoder, &targets.color_view, &targets.depth_z_view, &items);
        self.encode_linear_depth_pass(
            &mut encoder,
            &targets.linear_depth_view,
            &targets.depth_z_view,
            &items,
        );

        let ext = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.color_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.color_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            ext,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.linear_depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.depth_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.depth_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            ext,
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let c_slice = targets.color_readback.slice(..);
        let d_slice = targets.depth_readback.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        c_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        d_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv()??;
        rx2.recv()??;

        let is_bgra = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let c_view = c_slice.get_mapped_range()?;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for row in 0..height {
            let start = (row * targets.color_bytes_per_row) as usize;
            let row_bytes = &c_view[start..start + (width * 4) as usize];
            for px in row_bytes.chunks_exact(4) {
                if is_bgra {
                    rgb.push(px[2]);
                    rgb.push(px[1]);
                    rgb.push(px[0]);
                } else {
                    rgb.push(px[0]);
                    rgb.push(px[1]);
                    rgb.push(px[2]);
                }
            }
        }
        drop(c_view);
        targets.color_readback.unmap();

        let d_view = d_slice.get_mapped_range()?;
        let mut depth_m = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            let start = (row * targets.depth_bytes_per_row) as usize;
            let row_bytes = &d_view[start..start + (width * 4) as usize];
            for px in row_bytes.chunks_exact(4) {
                depth_m.push(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
            }
        }
        drop(d_view);
        targets.depth_readback.unmap();

        // Unproject metric linear depth into robot-base world 3D point cloud
        let half_h = (0.5 * cam.fovy_deg.to_radians()).tan();
        let half_w = half_h * (width as f32 / height.max(1) as f32);
        let mut points_world = Vec::with_capacity((width * height) as usize);
        let mut valid_mask = Vec::with_capacity((width * height) as usize);
        for v in 0..height {
            let vn = ((v as f32 + 0.5) / height as f32) - 0.5;
            let y_cam_unit = -2.0 * half_h * vn;
            for u in 0..width {
                let un = ((u as f32 + 0.5) / width as f32) - 0.5;
                let x_cam_unit = 2.0 * half_w * un;
                let z = depth_m[(v * width + u) as usize];
                if z > 0.05 && z < 4.5 {
                    let p_cam = Vec3::new(x_cam_unit * z, y_cam_unit * z, -z);
                    let pw = cam.pos + cam.rot * p_cam;
                    points_world.push([pw.x as f64, pw.y as f64, pw.z as f64]);
                    valid_mask.push(true);
                } else {
                    points_world.push([0.0, 0.0, 0.0]);
                    valid_mask.push(false);
                }
            }
        }

        Ok(RgbdFrame {
            width,
            height,
            rgb,
            depth_m,
            points_world,
            valid_mask,
            cam,
        })
    }
}
