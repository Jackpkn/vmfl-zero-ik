//! Slim Apple Metal PBR + 2048x2048 Soft Shadow + Linear Depth RGB-D Renderer Orchestrator.

use crate::deformable::mesh::DeformableRenderMesh;
use crate::physics::types::{CameraPose, GeomSnapshot, GeomType, RawMeshData};
use crate::render::camera::{look_at_rh, mujoco_camera_view_proj, orthographic_rh};
use crate::render::effects::{VizOverlay, append_dynamic_effects};
use crate::render::materials::resolve_geom_material;
use crate::render::mesh::{
    GpuMesh, unit_box_vertices, unit_cylinder_vertices, unit_plane_vertices, unit_sphere_vertices,
};
use crate::render::pipelines::{
    DrawItem, KitchenPipelines, MAX_DRAW_OBJECTS, MeshKey, ObjectUniforms, OffscreenTargets,
    SceneUniforms,
};
use crate::scene::thermodynamics::KitchenThermalState;
use anyhow::Result;
use glam::{Mat3, Mat4, Vec3, Vec4};

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct RgbdFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub depth_m: Vec<f32>,
    pub points_world: Vec<[f64; 3]>,
    pub valid_mask: Vec<bool>,
    pub cam: CameraPose,
}

pub struct KitchenRenderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface_format: wgpu::TextureFormat,

    pipes: KitchenPipelines,
    box_mesh: GpuMesh,
    cyl_mesh: GpuMesh,
    sph_mesh: GpuMesh,
    plane_mesh: GpuMesh,
    compiled_meshes: Vec<GpuMesh>,
    dynamic_meshes: Vec<GpuMesh>,

    window_depth_tex: Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
    offscreen_cache: Option<OffscreenTargets>,
    fx_time_s: f32,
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
        let pipes = KitchenPipelines::build(&device, surface_format);
        let box_mesh = GpuMesh::from_vertices(&device, "UnitBox", &unit_box_vertices());
        let cyl_mesh = GpuMesh::from_vertices(&device, "UnitCyl", &unit_cylinder_vertices(28));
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
            pipes,
            box_mesh,
            cyl_mesh,
            sph_mesh,
            plane_mesh,
            compiled_meshes,
            dynamic_meshes: Vec::new(),
            window_depth_tex: None,
            offscreen_cache: None,
            fx_time_s: 0.0,
        })
    }

    fn build_draw_list(
        &mut self,
        cam_pos: Vec3,
        geoms: &[GeomSnapshot],
        deformables: &[DeformableRenderMesh],
        thermal: &KitchenThermalState,
        viz: Option<&VizOverlay>,
        dt_vis: f32,
        include_fx: bool,
    ) -> Vec<DrawItem> {
        self.fx_time_s += dt_vis;
        self.dynamic_meshes.clear();
        for (idx, dm) in deformables.iter().enumerate() {
            self.dynamic_meshes.push(GpuMesh::from_raw_p3_n3(
                &self.device,
                &format!("Deformable_{idx}"),
                &dm.vertices_p3_n3,
            ));
        }

        let mut items = Vec::with_capacity(geoms.len() + deformables.len() + 96);

        for g in geoms {
            if g.group == 3 {
                continue;
            }
            let (mesh_key, base_scale) = match g.geom_type {
                GeomType::Box => (MeshKey::Box, g.size),
                GeomType::Cylinder => (MeshKey::Cylinder, Vec3::new(g.size.x, g.size.x, g.size.y)),
                GeomType::Sphere => (MeshKey::Sphere, Vec3::splat(g.size.x)),
                GeomType::Capsule => (
                    MeshKey::Cylinder,
                    Vec3::new(g.size.x, g.size.x, g.size.y + g.size.x * 0.6),
                ),
                GeomType::Plane => (MeshKey::Plane, Vec3::new(0.54, 0.76, 1.0)),
                GeomType::Mesh => {
                    if g.dataid >= 0 && (g.dataid as usize) < self.compiled_meshes.len() {
                        (MeshKey::Compiled(g.dataid as usize), Vec3::ONE)
                    } else {
                        continue;
                    }
                }
                GeomType::Other => continue,
            };

            let mat = resolve_geom_material(g, base_scale, thermal);
            if !mat.visible {
                continue;
            }
            let is_glass = mat.style > 5.5 && mat.style < 6.5;
            let is_transparent = is_glass || mat.color[3] < 0.96;
            let model = Mat4::from_translation(mat.pos) * Mat4::from_mat3(g.rot) * Mat4::from_scale(mat.scale);
            let normal_mat = Mat4::from_mat3(Mat3::from_mat4(model).inverse().transpose());
            items.push(DrawItem {
                mesh_key,
                uniforms: ObjectUniforms {
                    model: model.to_cols_array_2d(),
                    normal_mat: normal_mat.to_cols_array_2d(),
                    base_color: mat.color,
                    pbr_params: [mat.metallic, mat.roughness, mat.emissive, mat.style],
                },
                world_pos: mat.pos.to_array(),
                cast_shadow: !is_transparent
                    && g.geom_type != GeomType::Plane
                    && g.name != "kitchen_floor"
                    && g.name != "apartment_wood_floor"
                    && !g.name.ends_with("_rug"),
                include_in_depth: !is_glass && g.name != "kitchen_counter_slab",
                is_transparent,
            });
        }

        for (idx, dm) in deformables.iter().enumerate() {
            items.push(DrawItem {
                mesh_key: MeshKey::Dynamic(idx),
                uniforms: ObjectUniforms {
                    model: Mat4::IDENTITY.to_cols_array_2d(),
                    normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                    base_color: dm.base_color,
                    pbr_params: [dm.metallic, dm.roughness, 0.0, dm.style],
                },
                world_pos: [0.0, 0.0, 0.0],
                cast_shadow: true,
                include_in_depth: true,
                is_transparent: false,
            });
        }

        if include_fx {
            append_dynamic_effects(&mut items, thermal, viz, self.fx_time_s);
        }
        // Order opaque items first, then transparent glass/steam/FX sorted back-to-front!
        items.sort_by(|a, b| {
            a.is_transparent.cmp(&b.is_transparent).then_with(|| {
                if a.is_transparent {
                    let da = (Vec3::from_array(a.world_pos) - cam_pos).length_squared();
                    let db = (Vec3::from_array(b.world_pos) - cam_pos).length_squared();
                    db.total_cmp(&da)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
        });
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
        let light_pos = Vec3::new(-0.78, -0.95, 3.25);
        let light_target = Vec3::new(-0.88, 0.16, -0.35);
        let light_dir = (light_pos - light_target).normalize();
        let light_vp = orthographic_rh(-3.15, 3.15, -3.15, 3.15, 0.40, 7.8)
            * look_at_rh(light_pos, light_target, Vec3::Z);

        let b1 = thermal.burner1_pos;
        let scene_u = SceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            cam_pos: Vec4::from((cam_pos, 1.0)).to_array(),
            cam_fwd: Vec4::from((cam_fwd, 0.0)).to_array(),
            key_light_dir: Vec4::from((light_dir, 0.0)).to_array(),
            burner_pos_power: [b1[0], b1[1], b1[2], thermal.burner_power],
        };
        self.queue.write_buffer(&self.pipes.scene_buf, 0, bytemuck::bytes_of(&scene_u));

        let stride = self.pipes.obj_stride as usize;
        let obj_sz = std::mem::size_of::<ObjectUniforms>();
        let mut staging = vec![0u8; stride * items.len().max(1)];
        for (i, item) in items.iter().enumerate() {
            let off = i * stride;
            staging[off..off + obj_sz].copy_from_slice(bytemuck::bytes_of(&item.uniforms));
        }
        if !items.is_empty() {
            self.queue.write_buffer(&self.pipes.obj_buf, 0, &staging);
        }
    }

    fn mesh_for(&self, key: MeshKey) -> &GpuMesh {
        match key {
            MeshKey::Box => &self.box_mesh,
            MeshKey::Cylinder => &self.cyl_mesh,
            MeshKey::Sphere => &self.sph_mesh,
            MeshKey::Plane => &self.plane_mesh,
            MeshKey::Compiled(id) => &self.compiled_meshes[id],
            MeshKey::Dynamic(id) => &self.dynamic_meshes[id],
        }
    }

    fn draw_items<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, items: &[DrawItem], filter: impl Fn(&DrawItem) -> bool) {
        let stride = self.pipes.obj_stride as u32;
        for (i, item) in items.iter().enumerate() {
            if !filter(item) {
                continue;
            }
            let mesh = self.mesh_for(item.mesh_key);
            if mesh.vertex_count == 0 {
                continue;
            }
            pass.set_bind_group(1, &self.pipes.obj_bg, &[(i as u32) * stride]);
            pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
            pass.draw(0..mesh.vertex_count, 0..1);
        }
    }

    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        linear_depth_view: Option<&wgpu::TextureView>,
        items: &[DrawItem],
    ) {
        // 1. Shadow Pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ShadowPass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.pipes.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.shadow_pipeline);
            pass.set_bind_group(0, &self.pipes.shadow_scene_bg, &[]);
            self.draw_items(&mut pass, items, |it| it.cast_shadow);
        }
        // 2. Main PBR Color Pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MainPBRPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.13, b: 0.16, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.main_pipeline);
            pass.set_bind_group(0, &self.pipes.scene_bg, &[]);
            self.draw_items(&mut pass, items, |it| !it.is_transparent);
            pass.set_pipeline(&self.pipes.transparent_pipeline);
            pass.set_bind_group(0, &self.pipes.scene_bg, &[]);
            self.draw_items(&mut pass, items, |it| it.is_transparent);
        }
        // 3. Optional Metric Linear Depth Pass (RGB-D Perception)
        if let Some(ld_view) = linear_depth_view {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("LinearDepthPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ld_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.depth_pipeline);
            pass.set_bind_group(0, &self.pipes.scene_bg, &[]);
            self.draw_items(&mut pass, items, |it| it.include_in_depth);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view(
        &mut self,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        geoms: &[GeomSnapshot],
        deformables: &[DeformableRenderMesh],
        thermal: &KitchenThermalState,
        viz: Option<&VizOverlay>,
        dt_vis: f32,
    ) {
        let need_depth = !matches!(&self.window_depth_tex, Some((w, h, _, _)) if *w == width && *h == height);
        if need_depth {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("WindowDepth"),
                size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            self.window_depth_tex = Some((width, height, tex, view));
        }
        let items = self.build_draw_list(cam_pos, geoms, deformables, thermal, viz, dt_vis, true);
        self.upload_uniforms(view_proj, cam_pos, cam_fwd, thermal, &items);

        let depth_view = &self.window_depth_tex.as_ref().unwrap().3;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_passes(&mut encoder, target_view, depth_view, None, &items);
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_rgbd(
        &mut self,
        cam: &CameraPose,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        deformables: &[DeformableRenderMesh],
        thermal: &KitchenThermalState,
        include_fx: bool,
    ) -> Result<RgbdFrame> {
        let (vp, eye, fwd) = mujoco_camera_view_proj(cam, width as f32 / height.max(1) as f32);
        self.capture_rgbd_raw(vp, eye, fwd, cam.clone(), width, height, geoms, deformables, thermal, include_fx)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_rgb_from_view(
        &mut self,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        deformables: &[DeformableRenderMesh],
        thermal: &KitchenThermalState,
    ) -> Result<Vec<u8>> {
        let dummy = CameraPose { pos: cam_pos, rot: Mat3::IDENTITY, fovy_deg: 46.0 };
        Ok(self.capture_rgbd_raw(view_proj, cam_pos, cam_fwd, dummy, width, height, geoms, deformables, thermal, true)?.rgb)
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_rgbd_raw(
        &mut self,
        view_proj: Mat4,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        cam: CameraPose,
        width: u32,
        height: u32,
        geoms: &[GeomSnapshot],
        deformables: &[DeformableRenderMesh],
        thermal: &KitchenThermalState,
        include_fx: bool,
    ) -> Result<RgbdFrame> {
        let reuse = self.offscreen_cache.as_ref().is_some_and(|t| t.width == width && t.height == height);
        if !reuse {
            self.offscreen_cache = Some(OffscreenTargets::new(&self.device, self.surface_format, width, height));
        }
        let items = self.build_draw_list(cam_pos, geoms, deformables, thermal, None, 0.0, include_fx);
        self.upload_uniforms(view_proj, cam_pos, cam_fwd, thermal, &items);

        let targets = self.offscreen_cache.as_ref().unwrap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_passes(&mut encoder, &targets.color_view, &targets.depth_z_view, Some(&targets.linear_depth_view), &items);

        let ext = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &targets.color_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &targets.color_readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(targets.color_bytes_per_row), rows_per_image: Some(height) } },
            ext,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &targets.linear_depth_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &targets.depth_readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(targets.depth_bytes_per_row), rows_per_image: Some(height) } },
            ext,
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let c_slice = targets.color_readback.slice(..);
        let d_slice = targets.depth_readback.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        c_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
        d_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv()??;
        rx2.recv()??;

        let is_bgra = matches!(self.surface_format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        let c_view = c_slice.get_mapped_range()?;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for row in 0..height {
            let start = (row * targets.color_bytes_per_row) as usize;
            for px in c_view[start..start + (width * 4) as usize].chunks_exact(4) {
                if is_bgra { rgb.extend_from_slice(&[px[2], px[1], px[0]]); }
                else { rgb.extend_from_slice(&[px[0], px[1], px[2]]); }
            }
        }
        drop(c_view);
        targets.color_readback.unmap();

        let d_view = d_slice.get_mapped_range()?;
        let mut depth_m = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            let start = (row * targets.depth_bytes_per_row) as usize;
            for px in d_view[start..start + (width * 4) as usize].chunks_exact(4) {
                depth_m.push(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
            }
        }
        drop(d_view);
        targets.depth_readback.unmap();

        let half_h = (0.5 * cam.fovy_deg.to_radians()).tan();
        let half_w = half_h * (width as f32 / height.max(1) as f32);
        let mut points_world = Vec::with_capacity((width * height) as usize);
        let mut valid_mask = Vec::with_capacity((width * height) as usize);
        for v in 0..height {
            let y_unit = -2.0 * half_h * (((v as f32 + 0.5) / height as f32) - 0.5);
            for u in 0..width {
                let x_unit = 2.0 * half_w * (((u as f32 + 0.5) / width as f32) - 0.5);
                let z = depth_m[(v * width + u) as usize];
                if z > 0.05 && z < 4.5 {
                    let pw = cam.pos + cam.rot * Vec3::new(x_unit * z, y_unit * z, -z);
                    points_world.push([pw.x as f64, pw.y as f64, pw.z as f64]);
                    valid_mask.push(true);
                } else {
                    points_world.push([0.0, 0.0, 0.0]);
                    valid_mask.push(false);
                }
            }
        }

        Ok(RgbdFrame { width, height, rgb, depth_m, points_world, valid_mask, cam })
    }
}
